# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiler routing and bookkeeping of renderer.py, with the compiler processes replaced by stand-ins.

The real compilers (pdflatex, pdftoppm, cairosvg, matplotlib) run only inside the renderer image; test_sandbox.py
exercises them there when MATHVDIAGRAM_TEST_ROOTFS is set.
"""

import json
import sys
from pathlib import Path

import pytest

from resources_servers.mathvdiagram import renderer

from .conftest import png, triangle


REQUEST = {**renderer.CHECK_REQUEST, "memory_limit_bytes": None}
PNG = png(triangle())


@pytest.mark.parametrize(
    "fmt,code,order",
    [
        ("tikz", "anything", ["tikz", "python"]),
        ("svg", "<svg/>", ["svg", "python"]),
        ("python", "x = 1", ["python"]),
        ("python", "s = '<svg/>'", ["python", "svg"]),
        ("unknown", "\\draw (0,0) -- (1,1);", ["tikz", "python"]),
        ("unknown", "\\begin{tikzpicture}<svg>", ["tikz", "svg", "python"]),
        ("unknown", "hello world", ["python"]),
        # \nodes is not \node: markers must be whole command names.
        ("unknown", "\\nodes", ["python"]),
    ],
)
def test_compiler_order(fmt: str, code: str, order: list[str]) -> None:
    assert renderer.compiler_order(fmt, code) == order


def test_run_reports_exit_status_and_log(tmp_path: Path) -> None:
    assert renderer._run(["sh", "-c", "echo hello"], cwd=tmp_path, timeout_s=10, memory_limit_bytes=None) == (
        "exited",
        "hello\n",
    )
    outcome, log = renderer._run(
        ["sh", "-c", "echo bad >&2; exit 3"], cwd=tmp_path, timeout_s=10, memory_limit_bytes=None
    )
    assert (outcome, log) == ("exit_3", "bad\n")


def test_run_kills_the_process_group_on_timeout(tmp_path: Path) -> None:
    outcome, _ = renderer._run(
        ["sh", "-c", "sleep 30 & sleep 30"], cwd=tmp_path, timeout_s=0.5, memory_limit_bytes=None
    )
    assert outcome == "timeout"


def test_run_applies_the_memory_limit(tmp_path: Path) -> None:
    code = "x = bytearray(512 * 1024 * 1024)"
    outcome, log = renderer._run(
        [sys.executable, "-c", code], cwd=tmp_path, timeout_s=30, memory_limit_bytes=256 * 1024**2
    )
    assert outcome == "exit_1" and "MemoryError" in log


def test_decodable(tmp_path: Path) -> None:
    good, bad, link = tmp_path / "good.png", tmp_path / "bad.png", tmp_path / "link.png"
    good.write_bytes(PNG)
    bad.write_bytes(b"not an image")
    link.symlink_to(good)
    assert renderer._decodable(good)
    assert not renderer._decodable(bad)
    assert not renderer._decodable(link)
    assert not renderer._decodable(tmp_path / "missing.png")


class FakeRun:
    """Stands in for renderer._run: records each call and plays scripted outcomes, creating the declared files."""

    def __init__(self, *steps: tuple[str, str | None]) -> None:
        self.steps = list(steps)
        self.calls: list[list[str]] = []

    def __call__(
        self, argv: list[str], *, cwd: Path, timeout_s: float, memory_limit_bytes: int | None
    ) -> tuple[str, str]:
        self.calls.append(argv)
        outcome, creates = self.steps.pop(0)
        if creates:
            (cwd / creates).write_bytes(PNG if creates.endswith(".png") else b"%PDF")
        return outcome, f"log of {argv[0]}"


def run_compiler(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, code: str, fake: FakeRun) -> str:
    monkeypatch.setattr(renderer, "_run", fake)
    work = tmp_path / "work"
    work.mkdir()
    outcome, _ = renderer.COMPILERS[name](code, work, tmp_path / "output.png", REQUEST)
    return outcome


def test_tikz_adds_the_preamble_only_without_a_documentclass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = FakeRun(("exited", "diagram.pdf"), ("exited", "page.png"))
    assert run_compiler(monkeypatch, tmp_path, "tikz", "\\draw (0,0);", fake) == "ok"
    tex = (tmp_path / "work" / "diagram.tex").read_text()
    assert tex.startswith(renderer.TIKZ_PREAMBLE) and tex.endswith("\\draw (0,0);\n\\end{document}")
    assert fake.calls[0][0] == "pdflatex" and fake.calls[1][:4] == ["pdftoppm", "-png", "-r", "300"]
    assert (tmp_path / "output.png").read_bytes() == PNG


def test_tikz_keeps_a_full_document(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    document = "\\documentclass{standalone}\\begin{document}x\\end{document}"
    run_compiler(monkeypatch, tmp_path, "tikz", document, FakeRun(("exited", "diagram.pdf"), ("exited", "page.png")))
    assert (tmp_path / "work" / "diagram.tex").read_text() == document


@pytest.mark.parametrize(
    "steps,outcome",
    [
        ([("timeout", None)], "pdflatex_timeout"),
        ([("exit_1", None)], "pdflatex_failed"),
        ([("exited", "diagram.pdf"), ("timeout", None)], "pdftoppm_timeout"),
        ([("exited", "diagram.pdf"), ("exit_1", None)], "pdftoppm_failed"),
    ],
)
def test_tikz_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, steps: list, outcome: str) -> None:
    assert run_compiler(monkeypatch, tmp_path, "tikz", "\\draw;", FakeRun(*steps)) == outcome
    assert not (tmp_path / "output.png").exists()


@pytest.mark.parametrize(
    "code,wrapped",
    [
        ("<circle r='1'/>", True),
        ('<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"/>', False),
        ("<!-- c -->\n<SVG/>", False),
    ],
)
def test_svg_wraps_only_fragments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: str, wrapped: bool) -> None:
    fake = FakeRun(("exited", "page.png"))
    assert run_compiler(monkeypatch, tmp_path, "svg", code, fake) == "ok"
    written = (tmp_path / "work" / "diagram.svg").read_text()
    assert written.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600">') is wrapped
    assert fake.calls[0][-1] == "800"


@pytest.mark.parametrize("steps,outcome", [([("timeout", None)], "svg_timeout"), ([("exit_1", None)], "svg_failed")])
def test_svg_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, steps: list, outcome: str) -> None:
    assert run_compiler(monkeypatch, tmp_path, "svg", "<svg/>", FakeRun(*steps)) == outcome


@pytest.mark.parametrize(
    "steps,outcome",
    [
        ([("exited", "page.png")], "ok"),
        # The exit status is ignored when an image was saved, as in the authors' code.
        ([("exit_1", "page.png")], "ok"),
        ([("exit_1", None)], "python_failed"),
        ([("timeout", None)], "python_timeout"),
    ],
)
def test_python(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, steps: list, outcome: str) -> None:
    fake = FakeRun(*steps)
    assert run_compiler(monkeypatch, tmp_path, "python", "print(1)", fake) == outcome
    assert (tmp_path / "work" / "candidate.py").read_text() == "print(1)"
    assert fake.calls[0][-1] == "300"


def write_job(job: Path, code: str, fmt: str) -> None:
    job.mkdir(exist_ok=True)
    (job / "request.json").write_text(json.dumps({**REQUEST, "code": code, "format": fmt}))


def test_render_falls_back_to_a_compiler_that_fits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Python fails, then SVG (the code has an <svg tag) succeeds; TikZ is skipped because the code has no LaTeX.
    monkeypatch.setattr(renderer, "_run", FakeRun(("exit_1", None), ("exited", "page.png")))
    write_job(tmp_path, "<svg/>", "python")
    result = renderer.render(tmp_path)
    assert result["status"] == "ok" and result["compiler"] == "svg"
    assert [(a["compiler"], a["outcome"]) for a in result["attempts"]] == [("python", "python_failed"), ("svg", "ok")]
    assert (tmp_path / "output.png").read_bytes() == PNG


def test_render_reports_a_compile_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(renderer, "_run", FakeRun(("timeout", None)))
    write_job(tmp_path, "while True: pass", "python")
    assert renderer.render(tmp_path) == {
        "status": "compile_failed",
        "compiler": None,
        "attempts": [
            {
                "compiler": "python",
                "outcome": "python_timeout",
                "seconds": pytest.approx(0, abs=1),
                "log": "log of " + sys.executable,
            }
        ],
    }


def test_render_counts_a_compiler_crash_as_a_failed_attempt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def broken(*args: object, **kwargs: object) -> tuple[str, str]:
        raise FileNotFoundError("pdflatex")

    monkeypatch.setattr(renderer, "_run", broken)
    write_job(tmp_path, "\\draw;", "tikz")
    result = renderer.render(tmp_path)
    assert result["status"] == "compile_failed"
    assert [a["outcome"] for a in result["attempts"]] == ["tikz_error", "python_error"]


def test_check_passes_and_fails(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(
        renderer, "render", lambda job: {"compiler": json.loads((job / "request.json").read_text())["format"]}
    )
    renderer.check()
    assert "renderer check passed" in capsys.readouterr().out
    monkeypatch.setattr(renderer, "render", lambda job: {"compiler": None})
    with pytest.raises(SystemExit, match="renderer check failed for tikz"):
        renderer.check()
