# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host side of the render sandbox.

The unit tests replace the sandbox command with small shell scripts. The integration tests at the end run the real
sandbox and compilers; they need the unpacked renderer image: set MATHVDIAGRAM_TEST_ROOTFS to its directory on a
Linux host with unprivileged user namespaces.
"""

import asyncio
import os
import shutil
from pathlib import Path

import pytest

from resources_servers.mathvdiagram import sandbox
from resources_servers.mathvdiagram.sandbox import RenderLimits, check_rootfs, preflight, render, sandbox_command

from .conftest import png, triangle


PNG = png(triangle())


def test_limits_request_and_deadline() -> None:
    limits = RenderLimits()
    assert limits.request() == {
        "tikz_timeout_s": 60.0,
        "pdftoppm_timeout_s": 15.0,
        "svg_timeout_s": 60.0,
        "python_timeout_s": 30.0,
        "memory_limit_bytes": 8 * 1024**3,
        "tikz_dpi": 300,
        "svg_width": 800,
        "python_dpi": 300,
    }
    assert limits.deadline_s == 60 + 15 + 60 + 30 + 60


def test_sandbox_command() -> None:
    command = sandbox_command(Path("/rootfs"), Path("/job"), RenderLimits(workspace_size_mib=512), "/workspace")
    assert command[:8] == [
        "unshare",
        "--user",
        "--map-root-user",
        "--mount",
        "--net",
        "--pid",
        "--fork",
        "--kill-child",
    ]
    assert command[8:] == ["/bin/sh", str(sandbox.ENTER_SCRIPT), "/rootfs", "/job", "512", "/workspace"]


def test_check_rootfs_names_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing usr/local/bin/python"):
        check_rootfs(tmp_path)


def fake_sandbox(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    """Run ``script`` (sh, with $1 = the job directory) instead of the real sandbox."""

    def command(rootfs: Path, job: Path, limits: RenderLimits, *args: str) -> list[str]:
        return ["sh", "-c", script, "sandbox", str(job)]

    monkeypatch.setattr(sandbox, "sandbox_command", command)


def run(code: str = "x", fmt: str = "python", limits: RenderLimits | None = None) -> sandbox.RenderOutcome:
    return asyncio.run(render(code, fmt, rootfs=Path("/unused"), limits=limits or RenderLimits()))


def test_ok_returns_the_png(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "out.png").write_bytes(PNG)
    fake_sandbox(
        monkeypatch,
        f'grep -q \'"format": "svg"\' "$1/request.json" && cp {tmp_path}/out.png "$1/output.png" && '
        'echo \'{"status": "ok", "compiler": "svg", "attempts": [{"compiler": "svg", "outcome": "ok"}]}\' > "$1/result.json"',
    )
    outcome = run("<svg/>", "svg")
    assert (outcome.status, outcome.compiler, outcome.png) == ("ok", "svg", PNG)
    assert outcome.attempts == [{"compiler": "svg", "outcome": "ok"}]


def test_compile_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sandbox(monkeypatch, 'echo \'{"status": "compile_failed", "attempts": "junk"}\' > "$1/result.json"')
    outcome = run()
    assert (outcome.status, outcome.attempts, outcome.png) == ("compile_failed", [], None)


@pytest.mark.parametrize(
    "script,error",
    [
        ("echo boom; exit 1", "no valid result.json (exit 1): boom"),
        ('echo "{not json" > "$1/result.json"', "no valid result.json"),
        ('echo \'{"status": "maybe"}\' > "$1/result.json"', "no valid result.json"),
        ('ln -s /etc/hostname "$1/result.json"', "no valid result.json"),
        ('echo \'{"status": "ok"}\' > "$1/result.json"', "no output.png"),
        ('echo \'{"status": "ok"}\' > "$1/result.json"; ln -s /etc/hostname "$1/output.png"', "no output.png"),
        ('echo \'{"status": "ok"}\' > "$1/result.json"; mkdir "$1/output.png"', "no output.png"),
    ],
)
def test_sandbox_failures(monkeypatch: pytest.MonkeyPatch, script: str, error: str) -> None:
    fake_sandbox(monkeypatch, script)
    outcome = run()
    assert outcome.status == "sandbox_failed" and error in outcome.error


def test_deadline_kills_the_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sandbox(monkeypatch, "sleep 30")
    limits = RenderLimits(
        tikz_timeout_s=0.1, pdftoppm_timeout_s=0.1, svg_timeout_s=0.1, python_timeout_s=0.1, overhead_s=0.1
    )
    outcome = run(limits=limits)
    assert outcome.status == "sandbox_failed" and "deadline" in outcome.error


def test_cancellation_kills_the_sandbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    marker = tmp_path / "still-running"
    fake_sandbox(monkeypatch, f"sleep 2; touch {marker}")

    async def cancel() -> None:
        task = asyncio.create_task(render("x", "python", rootfs=Path("/unused"), limits=RenderLimits()))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(2.5)

    asyncio.run(cancel())
    assert not marker.exists()


def test_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "check_rootfs", lambda rootfs: None)
    fake_sandbox(monkeypatch, 'test -f "$1/renderer.py" && echo "renderer check passed"')
    assert "renderer check passed" in preflight(Path("/unused"), RenderLimits())
    fake_sandbox(monkeypatch, "echo broken; exit 2")
    with pytest.raises(RuntimeError, match="preflight failed \\(exit 2\\): broken"):
        preflight(Path("/unused"), RenderLimits())


# --- Real sandbox ------------------------------------------------------------------------------------------------

ROOTFS = os.environ.get("MATHVDIAGRAM_TEST_ROOTFS")
real = pytest.mark.skipif(
    not ROOTFS or shutil.which("unshare") is None, reason="set MATHVDIAGRAM_TEST_ROOTFS to the unpacked renderer image"
)
FAST = RenderLimits(python_timeout_s=10, svg_timeout_s=20, tikz_timeout_s=30)


def real_run(code: str, fmt: str, limits: RenderLimits = FAST) -> sandbox.RenderOutcome:
    return asyncio.run(render(code, fmt, rootfs=Path(ROOTFS), limits=limits))


def attempts(outcome: sandbox.RenderOutcome) -> list[tuple[str, str]]:
    return [(attempt["compiler"], attempt["outcome"]) for attempt in outcome.attempts]


@real
def test_real_preflight() -> None:
    assert "renderer check passed" in preflight(Path(ROOTFS), FAST)


@real
@pytest.mark.parametrize(
    "code,fmt,compiler",
    [
        ("\\begin{tikzpicture}\\draw (0,0) circle (1) node {$\\pi$};\\end{tikzpicture}", "tikz", "tikz"),
        (
            "\\documentclass{standalone}\\usepackage{tikz}\\begin{document}\\tikz\\draw (0,0)--(1,1);\\end{document}",
            "tikz",
            "tikz",
        ),
        (
            '<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="40" height="10"><rect width="40" height="10"/></svg>',
            "svg",
            "svg",
        ),
        ('<circle cx="50" cy="50" r="40"/>', "svg", "svg"),
        (
            "import os\nimport matplotlib.pyplot as plt\nplt.plot([0, 1])\nplt.savefig(os.path.join('out', 'a.png'))",
            "python",
            "python",
        ),
        (
            "import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nax.plot([0, 1])\nax.figure.savefig('x.svg')",
            "python",
            "python",
        ),
        ("import matplotlib.pyplot as plt\nplt.plot([0, 1])\nplt.show()", "python", "python"),
        ("import matplotlib.pyplot as plt\nplt.plot([0, 1])", "python", "python"),
        ("from PIL import Image\nImage.new('RGB', (20, 10), 'red').save('picture.png')", "python", "python"),
        (
            "import matplotlib.pyplot as plt\nplt.plot([0, 1])\nplt.savefig('a.png')\nraise SystemExit(3)",
            "python",
            "python",
        ),
    ],
)
def test_real_renders(code: str, fmt: str, compiler: str) -> None:
    outcome = real_run(code, fmt)
    assert outcome.status == "ok" and outcome.compiler == compiler, outcome
    assert outcome.png.startswith(b"\x89PNG")


@real
def test_real_svg_keeps_its_aspect_ratio() -> None:
    import io

    from PIL import Image

    outcome = real_run(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 100"><rect width="400" height="100"/></svg>', "svg"
    )
    assert Image.open(io.BytesIO(outcome.png)).size == (800, 200)


@real
@pytest.mark.parametrize(
    "code,fmt,expected",
    [
        # No figure at all: nothing is saved.
        ("x = 1", "python", [("python", "python_failed")]),
        # A program that raises before saving gets no end-of-program save.
        (
            "import matplotlib.pyplot as plt\nplt.plot([0, 1])\nraise ValueError('late')",
            "python",
            [("python", "python_failed")],
        ),
        # Prose never becomes a typeset picture: TikZ and SVG do not fit it.
        ("I am sorry, I cannot draw this.", "unknown", [("python", "python_failed")]),
        ("while True: pass", "python", [("python", "python_timeout")]),
        ("x = bytearray(16 * 1024 ** 3)", "python", [("python", "python_failed")]),
        (
            "\\begin{tikzpicture}\\draw (0,0) -- (\\end{tikzpicture}",
            "tikz",
            [("tikz", "pdflatex_failed"), ("python", "python_failed")],
        ),
        ("<svg><unclosed></svg>", "svg", [("svg", "svg_failed"), ("python", "python_failed")]),
    ],
)
def test_real_compile_failures(code: str, fmt: str, expected: list[tuple[str, str]]) -> None:
    outcome = real_run(code, fmt)
    assert outcome.status == "compile_failed" and attempts(outcome) == expected, outcome


@real
def test_real_fallback_rescues_a_mislabelled_answer() -> None:
    outcome = real_run('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>', "python")
    assert outcome.compiler == "svg" and attempts(outcome) == [("python", "python_failed"), ("svg", "ok")]


@real
@pytest.mark.parametrize(
    "probe",
    [
        "import urllib.request\nurllib.request.urlopen('http://pypi.org', timeout=3)",
        f"open({str(Path(__file__))!r}).read()",
        "open('/usr/local/bin/python', 'ab')",
    ],
)
def test_real_isolation(probe: str) -> None:
    """No network, no host files, read-only image: each probe fails, so the answer does not compile."""
    outcome = real_run(probe + "\nimport matplotlib.pyplot as plt\nplt.plot([0, 1])", "python")
    assert outcome.status == "compile_failed", outcome
