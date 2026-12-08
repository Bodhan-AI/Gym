# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 MathVDiagram authors (diagram-ai/mathvdiagram)
# SPDX-License-Identifier: Apache-2.0
# The TikZ preamble and the pdflatex/pdftoppm/cairosvg calls are adapted from mathvdiagram/benchmark/generate.py at
# https://github.com/diagram-ai/mathvdiagram/tree/778150d (Apache-2.0).
"""Compile one extracted answer to a PNG. Runs only inside the renderer container, never on the Gym host.

Usage (inside the container)::

    python -I renderer.py JOB_DIR        # reads JOB_DIR/request.json, writes JOB_DIR/output.png + result.json
    python -I renderer.py --check        # dependency preflight

The compilers follow the paper (arXiv 2608.08964, Sec. 4): the detected format is tried first and, if it fails, the
remaining two in the order TikZ, SVG, Python. An answer whose format is unknown tries all three in that order. One
addition: a fallback compiler is tried only when the code has markers of its format (LaTeX/TikZ drawing commands for
TikZ, an ``<svg`` tag for SVG; Python is always tried). Without it, the TikZ step would typeset any text, such as
prose or Python that failed, as a page of text and count it as a compiled diagram.

- TikZ/LaTeX: the authors' preamble is added when the code has no ``\\documentclass``; pdflatex (60 s), then pdftoppm
  at 300 DPI, first page (15 s).
- SVG: cairosvg at 800 px wide, height from the SVG's own aspect ratio (60 s). A fragment without an ``<svg`` root is
  wrapped in the authors' 800x600 canvas.
- Python: run with matplotlib's Agg backend (30 s). Every figure save and ``plt.show()`` is redirected to the output
  at 300 DPI with ``bbox_inches='tight'``; PIL saves to a file name are redirected too; if nothing was saved when the
  program finishes normally, the current matplotlib figure is saved (a program that raises gets no such save). The program's exit status is ignored, as in the authors' code:
  a compiler succeeds when it leaves a decodable image.

Each compiler runs in its own process group with an address-space limit; a timeout kills the whole group. The caller
runs this script with no network and a read-only root file system.
"""

import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


COMPILER_ORDER = ("tikz", "svg", "python")
LOG_TAIL_CHARS = 2000

TIKZ_PREAMBLE = (
    "\\documentclass[border=2pt]{standalone}\n"
    "\\usepackage{tikz}\n"
    "\\usepackage{tikz-3dplot}\n"
    "\\usepackage{pgfplots}\n"
    "\\pgfplotsset{compat=1.18}\n"
    "\\usepackage{amsmath,amssymb,amsfonts}\n"
    "\\usepackage{xcolor}\n"
    "\\usepackage{graphicx}\n"
    "\\usepackage{lmodern}\n"
    "\\usepackage[T1]{fontenc}\n"
    "\\usepackage{circuitikz}\n"
    "\\usepackage{tikz-cd}\n"
    "\\usetikzlibrary{\n"
    "  calc,positioning,shapes.geometric,shapes.misc,shapes.symbols,\n"
    "  shapes.arrows,shapes.multipart,\n"
    "  decorations.pathmorphing,decorations.markings,decorations.pathreplacing,\n"
    "  decorations.text,\n"
    "  arrows.meta,arrows,\n"
    "  angles,quotes,\n"
    "  intersections,through,\n"
    "  patterns,shadings,\n"
    "  backgrounds,fit,\n"
    "  matrix,chains,trees,\n"
    "  3d,perspective,\n"
    "  plotmarks,\n"
    "  automata,petri,\n"
    "  mindmap,shadows,\n"
    "  spy,turtle,\n"
    "  folding,\n"
    "  babel,\n"
    "}\n"
    "\\begin{document}\n"
)

# Runs in a child interpreter: render one SVG file with cairosvg at a fixed width.
SVG_SCRIPT = """
import sys, cairosvg
source, target, width = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(source, "rb") as handle:
    cairosvg.svg2png(bytestring=handle.read(), write_to=target, output_width=width)
"""

# Runs in a child interpreter before the candidate program: route every save to the output path.
PYTHON_LAUNCHER = """
import os, runpy, sys
output, dpi = sys.argv[1], int(sys.argv[2])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
saved = []
_savefig = Figure.savefig
def savefig(figure, *args, **kwargs):
    _savefig(figure, output, format="png", dpi=dpi, bbox_inches="tight")
    saved.append(True)
Figure.savefig = savefig
def show(*args, **kwargs):
    if plt.get_fignums():
        plt.gcf().savefig(output)
plt.show = show
try:
    from PIL import Image
    _image_save = Image.Image.save
    def image_save(image, fp, *args, **kwargs):
        if isinstance(fp, (str, bytes, os.PathLike)):
            _image_save(image, output, format="PNG")
            saved.append(True)
        else:
            _image_save(image, fp, *args, **kwargs)
    Image.Image.save = image_save
except ImportError:
    pass
sys.argv = ["candidate.py"]
runpy.run_path("candidate.py", run_name="__main__")
# Reached only when the program finishes normally, like the save the authors append to the end of the code.
if not saved and plt.get_fignums():
    plt.gcf().savefig(output)
"""


def _limit_memory(limit_bytes: int | None):
    def apply() -> None:
        if limit_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    return apply


def _run(argv: list[str], *, cwd: Path, timeout_s: float, memory_limit_bytes: int | None) -> tuple[str, str]:
    """Run one compiler step; returns (outcome, log tail), outcome being "exited", "exit_<code>" or "timeout".

    Output goes to a file, not a pipe, so a descendant that leaves the process group cannot keep this call waiting.
    """
    log_path = cwd / f".{Path(argv[0]).name}.log"
    with open(log_path, "wb") as log_file:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=_limit_memory(memory_limit_bytes),
        )
        try:
            process.wait(timeout=timeout_s)
            outcome = "exited" if process.returncode == 0 else f"exit_{process.returncode}"
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            outcome = "timeout"
    with open(log_path, "rb") as log_file:
        log_file.seek(max(0, log_path.stat().st_size - 4 * LOG_TAIL_CHARS))
        return outcome, log_file.read().decode("utf-8", errors="replace")[-LOG_TAIL_CHARS:]


def _decodable(path: Path) -> bool:
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        return False
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as image:
            image.load()
        return True
    except Exception:
        return False


def compile_tikz(code: str, work: Path, output: Path, request: dict) -> tuple[str, str]:
    if "\\documentclass" not in code:
        code = f"{TIKZ_PREAMBLE}{code}\n\\end{{document}}"
    (work / "diagram.tex").write_text(code, encoding="utf-8")
    outcome, log = _run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "diagram.tex"],
        cwd=work,
        timeout_s=request["tikz_timeout_s"],
        memory_limit_bytes=request["memory_limit_bytes"],
    )
    if outcome == "timeout":
        return "pdflatex_timeout", log
    if not (work / "diagram.pdf").is_file():
        return "pdflatex_failed", log
    outcome, log = _run(
        ["pdftoppm", "-png", "-r", str(request["tikz_dpi"]), "-singlefile", "diagram.pdf", "page"],
        cwd=work,
        timeout_s=request["pdftoppm_timeout_s"],
        memory_limit_bytes=request["memory_limit_bytes"],
    )
    if outcome == "timeout":
        return "pdftoppm_timeout", log
    if not _decodable(work / "page.png"):
        return "pdftoppm_failed", log
    shutil.move(work / "page.png", output)
    return "ok", log


def compile_svg(code: str, work: Path, output: Path, request: dict) -> tuple[str, str]:
    if "<svg" not in code.lower():
        code = f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600">\n{code}\n</svg>'
    (work / "diagram.svg").write_text(code, encoding="utf-8")
    outcome, log = _run(
        [sys.executable, "-I", "-c", SVG_SCRIPT, "diagram.svg", "page.png", str(request["svg_width"])],
        cwd=work,
        timeout_s=request["svg_timeout_s"],
        memory_limit_bytes=request["memory_limit_bytes"],
    )
    if outcome == "timeout":
        return "svg_timeout", log
    if not _decodable(work / "page.png"):
        return "svg_failed", log
    shutil.move(work / "page.png", output)
    return "ok", log


def compile_python(code: str, work: Path, output: Path, request: dict) -> tuple[str, str]:
    (work / "candidate.py").write_text(code, encoding="utf-8")
    page = work / "page.png"
    outcome, log = _run(
        [sys.executable, "-I", "-c", PYTHON_LAUNCHER, str(page), str(request["python_dpi"])],
        cwd=work,
        timeout_s=request["python_timeout_s"],
        memory_limit_bytes=request["memory_limit_bytes"],
    )
    if outcome == "timeout":
        return "python_timeout", log
    if not _decodable(page):
        return "python_failed", log
    shutil.move(page, output)
    return "ok", log


COMPILERS = {"tikz": compile_tikz, "svg": compile_svg, "python": compile_python}


TIKZ_MARKERS = re.compile(
    r"\\(?:begin\{(?:tikzpicture|document|axis|circuitikz)\}|documentclass|tikz|draw|filldraw|fill|node|path|shade"
    r"|coordinate|foreach|addplot|clip)(?![a-zA-Z])"
)


def fits(name: str, code: str) -> bool:
    """Whether a fallback compiler may try the code: it must carry markers of that compiler's format."""
    if name == "tikz":
        return TIKZ_MARKERS.search(code) is not None
    if name == "svg":
        return "<svg" in code.lower()
    return True


def compiler_order(detected_format: str, code: str) -> list[str]:
    """The detected format first, then the remaining compilers, in the fixed order, that fit the code."""
    first = [detected_format] if detected_format in COMPILERS else []
    return first + [name for name in COMPILER_ORDER if name not in first and fits(name, code)]


def render(job: Path) -> dict:
    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    output = job / "output.png"
    attempts = []
    for name in compiler_order(request["format"], request["code"]):
        work = job / f"work_{name}"
        work.mkdir()
        started = time.monotonic()
        try:
            outcome, log = COMPILERS[name](request["code"], work, output, request)
        except Exception as exc:  # A compiler that cannot even be started counts as a failed attempt.
            outcome, log = f"{name}_error", f"{type(exc).__name__}: {exc}"
        attempts.append(
            {"compiler": name, "outcome": outcome, "seconds": round(time.monotonic() - started, 3), "log": log}
        )
        if outcome == "ok":
            return {"status": "ok", "compiler": name, "attempts": attempts}
    return {"status": "compile_failed", "compiler": None, "attempts": attempts}


CHECK_REQUEST = {
    "tikz_timeout_s": 120,
    "pdftoppm_timeout_s": 60,
    "svg_timeout_s": 60,
    "python_timeout_s": 120,
    "memory_limit_bytes": 8 * 1024**3,
    "tikz_dpi": 300,
    "svg_width": 800,
    "python_dpi": 300,
}
CHECK_CASES = {
    "tikz": "\\begin{tikzpicture}\\draw (0,0) -- (1,1) node[right] {$x^2$}; \\tdplotsetmaincoords{60}{110}"
    "\\begin{axis}[width=3cm]\\addplot {x};\\end{axis}\\draw (0,0) to[R] (2,0);\\end{tikzpicture}",
    "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"><circle cx="50" cy="50" r="40"/></svg>',
    "python": "import numpy, scipy, sympy, networkx, shapely, seaborn, pandas\nimport matplotlib.pyplot as plt\n"
    "plt.plot([0, 1], [0, 1])\nplt.savefig('ignored.pdf')",
}


def check() -> None:
    """Fail unless every compiler renders a known-good answer of its own format."""
    import tempfile

    for name, code in CHECK_CASES.items():
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            (job / "request.json").write_text(json.dumps({**CHECK_REQUEST, "code": code, "format": name}))
            result = render(job)
            if result["compiler"] != name:
                raise SystemExit(f"renderer check failed for {name}: {json.dumps(result)[:4000]}")
    print("renderer check passed")


if __name__ == "__main__":  # pragma: no cover (runs inside the sandbox; see tests/test_sandbox.py)
    if sys.argv[1:] == ["--check"]:
        check()
    elif len(sys.argv) == 2:
        job_dir = Path(sys.argv[1])
        (job_dir / "result.json").write_text(json.dumps(render(job_dir)), encoding="utf-8")
    else:
        raise SystemExit(__doc__)
