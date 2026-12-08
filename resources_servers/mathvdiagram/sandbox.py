# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run renderer.py on one answer in a throwaway Linux-namespace sandbox over the unpacked renderer image.

The image is a plain directory (``unsquashfs`` of the renderer ``.sqsh``, see ``sandbox_image/README.md``), so the
host needs only ``unshare`` and unprivileged user namespaces, not a container runtime. ``sandbox_enter.sh`` sets up
the isolation. Model code never runs outside it.

A render has three outcomes:

- ``ok``: a compiler produced a decodable image (``png`` holds its bytes).
- ``compile_failed``: every compiler failed or hit its limit. This is the model's failure (an unmasked zero).
- ``sandbox_failed``: the sandbox did not report a result (it could not start, exceeded its overall deadline, or
  left no valid ``result.json``). This says nothing about the answer, so the row is masked.
"""

import asyncio
import json
import os
import shutil
import signal
import stat
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


PACKAGE_DIR = Path(__file__).resolve().parent
RENDERER = PACKAGE_DIR / "renderer.py"
ENTER_SCRIPT = PACKAGE_DIR / "sandbox_enter.sh"
UNSHARE = ("unshare", "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork", "--kill-child")
OUTPUT_TAIL_CHARS = 4000


@dataclass(frozen=True)
class RenderLimits:
    tikz_timeout_s: float = 60.0
    pdftoppm_timeout_s: float = 15.0
    svg_timeout_s: float = 60.0
    python_timeout_s: float = 30.0
    memory_limit_gib: float = 8.0
    tikz_dpi: int = 300
    svg_width: int = 800
    python_dpi: int = 300
    workspace_size_mib: int = 2048
    # Added to the sum of the compiler limits to bound the whole sandbox run.
    overhead_s: float = 60.0

    def request(self) -> dict[str, float | int]:
        return {
            "tikz_timeout_s": self.tikz_timeout_s,
            "pdftoppm_timeout_s": self.pdftoppm_timeout_s,
            "svg_timeout_s": self.svg_timeout_s,
            "python_timeout_s": self.python_timeout_s,
            "memory_limit_bytes": int(self.memory_limit_gib * 1024**3),
            "tikz_dpi": self.tikz_dpi,
            "svg_width": self.svg_width,
            "python_dpi": self.python_dpi,
        }

    @property
    def deadline_s(self) -> float:
        compilers = self.tikz_timeout_s + self.pdftoppm_timeout_s + self.svg_timeout_s + self.python_timeout_s
        return compilers + self.overhead_s


@dataclass
class RenderOutcome:
    status: Literal["ok", "compile_failed", "sandbox_failed"]
    compiler: str | None = None
    attempts: list[dict] = field(default_factory=list)
    png: bytes | None = None
    error: str | None = None
    seconds: float = 0.0


def sandbox_command(rootfs: Path, job: Path, limits: RenderLimits, *renderer_args: str) -> list[str]:
    return [*UNSHARE, "/bin/sh", str(ENTER_SCRIPT), str(rootfs), str(job), str(limits.workspace_size_mib)] + list(
        renderer_args
    )


def check_rootfs(rootfs: Path) -> None:
    """Fail fast when the configured path is not an unpacked renderer image."""
    for required in ("usr/local/bin/python", "usr/bin/pdflatex", "usr/bin/pdftoppm", "usr/bin/setpriv", "workspace"):
        if not (rootfs / required).exists():
            raise FileNotFoundError(
                f"{rootfs} is not an unpacked mathvdiagram renderer image (missing {required}); "
                "see resources_servers/mathvdiagram/sandbox_image/README.md"
            )


def preflight(rootfs: Path, limits: RenderLimits, *, timeout_s: float = 600.0) -> str:
    """Run ``renderer.py --check`` in the sandbox: every compiler must render a known-good answer. Raises if not."""
    check_rootfs(rootfs)
    with tempfile.TemporaryDirectory(prefix="mathvdiagram-check-") as directory:
        job = Path(directory)
        shutil.copy(RENDERER, job / "renderer.py")
        (job / "request.json").write_text("{}", encoding="utf-8")
        completed = subprocess.run(
            sandbox_command(rootfs, job, limits, "--check"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
        )
    output = (completed.stdout + completed.stderr).decode("utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError(f"mathvdiagram renderer preflight failed (exit {completed.returncode}): {output[-4000:]}")
    return output


def _read_regular_file(path: Path) -> bytes | None:
    """The file's bytes if it is a regular file (never following a symbolic link), else None."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        return None
    with os.fdopen(descriptor, "rb") as handle:
        return handle.read()


async def _terminate(process: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await process.wait()


async def render(code: str, detected_format: str, *, rootfs: Path, limits: RenderLimits) -> RenderOutcome:
    """Compile one answer in a fresh sandbox."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    with tempfile.TemporaryDirectory(prefix="mathvdiagram-render-") as directory:
        job = Path(directory)
        shutil.copy(RENDERER, job / "renderer.py")
        request = {**limits.request(), "code": code, "format": detected_format}
        (job / "request.json").write_text(json.dumps(request), encoding="utf-8")
        process = await asyncio.create_subprocess_exec(
            *sandbox_command(rootfs, job, limits, "/workspace"),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout=limits.deadline_s)
        except TimeoutError:
            await _terminate(process)
            return RenderOutcome(
                status="sandbox_failed",
                error=f"the sandbox ran past its {limits.deadline_s:.0f} s deadline",
                seconds=loop.time() - started,
            )
        except asyncio.CancelledError:
            await asyncio.shield(_terminate(process))
            raise
        seconds = loop.time() - started
        log = output.decode("utf-8", errors="replace")[-OUTPUT_TAIL_CHARS:]
        raw_result = _read_regular_file(job / "result.json")
        try:
            result = json.loads(raw_result) if raw_result is not None else None
        except json.JSONDecodeError:
            result = None
        if not isinstance(result, dict) or result.get("status") not in ("ok", "compile_failed"):
            return RenderOutcome(
                status="sandbox_failed",
                error=f"no valid result.json (exit {process.returncode}): {log}",
                seconds=seconds,
            )
        attempts = result.get("attempts") if isinstance(result.get("attempts"), list) else []
        if result["status"] == "compile_failed":
            return RenderOutcome(status="compile_failed", attempts=attempts, seconds=seconds)
        png = _read_regular_file(job / "output.png")
        if not png:
            return RenderOutcome(
                status="sandbox_failed",
                attempts=attempts,
                error="result.json reports success but there is no output.png",
                seconds=seconds,
            )
        return RenderOutcome(status="ok", compiler=result.get("compiler"), attempts=attempts, png=png, seconds=seconds)
