# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a CPU-bound function in a forked child with a wall-clock limit.

math-verify (SymPy) and the renderer can stall or blow up on adversarial model output. Each call runs in its own
forked process that is killed at the deadline, so neither can block the server's event loop or poison its state.
The child's result is read while it runs, so results larger than the pipe buffer (rendered images) cannot deadlock.
"""

import asyncio
import contextlib
import multiprocessing as mp
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class ChildResult:
    status: Literal["ok", "timeout", "crashed", "error"]
    value: Any = None
    detail: str = ""


def _child(target: Callable[..., Any], args: tuple[Any, ...], connection: Any) -> None:
    try:
        connection.send(("ok", target(*args)))
    except BaseException as error:  # the parent reports it; nothing in the child may escape
        connection.send(("error", f"{type(error).__name__}: {error}"[:2000]))
    finally:
        connection.close()


async def run_in_child(target: Callable[..., Any], args: tuple[Any, ...], *, timeout_seconds: float) -> ChildResult:
    """``target(*args)`` in a forked process; ``target`` and its result must be picklable."""
    context = mp.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(target, args, sender), daemon=True)
    process.start()
    sender.close()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    try:
        while True:
            if receiver.poll():
                try:
                    status, value = receiver.recv()
                except EOFError:
                    return ChildResult("crashed", detail=f"exit code {process.exitcode}")
                if status == "ok":
                    return ChildResult("ok", value)
                return ChildResult("error", detail=value)
            if not process.is_alive():
                if receiver.poll():
                    continue
                return ChildResult("crashed", detail=f"exit code {process.exitcode}")
            remaining = deadline - loop.time()
            if remaining <= 0:
                return ChildResult("timeout", detail=f"no result within {timeout_seconds:g} s")
            await asyncio.sleep(min(0.02, remaining))
    finally:
        with contextlib.suppress(OSError, AssertionError, ValueError):
            if process.is_alive():
                process.kill()
            process.join(timeout=5.0)
        receiver.close()
