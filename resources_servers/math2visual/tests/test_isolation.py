# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
import time

from resources_servers.math2visual.isolation import run_in_child


def _double(value: int) -> int:
    return 2 * value


def _large(size: int) -> bytes:
    return b"x" * size


def _fail() -> None:
    raise RuntimeError("boom")


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _exit() -> None:
    os._exit(3)


def test_ok_and_large_result() -> None:
    assert asyncio.run(run_in_child(_double, (21,), timeout_seconds=10)).value == 42
    result = asyncio.run(run_in_child(_large, (8_000_000,), timeout_seconds=10))
    assert result.status == "ok" and len(result.value) == 8_000_000


def test_error_timeout_and_crash() -> None:
    error = asyncio.run(run_in_child(_fail, (), timeout_seconds=10))
    assert error.status == "error" and "RuntimeError: boom" in error.detail
    started = time.monotonic()
    timeout = asyncio.run(run_in_child(_sleep, (30,), timeout_seconds=0.3))
    assert timeout.status == "timeout" and time.monotonic() - started < 10
    crashed = asyncio.run(run_in_child(_exit, (), timeout_seconds=10))
    assert crashed.status == "crashed" and "3" in crashed.detail
