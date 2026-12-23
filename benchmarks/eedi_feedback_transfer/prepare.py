# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare eedi_feedback_transfer: the Eedi feedback set's scripted transfer rows (feedback, then another question with
the same misconception; 10,800 rows). Same data, checks and grading as eedi_feedback; see its prepare.py."""

import sys
from pathlib import Path

from benchmarks.eedi_feedback.prepare import prepare_transfer


def prepare(source: str | None = None, output: Path | None = None, *, check_source: bool = True) -> Path:
    kwargs = {"output": output} if output else {}
    return prepare_transfer(source, check_source=check_source, **kwargs)


if __name__ == "__main__":
    print(prepare(*sys.argv[1:2]))
