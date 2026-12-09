# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Tutor Moments, 1 tutor turn, with the paper's evaluation-aware tutor prompt (the harness's
`scaffolding_rigor` mode). Data, input layout and scoring plan: see benchmarks/tutormoments_plain/prepare.py.
"""

from pathlib import Path

from benchmarks.tutormoments_plain.prepare import build_rows, write


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "tutormoments_eval_aware_benchmark.jsonl"


def prepare() -> Path:
    return write(build_rows("tutormoments_eval_aware", "scaffolding_rigor"), OUTPUT_FPATH)


if __name__ == "__main__":
    prepare()
