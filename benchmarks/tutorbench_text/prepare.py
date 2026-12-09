# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the TutorBench samples without images, for text-only models (see benchmarks/tutorbench/prepare.py).

662 of the 1,473 samples: the 656 of the text batches and the 6 of the multimodal batches that have no image.
Prompts, layout and rubrics are tutorbench's own.
"""

from pathlib import Path

from benchmarks.tutorbench.prepare import build_rows, write


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "tutorbench_text_benchmark.jsonl"


def prepare() -> Path:
    return write(build_rows(with_images=False), OUTPUT_FPATH)


if __name__ == "__main__":
    prepare()
