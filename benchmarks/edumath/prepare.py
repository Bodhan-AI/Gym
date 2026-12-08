# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare EDUMATH (problem writing: 30 seeded prompts for each of the 38 substandards) from the pinned STEM dataset.

Usage: gym eval prepare --benchmark edumath
"""

from pathlib import Path

from resources_servers.edumath.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="bryanchrist/STEM",
    revision="b414eca2363d8a5c38aac07fb41d8ad38a225891",  # pragma: allowlist secret
    filename="stem.csv",
)
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "edumath_benchmark.jsonl"


def prepare() -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, variant="standard")


if __name__ == "__main__":
    print(prepare())
