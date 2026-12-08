# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Math2Visual (expr): 1,234 problems from the pinned Hugging Face dataset, prompt WITH the solution expression (the dataset's Formula) in the prompt.

Each row carries the dataset's Formal PNG (base64, about 16 KB median) as the grader's reference image.

Usage: gym eval prepare --benchmark math2visual_expr
"""

from pathlib import Path

from resources_servers.math2visual.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="junling24/Math2Visual-Generating_Pedagogically_Meaningful_Visuals_for_Math_Word_Problems",
    revision="8d3f56415e651bb44da01d515df72975da5c23d1",  # pragma: allowlist secret
)
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "math2visual_expr_benchmark.jsonl"


def prepare() -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, variant="expr")


if __name__ == "__main__":
    print(prepare())
