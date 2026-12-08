# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare TutorEval (open-book: all 834 questions, chapter in the prompt) from the pinned Hugging Face dataset.

Usage: gym eval prepare --benchmark tutoreval
"""

from pathlib import Path

from resources_servers.tutoreval.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="princeton-nlp/TutorEval",
    revision="aafd8c96c506f11755c005842c893677b76f20ca",  # pragma: allowlist secret
    parquet_glob="data/train-*.parquet",
)
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "tutoreval_benchmark.jsonl"


def prepare() -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, setting="open_book")


if __name__ == "__main__":
    print(prepare())
