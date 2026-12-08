# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare JEE-Advanced (all questions, images inline) from the pinned Hugging Face dataset.

Usage: gym eval prepare --benchmark jee_advanced
Optional: +prepare_script_args={languages:[english,hindi]} to keep only some languages (default: all 15).
"""

from collections.abc import Iterable
from pathlib import Path

from resources_servers.jee_neet.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="bodhan-ai/jee-advanced-bench", revision="168e6488e680593e807fb0a54fc4f16f58e4eb3e"
)  # pragma: allowlist secret
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "jee_advanced_benchmark.jsonl"


def prepare(languages: Iterable[str] | str | None = None) -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, languages=languages, text_only=False)


if __name__ == "__main__":
    print(prepare())
