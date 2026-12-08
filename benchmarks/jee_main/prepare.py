# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare JEE-Main (all questions, images inline) from the pinned Hugging Face dataset.

Usage: gym eval prepare --benchmark jee_main
Optional: +prepare_script_args={languages:[english,hindi]} to keep only some languages (default: all 15).
"""

from collections.abc import Iterable
from pathlib import Path

from resources_servers.jee_neet.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="bodhan-ai/jee-main-bench", revision="ee8585e333dd5ef4c6405bf1b71b0e3faed03852"
)  # pragma: allowlist secret
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "jee_main_benchmark.jsonl"


def prepare(languages: Iterable[str] | str | None = None) -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, languages=languages, text_only=False)


if __name__ == "__main__":
    print(prepare())
