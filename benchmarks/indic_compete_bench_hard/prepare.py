# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Indic Compete Bench Hard (ICB-Hard) (all questions, images inline) from the pinned Hugging Face dataset.

Usage: gym eval prepare --benchmark indic_compete_bench_hard
Optional: +prepare_script_args={languages:[english,hindi]} to keep only some languages (default: all 15).
"""

from collections.abc import Iterable
from pathlib import Path

from resources_servers.jee_neet.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="bodhan-ai/indic-compete-bench",
    revision="4348d4ab5763642977281421e2f68fc65e6469fb",  # pragma: allowlist secret
    split="indic_compete_bench_hard",
)
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "indic_compete_bench_hard_benchmark.jsonl"


def prepare(languages: Iterable[str] | str | None = None) -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, languages=languages, text_only=False)


if __name__ == "__main__":
    print(prepare())
