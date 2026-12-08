# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare NCERT-Bench (text) from the pinned, private Hugging Face dataset (set hf_token or $HF_TOKEN).

Usage: gym eval prepare --benchmark ncert_bench
Optional: +prepare_script_args={languages:[English,Hindi]} to keep only some languages (default: all 15).
"""

from collections.abc import Iterable
from pathlib import Path

from resources_servers.ncert_bench.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="bodhan-ai/ncert-bench",
    revision="c774a646d4336dc461e50c332193f07274951a6c",  # pragma: allowlist secret
    parquet_glob="all/*.parquet",
)
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "ncert_bench_benchmark.jsonl"


def prepare(languages: Iterable[str] | str | None = None) -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, languages=languages)


if __name__ == "__main__":
    print(prepare())
