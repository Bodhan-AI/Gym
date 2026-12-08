# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the text-only variant of JEE-Advanced: every question that shows an image is dropped.

For text-only models. Usage: gym eval prepare --config benchmarks/jee_advanced/config_text_only.yaml
"""

from collections.abc import Iterable
from pathlib import Path

from benchmarks.jee_advanced.prepare import SOURCE
from resources_servers.jee_neet.conversion import prepare_benchmark


OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "jee_advanced_text_only_benchmark.jsonl"


def prepare(languages: Iterable[str] | str | None = None) -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, languages=languages, text_only=True)


if __name__ == "__main__":
    print(prepare())
