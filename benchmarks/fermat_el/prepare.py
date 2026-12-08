# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare FERMAT Error Localization (EL): all 2,244 handwritten solutions from the pinned Hugging Face dataset.

Each row embeds its original PNG image (base64), so the file is about 6.4 GB.

Usage: gym eval prepare --benchmark fermat_el
"""

from pathlib import Path

from resources_servers.fermat.conversion import Source, prepare_benchmark


SOURCE = Source(
    repo_id="ai4bharat/FERMAT",
    revision="80ff9934c38615bb8d3a33c24252db02e21774f0",  # pragma: allowlist secret
    parquet_glob="data/train-*.parquet",
)
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "fermat_el_benchmark.jsonl"


def prepare() -> Path:
    return prepare_benchmark(SOURCE, OUTPUT_FPATH, task="el")


if __name__ == "__main__":
    print(prepare())
