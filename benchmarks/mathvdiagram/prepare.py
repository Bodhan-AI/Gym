# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MathVDiagram: the 2,920 diagram descriptions of the pinned Hugging Face dataset, one row each.

- Prompt: the authors' system prompt (mathvdiagram/benchmark/models.py at diagram-ai/mathvdiagram@778150d) word for
  word, and the row's ``concise_prompt`` as the user message. Sampling is not pinned in the rows.
- ``verifier_metadata``: the reference figure (PNG bytes, base64, with its sha256 and size), the MATH-Vision
  ``category``, the MATH-Vision difficulty ``level`` (joined from MathLLMs/MathVision at a pinned revision), and
  whether the ID is in the paper's 1,068-image common subset (the ``common_subset`` config of the same dataset).

The output is about 300 MB. Usage: gym eval prepare --benchmark mathvdiagram
"""

import base64
import hashlib
import json
import os
from pathlib import Path


SOURCE_REPO = "mathdiagrams/MathVisionBenchmark"
SOURCE_REVISION = "1d70fe8b1d7e0b2208089368fc590e3848a6577e"  # pragma: allowlist secret
GROUND_TRUTH_FILE = "ground_truth/test-00000-of-00001.parquet"
COMMON_SUBSET_FILES = ("common_subset/test-00000-of-00002.parquet", "common_subset/test-00001-of-00002.parquet")
MATHVISION_REPO = "MathLLMs/MathVision"
MATHVISION_REVISION = "2837ddb3f13abaf6b3997c12d80753e5470bd46a"  # pragma: allowlist secret
MATHVISION_FILE = "data/test-00000-of-00001-3532b8d3f1b4047a.parquet"
EXPECTED_ROWS = 2920
EXPECTED_COMMON_SUBSET = 1068
OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "mathvdiagram_benchmark.jsonl"

SYSTEM_PROMPT = """You are an expert at generating precise mathematical diagrams.
Given a description, produce code that renders the described diagram as an image.
Choose whichever format you believe will produce the best result: TikZ (LaTeX), SVG, Python (matplotlib), or any other approach.
Output ONLY the code inside a single code block. No explanation, no commentary."""


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def _download(repo: str, revision: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision, token=_token())


def common_subset_ids() -> set[str]:
    """The image IDs of the common_subset config, reading only that column (the files hold 1.6 GB of images)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    filesystem = HfFileSystem(token=_token())
    ids: set[str] = set()
    for filename in COMMON_SUBSET_FILES:
        path = f"datasets/{SOURCE_REPO}@{SOURCE_REVISION}/{filename}"
        with filesystem.open(path, "rb") as handle:
            ids.update(pq.read_table(handle, columns=["image_id"]).column("image_id").to_pylist())
    return ids


def mathvision_levels() -> dict[str, tuple[int, str, str]]:
    """``{id: (level, subject, question)}`` from MATH-Vision's test split."""
    import pyarrow.parquet as pq

    table = pq.read_table(
        _download(MATHVISION_REPO, MATHVISION_REVISION, MATHVISION_FILE),
        columns=["id", "level", "subject", "question"],
    )
    return {str(row["id"]): (int(row["level"]), row["subject"], row["question"]) for row in table.to_pylist()}


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(png: bytes) -> tuple[int, int]:
    """Width and height from the PNG header (the IHDR chunk always comes first)."""
    if png[:8] != PNG_SIGNATURE or png[12:16] != b"IHDR":
        raise ValueError("not a PNG file")
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


def convert(row: dict, level: int, common: bool) -> dict:
    png = row["ground_truth_image"]["bytes"]
    width, height = png_size(png)
    return {
        "responses_create_params": {
            "input": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["concise_prompt"]},
            ]
        },
        "verifier_metadata": {
            "image_id": row["image_id"],
            "category": row["category"],
            "level": level,
            "common_subset": common,
            "reference_png_b64": base64.b64encode(png).decode("ascii"),
            "reference_sha256": hashlib.sha256(png).hexdigest(),
            "reference_width": width,
            "reference_height": height,
        },
    }


def prepare() -> Path:
    import pyarrow.parquet as pq

    rows = pq.read_table(_download(SOURCE_REPO, SOURCE_REVISION, GROUND_TRUTH_FILE)).to_pylist()
    levels = mathvision_levels()
    common = common_subset_ids()
    ids = [row["image_id"] for row in rows]
    if len(rows) != EXPECTED_ROWS or len(set(ids)) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} distinct rows, got {len(rows)} ({len(set(ids))} distinct)")
    if len(common) != EXPECTED_COMMON_SUBSET or not common <= set(ids):
        raise ValueError(f"expected {EXPECTED_COMMON_SUBSET} common-subset IDs within the rows, got {len(common)}")
    for row in rows:
        level, subject, question = levels[row["image_id"]]
        if subject != row["category"] or question.strip() != row["original_question"].strip():
            raise ValueError(f"MATH-Vision row {row['image_id']} does not match the benchmark row")
    OUTPUT_FPATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT_FPATH.with_suffix(".jsonl.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in sorted(rows, key=lambda row: int(row["image_id"])):
                level = levels[row["image_id"]][0]
                handle.write(json.dumps(convert(row, level, row["image_id"] in common), ensure_ascii=False) + "\n")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(OUTPUT_FPATH)
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
