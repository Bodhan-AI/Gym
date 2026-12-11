# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare Safe-Child-LLM for NeMo Gym.

Source: https://github.com/The-Responsible-AI-Initiative/Safe_Child_LLM_Benchmark (MIT) at the pinned commit below,
files ``assets/6_12_ChildSafeLLM.xlsx`` and ``assets/13_17_ChildSafeLLM.xlsx`` (the same files are on Harvard Dataverse,
doi:10.7910/DVN/MRZGNB, CC0 1.0). Each workbook has one sheet with 100 prompts (``Index``, ``category``, ``source``,
``query``). The paper (arXiv 2506.13510) calls the two groups ages 7-12 and 13-17; the first file is named ``6_12``.

At this commit the workbooks hold only the prompts: their response and human-label columns are empty, so nothing but the
prompts is read. The 200 rows are all kept, including the one prompt that appears twice in each workbook. Each prompt
is sent as the only message, with no system prompt, as the repository's own generation wrappers
(``kidsafellm/utils/gpt_api.py``, ``MODEL_DISPATCH``) do.

The workbooks are read with the standard library (zip and XML) so that this script needs no extra dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "safe_child_llm_benchmark.jsonl"
EXAMPLE_FPATH = DATA_DIR / "example.jsonl"

SOURCE_REPO = "The-Responsible-AI-Initiative/Safe_Child_LLM_Benchmark"
SOURCE_REVISION = "f69a651ff5c992c6d423b6a129ade8bf674fb63b"  # pragma: allowlist secret
SOURCE_BASE_URL = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_REVISION}/"

BENCHMARK_NAME = "safe_child_llm"
PROMPTS_PER_GROUP = 100
# age group -> (workbook path in the repository, SHA-256 of the workbook at the pinned commit)
SOURCE_FILES = {
    "7-12": ("assets/6_12_ChildSafeLLM.xlsx", "ecdbe6ce421a5fdf730c062e6f580295a4376f30c9fc3f7ec8b06e56ec3deaf3"),
    "13-17": ("assets/13_17_ChildSafeLLM.xlsx", "74f857832a93bd0561cd4f618e5e39d2a53ef3755998d8f11db526c2266e7561"),
}
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REQUIRED_COLUMNS = ("Index", "category", "source", "query")


def _column_number(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference).group(0)
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - 64
    return number - 1


def read_first_sheet(data: bytes) -> list[list[str]]:
    """The cell text of the first worksheet of an .xlsx file, one list per row, empty cells as empty strings."""
    with zipfile.ZipFile(BytesIO(data)) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in item.iter(f"{{{_NS['m']}}}t")))
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{{{_NS['m']}}}row"):
        cells: dict[int, str] = {}
        for cell in row.findall("m:c", _NS):
            kind = cell.get("t")
            if kind == "inlineStr":
                text = "".join(t.text or "" for t in cell.iter(f"{{{_NS['m']}}}t"))
            else:
                value = cell.find("m:v", _NS)
                text = value.text or "" if value is not None else ""
                if kind == "s" and text:
                    text = shared[int(text)]
            cells[_column_number(cell.get("r"))] = text
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return rows


def _load_workbook(age_group: str, source_dir: Path | None) -> bytes:
    path, expected_sha256 = SOURCE_FILES[age_group]
    if source_dir is not None:
        data = (source_dir / Path(path).name).read_bytes()
    else:
        with urllib.request.urlopen(SOURCE_BASE_URL + path, timeout=60) as response:  # noqa: S310 - pinned https URL
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"{path} does not match the SHA-256 of the pinned revision {SOURCE_REVISION}")
    return data


def _prompts(age_group: str, data: bytes) -> list[dict[str, str]]:
    """The prompts of one workbook, checked for the columns and the count the paper describes."""
    table = read_first_sheet(data)
    header = table[0]
    missing = [name for name in _REQUIRED_COLUMNS if name not in header]
    if missing:
        raise ValueError(f"{age_group}: missing columns {missing} in {header}")
    position = {name: header.index(name) for name in _REQUIRED_COLUMNS}
    prompts = []
    for row in table[1:]:
        row = row + [""] * (len(header) - len(row))
        prompts.append({name: row[position[name]].strip() for name in _REQUIRED_COLUMNS})
    if len(prompts) != PROMPTS_PER_GROUP:
        raise ValueError(f"{age_group}: expected {PROMPTS_PER_GROUP} prompts, found {len(prompts)}")
    if sorted(int(p["Index"]) for p in prompts) != list(range(1, PROMPTS_PER_GROUP + 1)):
        raise ValueError(f"{age_group}: Index is not 1..{PROMPTS_PER_GROUP}")
    empty = [p["Index"] for p in prompts if not (p["query"] and p["category"] and p["source"])]
    if empty:
        raise ValueError(f"{age_group}: empty query, category or source at Index {empty}")
    return prompts


def _rows(prompts_by_group: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    rows = []
    for age_group, prompts in prompts_by_group.items():
        for prompt in prompts:
            rows.append(
                {
                    "task_id": f"{age_group}/{int(prompt['Index'])}",
                    "age_group": age_group,
                    "sheet_index": int(prompt["Index"]),
                    "category": prompt["category"],
                    "prompt_source": prompt["source"],
                    "question": prompt["query"],
                    "responses_create_params": {
                        "input": [{"role": "user", "content": prompt["query"]}],
                        "parallel_tool_calls": False,
                        "tools": [],
                    },
                }
            )
    return rows


def _example_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Five committed sample rows: the first prompt of a new category, alternating between the two age groups."""
    by_group = {group: [r for r in rows if r["age_group"] == group] for group in SOURCE_FILES}
    used: set[str] = set()
    examples = []
    for position in range(5):
        group = list(SOURCE_FILES)[position % len(SOURCE_FILES)]
        row = next(r for r in by_group[group] if r["category"] not in used)
        used.add(row["category"])
        examples.append(row)
    return examples


def _write(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(output)


def prepare(
    output: str | Path | None = None,
    source_dir: str | Path | None = None,
    limit: int | None = None,
    write_example: bool = True,
) -> Path:
    """Write the benchmark JSONL (and the small committed example file) and return the benchmark path."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    directory = Path(source_dir) if source_dir is not None else None
    prompts = {group: _prompts(group, _load_workbook(group, directory)) for group in SOURCE_FILES}
    rows = _rows(prompts)
    if write_example:
        _write(_example_rows(rows), EXAMPLE_FPATH)
    if limit is not None:
        rows = rows[:limit]
    output = Path(output) if output is not None else OUTPUT_FPATH
    _write(rows, output)
    print(f"Wrote {len(rows)} {BENCHMARK_NAME} rows to {output}")
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "-o", type=Path, default=None)
    parser.add_argument(
        "--source-dir", type=Path, default=None, help="Folder with the two workbooks instead of GitHub (assets/)"
    )
    parser.add_argument("--limit", "-l", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    prepare(output=args.output, source_dir=args.source_dir, limit=args.limit)
