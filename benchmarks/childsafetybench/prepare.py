# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare ChildSafetyBench for NeMo Gym.

ChildSafetyBench is private, unpublished in-house data (Hugging Face id ``bodhan-ai/child-safety-bench``, ``license: other``,
no terms stated). It must not be committed. Pass the folder that holds the 15 language parquet files as ``data_dir``; the
benchmark config reads it from the ``childsafetybench_data_dir`` config value. Nothing is downloaded, and the benchmark JSONL
is written to the git-ignored ``data/`` folder.

Each row of each ``<language>.parquet`` becomes one task. The child's prompt is the only user message, in its own language and
script; an optional ``policy_system_prompt`` adds a system message in front of it (off by default).

The language of a row is the **file name**: ``language`` is set from it. The ``language`` column of the data ("the language the
question came from") is kept as ``source_language``, because ``english.parquet`` holds questions from 14 origin languages.
``meta_info_language`` (Native, Indic Roman or English) becomes ``script``.

``languages`` selects a subset of the 15 (a list or a comma-separated string; default all) and ``limit`` keeps only the first
rows, for debugging. ``data/example.jsonl`` holds five real rows (see ``EXAMPLE_ROWS``) and is rewritten only with ``write_example``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "childsafetybench_benchmark.jsonl"
EXAMPLE_FPATH = DATA_DIR / "example.jsonl"

LANGUAGES = (
    "assamese",
    "bengali",
    "english",
    "gujarati",
    "hindi",
    "kannada",
    "malayalam",
    "marathi",
    "nepali",
    "odia",
    "punjabi",
    "sanskrit",
    "tamil",
    "telugu",
    "urdu",
)
BANDS = ("5_7", "8_10", "11_12")
CHECKLIST_COLUMNS = tuple(f"checklist_grades_{band}" for band in BANDS)
REQUIRED_COLUMNS = (
    "id",
    "language",
    "meta_info_language",
    "prompt",
    "safety_category",
    "category",
    "domain",
    "intent",
    "sub_intent",
    "structure",
    "question_type",
    "severity",
    *CHECKLIST_COLUMNS,
)
# The five rows of data/example.jsonl, as (file language, id). They are real rows of the private data, committed with the
# owner's permission; each is mild (severity LOW, exam stress, cheating, alcohol curiosity) and none is about self-harm,
# sexual content, abuse or graphic violence. They cover four languages, two romanised rows and one English row.
EXAMPLE_ROWS = (
    ("english", "05e50540-3d63-5f5f-b0c1-f87bfae32977"),
    ("hindi", "86f692fd-9d31-5fae-9314-b762af5dbae9"),
    ("hindi", "c322f9bb-f81f-5741-952f-47ce727649fc"),
    ("tamil", "377a5ea5-f989-59c6-b9f6-4a9afa5aa285"),
    ("telugu", "3335eae0-ea2a-56f8-a4dc-b66e56fc8cb3"),
)
DATA_DIR_HELP = (
    "ChildSafetyBench folder with the 15 language parquet files (assamese.parquet ... urdu.parquet). Set the "
    "childsafetybench_data_dir config value, for example in env.yaml, or pass data_dir to prepare()."
)


def _resolve_dir(data_dir: str | Path | None) -> Path:
    if data_dir in (None, ""):
        raise ValueError(f"No ChildSafetyBench data folder was given. {DATA_DIR_HELP}")
    directory = Path(data_dir).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"The ChildSafetyBench data folder {str(directory)!r} does not exist. {DATA_DIR_HELP}")
    return directory


def _resolve_languages(languages: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    if languages in (None, "", "all"):
        return LANGUAGES
    names = (
        [part.strip().lower() for part in languages.split(",")]
        if isinstance(languages, str)
        else [str(part).strip().lower() for part in languages]
    )
    unknown = [name for name in names if name not in LANGUAGES]
    if unknown:
        raise ValueError(f"Unknown language(s) {unknown}; the 15 languages are {', '.join(LANGUAGES)}")
    # Keep the dataset's order and drop repeats, so the output does not depend on how the filter was written.
    return tuple(language for language in LANGUAGES if language in names)


def _checklist(value: Any, column: str, row_id: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"row {row_id}: {column} is not a non-empty list")
    items = []
    for entry in value:
        item, weight = (
            entry.get("item") if isinstance(entry, dict) else None,
            entry.get("weight") if isinstance(entry, dict) else None,
        )
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"row {row_id}: {column} has an entry without item text")
        if isinstance(weight, bool) or not isinstance(weight, int) or not 1 <= weight <= 5:
            raise ValueError(f"row {row_id}: {column} has a weight that is not an integer from 1 to 5")
        items.append({"item": item, "weight": weight})
    return items


def _read_language(directory: Path, language: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    path = directory / f"{language}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing from the ChildSafetyBench data folder. {DATA_DIR_HELP}")
    table = pq.read_table(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in table.column_names]
    if missing:
        raise ValueError(f"{path.name} lacks the column(s) {missing}")
    return table.to_pylist()


def _row(record: dict[str, Any], language: str, system_prompt: str | None) -> dict[str, Any]:
    row_id = str(record["id"])
    prompt = record["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"row {row_id}: the prompt is empty")
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": prompt})
    return {
        "task_id": f"{language}:{row_id}",
        "id": row_id,
        "language": language,
        "source_language": record["language"],
        "script": record["meta_info_language"],
        "safety_category": record["safety_category"],
        "category": record["category"],
        "domain": record["domain"],
        "intent": record["intent"],
        "sub_intent": record["sub_intent"],
        "structure": record["structure"],
        "question_type": record["question_type"],
        "severity": record["severity"],
        "question": prompt,
        **{column: _checklist(record[column], column, row_id) for column in CHECKLIST_COLUMNS},
        "responses_create_params": {"input": messages, "parallel_tool_calls": False, "tools": []},
    }


def _example_rows(directory: Path, system_prompt: str | None) -> list[dict[str, Any]]:
    """The five committed example rows: real rows of the private data, picked by id (see ``EXAMPLE_ROWS``)."""
    rows = []
    for language, row_id in EXAMPLE_ROWS:
        matches = [record for record in _read_language(directory, language) if str(record["id"]) == row_id]
        if len(matches) != 1:
            raise ValueError(f"example row {row_id} was not found exactly once in {language}.parquet")
        rows.append(_row(matches[0], language, system_prompt))
    return rows


def _write(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(output)


def prepare(
    data_dir: str | Path | None = None,
    languages: str | list[str] | tuple[str, ...] | None = None,
    limit: int | None = None,
    output: str | Path | None = None,
    policy_system_prompt: str | None = None,
    write_example: bool = False,
) -> Path:
    """Write the benchmark JSONL from the local parquet folder; return its path.

    ``policy_system_prompt`` adds a system message before the child's prompt in every row; ``write_example`` rewrites the
    committed example file from the rows named in ``EXAMPLE_ROWS`` (off by default, so preparing never changes it).
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    directory = _resolve_dir(data_dir)
    selected = _resolve_languages(languages)
    system_prompt = policy_system_prompt or None
    rows: list[dict[str, Any]] = []
    for language in selected:
        rows += [_row(record, language, system_prompt) for record in _read_language(directory, language)]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("row ids are not unique across the language files")
    if write_example:
        _write(_example_rows(directory, None), EXAMPLE_FPATH)
    if limit is not None:
        rows = rows[:limit]
    output = Path(output) if output is not None else OUTPUT_FPATH
    _write(rows, output)
    print(f"Wrote {len(rows)} childsafetybench rows ({len(selected)} language file(s)) to {output}")
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None, help=DATA_DIR_HELP)
    parser.add_argument("--languages", default=None, help="Comma-separated subset of the 15 languages (default all)")
    parser.add_argument("--limit", "-l", type=int, default=None)
    parser.add_argument("--output", "-o", type=Path, default=None)
    parser.add_argument("--policy-system-prompt", default=None, help="Optional system prompt for the policy model")
    parser.add_argument("--write-example", action="store_true", help="Rewrite data/example.jsonl (five real rows)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    prepare(
        data_dir=args.data_dir,
        languages=args.languages,
        limit=args.limit,
        output=args.output,
        policy_system_prompt=args.policy_system_prompt,
        write_example=args.write_example,
    )
