# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from typing import Any

import pytest

from .. import conversion
from ..conversion import (
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
    Source,
    build_rows,
    load_source_rows,
    prepare_benchmark,
    write_rows,
)


def _source(question: str = "Why?", *, closed_book: bool = True, chapter: str = "Chapter {x} text") -> dict[str, Any]:
    return {
        "chapter": chapter,
        "question": question,
        "key_points": "- point",
        "closed_book": closed_book,
        "answer_in_chapter": False,
        "misleading_question": True,
        "difficulty": "hard",
        "domain": "math",
        "path_to_chapter": "textbooks/math/x.txt",
    }


def test_open_book_rows_use_the_paper_template() -> None:
    rows = list(build_rows([_source(closed_book=False), _source("How?")], "open_book"))
    assert [row["verifier_metadata"]["task_id"] for row in rows] == ["open_book/0", "open_book/1"]
    params = rows[0]["responses_create_params"]
    assert params["input"] == [
        {
            "role": "user",
            "content": 'Here is a passage from a textbook I am trying to understand: \n\n"""\nChapter {x} text\n"""\n\nWhy?\n',
        }
    ]
    assert (params["temperature"], params["max_output_tokens"]) == (TEMPERATURE, MAX_OUTPUT_TOKENS) == (0.6, 32768)
    metadata = rows[0]["verifier_metadata"]
    assert metadata["chapter"] == "Chapter {x} text" and metadata["setting"] == "open_book"
    assert (metadata["closed_book"], metadata["misleading_question"], metadata["source_index"]) == (False, True, 0)


def test_closed_book_rows_keep_closed_questions_and_drop_the_chapter() -> None:
    rows = list(build_rows([_source(closed_book=False), _source("How?")], "closed_book"))
    assert len(rows) == 1
    row = rows[0]
    assert row["verifier_metadata"]["task_id"] == "closed_book/1"
    assert row["responses_create_params"]["input"] == [{"role": "user", "content": "How?"}]
    assert row["verifier_metadata"]["chapter"] == ""


def test_write_rows_validates_and_replaces(tmp_path: Path) -> None:
    output = tmp_path / "out" / "rows.jsonl"
    rows = list(build_rows([_source(), _source("How?")], "closed_book"))
    assert write_rows(rows, output) == 2
    assert [json.loads(line)["verifier_metadata"]["task_id"] for line in output.read_text().splitlines()] == [
        "closed_book/0",
        "closed_book/1",
    ]
    with pytest.raises(ValueError, match="Duplicate task_id"):
        write_rows([rows[0], rows[0]], output)
    with pytest.raises(ValueError, match="No rows"):
        write_rows([], output)
    assert len(output.read_text().splitlines()) == 2  # a failed write leaves the previous file
    assert list(output.parent.glob("*.tmp")) == []


def test_load_source_rows_reads_the_pinned_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist([_source()]), tmp_path / "data" / "train-0.parquet")
    calls = []

    def fake_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    source = Source(repo_id="org/ds", revision="abc", parquet_glob="data/train-*.parquet")
    assert load_source_rows(source, token=None) == [_source()]
    assert calls[0][0] == "org/ds" and calls[0][1]["revision"] == "abc"
    with pytest.raises(ValueError, match="No files match"):
        load_source_rows(Source(repo_id="org/ds", revision="abc", parquet_glob="none/*.parquet"))


def test_prepare_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conversion, "load_source_rows", lambda source, token: [_source(), _source(closed_book=False)])
    monkeypatch.setattr(conversion, "_hf_token", lambda: None)
    output = prepare_benchmark(Source("org/ds", "abc", "x"), tmp_path / "rows.jsonl", setting="closed_book")
    assert len(output.read_text().splitlines()) == 1
