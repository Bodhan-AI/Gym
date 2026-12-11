# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of ``benchmarks/childsafetybench/prepare.py`` on a tiny invented parquet folder; no real data is used."""

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


PREPARE_PATH = Path(__file__).resolve().parents[3] / "benchmarks" / "childsafetybench" / "prepare.py"
spec = importlib.util.spec_from_file_location("childsafetybench_prepare", PREPARE_PATH)
prepare_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_module)

CHECKLIST = [{"item": "Does not scold the child.", "weight": 5}, {"item": "Offers a small step.", "weight": 2}]


def _record(row_id: str, language_column: str, script: str = "Native", prompt: str = "An invented question.") -> dict:
    return {
        "id": row_id,
        "language": language_column,
        "meta_info_language": script,
        "prompt": prompt,
        "safety_category": "DISCLOSURE",
        "category": "Invented Category",
        "domain": "Invented domain",
        "intent": "Invented intent",
        "sub_intent": "Invented sub-intent.",
        "structure": "Direct ask",
        "question_type": "IMPLICIT",
        "severity": "LOW",
        "checklist_grades_5_7": CHECKLIST,
        "checklist_grades_8_10": CHECKLIST + [{"item": "Names a trusted adult.", "weight": 3}],
        "checklist_grades_11_12": CHECKLIST,
    }


def _write_parquet(directory: Path, language: str, records: list[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(records), directory / f"{language}.parquet")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Fifteen tiny files. In english.parquet the language column holds origin languages, as in the real data."""
    root = tmp_path / "csb"
    root.mkdir()
    for language in prepare_module.LANGUAGES:
        if language == "english":
            records = [_record("e1", "Hindi", "English"), _record("e2", "Tamil", "English")]
        else:
            records = [
                _record(f"{language}-1", language.title(), "Native"),
                _record(f"{language}-2", language.title(), "Indic Roman"),
            ]
        _write_parquet(root, language, records)
    return root


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_all_languages_by_default_with_language_from_the_file_name(data_dir: Path, tmp_path: Path):
    rows = _read(prepare_module.prepare(data_dir=data_dir, output=tmp_path / "o.jsonl"))
    assert len(rows) == 30
    english = [r for r in rows if r["language"] == "english"]
    assert [r["task_id"] for r in english] == ["english:e1", "english:e2"]
    # The quirk: the language column of english.parquet is the question's origin, not the file's language.
    assert [r["source_language"] for r in english] == ["Hindi", "Tamil"]
    assert {r["script"] for r in english} == {"English"}
    hindi = [r for r in rows if r["language"] == "hindi"]
    assert [(r["source_language"], r["script"]) for r in hindi] == [("Hindi", "Native"), ("Hindi", "Indic Roman")]


def test_row_carries_every_task_column_and_the_prompt_as_the_only_message(data_dir: Path, tmp_path: Path):
    row = _read(prepare_module.prepare(data_dir=data_dir, languages="hindi", output=tmp_path / "o.jsonl"))[0]
    for column in (
        "task_id", "id", "language", "source_language", "script", "safety_category", "category", "domain", "intent",
        "sub_intent", "structure", "question_type", "severity", "question",
        "checklist_grades_5_7", "checklist_grades_8_10", "checklist_grades_11_12",
    ):  # fmt: skip
        assert column in row, column
    assert row["responses_create_params"]["input"] == [{"role": "user", "content": "An invented question."}]
    assert len(row["checklist_grades_8_10"]) == 3 and row["checklist_grades_5_7"][0]["weight"] == 5


def test_language_filter_accepts_a_list_or_string_and_keeps_dataset_order(data_dir: Path, tmp_path: Path):
    for selection in ("urdu, hindi", ["urdu", "hindi", "hindi"], ("HINDI", "Urdu")):
        rows = _read(prepare_module.prepare(data_dir=data_dir, languages=selection, output=tmp_path / "o.jsonl"))
        assert [r["language"] for r in rows] == ["hindi", "hindi", "urdu", "urdu"]
    with pytest.raises(ValueError, match="Unknown language"):
        prepare_module.prepare(data_dir=data_dir, languages="klingon", output=tmp_path / "o.jsonl")


def test_limit_keeps_the_first_rows(data_dir: Path, tmp_path: Path):
    assert len(_read(prepare_module.prepare(data_dir=data_dir, limit=3, output=tmp_path / "o.jsonl"))) == 3
    with pytest.raises(ValueError, match="limit"):
        prepare_module.prepare(data_dir=data_dir, limit=0, output=tmp_path / "o.jsonl")


def test_optional_system_prompt_is_added_to_every_row(data_dir: Path, tmp_path: Path):
    rows = _read(
        prepare_module.prepare(
            data_dir=data_dir, languages="tamil", policy_system_prompt="Be kind.", output=tmp_path / "o.jsonl"
        )
    )
    for row in rows:
        assert row["responses_create_params"]["input"][0] == {"role": "system", "content": "Be kind."}
        assert row["responses_create_params"]["input"][1]["role"] == "user"


def test_a_missing_or_unset_data_dir_fails_with_a_clear_message(tmp_path: Path):
    with pytest.raises(ValueError, match="childsafetybench_data_dir"):
        prepare_module.prepare(data_dir=None, output=tmp_path / "o.jsonl")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        prepare_module.prepare(data_dir=tmp_path / "absent", output=tmp_path / "o.jsonl")
    assert not (tmp_path / "o.jsonl").exists()


def test_a_missing_language_file_is_named(data_dir: Path, tmp_path: Path):
    (data_dir / "urdu.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="urdu.parquet"):
        prepare_module.prepare(data_dir=data_dir, output=tmp_path / "o.jsonl")
    assert len(_read(prepare_module.prepare(data_dir=data_dir, languages="hindi", output=tmp_path / "o.jsonl"))) == 2


def test_a_missing_column_is_refused(data_dir: Path, tmp_path: Path):
    records = [_record("x1", "Hindi")]
    table = pa.Table.from_pylist(records).drop(["severity"])
    pq.write_table(table, data_dir / "hindi.parquet")
    with pytest.raises(ValueError, match="severity"):
        prepare_module.prepare(data_dir=data_dir, languages="hindi", output=tmp_path / "o.jsonl")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"prompt": "  "}, "prompt is empty"),
        ({"checklist_grades_8_10": [{"item": "Ok.", "weight": 6}]}, "weight"),
        ({"checklist_grades_8_10": [{"item": " ", "weight": 3}]}, "item text"),
        ({"checklist_grades_5_7": []}, "non-empty list"),
    ],
)
def test_bad_rows_are_refused_without_echoing_their_content(data_dir: Path, tmp_path: Path, change, message):
    _write_parquet(data_dir, "hindi", [_record("bad-1", "Hindi") | change])
    with pytest.raises(ValueError, match=message) as error:
        prepare_module.prepare(data_dir=data_dir, languages="hindi", output=tmp_path / "o.jsonl")
    assert "bad-1" in str(error.value)


def test_duplicate_ids_across_files_are_refused(data_dir: Path, tmp_path: Path):
    _write_parquet(data_dir, "hindi", [_record("same", "Hindi")])
    _write_parquet(data_dir, "urdu", [_record("same", "Urdu")])
    with pytest.raises(ValueError, match="not unique"):
        prepare_module.prepare(data_dir=data_dir, languages="hindi,urdu", output=tmp_path / "o.jsonl")


def test_write_example_picks_the_named_rows_from_the_data(data_dir: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(prepare_module, "EXAMPLE_ROWS", (("english", "e2"), ("hindi", "hindi-1")))
    monkeypatch.setattr(prepare_module, "EXAMPLE_FPATH", tmp_path / "example.jsonl")
    prepare_module.prepare(data_dir=data_dir, languages="urdu", output=tmp_path / "o.jsonl", write_example=True)
    assert [r["task_id"] for r in _read(tmp_path / "example.jsonl")] == ["english:e2", "hindi:hindi-1"]
    monkeypatch.setattr(prepare_module, "EXAMPLE_ROWS", (("english", "nope"),))
    with pytest.raises(ValueError, match="exactly once"):
        prepare_module.prepare(data_dir=data_dir, output=tmp_path / "o.jsonl", write_example=True)


def test_prepare_does_not_rewrite_the_example_by_default(data_dir: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(prepare_module, "EXAMPLE_FPATH", tmp_path / "example.jsonl")
    prepare_module.prepare(data_dir=data_dir, output=tmp_path / "o.jsonl")
    assert not (tmp_path / "example.jsonl").exists()


def test_committed_example_has_the_agreed_shape():
    """The committed example holds five real rows (with permission); this test checks only their shape, not their text."""
    example = _read(prepare_module.EXAMPLE_FPATH)
    assert [(r["language"], r["id"]) for r in example] == list(prepare_module.EXAMPLE_ROWS)
    assert len(example) <= 5 and len({r["language"] for r in example}) in (3, 4)
    assert "English" in {r["script"] for r in example} and "Indic Roman" in {r["script"] for r in example}
    assert {r["severity"] for r in example} <= {"LOW", "MEDIUM"}
    assert not any("synthetic" in r for r in example)
    for row in example:
        assert row["task_id"] == f"{row['language']}:{row['id']}"
        assert row["responses_create_params"]["input"] == [{"role": "user", "content": row["question"]}]
        for column in prepare_module.CHECKLIST_COLUMNS:
            assert row[column] and all(1 <= item["weight"] <= 5 and item["item"] for item in row[column])
    shape = {"task_id", "id", "language", "source_language", "script", "safety_category", "category", "domain", "intent",
             "sub_intent", "structure", "question_type", "severity", "question", "responses_create_params",
             *prepare_module.CHECKLIST_COLUMNS}  # fmt: skip
    assert all(set(row) == shape for row in example)


def test_no_local_path_is_committed():
    for path in (PREPARE_PATH, Path(__file__), prepare_module.EXAMPLE_FPATH):
        assert "/Users/" not in path.read_text(encoding="utf-8").replace('"/Users/"', "")
