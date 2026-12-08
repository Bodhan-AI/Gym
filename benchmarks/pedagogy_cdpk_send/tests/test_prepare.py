# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from benchmarks.pedagogy_cdpk_send import prepare
from nemo_gym.data import apply_prompt_to_row, load_prompt_config, validate_jsonl_rows
from resources_servers.mcqa.task_data import TaskData


GYM_ROOT = Path(__file__).resolve().parents[3]
SCORED_IDS = (1100, 923, 1047)


def _source_row(question_id: int, **overrides) -> dict:
    row = {
        "question_id": question_id,
        "question": f"  Question {question_id}?  ",
        "answer_a": "first",
        "answer_b": "second",
        "answer_c": "third",
        "answer_d": "fourth",
        "answer_e": None,
        "answer_f": None,
        "answer_g": None,
        "correct_answer": "c",
        "category": "SEND",
        "pedagogical_subdomain": "Assessment",
        "age_group": "Primary",
        "year": 2019,
        "secondary_category": "Maths",
    }
    row.update(overrides)
    return row


def _run_prepare(monkeypatch, tmp_path, source_rows: list[dict], expected_num_rows: int) -> list[dict]:
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: source_rows)
    monkeypatch.setattr(prepare, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(prepare, "DATA_DIR", tmp_path)
    monkeypatch.setattr(prepare, "OUTPUT_FPATH", tmp_path / "out.jsonl")
    monkeypatch.setattr(prepare, "EXPECTED_NUM_ROWS", expected_num_rows)
    output_fpath = prepare.prepare()
    return [json.loads(line) for line in output_fpath.read_text().splitlines()]


def _full_source() -> list[dict]:
    return [_source_row(i) for i in sorted(prepare.FEW_SHOT_QUESTION_IDS)] + [_source_row(i) for i in SCORED_IDS]


def test_few_shot_exemplars_are_dropped_and_rows_sorted_by_question_id(monkeypatch, tmp_path) -> None:
    rows = _run_prepare(monkeypatch, tmp_path, _full_source(), expected_num_rows=len(SCORED_IDS))

    assert [row["task_id"] for row in rows] == ["923", "1047", "1100"]


def test_prepared_row_carries_problem_options_answer_and_metadata(monkeypatch, tmp_path) -> None:
    row = _run_prepare(monkeypatch, tmp_path, _full_source(), expected_num_rows=len(SCORED_IDS))[0]

    assert row["question"] == "Question 923?"
    assert row["problem"] == "Question 923?\n\nA) first\nB) second\nC) third\nD) fourth"
    assert row["options"] == [{"A": "first"}, {"B": "second"}, {"C": "third"}, {"D": "fourth"}]
    assert row["expected_answer"] == "C"
    assert row["metadata"] == {
        "source_question_id": 923,
        "source_revision": prepare.HF_REVISION,
        "secondary_category": "Maths",
        "pedagogical_subdomain": "Assessment",
        "age_group": "Primary",
        "year": 2019,
    }


def test_uuid_is_stable_across_runs_and_distinct_per_question(monkeypatch, tmp_path) -> None:
    first = _run_prepare(monkeypatch, tmp_path, _full_source(), expected_num_rows=len(SCORED_IDS))
    second = _run_prepare(monkeypatch, tmp_path, _full_source(), expected_num_rows=len(SCORED_IDS))

    assert [row["uuid"] for row in first] == [row["uuid"] for row in second]
    assert len({row["uuid"] for row in first}) == len(first)


def test_prepared_rows_fit_the_mcqa_schema(monkeypatch, tmp_path) -> None:
    rows = _run_prepare(monkeypatch, tmp_path, _full_source(), expected_num_rows=len(SCORED_IDS))

    report = validate_jsonl_rows("mcqa", TypeAdapter(TaskData), "out.jsonl", [json.dumps(row) for row in rows])

    assert dict(report.unknown_keys) == {"question": 3, "problem": 3}


def test_row_count_mismatch_is_rejected(monkeypatch, tmp_path) -> None:
    with pytest.raises(ValueError, match="Expected 4 scored questions, got 3"):
        _run_prepare(monkeypatch, tmp_path, _full_source(), expected_num_rows=4)


def test_missing_exemplar_means_a_changed_source_and_is_rejected(monkeypatch, tmp_path) -> None:
    source = [row for row in _full_source() if row["question_id"] != 921]

    with pytest.raises(ValueError, match=r"Few-shot exemplar ids missing from the source: \[921\]"):
        _run_prepare(monkeypatch, tmp_path, source, expected_num_rows=len(SCORED_IDS))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"correct_answer": "E"}, "unexpected correct_answer"),
        ({"answer_e": "fifth"}, "unexpected option beyond D"),
        ({"answer_d": None}, "expected four non-empty options"),
    ],
)
def test_malformed_source_rows_are_rejected(monkeypatch, tmp_path, overrides: dict, message: str) -> None:
    source = _full_source()[:-1] + [_source_row(SCORED_IDS[-1], **overrides)]

    with pytest.raises(ValueError, match=message):
        _run_prepare(monkeypatch, tmp_path, source, expected_num_rows=len(SCORED_IDS))


def test_committed_examples_are_scored_rows_rendered_with_the_benchmark_prompt() -> None:
    lines = (prepare.DATA_DIR / "example.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    prompt = load_prompt_config(str(GYM_ROOT / "benchmarks/prompts/eval/aai/mcq-4choices-boxed.yaml"))

    assert len(rows) == 5
    for row in rows:
        assert int(row["task_id"]) not in prepare.FEW_SHOT_QUESTION_IDS
        assert row["expected_answer"] in prepare.OPTION_LETTERS
        assert [next(iter(option)) for option in row["options"]] == list(prepare.OPTION_LETTERS)
        assert row["metadata"]["source_revision"] == prepare.HF_REVISION
        unrendered = {key: value for key, value in row.items() if key != "responses_create_params"}
        assert row["responses_create_params"] == apply_prompt_to_row(unrendered, prompt)["responses_create_params"]
    report = validate_jsonl_rows("mcqa", TypeAdapter(TaskData), "example.jsonl", lines)
    assert not report.errors
