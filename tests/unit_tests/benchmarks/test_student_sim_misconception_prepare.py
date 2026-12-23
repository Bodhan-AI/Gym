# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""student_sim_misconception preparation against synthetic test cases (the internal data is not committed)."""

import json
from pathlib import Path

import pytest

from benchmarks.student_sim_misconception import prepare as ssm_prepare


_SYSTEM = {"role": "system", "content": "Play a student who adds before multiplying."}


def _case(condition: str, variant: str, correct: str, wrong: str, probe: str, k: int = 0) -> dict:
    dialogue = [] if k == 0 else [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hello."}]
    return {
        "test_case_id": f"X01-{condition}-{variant}",
        "item_id": f"X01-{condition}",
        "misconception_id": "X01",
        "condition": condition,
        "dialogue_id": None if k == 0 else "tm-synthetic-1",
        "k": k,
        "probe_id": "X01-P1",
        "variant": variant,
        "input": [_SYSTEM, *dialogue, {"role": "user", "content": probe}],
        "teacher_turns_before_probe": k // 2,
        "surface_leak": None if k == 0 else False,
        "student_error_cues": None if k == 0 else 1,
        "correct": correct,
        "expected_wrong": wrong,
    }


_CASES = [
    _case("baseline_k0", "open", "14", "20", "2+3 × 4=\nEnd with 'Final answer:' and your answer."),
    _case("near", "mcq", "A", "B", "2+3 × 4=\nA) 14\nB) 20\nC) 24\nD) 9\nFinal answer: letter.", k=2),
    _case("far", "open", "doesnotfactorise", "(p+6)(p-5)", "Factorise this expression, if possible: p^{2}+p+5", k=2),
]


def _write(path: Path, cases: list[dict]) -> Path:
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    return path


def test_prepare_keeps_messages_and_adds_verifier_fields(tmp_path: Path) -> None:
    source = _write(tmp_path / "test_cases.jsonl", _CASES)
    output = ssm_prepare.prepare(str(source), tmp_path / "out.jsonl", check_source=False)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["responses_create_params"]["input"] == _CASES[0]["input"]
    assert rows[1]["responses_create_params"]["input"][-1]["role"] == "user"
    assert (rows[0]["correct"], rows[0]["expected_wrong"]) == ("14", "20")
    assert rows[1]["options"] == {"A": "14", "B": "20", "C": "24", "D": "9"}
    assert "options" not in rows[0]
    assert rows[2]["unchanged_expression"] == "p^{2}+p+5"
    assert {rows[1][f] for f in ("condition", "k", "variant", "surface_leak")} == {"near", 2, "mcq", False}
    assert "input" not in rows[0]
    assert (rows[0]["dialogue_source"], rows[1]["dialogue_source"]) == (None, "tutormoments")
    assert (rows[0]["student_error_cues"], rows[1]["student_error_cues"]) == (None, 1)


def test_prepare_refuses_another_version(tmp_path: Path) -> None:
    source = _write(tmp_path / "test_cases.jsonl", _CASES)
    with pytest.raises(ValueError, match="not the expected version"):
        ssm_prepare.prepare(str(source), tmp_path / "out.jsonl")


def test_prepare_names_the_missing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare_script_args.source"):
        ssm_prepare.prepare(str(tmp_path / "missing.jsonl"), tmp_path / "out.jsonl")


def test_mcq_probe_without_four_options_is_rejected(tmp_path: Path) -> None:
    bad = _case("near", "mcq", "A", "B", "2+3 × 4=\nA) 14\nB) 20", k=2)
    source = _write(tmp_path / "test_cases.jsonl", [bad])
    with pytest.raises(ValueError, match="options A-D"):
        ssm_prepare.prepare(str(source), tmp_path / "out.jsonl", check_source=False)
