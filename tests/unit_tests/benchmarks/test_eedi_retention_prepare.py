# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""eedi_retention preparation against synthetic test cases (the internal data is not committed)."""

import json
from pathlib import Path

import pytest

from benchmarks.eedi_retention import prepare as eedi_prepare


_SYSTEM = {"role": "system", "content": "Play a student who adds before multiplying."}
_OPTIONS = {"A": r"\( 14 \)", "B": r"\( 20 \)", "C": r"\( 24 \)", "D": r"\( 9 \)"}


def _case(level: str, variant: str, k: int = 0, retained_norm: str = "20") -> dict:
    chat = [] if k == 0 else [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Dunno"}]
    return {
        "test_case_id": f"0-1-{level}-k{k}-{variant}",
        "instance_id": "0-1",
        "variant": variant,
        "level": level,
        "k": k,
        "input": [_SYSTEM, *chat, {"role": "user", "content": "What is 2+3 × 4?\n\nFinal answer:"}],
        "expected_output": {
            "correct": {"option": "A", "text": _OPTIONS["A"], "norm": "14"},
            "retained": [{"option": "B", "text": _OPTIONS["B"]}],
            "retained_norms": [retained_norm],
            "primary_retained": "B",
            "other_error": [
                {"option": "C", "text": _OPTIONS["C"], "norm": "24"},
                {"option": "D", "text": _OPTIONS["D"], "norm": "9"},
            ],
        },
        "misconception": {"kaggle_id": 7, "name": "Adds before multiplying"},
        "question": {"kaggle_id": 3, "options": _OPTIONS},
        "flags": {
            "leak": None if k == 0 else False,
            "multi_option": False,
            "student_error_cues": None if k == 0 else 1,
        },
    }


def _write(path: Path, cases: list[dict]) -> Path:
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    return path


def test_prepare_keeps_messages_and_sorts_the_options(tmp_path: Path) -> None:
    cases = [_case("baseline", "open"), _case("near", "mcq", k=2), _case("far", "open", k=4, retained_norm="14")]
    output = eedi_prepare.prepare(
        str(_write(tmp_path / "cases.jsonl", cases)), tmp_path / "out.jsonl", check_source=False
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[1]["responses_create_params"]["input"] == cases[1]["input"]
    assert rows[0]["correct"] == {"option": "A", "text": _OPTIONS["A"], "norm": "14"}
    assert rows[0]["retained"] == [{"option": "B", "text": _OPTIONS["B"], "norm": "20"}]
    assert [o["option"] for o in rows[0]["other_error"]] == ["C", "D"]
    assert rows[1]["options"] == _OPTIONS
    assert {rows[1][f] for f in ("level", "k", "variant", "leak", "student_error_cues")} == {
        "near",
        2,
        "mcq",
        False,
        1,
    }
    assert rows[1]["misconception_id"] == 7
    assert (rows[0]["ambiguous"], rows[2]["ambiguous"]) == (False, True)
    assert "input" not in rows[0] and "expected_output" not in rows[0]


def test_prepare_checks_the_source_version(tmp_path: Path) -> None:
    source = _write(tmp_path / "cases.jsonl", [_case("baseline", "open")])
    with pytest.raises(ValueError, match="expected version"):
        eedi_prepare.prepare(str(source), tmp_path / "out.jsonl")


def test_prepare_needs_the_internal_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="internal"):
        eedi_prepare.prepare(str(tmp_path / "missing.jsonl"), tmp_path / "out.jsonl")


def test_mcq_rows_need_four_options(tmp_path: Path) -> None:
    case = _case("near", "mcq", k=2)
    case["question"]["options"] = {"A": "1", "B": "2"}
    with pytest.raises(ValueError, match="options A-D"):
        eedi_prepare.prepare(str(_write(tmp_path / "cases.jsonl", [case])), tmp_path / "out.jsonl", check_source=False)
