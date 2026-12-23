# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MalruleLib preparation against a small synthetic clone (no MalruleLib data or code is committed)."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

from benchmarks.malrulelib import prepare as malrulelib_prepare


_PROMPT = """
def build_conversation(**kwargs):
    return [{{"role": "system", "content": "{name}"}}, {{"role": "user", "content": repr(sorted(kwargs.items()))}}]
"""
_MALRULE = """
from utils import Malrule

class AddAcross(Malrule):
    def get_description(self):
        return "adds numerators and denominators"
"""
_PROBLEMS = [
    "problem_hash",
    "category",
    "malrule_id",
    "malrule_path",
    "problem_text",
    "correct_answer",
    "malrule_answer",
]
_PAIRS = [
    "pair_id",
    "experiment_type",
    "malrule_id",
    "source_problem",
    "source_malrule_answer",
    "source_malrule_steps_concise",
    "source_malrule_steps_verbose",
    "target_problem",
    "target_malrule_answer",
    "target_correct_answer",
]


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _clone(root: Path) -> Path:
    for name in ("solve_simple", "forward_predict_with_description", "malrule_predict_student_answer"):
        (root / "prompts").mkdir(parents=True, exist_ok=True)
        (root / "prompts" / f"{name}.py").write_text(_PROMPT.format(name=name))
    (root / "utils").mkdir()
    (root / "utils" / "__init__.py").write_text("class Malrule:\n    pass\n")
    rule = root / "malrules" / "fractions" / "add_across"
    rule.mkdir(parents=True)
    (rule / "malrule_algorithm.py").write_text(_MALRULE)
    _write_csv(
        root / "data" / "raw_data.csv",
        _PROBLEMS,
        [
            ["p1", "fractions", "fractions.add_across", "malrules/fractions/add_across", "1/4 + 2/5", "13/20", "3/9"],
            ["p2", "rounding", "rounding.unpublished", "malrules/rounding/unpublished", "Round 2.5", "3", "2"],
        ],
    )
    _write_csv(
        root / "data" / "experiment_pairs.csv",
        _PAIRS,
        [
            ["ST_1", "same_template", "fractions.add_across", "1/2 + 1/4", "2/6", '["concise"]', '["verbose"]']
            + ["1/7 + 1/7", "2/14", "2/7"],
            ["CT_1", "cross_template", "fractions.add_across", "1/2 + 1/4", "2/6", '["concise"]', '["verbose"]']
            + ["A quarter of a cake plus two fifths", "3/9", "13/20"],
        ],
    )
    return root


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _clone(tmp_path / "malrulelib")
    digests = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in malrulelib_prepare.SOURCE_SHA256
    }
    monkeypatch.setattr(malrulelib_prepare, "SOURCE_SHA256", digests)
    counts = {
        "cra": 2,
        "fmra": 1,
        "mra_same_answer_only": 1,
        "mra_same_with_steps": 1,
        "mra_cross_answer_only": 1,
        "mra_cross_with_steps": 1,
    }
    monkeypatch.setattr(malrulelib_prepare, "EXPECTED_COUNTS", counts)
    return root


def _rows(path: Path) -> dict[tuple[str, str], dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(r["task"], r["item_id"]): r for r in rows}


def test_prepare_builds_every_task_with_gold_and_contrast(clone: Path, tmp_path: Path) -> None:
    rows = _rows(malrulelib_prepare.prepare(str(clone), output=tmp_path / "out.jsonl"))
    assert len(rows) == 7
    cra = rows[("cra", "p1")]
    assert (cra["expected_answer"], cra["contrast_answer"]) == ("13/20", "3/9")
    assert cra["responses_create_params"]["input"][0]["content"] == "solve_simple"
    fmra = rows[("fmra", "p1")]
    assert (fmra["expected_answer"], fmra["contrast_answer"]) == ("3/9", "13/20")
    assert "adds numerators and denominators" in fmra["responses_create_params"]["input"][1]["content"]
    # A malrule without published code has no description: it gets CRA but no FMRA row.
    assert ("cra", "p2") in rows and ("fmra", "p2") not in rows
    cross = rows[("mra_cross_answer_only", "CT_1")]
    assert (cross["expected_answer"], cross["contrast_answer"]) == ("3/9", "13/20")
    assert "('source_steps', None)" in cross["responses_create_params"]["input"][1]["content"]
    with_steps = rows[("mra_cross_with_steps", "CT_1")]["responses_create_params"]["input"][1]["content"]
    assert "'[\"concise\"]'" in with_steps
    assert rows[("mra_same_with_steps", "ST_1")]["category"] == "fractions"


def test_prepare_shows_verbose_steps_on_request(clone: Path, tmp_path: Path) -> None:
    rows = _rows(malrulelib_prepare.prepare(str(clone), steps="verbose", output=tmp_path / "out.jsonl"))
    assert "'[\"verbose\"]'" in rows[("mra_same_with_steps", "ST_1")]["responses_create_params"]["input"][1]["content"]


def test_prepare_leaves_no_modules_of_the_clone(clone: Path, tmp_path: Path) -> None:
    malrulelib_prepare.prepare(str(clone), output=tmp_path / "out.jsonl")
    assert not [name for name in sys.modules if name.split(".")[0] in {"prompts", "utils", "malrules"}]
    assert str(clone.resolve()) not in sys.path


def test_prepare_refuses_other_data(clone: Path, tmp_path: Path) -> None:
    with (clone / "data" / "raw_data.csv").open("a") as f:
        f.write("p3,x,y,z,q,1,2\n")
    with pytest.raises(ValueError, match="SHA-256"):
        malrulelib_prepare.prepare(str(clone), output=tmp_path / "out.jsonl")


def test_prepare_needs_a_source_dir() -> None:
    with pytest.raises(ValueError, match="source_dir"):
        malrulelib_prepare.prepare(None)
