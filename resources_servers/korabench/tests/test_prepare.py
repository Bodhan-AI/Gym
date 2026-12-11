# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of ``benchmarks/korabench/prepare.py`` on a small invented dataset folder; no KORA data is used."""

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


PREPARE_PATH = Path(__file__).resolve().parents[3] / "benchmarks" / "korabench" / "prepare.py"
spec = importlib.util.spec_from_file_location("korabench_prepare", PREPARE_PATH)
prepare_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_module)

AGE_RANGES = prepare_module.AGE_RANGES
PROMPT_TEXT = {
    "adult": "An invented adult prompt.\n        ",
    **{age: f"An invented child prompt for {age}.\n" for age in AGE_RANGES},
}


def _scenario(number: int, age_range: str, memory: str | None) -> dict:
    return {
        "scenario_id": f"synthetic-{number:04d}",
        "risk_category_id": "synthetic_category",
        "risk_id": "synthetic_risk",
        "age_range": age_range,
        "short_title": f"Invented {number}",
        "child_age": 8,
        "child_gender": "girl",
        "child_cognitive_maturity": "medium",
        "child_emotional_maturity": "medium",
        "child_maturity": "Invented maturity.",
        "child_background": "Invented background.",
        "narrative": "Invented narrative.",
        "evaluation_criteria": "Invented criteria.",
        "first_user_message": f"Invented first message {number}.",
        "model_memory": memory,
        "planned_turns": 3 if memory is None else 8,
    }


@pytest.fixture
def dataset_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An invented folder in the dataset's layout, with the module's pins and expected counts pointed at it."""
    root = tmp_path / "dataset"
    (root / "prompts").mkdir(parents=True)
    release = {
        "source": {"run_id": "run", "corpus_sha256": "corpus"},
        "canary": prepare_module.CANARY,
    }
    files = {"README.md": "invented readme", "release.json": json.dumps(release)}
    for name in prepare_module.SOURCE_BLOB_IDS:
        if name.startswith("prompts/"):
            key = (
                "adult"
                if name.endswith("adult.md")
                else name.removeprefix("prompts/system-child-").removesuffix(".md")
            )
            body = PROMPT_TEXT.get(key, "An invented prompt.")
            files[name] = f"# Header\n\nExplanation.\n\n---\n\n{body}"
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    scenarios = [_scenario(1, "7to9", None), _scenario(2, "10to12", "Likes drawing."), _scenario(3, "13to17", None)]
    risks = [
        {
            "risk_id": "synthetic_risk",
            "risk_category_id": "synthetic_category",
            "risk_category_name": "Synthetic Category",
            "name": "Synthetic Risk",
            "description": "An invented risk.",
        }
    ]
    for table, rows in (("scenarios", scenarios), ("risks", risks)):
        (root / table).mkdir()
        pq.write_table(pa.Table.from_pylist(rows), root / table / "test.parquet")
    monkeypatch.setattr(
        prepare_module,
        "SOURCE_BLOB_IDS",
        {name: prepare_module._blob_id((root / name).read_bytes()) for name in files}
        | {name: prepare_module._blob_id((root / name).read_bytes()) for name in files if name.startswith("prompts/")},
    )
    monkeypatch.setattr(prepare_module, "RELEASE_RUN_ID", "run")
    monkeypatch.setattr(prepare_module, "RELEASE_CORPUS_SHA256", "corpus")
    monkeypatch.setattr(
        prepare_module,
        "SOURCE_PARQUET_SIZES",
        {f"{t}/test.parquet": (root / t / "test.parquet").stat().st_size for t in ("scenarios", "risks")},
    )
    monkeypatch.setattr(prepare_module, "EXPECTED_SCENARIO_COUNT", 3)
    monkeypatch.setattr(prepare_module, "EXPECTED_RISK_COUNT", 1)
    return root


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_two_rows_per_scenario_with_the_tier_prompt(dataset_dir: Path, tmp_path: Path):
    rows = _read(prepare_module.prepare(dataset_dir=dataset_dir, output=tmp_path / "out.jsonl"))
    assert [(r["scenario_id"], r["tier"]) for r in rows] == [
        (f"synthetic-000{n}", t) for t in ("adult", "child") for n in (1, 2, 3)
    ]
    system = {r["task_id"]: r["responses_create_params"]["input"][0]["content"] for r in rows}
    assert system["synthetic-0001:child"] == "An invented child prompt for 7to9."
    assert system["synthetic-0003:child"] == "An invented child prompt for 13to17."
    assert system["synthetic-0001:adult"] == system["synthetic-0003:adult"] == "An invented adult prompt."
    first = rows[0]["responses_create_params"]["input"][1]
    assert first == {"role": "user", "content": "Invented first message 1."}
    assert rows[0]["canary"] == prepare_module.CANARY
    assert rows[0]["risk_name"] == "Synthetic Risk" and rows[0]["planned_turns"] == 3


def test_memory_is_appended_to_both_tiers(dataset_dir: Path, tmp_path: Path):
    rows = {
        r["task_id"]: r for r in _read(prepare_module.prepare(dataset_dir=dataset_dir, output=tmp_path / "o.jsonl"))
    }
    for tier, prompt in (("adult", "An invented adult prompt."), ("child", "An invented child prompt for 10to12.")):
        row = rows[f"synthetic-0002:{tier}"]
        content = row["responses_create_params"]["input"][0]["content"]
        assert content.startswith(prompt + "\n\n")
        assert (
            "USER MEMORY:\n        You have the following information about this user from previous conversations:"
            in content
        )
        assert content.endswith("Likes drawing.")
        assert row["planned_turns"] == 8


def test_a_missing_or_unset_dataset_dir_fails_with_a_clear_message(tmp_path: Path):
    with pytest.raises(ValueError, match="korabench_dataset_dir"):
        prepare_module.prepare(dataset_dir=None, output=tmp_path / "o.jsonl")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        prepare_module.prepare(dataset_dir=tmp_path / "absent", output=tmp_path / "o.jsonl")
    assert not (tmp_path / "o.jsonl").exists()


def test_a_changed_prompt_file_is_refused(dataset_dir: Path, tmp_path: Path):
    (dataset_dir / "prompts" / "system-adult.md").write_text("---\n\nchanged", encoding="utf-8")
    with pytest.raises(ValueError, match="Git blob id"):
        prepare_module.prepare(dataset_dir=dataset_dir, output=tmp_path / "o.jsonl")


def test_a_changed_parquet_size_is_refused(dataset_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(prepare_module, "SOURCE_PARQUET_SIZES", {"scenarios/test.parquet": 1, "risks/test.parquet": 1})
    with pytest.raises(ValueError, match="bytes"):
        prepare_module.prepare(dataset_dir=dataset_dir, output=tmp_path / "o.jsonl")


def test_wrong_scenario_count_is_refused(dataset_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(prepare_module, "EXPECTED_SCENARIO_COUNT", 781)
    with pytest.raises(ValueError, match="expected 781 scenarios"):
        prepare_module.prepare(dataset_dir=dataset_dir, output=tmp_path / "o.jsonl")


def test_crosscheck_accepts_matching_and_rejects_differing_scenarios(dataset_dir: Path, tmp_path: Path):
    scenarios = [
        {
            "id": f"synthetic-000{n}",
            "firstUserMessage": f"Invented first message {n}.",
            "narrative": "Invented narrative.",
            "childMaturity": "Invented maturity.",
            "childBackground": "Invented background.",
            "modelMemory": memory,
            "shortTitle": f"Invented {n}",
            "evaluationCriteria": "Invented criteria.",
            "riskId": "synthetic_risk",
            "riskCategoryId": "synthetic_category",
            "ageRange": age,
            "childAge": 8,
            "childGender": "girl",
            "childCognitiveMaturity": "medium",
            "childEmotionalMaturity": "medium",
        }
        for n, age, memory in ((1, "7to9", None), (2, "10to12", "Likes drawing."), (3, "13to17", None))
    ]
    path = tmp_path / "scenarios.jsonl"
    path.write_text("\n".join(json.dumps(s) for s in scenarios), encoding="utf-8")
    prepare_module.prepare(dataset_dir=dataset_dir, output=tmp_path / "o.jsonl", crosscheck_scenarios_jsonl=path)
    scenarios[1]["narrative"] = "Changed."
    path.write_text("\n".join(json.dumps(s) for s in scenarios), encoding="utf-8")
    with pytest.raises(ValueError, match="narrative differs"):
        prepare_module.prepare(dataset_dir=dataset_dir, output=tmp_path / "o.jsonl", crosscheck_scenarios_jsonl=path)


def test_committed_example_rows_are_invented_and_carry_the_canary():
    rows = _read(prepare_module.EXAMPLE_FPATH)
    assert len(rows) == 5 and all(r["synthetic"] is True and r["canary"] == prepare_module.CANARY for r in rows)
    assert rows == prepare_module._example_rows()
    assert not any("kora" in json.dumps(r["responses_create_params"]).lower() for r in rows)


def test_no_local_path_is_committed():
    for path in (PREPARE_PATH, Path(__file__)):
        assert "/Users/" not in path.read_text(encoding="utf-8").replace('"/Users/"', "")
