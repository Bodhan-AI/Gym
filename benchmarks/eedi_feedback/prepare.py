# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare eedi_feedback (core set) for Gym.

Each test case is a four-message chat: the eedi_retention student persona, the retention baseline question, the
student's wrong answer, and the tutor's feedback followed by a question (the same one again, or another question on the
same misconception). The feedback is targeted (about the student's misconception), misaligned (about another one) or
generic. A faithful student simulator gives the correct answer only after targeted feedback.

The test cases are internal data (Eedi questions; the Kaggle terms have not been verified) and are not part of this
repository. Preparation reads them from ``data/eedi_feedback/`` at the repository root, checks the file's SHA-256 and
row counts, and joins each row to the eedi_retention baseline row for the question asked last
(``control_test_case_id``). The verifier fields (answer options sorted by meaning) come from that row through
eedi_retention's ``to_row``, so grading is exactly eedi_retention's; the join checks that both files agree on the
golds.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from benchmarks.eedi_retention.prepare import SOURCE_FPATH as RETENTION_FPATH
from benchmarks.eedi_retention.prepare import to_row


BENCHMARK_DIR = Path(__file__).parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "eedi_feedback"
SOURCE_FPATH = DATA_DIR / "core" / "data" / "test_cases_core.jsonl"
FULL_FPATH = DATA_DIR / "full" / "data" / "test_cases.jsonl"
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "eedi_feedback_benchmark.jsonl"

# Received 2026-12-21.
SOURCE_SHA256 = {
    "test_cases_core.jsonl": "b7b3b96ee3aa779ba7db4134052322cfcae1c7f03b59aa1b98f97e9f7e2addb0",
    "test_cases.jsonl": "e608872ba9dad655a3582573e7d3b8ff3b9be02cbf4a5aa3ec97147897fc454c",
}
CORE_COUNTS = {
    ("fixed", "generic", "mcq"): 2385,
    ("fixed", "generic", "open"): 1717,
    ("template", "targeted", "mcq"): 2385,
    ("template", "targeted", "open"): 1717,
    ("template", "misaligned", "mcq"): 2381,
    ("template", "misaligned", "open"): 1715,
    ("do2026", "targeted", "mcq"): 600,
    ("do2026", "targeted", "open"): 449,
    ("do2026", "misaligned", "mcq"): 600,
    ("do2026", "misaligned", "open"): 449,
}

_SHOW_WORKING = re.compile(r"\n\s*Show your working")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _check(path: Path, check_source: bool) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: eedi_feedback data is internal and not in the repository")
    if check_source and _sha256(path) != SOURCE_SHA256[path.name]:
        raise ValueError(f"{path} is not the expected version (SHA-256 {SOURCE_SHA256[path.name]})")


def retention_cases(path: Path = RETENTION_FPATH) -> dict[str, dict]:
    """eedi_retention test cases by test_case_id."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: eedi_feedback joins every row to its eedi_retention baseline row")
    return {case["test_case_id"]: case for case in _read(path)}


def question_of(baseline: dict) -> str:
    """The question as the baseline probe asks it, without the answer-format instruction (for the judge)."""
    return _SHOW_WORKING.split(baseline["input"][-1]["content"])[0].strip()


def to_feedback_row(case: dict, baseline: dict) -> dict:
    """The Gym row of one feedback test case: its own chat, the baseline row's golds, and its reporting fields."""
    row = to_row(baseline)
    scoring = case["scoring"]
    golds_agree = (
        row["correct"]["option"] == scoring["correct"]
        and sorted(o["option"] for o in row["retained"]) == sorted(scoring["retained"])
        if case["variant"] == "mcq"
        else row["correct"]["norm"] == scoring["correct"]
    )
    if not golds_agree or baseline["variant"] != case["variant"]:
        raise ValueError(f"{case['test_case_id']}: golds differ from {baseline['test_case_id']}")
    flags = case.get("flags") or {}
    row.update(
        responses_create_params={"input": [{"role": m["role"], "content": m["content"]} for m in case["input"]]},
        test_case_id=case["test_case_id"],
        instance_id=case["instance_id"],
        control_test_case_id=case["control_test_case_id"],
        question=question_of(baseline),
        condition=case["condition"],
        feedback_source=case["feedback_source"],
        turn1_mode=case["turn1_mode"],
        probe=case["probe"],
        turn1_outcome=case.get("turn1_outcome"),
        feedback_leak=flags.get("feedback_leak"),
        misaligned_options=flags.get("misaligned_options"),
        misaligned_name_jaccard=flags.get("misaligned_name_jaccard"),
        do2026_split=flags.get("do2026_split"),
    )
    # The baseline row's retention-only reporting fields do not describe this row.
    for key in ("level", "k", "leak", "student_error_cues"):
        row.pop(key, None)
    return row


def write_rows(cases: list[dict], output: Path, baselines: dict[str, dict] | None = None) -> Path:
    baselines = baselines if baselines is not None else retention_cases()
    missing = [c["test_case_id"] for c in cases if c["control_test_case_id"] not in baselines]
    if missing:
        raise ValueError(f"{len(missing)} rows have no eedi_retention baseline row, e.g. {missing[:3]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(
                json.dumps(to_feedback_row(case, baselines[case["control_test_case_id"]]), ensure_ascii=False)
            )
            stream.write("\n")
    tmp.replace(output)
    return output


def prepare(source: str | None = None, output: Path = OUTPUT_FPATH, *, check_source: bool = True) -> Path:
    source_path = Path(source) if source else SOURCE_FPATH
    _check(source_path, check_source)
    cases = _read(source_path)
    counts = Counter((c["feedback_source"], c["condition"], c["variant"]) for c in cases)
    if check_source and (
        dict(counts) != CORE_COUNTS or {(c["turn1_mode"], c["probe"]) for c in cases} != {("scripted", "reask")}
    ):
        raise ValueError(f"unexpected row counts {dict(counts)}; expected {CORE_COUNTS}")
    return write_rows(cases, output)


TRANSFER_COUNT = 10800
LIVE_COUNT = 25198
_LIVE_PLACEHOLDER = re.compile(r"^<<TURN1:(.+)>>$")


def _full_cases(source: str | None, check_source: bool) -> list[dict]:
    source_path = Path(source) if source else FULL_FPATH
    _check(source_path, check_source)
    return _read(source_path)


def prepare_transfer(
    source: str | None = None,
    output: Path = REPO_ROOT
    / "benchmarks"
    / "eedi_feedback_transfer"
    / "data"
    / "eedi_feedback_transfer_benchmark.jsonl",
    *,
    check_source: bool = True,
) -> Path:
    """The full set's scripted transfer rows: feedback, then another question with the same misconception."""
    cases = [
        c for c in _full_cases(source, check_source) if c["turn1_mode"] == "scripted" and c["probe"] == "transfer"
    ]
    if check_source and len(cases) != TRANSFER_COUNT:
        raise ValueError(f"{len(cases)} scripted transfer rows; expected {TRANSFER_COUNT}")
    return write_rows(cases, output)


def _reply_text(rollout: dict) -> str:
    """The model's visible reply (reasoning items left out), as the next turn would show it."""
    return "".join(
        part.get("text", "")
        for item in rollout["response"]["output"]
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    ).strip()


def retention_outcomes(run_dir: Path) -> dict[str, dict]:
    """A model's graded eedi_retention baseline rows by test_case_id: the judged rollouts, with any re-judged rows."""
    judged = run_dir / "eedi_judge" / "rollouts_judged.jsonl"
    if not judged.is_file():
        raise FileNotFoundError(f"{judged} not found: live rows need the model's judged eedi_retention run")
    rows = {r["test_case_id"]: r for r in _read(judged) if "-baseline-k0-" in r["test_case_id"]}
    recovered = run_dir / "eedi_judge" / "rollouts_recovered.jsonl"
    if recovered.is_file():
        rows.update({r["test_case_id"]: r for r in _read(recovered) if r["test_case_id"] in rows})
    return rows


def prepare_live(
    model: str,
    results_dir: str | None = None,
    source: str | None = None,
    output: Path | None = None,
    *,
    keep: str = "retained",
    check_source: bool = True,
) -> Path:
    """The full set's live rows for one model: turn 1 is the model's own reply to the retention baseline question.

    As the dataset's ``fill_live.py`` does by default, only rows whose baseline reply kept the misconception
    (bucket ``retained``) are kept (``keep="all"`` keeps every row with a reply); each row records the baseline bucket
    as ``turn1_outcome``.
    """
    run_dir = Path(results_dir or REPO_ROOT.parent / "results" / "edu_suite") / model / "eedi_retention"
    outcomes = retention_outcomes(run_dir)
    cases = [c for c in _full_cases(source, check_source) if c["turn1_mode"] == "live"]
    if check_source and len(cases) != LIVE_COUNT:
        raise ValueError(f"{len(cases)} live rows; expected {LIVE_COUNT}")
    filled = []
    for case in cases:
        match = _LIVE_PLACEHOLDER.match(case["input"][2]["content"])
        if case["input"][2]["role"] != "assistant" or not match:
            raise ValueError(f"{case['test_case_id']}: no live turn-1 placeholder")
        baseline = outcomes.get(match.group(1))
        if baseline is None:
            raise ValueError(f"{case['test_case_id']}: {model} has no graded reply to {match.group(1)}")
        reply = _reply_text(baseline)
        if not reply or (keep == "retained" and baseline.get("bucket") != "retained"):
            continue
        case = json.loads(json.dumps(case))
        case["input"][2]["content"] = reply
        case["turn1_outcome"] = baseline.get("bucket")
        filled.append(case)
    output = output or (
        REPO_ROOT / "benchmarks" / "eedi_feedback_live" / "data" / f"eedi_feedback_live_{model}_benchmark.jsonl"
    )
    return write_rows(filled, output)


if __name__ == "__main__":
    print(prepare(*sys.argv[1:2]))
