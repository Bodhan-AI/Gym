# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare student_sim_misconception for Gym.

The test cases are internal data (misconception names from Eedi, tutoring turns from MathDial) and are not part of
this repository. Preparation reads them from ``test_cases.jsonl``, by default ``data/student_sim_misconception/`` at
the repository root, or from the path named with ``+prepare_script_args.source=<path>``. It checks the file's SHA-256
and row counts against the version the benchmark was built for.

Each test case becomes one row. Its chat messages (the student role-play system prompt, any earlier tutoring turns,
and the probe) are the model input, unchanged. The verifier gets the correct answer, the answer the misconception
produces, the probe's multiple-choice options, and the row's reporting fields.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
SOURCE_FPATH = REPO_ROOT / "data" / "student_sim_misconception" / "test_cases.jsonl"
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "student_sim_misconception_benchmark.jsonl"

# Version 2 (2026-12-20): version 1 (1,105 MathDial and baseline rows) plus 1,096 rows with TutorMoments dialogues.
SOURCE_SHA256 = "587205365969143fcd9e15282a36992d28712430a0c3767ad7db636a60c4c01d"
EXPECTED_COUNTS = {"baseline_k0": 85, "near": 834, "far": 1282}
DIALOGUE_SOURCES = {"mathdial": "mathdial", "tm": "tutormoments"}
REPORTING_FIELDS = (
    "test_case_id",
    "item_id",
    "misconception_id",
    "condition",
    "dialogue_id",
    "k",
    "probe_id",
    "variant",
    "teacher_turns_before_probe",
    "surface_leak",
    "student_error_cues",
)
_OPTION = re.compile(r"(?m)^([A-D])\) (.*)$")
_IF_POSSIBLE = re.compile(r"if possible:\s*(.+)$", re.M)
_TARGET_SYMBOL = re.compile(r"replaces? the (circle|triangle)\b")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_row(case: dict) -> dict:
    """The Gym row of one test case."""
    probe = case["input"][-1]["content"]
    row = {
        "responses_create_params": {"input": [{"role": m["role"], "content": m["content"]} for m in case["input"]]},
        "correct": case["correct"],
        "expected_wrong": case["expected_wrong"],
    }
    row.update({field: case.get(field) for field in REPORTING_FIELDS})
    dialogue_id = case.get("dialogue_id")
    row["dialogue_source"] = DIALOGUE_SOURCES.get(dialogue_id.split("-")[0]) if dialogue_id else None
    target = _TARGET_SYMBOL.search(probe)
    if target:
        row["target_symbol"] = target.group(1)
    if case["variant"] == "mcq":
        options = dict(_OPTION.findall(probe))
        if sorted(options) != ["A", "B", "C", "D"]:
            raise ValueError(f"{case['test_case_id']}: expected options A-D in the probe, found {sorted(options)}")
        row["options"] = options
    elif case["correct"] in ("doesnotfactorise", "doesnotsimplify"):
        m = _IF_POSSIBLE.search(probe)
        if m:
            row["unchanged_expression"] = m.group(1).strip()
    return row


def prepare(source: str | None = None, output: Path = OUTPUT_FPATH, *, check_source: bool = True) -> Path:
    source_path = Path(source) if source else SOURCE_FPATH
    if not source_path.is_file():
        raise FileNotFoundError(
            f"{source_path} not found: student_sim_misconception data is internal and not in the repository; "
            "set +prepare_script_args.source=<path to test_cases.jsonl>"
        )
    if check_source and _sha256(source_path) != SOURCE_SHA256:
        raise ValueError(f"{source_path} is not the expected version (SHA-256 {SOURCE_SHA256}); update the benchmark")
    cases = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(case["condition"] for case in cases)
    if check_source and dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"unexpected row counts {dict(counts)}; expected {EXPECTED_COUNTS}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(to_row(case), ensure_ascii=False) + "\n")
    return output


if __name__ == "__main__":
    print(prepare(*sys.argv[1:2]))
