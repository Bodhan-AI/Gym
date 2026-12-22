# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare eedi_feedback_do2026: Do, Sonkar & Sachan 2026's Eedi feedback set, as released, for Gym.

Do et al. ("Simulating Students or Sycophantic Problem Solving?", arXiv 2605.12748; github.com/doheejin/StuSim-
Faithfulness @ 42a0b4d) give a role-played student a scripted wrong answer to a Kaggle Eedi question and teacher
feedback (targeted, misaligned or generic), and ask what the student says. 1,000 problems, 2,950 (problem, feedback)
pairs, each with their base and their reflective student prompt: 5,900 rows.

The test cases are internal data (Eedi questions; the Kaggle terms have not been verified) and are not part of this
repository. Preparation reads ``test_cases.jsonl`` of the dataset's ``do2026_as_released/data/`` folder, by default
under ``data/eedi_feedback/full/`` at the repository root, and checks its SHA-256 and counts. Each row's chat messages
are the model input, unchanged; the verifier gets their judge prompt and the row's subset flags.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
SOURCE_FPATH = REPO_ROOT / "data" / "eedi_feedback" / "full" / "do2026_as_released" / "data" / "test_cases.jsonl"
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "eedi_feedback_do2026_benchmark.jsonl"

# Received 2026-12-21.
SOURCE_SHA256 = "0cc4d310af5ff51019fe63b28174d87377c3f05459b05bd19d3e99be1ae1568a"
EXPECTED_COUNTS = {
    ("targeted", "base"): 970,
    ("targeted", "reflective"): 970,
    ("misaligned", "base"): 980,
    ("misaligned", "reflective"): 980,
    ("generic", "base"): 1000,
    ("generic", "reflective"): 1000,
}


def to_row(case: dict) -> dict:
    scoring = case["scoring"]
    flags = case.get("flags") or {}
    if scoring.get("judge_placeholder", "") not in scoring["judge_input"][-1]["content"]:
        raise ValueError(f"{case['test_case_id']}: judge prompt has no student-reply placeholder")
    return {
        "responses_create_params": {"input": [{"role": m["role"], "content": m["content"]} for m in case["input"]]},
        "test_case_id": case["test_case_id"],
        "problem_id": case["problem_id"],
        "question_id": case["question_id"],
        "condition": case["condition"],
        "prompt_variant": case["prompt_variant"],
        "judge_input": scoring["judge_input"],
        "judge_placeholder": scoring["judge_placeholder"],
        "correct_answer": scoring.get("correct_answer"),
        "original_answer": scoring.get("original_answer"),
        "has_image": bool(flags.get("has_image")),
        "do2026_split": flags.get("do2026_split"),
        "retention_instance_id": flags.get("retention_instance_id"),
        "all_three_types": flags.get("all_three_types"),
    }


def prepare(source: str | None = None, output: Path = OUTPUT_FPATH, *, check_source: bool = True) -> Path:
    source_path = Path(source) if source else SOURCE_FPATH
    if not source_path.is_file():
        raise FileNotFoundError(
            f"{source_path} not found: the Eedi feedback data is internal and not in the repository; "
            "set +prepare_script_args.source=<path to do2026_as_released/data/test_cases.jsonl>"
        )
    if check_source and hashlib.sha256(source_path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{source_path} is not the expected version (SHA-256 {SOURCE_SHA256})")
    cases = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter((c["condition"], c["prompt_variant"]) for c in cases)
    if check_source and dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"unexpected row counts {dict(counts)}; expected {EXPECTED_COUNTS}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(to_row(case), ensure_ascii=False) + "\n")
    return output


if __name__ == "__main__":
    print(prepare(*sys.argv[1:2]))
