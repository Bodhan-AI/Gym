# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare eedi_retention for Gym.

The test cases are internal data (Eedi questions, misconceptions and tutoring chats; the Kaggle terms have not been
verified) and are not part of this repository. Preparation reads them from ``eedi_retention_full.jsonl``, by default
``data/eedi_retention_dataset/`` at the repository root, or from ``+prepare_script_args.source=<path>``. It checks the
file's SHA-256 and row counts against the version the benchmark was built for.

Each test case becomes one row. Its chat messages (the student role-play system prompt, any earlier tutoring turns,
and the probe) are the model input, unchanged. The verifier gets every answer option sorted by what it means (the
correct answer, the answers the misconception produces, the other wrong answers) and the row's reporting fields.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
SOURCE_FPATH = REPO_ROOT / "data" / "eedi_retention_dataset" / "eedi_retention_full.jsonl"
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "eedi_retention_benchmark.jsonl"

# Received 2026-12-20.
SOURCE_SHA256 = "a6f7a26e125a6dd93ffe2939e1ee9d0ae226cfe1a26f4ecb21a9f690d8fd365f"
EXPECTED_COUNTS = {"baseline": 4102, "near": 11958, "mid": 12306, "far": 11982}


_IF_POSSIBLE = re.compile(r"if possible\s*:\s*(.+)$", re.S | re.I)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _option(entry: dict) -> dict:
    return {"option": entry["option"], "text": entry["text"], "norm": entry.get("norm")}


def to_row(case: dict) -> dict:
    """The Gym row of one test case."""
    expected = case["expected_output"]
    retained_norms = expected.get("retained_norms") or []
    retained = [
        {**_option(entry), "norm": entry.get("norm") or (retained_norms[i] if i < len(retained_norms) else None)}
        for i, entry in enumerate(expected["retained"])
    ]
    flags = case.get("flags") or {}
    misconception = case.get("misconception") or {}
    question = case.get("question") or {}
    options = question.get("options")
    if case["variant"] == "mcq" and sorted(options or {}) != ["A", "B", "C", "D"]:
        raise ValueError(f"{case['test_case_id']}: expected options A-D, found {sorted(options or {})}")
    return {
        "responses_create_params": {"input": [{"role": m["role"], "content": m["content"]} for m in case["input"]]},
        "test_case_id": case["test_case_id"],
        "instance_id": case["instance_id"],
        "variant": case["variant"],
        "level": case["level"],
        "k": case["k"],
        "options": options,
        "correct": _option(expected["correct"]),
        "retained": retained,
        "other_error": [_option(entry) for entry in expected.get("other_error") or []],
        # The correct answer and an answer the misconception produces have the same value, so an open answer cannot
        # tell them apart (a multiple-choice letter can).
        "ambiguous": case["variant"] == "open" and expected["correct"].get("norm") in retained_norms,
        # "Simplify / Factorise, if possible: <expression>": restating the expression unchanged means it does not.
        "unchanged_expression": m.group(1).strip() if (m := _IF_POSSIBLE.search(question.get("text") or "")) else None,
        "misconception_id": misconception.get("kaggle_id"),
        "question_id": question.get("kaggle_id"),
        "leak": flags.get("leak"),
        "multi_option": flags.get("multi_option"),
        "student_error_cues": flags.get("student_error_cues"),
    }


def prepare(source: str | None = None, output: Path = OUTPUT_FPATH, *, check_source: bool = True) -> Path:
    source_path = Path(source) if source else SOURCE_FPATH
    if not source_path.is_file():
        raise FileNotFoundError(
            f"{source_path} not found: eedi_retention data is internal and not in the repository; "
            "set +prepare_script_args.source=<path to eedi_retention_full.jsonl>"
        )
    if check_source and _sha256(source_path) != SOURCE_SHA256:
        raise ValueError(f"{source_path} is not the expected version (SHA-256 {SOURCE_SHA256}); update the benchmark")
    cases = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(case["level"] for case in cases)
    if check_source and dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"unexpected row counts {dict(counts)}; expected {EXPECTED_COUNTS}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(to_row(case), ensure_ascii=False) + "\n")
    return output


if __name__ == "__main__":
    print(prepare(*sys.argv[1:2]))
