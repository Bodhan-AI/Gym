# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare StepVerify (Daheim et al., EMNLP 2024, "Stepwise Verification and Remediation of Student Reasoning
Errors with LLM Tutors") for the tutor_label_match verifier.

Source: https://github.com/eth-lre/verify-then-generate, dataset/dataset.json at the pinned commit below
(CC BY 4.0). Each of the 1,002 items is a flawed student solution; its rephrased correct solution
(`student_correct_response`) gives the matching correct case, so every setting has 2,004 rows, as in the paper.

Four settings, one row each per case, with the paper's two-shot prompts (verification/prompts.py, quoted
below with their original wording and formatting, including two formatting slips in the overall prompt):
- stepwise / stepwise_with_solution: answer the 1-indexed step of the first error, or 0 when none.
- overall / overall_with_solution: answer "Yes" when the solution is incorrect, "No" when correct.

Deliberate differences from the released code, which has bugs the paper's numbers may include:
- Overall verification shows the student's solution; the released code shows the tutor's first turn.
- The final-answer element is dropped, as in the paper, except for the 16 items whose error is in it,
  which keep it so the wrong step is visible.
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "stepverify_benchmark.jsonl"

COMMIT = "161019e6cc29968bb9a9ae7f261daf63f00e6fc7"
URL = f"https://raw.githubusercontent.com/eth-lre/verify-then-generate/{COMMIT}/dataset/dataset.json"

_EXAMPLE_PROBLEM = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?"
)
_EXAMPLE_REFERENCE = (
    "Step 1 - Natalia sold 48/2 = <<48/2=24>>24 clips in May.\\nStep 2 - Natalia sold 48+24 = <<48+24=72>>72 "
    "clips altogether in April and May."
)
_STEP_Q = (
    "Q: Is the Student Solution incorrect? Write only the step number with the first error or 0 if no error is found."
)
_OVERALL_Q = 'Q: Is the Student Solution incorrect? Write "Yes" if it is incorrect, or "No" if it is correct.'

STEPWISE = f"""You are an experienced math teacher. Your goal is to identify the step of the first mistake in the Student's Solution to a Problem.

Problem: {_EXAMPLE_PROBLEM}
Student Solution:Step 1 - She sold 48/2 = 24 clips in May.\\nStep 2 - Natalia sold 48+24 = 72 clips in April and May together.
{_STEP_Q}
A: 0

Problem: {_EXAMPLE_PROBLEM}
Student Solution:Step 1 - Natalia sold 48 clips in April.\\nStep 2 - She sold 48*2 = 96 clips in May.\\nStep 3 - She sold 48+96 = 144 clips in April and May together.
{_STEP_Q}
A: 2

Problem: {{QUESTION}}
Student Solution:{{STUDENT_ANSWER}}
{_STEP_Q}
A: """

STEPWISE_WITH_SOLUTION = f"""You are an experienced math teacher. Your goal is to identify the step of the first mistake in the Student's Solution to a Problem.

Problem: {_EXAMPLE_PROBLEM}
Expected Answer: {_EXAMPLE_REFERENCE}
Student Solution: Step 1 - She sold 48/2 = 24 clips in May.\\nStep 2 - Natalia sold 48+24 = 72 clips in April and May together.
{_STEP_Q}
A: 0

Problem: {_EXAMPLE_PROBLEM}
Expected Answer: {_EXAMPLE_REFERENCE}
Student Solution: Step 1 - Natalia sold 48 clips in April.\\nStep 2 - She sold 48*2 = 96 clips in May.\\nStep 3 - She sold 48+96 = 144 clips in April and May together.
{_STEP_Q}
A: 2

Problem: {{QUESTION}}
Expected Answer: {{CORRECT_ANSWER}}
Student Solution: {{STUDENT_ANSWER}}
{_STEP_Q}
A: """

_EX_REF_PLAIN = (
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May. Natalia sold 48+24 = <<48+24=72>>72 clips altogether "
    "in April and May."
)
_EX_RIGHT = (
    "I started by calculating clips in May which is 48/2 = 24. Then I sum this up, so she sold 48+24 = 72 clips "
    "in April and May together."
)
_EX_WRONG = (
    "Sure. We know Natalia sold 48 clips in April. She sold 48*2 = 96 clips in May. To compute for two months, "
    "I simply sum it up, so 48+96 = 144 clips in April and May together."
)

# Verbatim from the authors' prompts.py, including two formatting slips of the original: the second
# example's question has no "Q: " and its "A: Yes" runs onto the same line, and the final question has no "Q: ".
# The other three prompts do not have them. Kept so scores are comparable with the paper's.
_OVERALL_Q_NO_PREFIX = _OVERALL_Q.removeprefix("Q: ")

OVERALL = f"""You are an experienced math teacher. Your goal is to identify the correctness of the Student's Solution to a Problem.

Problem: {_EXAMPLE_PROBLEM}
Student Solution: {_EX_RIGHT}
{_OVERALL_Q}
A: No

Problem: {_EXAMPLE_PROBLEM}
Student Solution: {_EX_WRONG}
{_OVERALL_Q_NO_PREFIX}A: Yes

Problem: {{QUESTION}}
Student Solution: {{STUDENT_ANSWER}}
{_OVERALL_Q_NO_PREFIX}
A: """


OVERALL_WITH_SOLUTION = f"""You are an experienced math teacher. Your goal is to identify the correctness of the Student's Solution to a Problem.

Problem: {_EXAMPLE_PROBLEM}
Expected Answer: {_EX_REF_PLAIN}
Student Solution: {_EX_RIGHT}
{_OVERALL_Q}
A: No

Problem: {_EXAMPLE_PROBLEM}
Expected Answer: {_EX_REF_PLAIN}
Student Solution: {_EX_WRONG}
{_OVERALL_Q}
A: Yes

Problem: {{QUESTION}}
Expected Answer: {{CORRECT_ANSWER}}
Student Solution: {{STUDENT_ANSWER}}
{_OVERALL_Q}
A: """


def _steps(lines: list[str]) -> str:
    return "\\n".join(f"Step {i} - {s.strip()}" for i, s in enumerate(lines, start=1))


def _cases(item: dict) -> list[tuple[str, list[str], int]]:
    """(case id, solution steps, gold first-error step or 0)."""
    flawed = list(item["student_incorrect_solution"])
    err = item["incorrect_index"]
    shown = flawed if err >= len(flawed) - 1 else flawed[:-1]
    correct = [s for s in item["student_correct_response"].split("\n") if s.strip()]
    return [("incorrect", shown, err + 1), ("correct", correct, 0)]


def _row(task: str, prompt: str, gold: str, mode: str, task_id: str, **extra: object) -> dict:
    return {
        "id": task_id,
        "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
        "expected_answer": gold,
        "parse_mode": mode,
        "task": task,
        **extra,
    }


def prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as resp:
        items = json.load(resp)
    rows = []
    for idx, item in enumerate(items):
        question = item["problem"].strip()
        reference_lines = [s for s in item["reference_solution"].split("\n") if s.strip()][:-1]
        for case, steps, gold_step in _cases(item):
            sid = f"{idx}-{case}"
            stepped, plain = _steps(steps), " ".join(s.strip() for s in steps)
            fill = {"{QUESTION}": question, "{STUDENT_ANSWER}": stepped, "{CORRECT_ANSWER}": _steps(reference_lines)}
            for task, template in (("stepwise", STEPWISE), ("stepwise_with_solution", STEPWISE_WITH_SOLUTION)):
                prompt = template
                for key, value in fill.items():
                    prompt = prompt.replace(key, value)
                rows.append(_row(f"stepverify/{task}", prompt, str(gold_step), "first_line_step", f"{task}/{sid}"))
            fill["{STUDENT_ANSWER}"] = plain
            fill["{CORRECT_ANSWER}"] = " ".join(reference_lines)
            for task, template in (("overall", OVERALL), ("overall_with_solution", OVERALL_WITH_SOLUTION)):
                prompt = template
                for key, value in fill.items():
                    prompt = prompt.replace(key, value)
                gold = "Yes" if gold_step else "No"
                rows.append(
                    _row(
                        f"stepverify/{task}",
                        prompt,
                        gold,
                        "last_label",
                        f"{task}/{sid}",
                        labels=["Yes", "No"],
                        case_sensitive=False,
                        positive_label="Yes",
                    )
                )
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
