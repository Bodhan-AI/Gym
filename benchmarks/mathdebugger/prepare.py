# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MathDebugger (arXiv 2502.19058) for the tutor_label_match verifier.

Source: github.com/haolpku/MathDebugger at the pinned commit (no license file in the repo). Four tasks, each
on a GSM8K-based (simple) and a MATH-based (challenging) split, 8,610 rows in total (every row of
the repo's data files: question_detect 4,000, question_type 2,000, answer_detect 2,000, answer_type 610):
- question_detect: is the question correct?          gold "Correct" / "Incorrect"     (check_correct_question)
- question_type:   which of 4 question error types?                                  (check_type_question)
- answer_detect:   is the answer correct?            gold from `extent`               (check_correct_answer)
- answer_type:     which of 3 answer error types?                                    (check_type_answer)

Prompts and system prompts are the repo's cot_GPT.py ones. The label read from the answer is whichever label
occurs last, as in cot_GPT.py; an answer with no label scores as wrong (the repo's detection scripts count it
as "incorrect").
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "mathdebugger_benchmark.jsonl"

COMMIT = "b923823b53f6efa52fb686bce981e6e20a24e981"
BASE = f"https://raw.githubusercontent.com/haolpku/MathDebugger/{COMMIT}"
SPLITS = ("gsm8k", "math")

Q_SYSTEM = "You are an intelligent chatbot designed for evaluating math questions."
QA_SYSTEM = "You are an intelligent chatbot designed for evaluating math questions and answers."
# The two error-type scripts write their system prompt on its own line, so it starts and ends with a newline.
Q_TYPE_SYSTEM = f"\n{Q_SYSTEM}\n"
QA_TYPE_SYSTEM = f"\n{QA_SYSTEM}\n"

QUESTION_DETECT = """
            I want you to evaluate the following math question:

            Question: {question}

            Please determine if the question is correct or not. Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.

           \x20"""

QUESTION_TYPE = """
    I want you to evaluate the following math question:

    Question: {question}

    you need to determine the type of error in the question. The question is incorrect, and your task is to classify the type of error.\x20

    Return one of the following error types:
    "expression_error": Contains pronouns or expressions that are unclear or ambiguous, leading to multiple possible interpretations of the problem; includes grammatical errors, unclear expressions, or incoherent writing that is difficult to read and understand, or even nonsensical; contains unnecessary or irrelevant conditions; misuses technical terms, jargon, or concepts.
    "lack_of_conditions": Missing necessary charts, diagrams, or illustrations; lacking key conditions required to solve the problem.
    "contradictions": Contains contradictory conditions; the solution to the problem does not exist.
    "unrealistic": The result should be an integer, but is presented as a non-integer, which is not feasible in the real world (e.g., 0.5 people); includes conditions that violate common sense or natural laws, making the problem absurd or meaningless.

    Answer Step By Step, and finally return only one of these error types.
   \x20"""

ANSWER_DETECT = """
    I want you to evaluate the following math question and answer:

    Question: {question}

    Answer: {answer}

    Please determine if the answer is correct or not. Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.

   \x20"""

ANSWER_TYPE = """
    I want you to evaluate the following math question and answer:

    Question: {question}

    Answer: {answer}

    you need to determine the type of error in the answer. The answer is incorrect, and your task is to classify the type of error.\x20

    Return one of the following error types:
    "logic error": Errors in problem-solving methods and mathematical logic, including failure to correctly understand the problem, incorrect logic, or steps that are not feasible (e.g., 0.5 people), etc.
    "computing error": Calculation errors, including mistakes in program steps, numerical approximation issues, etc.
    "expression error": Language expression errors, including unclear expression, grammatical issues, too little or excessive response, adding extra conditions, etc.
   \x20
    Answer Step By Step, and finally return only one of these error types.
   \x20"""

DETECT_LABELS = ["Correct", "Incorrect"]
QUESTION_TYPES = ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"]
ANSWER_TYPES = ["logic error", "computing error", "expression error"]


def _fetch(path: str) -> list[dict]:
    with urllib.request.urlopen(f"{BASE}/{path}") as resp:
        return json.load(resp)


def _row(task: str, idx: int, system: str, user: str, gold: str, labels: list[str], positive: str | None) -> dict:
    row = {
        "id": f"{task}/{idx}",
        "responses_create_params": {
            "input": [{"role": "system", "content": system}, {"role": "user", "content": user}]
        },
        "expected_answer": gold,
        "parse_mode": "last_label",
        "task": f"mathdebugger/{task}",
        "labels": labels,
        "case_sensitive": True,
    }
    if positive:
        row["positive_label"] = positive
    return row


def prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        for i, e in enumerate(_fetch(f"check_correct_question/data/{split}.json")):
            gold = "Correct" if e["type"] == "correct" else "Incorrect"
            prompt = QUESTION_DETECT.format(question=e["output"])
            rows.append(_row(f"question_detect/{split}", i, Q_SYSTEM, prompt, gold, DETECT_LABELS, "Correct"))
        for i, e in enumerate(_fetch(f"check_type_question/data/{split}.json")):
            prompt = QUESTION_TYPE.format(question=e["output"])
            rows.append(_row(f"question_type/{split}", i, Q_TYPE_SYSTEM, prompt, e["type"], QUESTION_TYPES, None))
        for i, e in enumerate(_fetch(f"check_correct_answer/data/{split}.json")):
            gold = "Correct" if e["extent"] == "no error" else "Incorrect"
            prompt = ANSWER_DETECT.format(question=e["question"], answer=e["answer"])
            rows.append(_row(f"answer_detect/{split}", i, QA_SYSTEM, prompt, gold, DETECT_LABELS, "Correct"))
        for i, e in enumerate(_fetch(f"check_type_answer/data/{split}.json")):
            prompt = ANSWER_TYPE.format(question=e["question"], answer=e["answer"])
            rows.append(_row(f"answer_type/{split}", i, QA_TYPE_SYSTEM, prompt, e["type"], ANSWER_TYPES, None))
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
