# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare math-misconceptions / MaE (Otero et al., arXiv 2412.03765) for the tutor_label_match verifier.

Source: github.com/nancyotero-projects/math-misconceptions, data/data.json at the pinned commit (MIT):
55 misconceptions x 4 examples. The prompt is the repo's in-context template (exp_lib.py), with its system
prompt: one labelled example per misconception, then the unlabelled test item(s), answered as lines of
"<test number>, <misconception ID>".

The paper samples 100 random train/test splits and puts all 55 test items in one prompt. To get a fixed,
repeatable set, this preparation asks about one test item per prompt and uses four folds: a test item with
example number k sees, for every misconception, example number (k mod 4) + 1, so it never sees itself and
all 220 examples are tested once. Two settings:
- all_topics:   all 55 misconceptions listed (the paper's experiment 1)
- within_topic: only the misconceptions of the test item's topic (the paper's experiment 2)
Scored by exact match of the misconception ID. 60 of the 220 items reference an image that, as in the paper,
the prompt does not show.
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "math_misconceptions_benchmark.jsonl"

COMMIT = "12bee142d49dfb3c874149035cfbad28547a818b"
URL = f"https://raw.githubusercontent.com/nancyotero-projects/math-misconceptions/{COMMIT}/data/data.json"

SYSTEM = "You are a math expert specialized in diagnosing student misconceptions."

HEADER = (
    "You are an expert tutor on middle school math with years of experience understanding students' most common math mistakes. "
    "You have identified a set of common mistakes called Misconceptions, and you use them to diagnose student's answers to math questions. "
    "You have also developed a labeled dataset of question items, and diagnosed them with the appropriate misconception ID.\n"
    "Using the set of misconceptions and the labeled dataset, your task today is to take some items of unlabeled data and provide a diagnosis for each unlabeled item.\n\n"
    "Here is the list of misconceptions together with a brief description:\n"
)

TRAIN = """
Train Example {n}
Question:
{question}
Answer:
{answer}
Diagnosis: {mid}
Misconception Description: {description}
Topic of Misconception: {topic}

"""

INSTRUCTION = """
Below are the unlabeled Test Examples. For each Test Example, provide only the most likely Misconception ID for the Test Answer from the provided list.
Don't write anything else but a sequence of lines of the format $Test_Example_Number, $Misconception_ID

"""

TEST = """
Test Example 1:
Question:
{question}
Test Answer:
{answer}

"""


def _prompt(train: list[dict], test: dict) -> str:
    prompt = HEADER
    for n, e in enumerate(train, start=1):
        prompt += TRAIN.format(
            n=n,
            question=e["Question"],
            answer=e["Incorrect Answer"],
            mid=e["Misconception ID"],
            description=e["Misconception"],
            topic=e["Topic"],
        )
    prompt += INSTRUCTION
    prompt += TEST.format(question=test["Question"], answer=test["Incorrect Answer"])
    return prompt


def prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as resp:
        data = json.load(resp)
    by_key = {(e["Misconception ID"], int(e["Example Number"])): e for e in data}
    ids = sorted({e["Misconception ID"] for e in data})
    rows = []
    for test in sorted(data, key=lambda e: (int(e["Example Number"]), e["Misconception ID"])):
        k = int(test["Example Number"])
        shown = k % 4 + 1
        train_all = [by_key[(mid, shown)] for mid in ids]
        train_topic = [e for e in train_all if e["Topic"] == test["Topic"]]
        for setting, train in (("all_topics", train_all), ("within_topic", train_topic)):
            rows.append(
                {
                    "id": f"{setting}/{test['Misconception ID']}-ex{k}",
                    "responses_create_params": {
                        "input": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": _prompt(train, test)},
                        ]
                    },
                    "expected_answer": test["Misconception ID"],
                    "parse_mode": "misconception_id",
                    "task": f"math_misconceptions/{setting}",
                    "topic": test["Topic"],
                }
            )
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
