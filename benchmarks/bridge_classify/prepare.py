# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Bridge decision classification (Wang et al., NAACL 2024) for the tutor_label_match verifier.

Source: github.com/rosewang2008/bridge at the pinned commit (MIT): `dataset/test.json`, 210 rows, each a 4-message
conversation snippet ending in a student mistake, labelled by an expert with the student's error type (`e`), the
remediation strategy (`z_what`) and the intention (`z_why`).

The model predicts the expert's decisions with the authors' zero-shot prompts, `prompts/task1_infer_error/gpt4.txt`
(error) and `prompts/task2_strategy/gpt4.txt` (strategy and intention in one answer), used verbatim. This is Task A
and Task B of the paper's first arXiv version (2310.10648v1, "Step-by-Step Remediation of Students' Mathematical
Mistakes"); the final version dropped the classification results. The conversation is written one message per line
as "<user>: <text>", as in the authors' saved prompts.

Score: exact match with the expert's label over all 210 rows, as v1 reports it. About 5-10% of gold labels are
the annotator's free text instead of a listed option; those rows count as wrong for every prediction (gold
`free_text`), which is how v1's numbers come out.
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "bridge_classify_benchmark.jsonl"

COMMIT = "a5b1d426ce517e0aeb4b7b2a64e842501c98e38f"
RAW = f"https://raw.githubusercontent.com/rosewang2008/bridge/{COMMIT}"

# Option numbers as the prompts list them. In the error prompt 5 is "other" and 6 is "diagnose".
ERRORS = ["guess", "misinterpret", "careless", "right-idea", "imprecise", "other", "diagnose"]
STRATEGIES = [
    "explain_concept",
    "ask_question",
    "provide_hint",
    "provide_strategy",
    "provide_example",
    "provide_correction",
    "provide_similar_problem",
    "simplify_question",
    "affirm_correct_answer",
    "encourage_student",
    "other",
]
INTENTIONS = [
    "motivate_student",
    "elaborate_answer",
    "correct_mistake",
    "hint_mistake",
    "clarify_misunderstanding",
    "understand_topic",
    "diagnose_mistake",
    "support_thinking",
    "explain_mistake",
    "signal_goal",
    "other",
]
FREE_TEXT = "free_text"


def fetch(path: str) -> str:
    with urllib.request.urlopen(f"{RAW}/{path}") as resp:
        return resp.read().decode("utf-8")


def conversation(messages: list[dict]) -> str:
    return "\n".join(f"{m['user']}: {m['text']}" for m in messages)


def gold(label: str, options: list[str]) -> str:
    return label if label in options and label != "other" else FREE_TEXT


def build_rows() -> list[dict]:
    error_prompt = fetch("prompts/task1_infer_error/gpt4.txt")
    strategy_prompt = fetch("prompts/task2_strategy/gpt4.txt")
    rows = []
    for i, ex in enumerate(json.loads(fetch("dataset/test.json"))):
        values = {"lesson_topic": ex["lesson_topic"], "c_h": conversation(ex["c_h"])}
        meta = {"c_id": ex["c_id"], "gold_labels": {"e": ex["e"], "z_what": ex["z_what"], "z_why": ex["z_why"]}}
        for task, prompt, fields in (
            ("error", error_prompt, [("answer", "error", ERRORS, ex["e"])]),
            (
                "strategy_intention",
                strategy_prompt,
                [
                    ("strategy", "strategy", STRATEGIES, ex["z_what"]),
                    ("intention", "intention", INTENTIONS, ex["z_why"]),
                ],
            ),
        ):
            rows.append(
                {
                    "id": f"{task}/{i}",
                    "responses_create_params": {"input": [{"role": "user", "content": prompt.format(**values)}]},
                    "expected_answer": "",
                    "parse_mode": "json_options",
                    "task": "bridge_classify",
                    "option_fields": [
                        {"key": key, "group": group, "options": options, "gold": gold(label, options)}
                        for key, group, options, label in fields
                    ],
                    **meta,
                }
            )
    return rows


def prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in build_rows():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
