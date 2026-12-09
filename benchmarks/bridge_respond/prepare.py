# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Bridge response generation (Wang et al., NAACL 2024) for the tutor_reply verifier.

Source: github.com/rosewang2008/bridge at the same pinned commit as bridge_classify (MIT). The model writes the
tutor's next message after a student mistake with the authors' prompt `prompts/task3_generate_response/gpt4_rFalse.txt`,
used verbatim, under the paper's decision conditions (Table 1):

| condition | decisions in the prompt | rows |
| --- | --- | --- |
| `none` | none | 210 (test split) |
| `expert` | the expert's error, strategy and intention | 210 |
| `random` | the random decisions the authors drew, from their saved `outputs/responses/random_gpt4.json` | 100 |

The paper's fourth condition, `self` (the model's own decisions from bridge_classify), needs that benchmark's
answers first and is not included.

Decisions are written into the prompt as the authors' saved prompts show (`model_prompt` in their outputs): the
error description from `scripts/constants.py` followed by a space, then "In your response, <strategy> to
<intention>." with the listed names lowercased; an annotator's free-text label is pasted in as written. The
conversation is one message per line as "<user>: <text>".

The paper scores the replies by human pairwise comparison with the original tutor's reply (`c_r`), so this
benchmark keeps the reply for a judge run later; each row carries `original_reply` and `expert_reply`.
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "bridge_respond_benchmark.jsonl"

COMMIT = "a5b1d426ce517e0aeb4b7b2a64e842501c98e38f"
RAW = f"https://raw.githubusercontent.com/rosewang2008/bridge/{COMMIT}"

# scripts/constants.py: MISCONCEPTIONS, REVISION_STRATEGIES and INTENTIONS (value -> name).
ERROR_NAMES = {
    "guess": "Student does not seem to understand or guessed the answer.",
    "misinterpret": "Student misinterpreted the question.",
    "careless": "Student made a careless mistake.",
    "right-idea": "Student has the right idea, but is not quite there.",
    "imprecise": "Student's answer is not precise enough or the tutor is being too picky about the form of the "
    "student's answer.",
    "diagnose": "You are not sure why the student made a mistake but you are going to try to diagnose the student.",
}
STRATEGY_NAMES = {
    "explain_concept": "Explain a concept",
    "ask_question": "Ask a question",
    "provide_hint": "Provide a hint",
    "provide_strategy": "Provide a strategy",
    "provide_example": "Provide a worked example",
    "provide_correction": "Provide a minor correction",
    "provide_similar_problem": "Provide a similar problem",
    "simplify_question": "Simplify the question",
    "affirm_correct_answer": "Affirm the correct answer",
    "encourage_student": "Encourage the student",
}
INTENTION_NAMES = {
    "motivate_student": "Motivate the student",
    "elaborate_answer": "Get the student to elaborate their answer",
    "correct_mistake": "Correct the student's mistake",
    "hint_mistake": "Hint at the student's mistake",
    "clarify_misunderstanding": "Clarify the student's misunderstanding",
    "understand_topic": "Help the student understand the lesson topic or solution strategy",
    "diagnose_mistake": "Diagnose the student's mistake",
    "support_thinking": "Support the student in their thinking or problem-solving",
    "explain_mistake": "Explain the student's mistake (eg. what is wrong in their answer or why is it incorrect)",
    "signal_goal": "Signal to the student that they have solved or not solved the problem",
}


def fetch(path: str) -> str:
    with urllib.request.urlopen(f"{RAW}/{path}") as resp:
        return resp.read().decode("utf-8")


def conversation(messages: list[dict]) -> str:
    return "\n".join(f"{m['user']}: {m['text']}" for m in messages)


def expert_turns(revision: list[dict]) -> list[dict]:
    """The expert's rewrite: the leading tutor messages of `c_revision`. In test.json this equals `c_r_` on all 210
    rows; in the authors' saved outputs (the source of the `random` rows) `c_r_` holds the model's reply instead."""
    turns = []
    for message in revision:
        if message["user"] != "tutor":
            break
        turns.append(message)
    return turns


def decisions(e: str, z_what: str, z_why: str) -> tuple[str, str]:
    """The `{e}` and `{z}` parts of the prompt."""
    error = ERROR_NAMES.get(e, e) + " "
    strategy = STRATEGY_NAMES[z_what].lower() if z_what in STRATEGY_NAMES else z_what
    intention = INTENTION_NAMES[z_why].lower() if z_why in INTENTION_NAMES else z_why
    return error, f"In your response, {strategy} to {intention}."


def row(condition: str, index: int, template: str, ex: dict, e_text: str = "", z_text: str = "") -> dict:
    prompt = template.format(lesson_topic=ex["lesson_topic"], e=e_text, z=z_text, c_h=conversation(ex["c_h"]))
    return {
        "id": f"{condition}/{index}",
        "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
        "task": f"bridge_respond/{condition}",
        "score_mode": "none",
        "c_id": ex["c_id"],
        # The decisions written into the prompt (none for the `none` condition).
        "decisions": {} if condition == "none" else {k: ex[k] for k in ("e", "z_what", "z_why")},
        "original_reply": conversation(ex["c_r"]),
        "expert_reply": conversation(expert_turns(ex["c_revision"])),
    }


def build_rows() -> list[dict]:
    template = fetch("prompts/task3_generate_response/gpt4_rFalse.txt")
    test = json.loads(fetch("dataset/test.json"))
    rows = [row("none", i, template, ex) for i, ex in enumerate(test)]
    for i, ex in enumerate(test):
        e, z = decisions(ex["e"], ex["z_what"], ex["z_why"])
        rows.append(row("expert", i, template, ex, e, z))
    for i, ex in enumerate(json.loads(fetch("outputs/responses/random_gpt4.json"))):
        e, z = decisions(ex["e"], ex["z_what"], ex["z_why"])
        rows.append(row("random", i, template, ex, e, z))
    return rows


def prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for r in build_rows():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
