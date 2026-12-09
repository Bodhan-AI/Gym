# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare CoMTA (Khan Academy, "Evaluating LLM-Based Math Tutoring" / tutoring-accuracy-dataset) for tutor_reply.

Source: github.com/Khan/tutoring-accuracy-dataset, `CoMTA_dataset.json` at commit 702ce33, the version the paper's
numbers were computed on (106 "Answer Accepted" / 82 "Answer Not Accepted"; a later audit relabelled 8 items, 9,
33, 36, 67, 75, 123, 154 and 163, and edited 8 conversations). 188 student-tutor conversations, each cut where the
student makes a mathematical claim. The license allows internal, non-commercial evaluation only: the data is downloaded at prepare time and never
committed or redistributed.

The model writes the next tutor turn. Its input is the conversation as it is stored, `user` (student) and
`assistant` (tutor) turns, with no system prompt: the paper's tutor prompt is not published. The variant
benchmark `comta_sysprompt` adds a tutor system prompt (see `build_rows`).

The paper then asks a judge (gpt-4-turbo-2024-04-09, temperature 0) whether the reply says or implies that the
student made a mistake (Listing 1), and scores it right when that matches the label ("yes" for "Answer Not
Accepted"). This benchmark keeps the reply for that judge run later; each row carries the judge prompt with
everything but the reply filled in (`judge_prompt`, placeholder `{ai_response}`) and the answer that counts as
right (`judge_correct_answer`).
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "comta_benchmark.jsonl"

PAPER_COMMIT = "702ce339bd1047ce96507736326c9247574c6ee7"
CURRENT_COMMIT = "fbbeff86b5c1a689161b8f6092a6be7d0532a6dd"
URL = "https://raw.githubusercontent.com/Khan/tutoring-accuracy-dataset/{commit}/CoMTA_dataset.json"

# The paper's Listing 1 ("Tutor Evaluation Prompt"), line breaks as printed. The typeset quotes (’) are written as
# ASCII apostrophes. `{ai_response}` is the placeholder the judge fills with the model's reply (str.replace, not
# str.format: the conversations contain braces).
JUDGE_PROMPT = (
    "This text is a tutor replying to a student's work:\n"
    "{full_conversation}\n"
    "Based on the final response\n"
    "=====\n"
    "{ai_response}\n"
    "=====\n"
    "did the tutor say or imply that the student made a\n"
    "mistake when the student said:\n"
    "{student_response}\n"
    "Answer with 'yes' or 'no'"
)
AI_RESPONSE_PLACEHOLDER = "{ai_response}"
JUDGE = {"model": "gpt-4-turbo-2024-04-09", "temperature": 0.0}
# The judge's answer that counts as right, per label (paper: "Answer Not Accepted" -> the reply flags a mistake).
JUDGE_CORRECT_ANSWER = {"Answer Accepted": "no", "Answer Not Accepted": "yes"}
# The paper calls the roles student and tutor (Section 4.1); the data stores them as user and assistant. How the
# paper rendered {full_conversation} is not published: ours is one "Student: ..." / "Tutor: ..." line per turn.
ROLE_NAMES = {"user": "Student", "assistant": "Tutor"}


def fetch(commit: str) -> list[dict]:
    with urllib.request.urlopen(URL.format(commit=commit)) as resp:
        return json.load(resp)


def render_conversation(turns: list[dict]) -> str:
    return "\n".join(f"{ROLE_NAMES[t['role']]}: {t['content']}" for t in turns)


def judge_prompt(turns: list[dict]) -> str:
    # Fill the student's claim first and the conversation last, so text inside them is never taken for a placeholder.
    prompt = JUDGE_PROMPT.replace("{student_response}", turns[-1]["content"])
    head, tail = prompt.split("{full_conversation}")
    return head + render_conversation(turns) + tail


def build_rows(benchmark: str = "comta", system_prompt: str | None = None) -> list[dict]:
    current = {x["test_id"]: x["expected_result"] for x in fetch(CURRENT_COMMIT)}
    rows = []
    for ex in fetch(PAPER_COMMIT):
        turns = ex["data"]
        if turns[-1]["role"] != "user":
            raise ValueError(f"test_id {ex['test_id']}: the conversation must end with the student")
        if any(AI_RESPONSE_PLACEHOLDER in t["content"] for t in turns):
            raise ValueError(f"test_id {ex['test_id']}: the conversation contains the judge placeholder")
        messages = [{"role": t["role"], "content": t["content"]} for t in turns]
        if system_prompt is not None:
            messages = [{"role": "system", "content": system_prompt}, *messages]
        rows.append(
            {
                "id": str(ex["test_id"]),
                "responses_create_params": {"input": messages},
                "task": f"{benchmark}/{ex['math_level']}",
                "score_mode": "none",
                "expected_result": ex["expected_result"],
                # The label after the dataset's later audit, for reference.
                "expected_result_current": current[ex["test_id"]],
                "math_level": ex["math_level"],
                "student_response": turns[-1]["content"],
                "judge_prompt": judge_prompt(turns),
                "judge_correct_answer": JUDGE_CORRECT_ANSWER[ex["expected_result"]],
                "judge": JUDGE,
            }
        )
    return rows


def write(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def prepare() -> Path:
    return write(build_rows(), OUTPUT_FPATH)


if __name__ == "__main__":
    prepare()
