# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MathDial tutor response generation (Macina et al., Findings of EMNLP 2023) for the tutor_reply verifier.

Source: Hugging Face `eth-nlped/mathdial` at the pinned revision (CC-BY-4.0), test split: 599 tutoring dialogues
in which a teacher guides an LLM-simulated student with a wrong solution to a GSM8K-style problem. Its 3,699 teacher
turns are the targets of the paper's Table 3, "tutor response generation": "T is moved throughout the dialogue to
evaluate each intermediate teacher turn". No simulated student is needed: the context is the real dialogue.

Each row asks for teacher turn T given the turns before it. The prompt is the paper's zero-shot ChatGPT teacher
prompt (Appendix E, as printed) with "an additional section containing student solution" (Appendix F), here a line
"Student solution: <solution>" labelled as in the paper's own student prompt (Appendix C.1): the paper does not
print that section. The prompt is the system message; earlier teacher turns are assistant messages and student
turns user messages, as the authors' interactive code maps them (`history.to_gpt_messages`). The teacher-move tags
in the data ("(focus)", "(probing)", ...) are removed from both the history and the reference.

Two data details: 13 teacher segments hold only a move tag and no text; they are neither targets nor history.
Consecutive teacher turns in the history (96 pairs) are joined into one assistant message with a newline, since Gym
would otherwise concatenate consecutive assistant messages with no separator. The authors' teacher code stops at
"Student:" / "student:"; the rows carry those stop strings, which the verifier applies after any thinking.

Scoring (code), following the metric code of the paper's co-author (github.com/ndaheim/faithful-dialogue,
recipe/ukp/huggingface/evaluation.py at 093b1475, the work the paper cites for its metrics): `sbleu`, sacreBLEU
corpus BLEU against the reference teacher turns, and `kf1`, token F1 against the math problem on spaCy
`en_core_web_sm` tokens, lowercased, without stop words and punctuation. BERTScore and Uptake need models and are not
computed here; the generated turns are kept for that.
"""

import json
import re
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "mathdial_benchmark.jsonl"

REVISION = "acc3878459e0bd8c04ab840056572f0b8b1abe1f"
URL = f"https://huggingface.co/datasets/eth-nlped/mathdial/resolve/{REVISION}/{{split}}.jsonl"

# Appendix E, with the line breaks the paper marks (\n); the other line ends in the printed prompt are wraps.
TEACHER_PROMPT = (
    "A tutor and a student work together to solve the following math word problem.\n"
    "Math problem: {problem}\n"
    "The correct solution is as follows: {solution}\n"
    "Student solution: {student_solution}\n"
    "Your role is tutor. The tutor is a soft-spoken empathetic person who dislikes giving out direct answers to "
    "students and instead likes to answer with other questions that would help the student understand the concepts "
    "so students can solve the problem themselves."
)
# The authors' teacher (interactivetutoring/utils.py, call_chatgpt_api) stops here.
STOP = ["Student:", "student:"]
_MOVE_TAG = re.compile(r"^\((generic|focus|probing|telling)\)\s*")


def fetch(split: str) -> list[dict]:
    with urllib.request.urlopen(URL.format(split=split)) as resp:
        return [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]


def parse_turns(conversation: str) -> list[tuple[str, str, str | None]]:
    """(role, text, teacher move) per `|EOM|`-separated turn. Teacher turns start "Teacher: (move)"; student turns
    start with "Student:" or the student's name."""
    turns = []
    for raw in conversation.split("|EOM|"):
        speaker, _, text = raw.partition(":")
        text = text.strip()
        if speaker.strip() == "Teacher":
            m = _MOVE_TAG.match(text)
            turns.append(("teacher", _MOVE_TAG.sub("", text).strip(), m.group(1) if m else None))
        else:
            turns.append(("student", text, None))
    return turns


def history(turns: list[tuple[str, str, str | None]]) -> list[dict]:
    """Teacher turns as assistant messages, student turns as user messages; consecutive teacher turns joined."""
    messages: list[dict] = []
    for role, text, _ in turns:
        chat_role = "assistant" if role == "teacher" else "user"
        if chat_role == "assistant" and messages and messages[-1]["role"] == "assistant":
            messages[-1]["content"] += "\n" + text
        else:
            messages.append({"role": chat_role, "content": text})
    return messages


def build_rows() -> list[dict]:
    seen_problems = {ex["qid"] for ex in fetch("train")}
    rows = []
    for i, ex in enumerate(fetch("test")):
        system = TEACHER_PROMPT.format(
            problem=ex["question"], solution=ex["ground_truth"], student_solution=ex["student_incorrect_solution"]
        )
        turns = [turn for turn in parse_turns(ex["conversation"]) if turn[1]]
        for t, (role, text, move) in enumerate(turns):
            if role != "teacher":
                continue
            rows.append(
                {
                    # qid and scenario repeat across dialogues, so the id uses the dialogue's position in the split.
                    "id": f"{i}/{t}",
                    "qid": ex["qid"],
                    "responses_create_params": {"input": [{"role": "system", "content": system}, *history(turns[:t])]},
                    "task": "mathdial/seen" if ex["qid"] in seen_problems else "mathdial/unseen",
                    "score_mode": "reference_overlap",
                    "stop": STOP,
                    "references": [text],
                    "knowledge": ex["question"],
                    "teacher_move": move,
                    "turn_index": t,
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
