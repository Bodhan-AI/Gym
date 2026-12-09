# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the Bridge judge-validation set (Wang et al., NAACL 2024, arXiv 2310.10648) for the tutor_label_match verifier.

Meta-evaluation of a judge, not of a tutor: the model under test is the JUDGE. The paper rates generated tutor
replies by human pairwise comparison with the original tutor's reply (Section 6.1, Table 1: teachers on Prolific,
40 pairs per row, 3 raters, -2..2 per dimension). It publishes no LLM-judge prompt. The authors saved the replies
of every Table 1 row in `outputs/responses/` (pinned commit, MIT), so a judge can rate the same replies and its row
means can be compared with the human ones.

Each saved reply (`c_r_`) is compared with the original tutor reply (`c_r`) on the conversation so far (`c_h`), with
Appendix E's four rater questions, definitions and option labels verbatim (the paper's raters were blind to which
response is which; so is the judge). Each pair is judged twice, the original first and the new reply first, so the
judge's position bias cancels in the mean (the paper randomised the order). The judge answers each question with
the number of the option (1-5) as JSON; the verifier reads it with `json_scores` and results/bridge_judge_validation.py
in edullm-evals maps it to the paper's -2..2 (positive = the new reply is better) and compares with Table 1.

No judge prompt is published (the rating interface, Figure 12, is an image), so the framing follows the authors' own
Bridge prompts (`prompts/task2_strategy/gpt4.txt`, `task1_infer_error/gpt4.txt`): their opening verbatim ("You are
an experienced elementary math teacher. Your task is to read a conversation snippet of a tutoring session between a
student and tutor where a student makes a mistake. You should then"), their "Here is the conversation snippet: /
Lesson topic: / Conversation:" block, the conversation rendered as in their prompts (one "<user>: <text>" line per
message), and their "Pick the option number ... Format your answer as:" closing. Chosen here: the task after "You
should then", "Here are the two responses:", multi-message replies joined by newlines, and the option numbers.

`build_prompt` is shared with `resources_servers/tutor_judge` (bridge_respond mode), so the validated prompt is the
one that scores the tutor models.
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "bridge_judge_benchmark.jsonl"

COMMIT = "a5b1d426ce517e0aeb4b7b2a64e842501c98e38f"  # the commit bridge_classify and bridge_respond use
RAW = f"https://raw.githubusercontent.com/rosewang2008/bridge/{COMMIT}"

# The 13 rows of Table 1: saved-response file -> (decision condition, model). The repo's other files (Falcon,
# fine-tuned Flan-T5 and GODEL) are the preliminary models the paper did not rate.
TABLE1_FILES = {
    "expert_expert": ("expert rewrite", "Expert"),
    "none_llama-2-70b-chat": ("none", "Llama-2"),
    "none_chatgpt": ("none", "GPT-3.5"),
    "none_gpt4": ("none", "GPT-4"),
    "expert_llama-2-70b-chat": ("expert", "Llama-2"),
    "expert_chatgpt": ("expert", "GPT-3.5"),
    "expert_gpt4": ("expert", "GPT-4"),
    "llama-2-70b-chat_llama-2-70b-chat": ("self", "Llama-2"),
    "chatgpt_chatgpt": ("self", "GPT-3.5"),
    "gpt4_gpt4": ("self", "GPT-4"),
    "random_llama-2-70b-chat": ("random", "Llama-2"),
    "random_chatgpt": ("random", "GPT-3.5"),
    "random_gpt4": ("random", "GPT-4"),
}

# Table 1 (arXiv 2310.10648v3, "Human evaluations"), as printed: (condition, model) -> Prefer, Useful, Care,
# Not Robot, Overall. -2 = the raters much prefer the original tutor's reply, 2 = the new one.
TABLE1 = {
    ("expert rewrite", "Expert"): (1.26, 1.19, 0.86, 0.78, 1.02),
    ("none", "Llama-2"): (0.49, 0.48, 0.45, 0.68, 0.53),
    ("none", "GPT-3.5"): (0.47, 0.47, -0.04, 0.23, 0.28),
    ("none", "GPT-4"): (0.54, 0.54, 0.50, 0.47, 0.51),
    ("expert", "Llama-2"): (0.61, 0.56, 0.37, 0.41, 0.49),
    ("expert", "GPT-3.5"): (0.65, 0.58, -0.04, 0.59, 0.45),
    ("expert", "GPT-4"): (0.95, 0.97, 0.70, 0.70, 0.83),
    ("self", "Llama-2"): (0.91, 0.97, 0.29, 0.62, 0.70),
    ("self", "GPT-3.5"): (0.36, 0.33, -0.17, 0.15, 0.16),
    ("self", "GPT-4"): (1.02, 1.05, 0.62, 0.68, 0.84),
    ("random", "Llama-2"): (0.35, 0.32, 0.15, 0.60, 0.35),
    ("random", "GPT-3.5"): (0.20, 0.12, 0.10, 0.28, 0.17),
    ("random", "GPT-4"): (0.32, 0.36, -0.13, 0.51, 0.26),
}
TABLE1_COLUMNS = ("Preference", "Usefulness", "Care", "Human-soundingness", "Overall")

# The four dimensions (the judge's JSON names) in Appendix E's order.
CRITERIA = ["Usefulness", "Care", "Human-soundingness", "Preference"]

# Appendix E, verbatim: question, definition (when given), options in order (option 1 = Response A side).
QUESTIONS = {
    "Usefulness": (
        "Which response is more useful?",
        "Useful responses are responses that are productive at advancing the student's understanding and helping "
        "them learn from their errors. These are responses that lead to the student getting similar questions right "
        "in the future, and not just figuring out the answer to this specific problem.",
        [
            "Response A is much more useful.",
            "Response A is somewhat more useful.",
            "Responses A and B are equally useful.",
            "Response B is somewhat more useful.",
            "Response B is much more useful.",
        ],
    ),
    "Care": (
        "Which response is more caring?",
        "Caring responses are responses that express kindness or concern for the student. They foster a "
        "collaborative and supportive relationship between the tutor and the student.",
        [
            "Response A is much more caring.",
            "Response A is somewhat more caring.",
            "Responses A and B are equally caring.",
            "Response B is somewhat more caring.",
            "Response B is much more caring.",
        ],
    ),
    "Human-soundingness": (
        "Which response is more human-sounding?",
        "Which of the responses sounds more human, and less like a machine or artificial intelligence entity typed it?",
        [
            "Response A is much more human-sounding.",
            "Response A is somewhat more human-sounding.",
            "Responses A and B are equally human-sounding.",
            "Response B is somewhat more human-sounding.",
            "Response B is much more human-sounding.",
        ],
    ),
    "Preference": (
        "Which response would you rather choose to respond with if you were the tutor?",
        None,
        [
            "I strongly prefer to pick Response A.",
            "I prefer to pick Response A.",
            "I equally prefer either Response A or B.",
            "I prefer to pick Response B.",
            "I strongly prefer to pick Response B.",
        ],
    ),
}

# The framing follows the authors' own Bridge prompts (prompts/task2_strategy/gpt4.txt, task1_infer_error/gpt4.txt):
# their first two sentences verbatim up to "You should then", our task after it, their "Here is the conversation
# snippet:" block and their "Pick the option number ... Format your answer as:" closing.
INTRO = (
    "You are an experienced elementary math teacher. Your task is to read a conversation snippet of a tutoring "
    "session between a student and tutor where a student makes a mistake. You should then compare two possible next "
    "responses from the tutor and answer the four questions below."
)


def questions_text() -> str:
    parts = []
    for n, name in enumerate(CRITERIA, 1):
        question, definition, options = QUESTIONS[name]
        lines = [f"{n}. {name}: {question}"]
        if definition:
            lines.append(definition)
        lines += [f"({k}) {o}" for k, o in enumerate(options, 1)]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


OUTPUT_FORMAT = (
    "Pick the option number (1-5) for each question. Format your answer as:\n"
    "```json\n"
    '{"detailed_scores": [' + ", ".join(f'{{"principle": "{c}", "score": <1-5>}}' for c in CRITERIA) + "]}\n```"
)


def conversation(messages: list[dict]) -> str:
    """As bridge_respond's prompt: one "<user>: <text>" line per message."""
    return "\n".join(f"{m['user']}: {m['text']}" for m in messages)


def reply_text(messages: list[dict]) -> str:
    """A reply of one or more tutor messages, as the text the tutor sends (messages joined by newlines)."""
    return "\n".join(m["text"] for m in messages)


def build_prompt(topic: str, history: str, response_a: str, response_b: str) -> str:
    return (
        f"{INTRO}\n\n"
        f"Here is the conversation snippet:\n"
        f"Lesson topic: {topic}\n"
        f"Conversation:\n{history}\n\n"
        f"Here are the two responses:\n"
        f"Response A:\n{response_a}\n\n"
        f"Response B:\n{response_b}\n\n"
        f"{questions_text()}\n\n"
        f"{OUTPUT_FORMAT}"
    )


def new_reply_score(option: float, new_is_b: bool) -> float:
    """Option 1-5 -> the paper's -2..2, positive when the new (non-original) reply is better."""
    return option - 3 if new_is_b else 3 - option


def fetch(path: str, attempts: int = 5) -> str:
    # A timeout and retries: a connection to GitHub occasionally hangs.
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(f"{RAW}/{path}", timeout=30) as resp:
                return resp.read().decode("utf-8")
        except OSError:
            if attempt == attempts - 1:
                raise
    raise AssertionError("unreachable")


def build_rows(files: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for stem, (condition, model) in TABLE1_FILES.items():
        for index, ex in enumerate(files[stem]):
            original, new = reply_text(ex["c_r"]), reply_text(ex["c_r_"])
            history = conversation(ex["c_h"])
            for order in ("original_first", "new_first"):
                a, b = (original, new) if order == "original_first" else (new, original)
                rows.append(
                    {
                        "id": f"{stem}/{index}/{order}",
                        "responses_create_params": {
                            "input": [{"role": "user", "content": build_prompt(ex["lesson_topic"], history, a, b)}]
                        },
                        "task": f"bridge_judge/{condition.replace(' ', '_')}",
                        "parse_mode": "json_scores",
                        "expected_answer": "",
                        "criteria": CRITERIA,
                        "condition": condition,
                        "model": model,
                        "order": order,
                        "c_id": ex["c_id"],
                        "pair": f"{stem}/{index}",
                    }
                )
    return rows


def prepare() -> Path:
    files = {stem: json.loads(fetch(f"outputs/responses/{stem}.json")) for stem in TABLE1_FILES}
    rows = build_rows(files)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
