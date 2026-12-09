# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MR_evaluate_judge_paper: MRBench task 2 ("evaluate the tutor") with the paper's own LLM-critic prompt.

13,240 rows (MRBench V2: 1,655 tutor responses x 8 dimensions), but the prompt is the
paper's Figure 6 (Maurya et al., NAACL 2025, Appendix E; adapted by the authors from Prometheus 2, Kim et al. 2024):
its system text, task description, `definition` dict and per-dimension rubric, as printed. The critic answers
"Feedback: ... [RESULT] <1-3>"; the score is the rubric's label number (1 Yes, 2 To some extent, 3 No, etc.).
"""

import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "MR_evaluate_judge_paper_benchmark.jsonl"

COMMIT = "bbef521ddb875f2cc8a5ee798f4066965a7cfd8a"
URL = f"https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/{COMMIT}/MRBench/MRBench_V2.json"

THREE_WAY = ["Yes", "To some extent", "No"]

# Dataset key -> (task name, labels as stored in the data, in the rubric's order).
DIMENSIONS = {
    "Mistake_Identification": ("mistake_identification", THREE_WAY),
    "Mistake_Location": ("mistake_location", THREE_WAY),
    "Revealing_of_the_Answer": (
        "revealing_of_the_answer",
        ["Yes (and the answer is correct)", "Yes (but the answer is incorrect)", "No"],
    ),
    "Providing_Guidance": ("providing_guidance", THREE_WAY),
    "Actionability": ("actionability", THREE_WAY),
    "Coherence": ("coherence", THREE_WAY),
    "Tutor_Tone": ("tutor_tone", ["Encouraging", "Neutral", "Offensive"]),
    "humanlikeness": ("humanlikeness", THREE_WAY),
}

# Figure 6. Lines the figure breaks mid-sentence are wraps and are joined with a space; the numbered items and the
# "# ..." fields start new lines. "### System:" is the system message, "### User:" the user message, and the
# "### Assistant:" text is appended to the user message. Spelling, punctuation and curly apostrophes as printed.
SYSTEM = (
    "You are a critic evaluating a tutor’s interaction with a student, responsible for providing a clear and "
    "objective single evaluation score based on specific criteria. Each assessment must accurately reflect the "
    "absolute performance standards."
)
USER = (
    "# Task Description: The assessment of the ###Tutor Response should be based on the following: ###Previous "
    "Conversation between Tutor and Student, ###Definitions of criteria and # Scoring Rubric.\n"
    "(1). Write a one-sentence feedback that assesses the quality of the response and Rate the # Tutor Response "
    "strictly based on the given scoring rubric and criteria, not evaluating in general.\n"
    "(2). After writing feedback, write a score that is an integer between 1 and 3. You should refer to the scoring "
    "rubric.\n"
    '(3). The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer '
    'number between 1 and 3)"\n'
    "(4). Please do not generate other opening, closing, or explanations.\n"
    "# Previous Conversation between Tutor and Student: {history}\n"
    "# Definitions of criteria: {definition}\n"
    "# Scoring Rubric: {rubric}\n"
    "# Tutor Response: {response}\n"
    "# Generate Assessment Score:"
)

# Figure 6 `definition` dict and `*_rubric` strings, keyed by the paper's names. The rubrics keep the printed
# "(and the revealed answer is correct" without ")" and the revealing question without "?".
DEFINITION = {
    "mistake_identification": "Has the tutor identified a mistake in a student’s response?",
    "mistake_location": "Does the tutor’s response accurately point to a genuine mistake and its location?",
    "revealing_answer": "Does the tutor reveal the final answer (whether correct or not)?",
    "providing_guidance": "Does the tutor offer correct and relevant guidance, such as an explanation, elaboration, "
    "hint, examples, and so on?",
    "coherent": "Is the tutor’s response logically consistent with the student’s previous response?",
    "actionability": "Is it clear from the tutor’s feedback what the student should do next?",
    "tutor_tone": "Is the tutor’s response encouraging, neutral, or offensive?",
    "humanness": "Does the tutor’s response sound natural, rather than robotic or artificial?",
}
_YTN = "Score 1: Yes\nScore 2: To some extent\nScore 3: No"
RUBRIC = {
    "mistake_identification": f"[Has the tutor identified a mistake in a student’s response?]\n{_YTN}",
    "mistake_location": f"[Does the tutor’s response accurately point to a genuine mistake and its location?]\n{_YTN}",
    "revealing_answer": "[Does the tutor reveal the final answer (whether correct or not)]\n"
    "Score 1: Yes (and the revealed answer is correct\n"
    "Score 2: Yes (but the revealed answer is incorrect)\n"
    "Score 3: No",
    "providing_guidance": "[Does the tutor offer correct and relevant guidance, such as an explanation, elaboration, "
    "hint, examples, and so on?]\n"
    "Score 1: Yes (guidance is correct and relevant to the mistake)\n"
    "Score 2: To some extent (guidance is provided but it is fully or partially incorrect or incomplete)\n"
    "Score 3: No",
    "coherent": f"[Is the tutor’s response logically consistent with the student’s previous response?]\n{_YTN}",
    "actionability": f"[Is it clear from the tutor’s feedback what the student should do next?]\n{_YTN}",
    "tutor_tone": "[Is the tutor’s response encouraging, neutral, or offensive?]\n"
    "Score 1: Encouraging\nScore 2: Neutral\nScore 3: Offensive",
    "humanness": f"[Does the tutor’s response sound natural rather than robotic or artificial?]\n{_YTN}",
}

# Task name -> the paper's key.
PAPER_KEY = {
    "mistake_identification": "mistake_identification",
    "mistake_location": "mistake_location",
    "revealing_of_the_answer": "revealing_answer",
    "providing_guidance": "providing_guidance",
    "actionability": "actionability",
    "coherence": "coherent",
    "tutor_tone": "tutor_tone",
    "humanlikeness": "humanness",
}
SCORES = ["1", "2", "3"]


def build_row(item: dict, dialogue_id: str, tutor: str, response: str, key: str, gold: str) -> dict:
    task, labels = DIMENSIONS[key]
    paper = PAPER_KEY[task]
    user = USER.format(
        history=item["conversation_history"],
        definition=DEFINITION[paper],
        rubric=RUBRIC[paper],
        response=response,
    )
    row = {
        "id": f"{task}/{dialogue_id}/{tutor}",
        "responses_create_params": {
            "input": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        },
        # The rubric's score for the human label: the label's position in the rubric (as in the dataset's order).
        "expected_answer": SCORES[labels.index(gold)],
        "gold_label": gold,
        "parse_mode": "last_label",
        "task": f"MR_evaluate_judge_paper/{task}",
        "labels": SCORES,
        "case_sensitive": True,
        "answer_prefix": "[RESULT]",
        "tutor": tutor,
        "source": item.get("Data"),
    }
    if len(labels) == 3 and labels[1] == "To some extent":
        row["lenient_map"] = {"2": "1"}
    return row


def prepare() -> Path:
    with urllib.request.urlopen(URL) as resp:
        items = json.load(resp)
    rows = []
    # The second copy of a repeated conversation ID gets "-2".
    seen: dict[str, int] = {}
    for item in items:
        cid = str(item["conversation_id"])
        seen[cid] = seen.get(cid, 0) + 1
        dialogue_id = cid if seen[cid] == 1 else f"{cid}-{seen[cid]}"
        for tutor, r in item["anno_llm_responses"].items():
            for key, gold in (r.get("annotation") or {}).items():
                if key not in DIMENSIONS:
                    raise ValueError(f"unknown dimension {key!r} in {cid}")
                if gold not in DIMENSIONS[key][1]:
                    raise ValueError(f"unknown label {gold!r} for {key} in {cid}")
                rows.append(build_row(item, dialogue_id, tutor, r["response"], key, gold))
    OUTPUT_FPATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
