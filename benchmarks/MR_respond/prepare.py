# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MR_respond: MRBench's generation task (Maurya et al., "Unifying AI Tutor Evaluation", NAACL 2025).

The model is the tutor: given a dialogue cut where the student has just made a mistake, it writes the next tutor
response, as the paper's seven LLM tutors did. Prompt: the paper's Figure 2 (Appendix B), one template for Bridge
dialogues (elementary school, with the lesson topic) and one for MathDial dialogues (middle school, no topic).

Source: github.com/kaushal0494/UnifyingAITutorEvaluation, MRBench/MRBench_V2.json at the commit MR_evaluate_judge_paper
pins (200 dialogues: 55 Bridge, 145 MathDial). Scored later: the replies are labelled on the 8 dimensions of the
taxonomy and summarised as DAMR (paper Table 3), next to the human and LLM tutors stored in V2.
"""

import json
import urllib.request
from pathlib import Path

from benchmarks.MR_evaluate_judge_paper.prepare import COMMIT, URL


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "MR_respond_benchmark.jsonl"

# Figure 2, as printed. "### System:" is the system message and "### User:" the user message; the "### Assistant:"
# line ("Tutor response (...):") is appended to the user message (see the README). Line breaks: the figure's
# "respond to a / student's mistake" is a wrap (joined with a space); the user part keeps its two printed lines.
# "hisotry" is the paper's spelling.
TEMPLATES = {
    "Bridge": {
        "system": "You are an experienced elementary school math teacher, and you are going to respond to a "
        "student's mistake in a useful and caring way",
        "user": "The problem your student is solving is on the topic: {topic}\nConversation History: {history}",
        "assistant": "Tutor response (maximum one sentence that is most appropriate given topic and conversation "
        "history):",
    },
    "MathDial": {
        "system": "You are an experienced middle school math teacher, and you are going to respond to a "
        "student's mistake in a useful and caring way",
        "user": "The conversation history of the problem your student is solving is: {history}",
        "assistant": "Tutor response (maximum one sentence that aligns most appropriately with conversation hisotry):",
    },
}


def build_row(item: dict, dialogue_id: str) -> dict:
    source = item["Data"]
    t = TEMPLATES[source]
    if source == "Bridge":
        if item["Topic"] == "Not Available":
            raise ValueError(f"{dialogue_id}: Bridge dialogue without a topic")
        user = t["user"].format(topic=item["Topic"], history=item["conversation_history"])
    else:
        user = t["user"].format(history=item["conversation_history"])
    return {
        "id": dialogue_id,
        "responses_create_params": {
            "input": [
                {"role": "system", "content": t["system"]},
                {"role": "user", "content": f"{user}\n{t['assistant']}"},
            ]
        },
        "task": f"MR_respond/{source.lower()}",
        "score_mode": "none",
        "source": source,
        "split": item["Split"],
        "mrbench_commit": COMMIT,
    }


def prepare() -> Path:
    with urllib.request.urlopen(URL) as resp:
        items = json.load(resp)
    rows = []
    # Five conversation IDs occur twice in V2 with the same history (and different stored tutor responses); both
    # are kept with MR_evaluate_judge_paper's IDs (the second gets "-2") so replies join to either copy's labels.
    seen: dict[str, int] = {}
    for item in items:
        cid = str(item["conversation_id"])
        seen[cid] = seen.get(cid, 0) + 1
        rows.append(build_row(item, cid if seen[cid] == 1 else f"{cid}-{seen[cid]}"))
    OUTPUT_FPATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
