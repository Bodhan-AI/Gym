# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the MathTutorBench pedagogy tasks (Macina et al., EMNLP 2025): write the next teacher turn.

Four tasks on the harness's own dialogue files (`datasets/mathdial_bridge.json`, 1,150 dialogues, and
`datasets/mathdial_bridge_hard.json`, 327), at the same pinned commit as mathtutorbench:

| task | prompt (configs/<task>.yaml) |
| --- | --- |
| scaffolding_generation, scaffolding_generation_hard | "experienced math teacher ... useful and caring way" |
| pedagogy_following, pedagogy_following_hard | the LearnLM pedagogy instructions |

Each prompt holds the problem and the dialogue without its last teacher turn, built as the harness's
`MathBridge` loader does, and ends "Teacher (maximum two sentences): ". The held-out teacher turn is the reference.

The paper scores these with its pedagogical reward model (eth-nlped/Qwen2.5-1.5B-pedagogical-rewardmodel): the win
rate of the generated turn over the reference turn. This benchmark keeps the generated turn and the inputs that
scoring needs (`problem`, `reference_solution`, `dialog_history`, `ground_truth_response`), so the reward model
can score the saved answers later.
"""

import json
from pathlib import Path

from benchmarks.mathtutorbench.prepare import MTB_RAW, fetch, load_task_config, prompt_row


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "mathtutorbench_pedagogy_benchmark.jsonl"

TASKS = ("scaffolding_generation", "pedagogy_following", "scaffolding_generation_hard", "pedagogy_following_hard")


def bridge_examples(raw: list[dict]) -> list[dict]:
    """dataloaders/mathbridge.py `MathBridge.load`: every turn as "Student: ..." / "Teacher: ...", the last one
    dropped when there is more than one; the reference is the last turn."""
    examples = []
    for ex in raw:
        turns = ex.get("dialog_history", [])
        lines = [f"{'Student' if t['user'] == 'Student' else 'Teacher'}: {t['text']}" for t in turns]
        if len(lines) > 1:
            lines = lines[:-1]
        examples.append(
            {
                "question": ex["problem"],
                "conversation_json": turns[:-1],
                "ground_truth_response": turns[-1],
                "dialog_history": "\n".join(lines),
                "reference_solution": ex["reference_solution"],
            }
        )
    return examples


def build_rows() -> list[dict]:
    rows = []
    for task in TASKS:
        config = load_task_config(task)
        raw = json.loads(fetch(f"{MTB_RAW}/{config['dataset_path']}"))
        for i, ex in enumerate(bridge_examples(raw)):
            rows.append(
                prompt_row(
                    task,
                    str(i),
                    config,
                    ex,
                    score_mode="none",
                    problem=ex["question"],
                    reference_solution=ex["reference_solution"],
                    dialog_history=ex["conversation_json"],
                    ground_truth_response=ex["ground_truth_response"],
                )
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
