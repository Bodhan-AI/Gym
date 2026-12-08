# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the Pedagogy Benchmark CDPK split (Cross-Domain Pedagogical Knowledge) for NeMo Gym.

Downloads the ``cdpk_main`` config of the HuggingFace dataset ``AI-for-Education/pedagogy-benchmark`` at a pinned
revision and writes rows for the shared ``mcqa`` resources server. Prompts are not baked in: the benchmark config
applies ``benchmarks/prompts/eval/aai/mcq-4choices-boxed.yaml`` at rollout time.

The HF config holds 920 questions. The paper (arXiv:2506.18710) used 21 of them, three per subject, as fixed
few-shot exemplars and scored the remaining 899. This benchmark is zero-shot but scores the same 899 questions, so
the exemplar ids are dropped. They were identified by matching the authors' per-subject ``dev`` CSVs (DVC-tracked
in https://github.com/AI-for-Education/pedagogy-benchmark) against the HF rows.
"""

import json
import uuid
from pathlib import Path

from nemo_gym.config import HF_TOKEN_KEY_NAME, get_global_config_dict


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "pedagogy_cdpk_main_benchmark.jsonl"

HF_DATASET_ID = "AI-for-Education/pedagogy-benchmark"
HF_CONFIG_NAME = "cdpk_main"
HF_REVISION = "55133a11b8f3c05adc186c11d8e4e100219dd36d"

# Few-shot exemplars of the original 3-shot protocol (first three ids of each subject), excluded from scoring.
FEW_SHOT_QUESTION_IDS = frozenset(
    {
        *(0, 1, 2),  # Science
        *(186, 187, 188),  # Literacy
        *(340, 341, 342),  # Creative arts
        *(490, 491, 492),  # Maths
        *(619, 620, 621),  # Social studies
        *(732, 733, 734),  # Technology
        *(841, 842, 843),  # General
    }
)
EXPECTED_NUM_ROWS = 899

OPTION_LETTERS = ("A", "B", "C", "D")
UNUSED_OPTION_FIELDS = ("answer_e", "answer_f", "answer_g")
METADATA_FIELDS = ("category", "pedagogical_subdomain", "age_group", "year")


def _to_gym_row(source: dict) -> dict:
    question_id = source["question_id"]
    options = {letter: (source[f"answer_{letter.lower()}"] or "").strip() for letter in OPTION_LETTERS}
    if not all(options.values()):
        raise ValueError(f"question_id={question_id}: expected four non-empty options A-D")
    if any(source.get(field) not in (None, "") for field in UNUSED_OPTION_FIELDS):
        raise ValueError(f"question_id={question_id}: unexpected option beyond D")
    expected_answer = (source["correct_answer"] or "").strip().upper()
    if expected_answer not in OPTION_LETTERS:
        raise ValueError(f"question_id={question_id}: unexpected correct_answer {source['correct_answer']!r}")

    question = source["question"].strip()
    options_text = "\n".join(f"{letter}) {text}" for letter, text in options.items())
    return {
        "question": question,
        # `problem` is the placeholder the shared eval/aai MCQ prompts read.
        "problem": f"{question}\n\n{options_text}",
        "options": [{letter: text} for letter, text in options.items()],
        "expected_answer": expected_answer,
        "task_id": str(question_id),
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"hf://{HF_DATASET_ID}/{HF_CONFIG_NAME}/{question_id}")),
        "metadata": {
            "source_question_id": question_id,
            "source_revision": HF_REVISION,
            **{field: source[field] for field in METADATA_FIELDS},
        },
    }


def prepare() -> Path:
    """Download the pinned HF revision, drop the few-shot exemplars and write the benchmark JSONL."""
    from datasets import load_dataset

    hf_token = get_global_config_dict().get(HF_TOKEN_KEY_NAME)
    print(f"Downloading {HF_DATASET_ID} ({HF_CONFIG_NAME}) at revision {HF_REVISION}...")
    source_rows = list(
        load_dataset(HF_DATASET_ID, HF_CONFIG_NAME, split="train", revision=HF_REVISION, token=hf_token)
    )

    question_ids = [row["question_id"] for row in source_rows]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Source dataset has duplicate question_id values")
    missing_exemplars = FEW_SHOT_QUESTION_IDS - set(question_ids)
    if missing_exemplars:
        raise ValueError(f"Few-shot exemplar ids missing from the source: {sorted(missing_exemplars)}")

    scored = sorted(
        (row for row in source_rows if row["question_id"] not in FEW_SHOT_QUESTION_IDS),
        key=lambda row: row["question_id"],
    )
    rows = [_to_gym_row(row) for row in scored]
    if len(rows) != EXPECTED_NUM_ROWS:
        raise ValueError(f"Expected {EXPECTED_NUM_ROWS} scored questions, got {len(rows)}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FPATH, "w") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    print(f"Wrote {len(rows)} questions to {OUTPUT_FPATH}")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
