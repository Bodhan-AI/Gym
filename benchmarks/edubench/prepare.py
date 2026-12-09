# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare EduBench (Xu et al., arXiv 2505.16160) for the tutor_reply verifier.

Source: github.com/ybai-nlp/EduBench at the pinned commit (MIT), `data/all_data/sampled_data/{en,zh}_data_sampled.jsonl`:
the paper's evaluation set, 99 English and 99 Chinese items, 11 per scenario for 9 scenarios (question answering,
error correction, idea provision, automatic grading, emotional support, question generation, teaching material
generation, and two personalization scenarios). These are the 198 items the authors' released scores cover
(`model_eval_score/model_sampled_eval_scores.csv`).

The model's input is the item's question text, as one user message with no system prompt: that text, with its
scenario instructions and "in JSON format" request, is what the scored models were given. It is taken from the
released scores (`question` per language and `question_id`), which equal the sampled files' `question` for 197 of
the 198 items. For zh item 58 the sampled file repeats item 60's question; the scores hold the question actually
scored, so that one is used.

The paper scores each answer with a judge (DeepSeek-V3 for the headline table) on 3-8 scenario criteria from 1 to
10, in one call per item (prompt in Appendix F); the scenario score is the mean over items and criteria. This
benchmark keeps the answer for that judge run later; each row carries the item's criteria (`evaluation_metrics`).
"""

import csv
import io
import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "edubench_benchmark.jsonl"

COMMIT = "f19004a5c68c27cd9d354401654345072fb712c6"
RAW = f"https://raw.githubusercontent.com/ybai-nlp/EduBench/{COMMIT}/data/all_data"


def _get(path: str) -> str:
    with urllib.request.urlopen(f"{RAW}/{path}") as resp:
        return resp.read().decode("utf-8")


def fetch(lang: str) -> list[dict]:
    return [json.loads(line) for line in _get(f"sampled_data/{lang}_data_sampled.jsonl").splitlines() if line.strip()]


def scored_questions() -> dict[tuple[str, int], str]:
    """(language, question_id) -> the question text in the authors' released scores (one text per item)."""
    out: dict[tuple[str, int], str] = {}
    for row in csv.DictReader(io.StringIO(_get("model_eval_score/model_sampled_eval_scores.csv"))):
        key = (row["language"], int(row["question_id"]))
        if out.setdefault(key, row["question"]) != row["question"]:
            raise ValueError(f"item {key} has more than one question in the released scores")
    return out


def build_rows() -> list[dict]:
    scored = scored_questions()
    rows = []
    for lang in ("en", "zh"):
        for i, ex in enumerate(fetch(lang)):
            scenario = ex["question_type_EN"]
            question = scored[(lang, i)]
            rows.append(
                {
                    "id": f"{lang}/{i}",
                    "responses_create_params": {"input": [{"role": "user", "content": question}]},
                    "task": f"edubench/{lang}/{scenario}",
                    "score_mode": "none",
                    "language": lang,
                    "scenario": scenario,
                    "evaluation_metrics": ex["evaluation_metrics"],
                    "question_differs_from_sampled_file": question != ex["question"],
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
