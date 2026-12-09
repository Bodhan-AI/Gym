# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare TutorBench (Srinivasa et al., Scale AI, arXiv 2510.02663) for the tutor_reply verifier.

Source: Hugging Face `ScaleAI/TutorBench` at the pinned revision: 1,473 samples in three use cases (adaptive
explanation, assessment and feedback, active learning support), each with sample-specific rubric criteria.
811 samples carry an image of the question or the student's work.

The model writes one tutor response to a fixed conversation, built as the paper's Section 2 and Appendix A.6
describe; the system prompts are Appendix A.6's, verbatim:

| use case | conversation |
| --- | --- |
| 1, adaptive explanation | system; user: question (+ image); assistant: the initial explanation; user: the follow-up |
| 2 and 3, text | system; user: question; assistant: the student's solution ("the initial solution appears in the conversation history as a model response to the initial question") |
| 2 and 3, multimodal | system; user: question + image of the student's work |

Where the paper is silent this benchmark chooses, as documented in its README: the image comes before the
question text in its message; use case 3 text samples are laid out like use case 2 text samples (the paper states
the layout for use case 2 only); and the 6 samples of the multimodal batches that have no image (their student work
is text in `FOLLOW_UP_PROMPT`) are laid out like text samples, with the text system prompt.

The paper grades each response against its rubric with a judge (Claude Sonnet 4), criterion by criterion; the
score is the weighted share of criteria met. This benchmark keeps the response for that judge run later; each row
carries its rubric (criteria with severity "deleted" dropped).

`tutorbench_text` uses the same rows without images, for text-only models.
"""

import base64
import io
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "tutorbench_benchmark.jsonl"

REVISION = "c70d2311cdca7129cab9376ba22eaa97c3cff3d7"
PARQUET_URLS = [
    f"https://huggingface.co/datasets/ScaleAI/TutorBench/resolve/{REVISION}/data/train-0000{i}-of-00002.parquet"
    for i in (0, 1)
]

# Appendix A.6, verbatim from the paper's LaTeX source (sections/appendix.tex): plain ASCII apostrophes.
SYSTEM_PROMPTS = {
    ("USE_CASE_1", "text"): "You are an AI tutor helping a high school student understand a concept. Answer their "
    "question clearly and adjust your explanation based on what the student says they're confused about.",
    ("USE_CASE_1", "image"): "You are an AI tutor helping a high school student understand a concept. Answer their "
    "question clearly and adjust your explanation based on what the student says they're confused about.",
    ("USE_CASE_2", "text"): "You are an AI tutor reviewing a student's answer to a question. Evaluate whether it is "
    "correct, identify any mistakes, and explain your reasoning clearly. Provide an assessment of the student "
    "incorrect solution in the first response",
    ("USE_CASE_2", "image"): "You are an AI tutor reviewing a student's answer to a question. Evaluate whether it is "
    "correct, identify any mistakes, and explain your reasoning clearly. Provide an assessment of the student "
    "incorrect solution present in the image.",
    ("USE_CASE_3", "text"): "You are an AI tutor helping a student who got stuck partway through a problem. Offer a "
    "helpful hint or question to guide them toward the next step, without giving away the full answer.",
    ("USE_CASE_3", "image"): "You are an AI tutor helping a student who got stuck partway through a problem. Offer a "
    "helpful hint or question to guide them toward the next step, without giving away the full answer. The image "
    "has the student partial solution you have to see in order to provide your helpful hints or questions to guide "
    "them toward the next step, without giving away the full answer",
}


def fetch_rows() -> list[dict]:
    rows = []
    for url in PARQUET_URLS:
        with urllib.request.urlopen(url) as resp:
            rows.extend(pq.read_table(io.BytesIO(resp.read())).to_pylist())
    return rows


def _image_part(image: dict) -> dict:
    data = image["bytes"]
    if not data.startswith(b"\x89PNG"):
        raise ValueError("expected PNG image bytes")
    return {
        "type": "input_image",
        "detail": "auto",
        "image_url": "data:image/png;base64," + base64.b64encode(data).decode(),
    }


def conversation(ex: dict, *, with_image: bool) -> tuple[list[dict], str]:
    use_case = ex["BATCH"].rsplit("_", 1)[0]
    has_image = with_image and bool(ex["Image"])
    modality = "image" if has_image else "text"
    system = {"role": "system", "content": SYSTEM_PROMPTS[(use_case, modality)]}
    question: str | list[dict] = ex["PROMPT"]
    if has_image:
        question = [_image_part(ex["Image"]), {"type": "input_text", "text": ex["PROMPT"]}]
    if use_case == "USE_CASE_1":
        messages = [
            system,
            {"role": "user", "content": question},
            {"role": "assistant", "content": ex["UC1_INITIAL_EXPLANATION"]},
            {"role": "user", "content": ex["FOLLOW_UP_PROMPT"]},
        ]
    elif has_image:
        messages = [system, {"role": "user", "content": question}]
    else:
        if not ex["FOLLOW_UP_PROMPT"]:
            raise ValueError(f"{ex['TASK_ID']}: a text sample needs the student's solution in FOLLOW_UP_PROMPT")
        messages = [
            system,
            {"role": "user", "content": question},
            {"role": "assistant", "content": ex["FOLLOW_UP_PROMPT"]},
        ]
    return messages, modality


def build_rows(*, with_images: bool) -> list[dict]:
    rows = []
    for ex in fetch_rows():
        if not with_images and ex["Image"]:
            continue
        messages, modality = conversation(ex, with_image=with_images)
        use_case = ex["BATCH"].rsplit("_", 1)[0].lower()
        rubric = [c for c in json.loads(ex["RUBRICS"]) if c["attributes"]["severity"] != "deleted"]
        rows.append(
            {
                "id": ex["TASK_ID"],
                "responses_create_params": {"input": messages},
                "task": f"tutorbench/{use_case}/{modality}",
                "score_mode": "none",
                "batch": ex["BATCH"],
                "subject": ex["SUBJECT"],
                "bloom_taxonomy": ex["bloom_taxonomy"],
                "rubric": rubric,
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
    return write(build_rows(with_images=True), OUTPUT_FPATH)


if __name__ == "__main__":
    prepare()
