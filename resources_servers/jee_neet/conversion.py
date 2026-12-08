# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert the bodhan-ai NEET-UG / JEE-Main / JEE-Advanced / Indic Compete Bench Hugging Face datasets into Gym rows.

Shared by the ``prepare*.py`` scripts of ``benchmarks/{neet_ug,jee_main,jee_advanced}`` and
``benchmarks/indic_compete_bench{,_hard}``. Each source question becomes one row per
language. The prompt is built here rather than at run time, because the images sit inside the text: every
``<image N>`` tag is replaced by that image, in place, as an ``input_image`` part of the user message.
"""

import base64
import json
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data import load_prompt_config
from resources_servers.jee_neet.task_data import OPTION_LETTERS, TaskData


LANGUAGES = (
    "english",
    "assamese",
    "bengali",
    "gujarati",
    "hindi",
    "kannada",
    "malayalam",
    "marathi",
    "nepali",
    "odia",
    "punjabi",
    "sanskrit",
    "tamil",
    "telugu",
    "urdu",
)
OPTIONS_PROMPT = "benchmarks/prompts/eval/jee_neet/options.yaml"
NUMERICAL_PROMPT = "benchmarks/prompts/eval/jee_neet/numerical.yaml"
SUBSETS = ("mcq", "numerical")
IMAGE_TAG = re.compile(r"<image (\d+)>")
# Placeholders that cannot occur in question text; question and option images are numbered separately.
IMAGE_SLOT = re.compile(r"\x00([QO])(\d+)\x00")
IMAGE_DETAIL = "high"
# Source ``metadata`` JSON fields copied into verifier_metadata for reference (not used for grading).
METADATA_KEYS = ("paper", "section", "marks", "negative_marks", "answer_raw")


@dataclass(frozen=True)
class Source:
    """One pinned Hugging Face dataset; ``split`` keeps only ``data/<subset>/<split>-*.parquet`` (None: all files)."""

    repo_id: str
    revision: str
    split: str | None = None


def image_data_url(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data[:6] in (b"GIF87a", b"GIF89a"):
        mime = "image/gif"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError(f"Unrecognized image format (first bytes {data[:12]!r})")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _slot_images(text: str, kind: str, count: int, where: str) -> str:
    """Replace ``<image N>`` with a placeholder for image N of ``kind``, checking N is in range."""

    def replace(match: re.Match) -> str:
        number = int(match.group(1))
        if not 1 <= number <= count:
            raise ValueError(f"{where}: <image {number}> but only {count} image(s)")
        return f"\x00{kind}{number}\x00"

    return IMAGE_TAG.sub(replace, text)


def build_content(text: str, images: dict[str, list[str]]) -> str | list[dict[str, str]]:
    """Split the filled prompt at its image placeholders into ``input_text`` / ``input_image`` parts.

    A prompt without images stays a plain string, so text-only models get an ordinary text message.
    """
    if not IMAGE_SLOT.search(text):
        return text
    parts: list[dict[str, str]] = []
    position = 0
    for match in IMAGE_SLOT.finditer(text):
        if match.start() > position:
            parts.append({"type": "input_text", "text": text[position : match.start()]})
        url = images[match.group(1)][int(match.group(2)) - 1]
        parts.append({"type": "input_image", "image_url": url, "detail": IMAGE_DETAIL})
        position = match.end()
    if position < len(text):
        parts.append({"type": "input_text", "text": text[position:]})
    return parts


def _images(source: dict[str, Any], column: str) -> list[bytes]:
    return [image["bytes"] for image in source.get(column) or []]


def has_image(source: dict[str, Any]) -> bool:
    """Whether the model would see an image: question or option images (solution images are never shown)."""
    return bool(source.get("question_images") or source.get("option_images"))


def convert(source: dict[str, Any], subset: str, language: str, image_urls: dict[str, list[str]]) -> dict[str, Any]:
    """Build one Gym row for one source question in one language."""
    question_id = source["question_id"]
    where = f"{question_id}/{language}"
    question = _slot_images(source[f"{language}_question"], "Q", len(image_urls["Q"]), where)
    metadata = json.loads(source["metadata"]) if source.get("metadata") else {}
    task: dict[str, Any] = {
        "task_id": f"{language}/{question_id}",
        "question_id": question_id,
        "exam": source["exam"],
        "language": language,
    }
    # NEET / JEE have a subject; Indic Compete Bench has a domain and marks which questions are also in ICB-Hard.
    for key in ("subject", "domain"):
        if source.get(key) is not None:
            task[key] = source[key]
    if "in_icb_hard" in source:
        task["difficulty_tier"] = "hard" if source["in_icb_hard"] else "standard"
    if "english_language_question" in source:
        task["english_language_question"] = source["english_language_question"]
    task["year"] = source["year"] if "year" in source else metadata.get("year")
    task["image_subset"] = "with_image" if has_image(source) else "text_only"
    task.update({key: metadata[key] for key in METADATA_KEYS if key in metadata})
    if subset == "mcq":
        options = source[f"{language}_options"]
        if len(options) != len(OPTION_LETTERS):
            raise ValueError(f"{where}: expected {len(OPTION_LETTERS)} options, got {len(options)}")
        lines = [
            f"({letter}) {_slot_images(option, 'O', len(image_urls['O']), where)}"
            for letter, option in zip(OPTION_LETTERS, options)
        ]
        prompt = load_prompt_config(OPTIONS_PROMPT).user.format(question=question, options="\n".join(lines))
        task["question_type"] = source["question_type"]
        task["expected_options"] = sorted({OPTION_LETTERS[index] for index in source["answer"]})
    elif subset == "numerical":
        prompt = load_prompt_config(NUMERICAL_PROMPT).user.format(question=question)
        task["question_type"] = "nat"
        task["answer_min"] = source["answer_min"]
        task["answer_max"] = source["answer_max"]
    else:
        raise ValueError(f"Unknown subset {subset!r}")
    TaskData.model_validate(task)
    return {
        "responses_create_params": {"input": [{"role": "user", "content": build_content(prompt, image_urls)}]},
        "verifier_metadata": task,
    }


def load_source_rows(source: Source, *, token: str | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Download the pinned snapshot and return ``(subset, row)`` pairs sorted by question id."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            source.repo_id, repo_type="dataset", revision=source.revision, token=token, allow_patterns=["data/*"]
        )
    )
    rows = []
    for subset in SUBSETS:
        pattern = f"{source.split}-*.parquet" if source.split else "*.parquet"
        for path in sorted((root / "data" / subset).glob(pattern)):
            rows.extend((subset, row) for row in pq.read_table(path).to_pylist())
    if not rows:
        raise ValueError(
            f"No parquet files under {root}/data for {source.repo_id}@{source.revision} (split {source.split})"
        )
    return sorted(rows, key=lambda pair: pair[1]["question_id"])


def build_rows(
    sources: Iterable[tuple[str, dict[str, Any]]], languages: Iterable[str], *, text_only: bool
) -> Iterator[dict[str, Any]]:
    """Rows ordered language by language; ``text_only`` drops every question that shows an image."""
    sources = [(subset, row) for subset, row in sources if not (text_only and has_image(row))]
    encoded = [
        {
            "Q": [image_data_url(b) for b in _images(row, "question_images")],
            "O": [image_data_url(b) for b in _images(row, "option_images")],
        }
        for _, row in sources
    ]
    for language in languages:
        for (subset, row), image_urls in zip(sources, encoded):
            yield convert(row, subset, language, image_urls)


def resolve_languages(languages: Iterable[str] | str | None) -> list[str]:
    if languages is None:
        return list(LANGUAGES)
    if isinstance(languages, str):
        languages = [part.strip() for part in languages.split(",") if part.strip()]
    languages = list(languages)
    unknown = sorted(set(languages) - set(LANGUAGES))
    if unknown or not languages:
        raise ValueError(f"Unknown or empty languages {unknown or languages}; choose from {', '.join(LANGUAGES)}")
    return [language for language in LANGUAGES if language in languages]


def write_rows(rows: Iterable[dict[str, Any]], output: Path) -> int:
    """Validate every row, then atomically replace ``output``; returns the number of rows written."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in rows:
                NeMoGymResponseCreateParamsNonStreaming.model_validate(row["responses_create_params"])
                task_id = row["verifier_metadata"]["task_id"]
                if task_id in seen:
                    raise ValueError(f"Duplicate task_id {task_id}")
                seen.add(task_id)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if not seen:
        temporary.unlink(missing_ok=True)
        raise ValueError("No rows to write")
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(temporary, 0o666 & ~umask)  # NamedTemporaryFile creates 0600
    os.replace(temporary, output)
    return len(seen)


def _hf_token() -> str | None:
    """Gym's configured ``hf_token``; None lets huggingface_hub fall back to $HF_TOKEN or a saved login."""
    from nemo_gym.config import HF_TOKEN_KEY_NAME, get_global_config_dict

    return get_global_config_dict().get(HF_TOKEN_KEY_NAME) or None


def prepare_benchmark(source: Source, output: Path, *, languages: Iterable[str] | str | None, text_only: bool) -> Path:
    """Download ``source`` (the datasets are private: set ``hf_token`` or $HF_TOKEN), convert it, write ``output``."""
    rows = build_rows(load_source_rows(source, token=_hf_token()), resolve_languages(languages), text_only=text_only)
    count = write_rows(rows, output)
    print(f"Wrote {count} rows to {output}")
    return Path(output)
