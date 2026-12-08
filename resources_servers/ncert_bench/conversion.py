# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert the bodhan-ai NCERT-Bench Hugging Face datasets into Gym rows.

Shared by ``benchmarks/ncert_bench/prepare.py`` and ``benchmarks/ncert_bench_vision/prepare.py``. Each source
question becomes one row per language. Row selection reproduces the original ncert-bench evaluation pipeline:

* ``English`` is the source ``question`` / ``solution`` columns, even on Hindi-medium rows where they are in Hindi;
  every other language reads ``question_<Language>_translation`` / ``solution_<Language>_translation``.
* A translated language drops a row when either of those columns is missing (``None``) or holds the failure marker
  ``*#NA#*``. Every language drops a row whose question text is empty or the marker. An empty solution does not
  drop the row.
* The judge's reference is always the source ``solution``, whatever the row's language.
* Duplicate source rows are kept; the Nth repeat of a source id gets a ``~N`` task-id suffix.

Question images (vision only) are inlined as the original bytes, as ``input_image`` parts after the question text.
"""

import base64
import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data import fill_prompt, load_prompt_config
from resources_servers.ncert_bench.task_data import TaskData


LANGUAGES = (
    "English",
    "Assamese",
    "Bengali",
    "Gujarati",
    "Hindi",
    "Kannada",
    "Malayalam",
    "Marathi",
    "Nepali",
    "Odiya",
    "Punjabi",
    "Sanskrit",
    "Tamil",
    "Telugu",
    "Urdu",
)
FAILURE_STRING = "*#NA#*"
PROMPT_CONFIG = "benchmarks/prompts/eval/ncert_bench/default.yaml"
IMAGE_DETAIL = "auto"


@dataclass(frozen=True)
class Source:
    """A pinned Hugging Face dataset snapshot and the parquet file(s) of its ``all`` config."""

    repo_id: str
    revision: str
    parquet_glob: str


def image_data_url(data: bytes) -> str:
    """Base64 data URL of the original image bytes, with the MIME type sniffed from the file header."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError(f"Unrecognized image format (first bytes {data[:12]!r})")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _column(language: str, column: str) -> str:
    return column if language == "English" else f"{column}_{language}_translation"


def _usable(value: Any) -> bool:
    """The original pipeline's test for a translation cell: present and not the failure marker."""
    return value is not None and not (isinstance(value, str) and value.strip() == FAILURE_STRING)


def build_content(question: str, image_urls: list[str]) -> str | list[dict[str, str]]:
    """The user turn's content: the question, then its images; a plain string when there are none."""
    if not image_urls:
        return question
    return [
        {"type": "input_text", "text": question},
        *({"type": "input_image", "image_url": url, "detail": IMAGE_DETAIL} for url in image_urls),
    ]


def convert(source: dict[str, Any], language: str, task_id: str, image_urls: list[str]) -> dict[str, Any] | None:
    """One Gym row for one source question in one language, or None when the language has no usable question."""
    question, solution = source[_column(language, "question")], source[_column(language, "solution")]
    if language != "English" and not (_usable(question) and _usable(solution)):
        return None
    if not isinstance(question, str) or question.strip() in ("", FAILURE_STRING):
        return None
    task = {
        "task_id": task_id,
        "source_id": source["id"],
        "language": language,
        "question": question,
        "reference": source["solution"] or "",
        "grade": source["class"],
        "subject": source["subject"],
        "question_type": source["question_type"] or "",
        "num_images": len(image_urls),
        **{key: source[key] for key in ("board", "medium", "topic") if source.get(key)},
        **_provenance(source.get("metadata")),
    }
    TaskData.model_validate(task)
    messages = fill_prompt(load_prompt_config(PROMPT_CONFIG), {"question": question})
    messages[-1]["content"] = build_content(messages[-1]["content"], image_urls)
    return {"responses_create_params": {"input": messages}, "verifier_metadata": task}


def _provenance(metadata: str | None) -> dict[str, Any]:
    parsed = json.loads(metadata) if metadata else {}
    return {key: parsed[key] for key in ("chapter", "exercise", "official_q_no") if parsed.get(key)}


def load_source_rows(source: Source, *, token: str | None = None) -> list[dict[str, Any]]:
    """Download the pinned snapshot and return its rows in file order."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            source.repo_id,
            repo_type="dataset",
            revision=source.revision,
            token=token,
            allow_patterns=[source.parquet_glob],
        )
    )
    paths = sorted(root.glob(source.parquet_glob))
    if not paths:
        raise ValueError(f"No files match {source.parquet_glob} in {source.repo_id}@{source.revision}")
    return [row for path in paths for row in pq.read_table(path).to_pylist()]


def build_rows(sources: list[dict[str, Any]], languages: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Rows ordered language by language, then by source order."""
    seen: Counter[str] = Counter()
    task_ids = []
    for source in sources:
        seen[source["id"]] += 1
        task_ids.append(source["id"] if seen[source["id"]] == 1 else f"{source['id']}~{seen[source['id']]}")
    images = [[image_data_url(image["bytes"]) for image in source.get("question_images") or []] for source in sources]
    for language in languages:
        for source, task_id, image_urls in zip(sources, task_ids, images):
            row = convert(source, language, f"{language}/{task_id}", image_urls)
            if row is not None:
                yield row


def resolve_languages(languages: Iterable[str] | str | None) -> list[str]:
    """All languages by default; otherwise the requested ones (case-insensitive), in ``LANGUAGES`` order."""
    if languages is None:
        return list(LANGUAGES)
    if isinstance(languages, str):
        languages = [part.strip() for part in languages.split(",") if part.strip()]
    requested = {str(language).lower() for language in languages}
    unknown = sorted(requested - {language.lower() for language in LANGUAGES})
    if unknown or not requested:
        raise ValueError(
            f"Unknown or empty languages {unknown or list(languages)}; choose from {', '.join(LANGUAGES)}"
        )
    return [language for language in LANGUAGES if language.lower() in requested]


def write_rows(rows: Iterable[dict[str, Any]], output: Path) -> Counter[str]:
    """Validate every row, then atomically replace ``output``; returns the row count per language."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in rows:
                NeMoGymResponseCreateParamsNonStreaming.model_validate(row["responses_create_params"])
                task_id = row["verifier_metadata"]["task_id"]
                if task_id in seen:
                    raise ValueError(f"Duplicate task_id {task_id}")
                seen.add(task_id)
                counts[row["verifier_metadata"]["language"]] += 1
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
    return counts


def _hf_token() -> str | None:
    """Gym's configured ``hf_token``; None lets huggingface_hub fall back to $HF_TOKEN or a saved login."""
    from nemo_gym.config import HF_TOKEN_KEY_NAME, get_global_config_dict

    return get_global_config_dict().get(HF_TOKEN_KEY_NAME) or None


def prepare_benchmark(source: Source, output: Path, *, languages: Iterable[str] | str | None) -> Path:
    """Download ``source`` (the datasets are private: set ``hf_token`` or $HF_TOKEN), convert it, write ``output``."""
    counts = write_rows(build_rows(load_source_rows(source, token=_hf_token()), resolve_languages(languages)), output)
    print(f"Wrote {sum(counts.values())} rows to {output}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return Path(output)
