# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert the ``princeton-nlp/TutorEval`` Hugging Face dataset into Gym rows.

Shared by ``benchmarks/tutoreval/prepare.py`` (open-book: all questions, chapter in the prompt) and
``benchmarks/tutoreval_closedbook/prepare.py`` (the ``closed_book`` questions only, bare question). This follows the
reference implementation's ``tutoreval/generate.py``: the same templates, the same question filter, no system
message. Every row also pins the policy sampling (``temperature``, ``max_output_tokens``); ``gym eval run
--temperature`` / ``--max-output-tokens`` replace them for a run.
"""

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data import fill_prompt, load_prompt_config
from resources_servers.tutoreval.task_data import Setting, TaskData


PROMPT_CONFIGS: dict[str, str] = {
    "open_book": "benchmarks/prompts/eval/tutoreval/open_book.yaml",
    "closed_book": "benchmarks/prompts/eval/tutoreval/closed_book.yaml",
}
TEMPERATURE = 0.6
MAX_OUTPUT_TOKENS = 32768


@dataclass(frozen=True)
class Source:
    """A pinned Hugging Face dataset snapshot and the parquet file(s) of its split."""

    repo_id: str
    revision: str
    parquet_glob: str


def convert(source: dict[str, Any], index: int, setting: Setting) -> dict[str, Any]:
    """One Gym row for the source question at ``index`` in ``setting``."""
    task = {
        "task_id": f"{setting}/{index}",
        "source_index": index,
        "setting": setting,
        "question": source["question"],
        "key_points": source["key_points"],
        "chapter": source["chapter"] if setting == "open_book" else "",
        "domain": source["domain"],
        "difficulty": source["difficulty"],
        "closed_book": source["closed_book"],
        "answer_in_chapter": source["answer_in_chapter"],
        "misleading_question": source["misleading_question"],
        "path_to_chapter": source["path_to_chapter"],
    }
    TaskData.model_validate(task)
    messages = fill_prompt(
        load_prompt_config(PROMPT_CONFIGS[setting]), {"chapter": source["chapter"], "question": source["question"]}
    )
    return {
        "responses_create_params": {
            "input": messages,
            "temperature": TEMPERATURE,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        },
        "verifier_metadata": task,
    }


def build_rows(sources: list[dict[str, Any]], setting: Setting) -> Iterator[dict[str, Any]]:
    """Rows in source order; ``closed_book`` keeps only the questions marked ``closed_book``."""
    for index, source in enumerate(sources):
        if setting == "closed_book" and not source["closed_book"]:
            continue
        yield convert(source, index, setting)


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


def write_rows(rows: Iterable[dict[str, Any]], output: Path) -> int:
    """Validate every row, then atomically replace ``output``; returns the row count."""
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


def prepare_benchmark(source: Source, output: Path, *, setting: Setting) -> Path:
    """Download ``source``, convert it for ``setting``, and write ``output``."""
    count = write_rows(build_rows(load_source_rows(source, token=_hf_token()), setting), output)
    print(f"Wrote {count} {setting} rows to {output}")
    return Path(output)
