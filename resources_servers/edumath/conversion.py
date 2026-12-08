# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build EDUMATH rows from the ``bryanchrist/STEM`` Hugging Face dataset.

Shared by ``benchmarks/edumath/prepare.py`` (problem writing) and ``benchmarks/edumath_interests/prepare.py`` (the
same task about a student-interest topic). EDUMATH has no test set: the paper samples prompts on the fly. Here the
prompts are fixed: 30 draws for each of the 38 substandards (1,140 rows), seeded so every run sees the same prompts.

Each draw follows the authors' ``generate.py`` (https://github.com/bryanchrist/EDUMATH, commit
640ba01e31b210063f7ac838befb7a77fb5906fa, GPL-3.0) as an independent implementation of its rule: up to 8 examples
picked with replacement from the substandard's STEM problems, first topped up from other substandards of the same
grade when the substandard has fewer than 8, and an example equal to one already picked is skipped (so a prompt can
show fewer than 8). Draws go substandard by substandard in STEM order, as the source loop does. The interest variant
uses the same draws and adds one topic per row from a separate seeded stream. Rows pin no sampling settings.
"""

import csv
import json
import os
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data import fill_prompt, load_prompt_config
from resources_servers.edumath.interest_topics import INTEREST_TOPICS
from resources_servers.edumath.task_data import TaskData, Variant


PROMPT_CONFIGS: dict[str, str] = {
    "standard": "benchmarks/prompts/eval/edumath/standard.yaml",
    "interests": "benchmarks/prompts/eval/edumath/interests.yaml",
}
# One example in the 8-shot block, verbatim from generate.py (its 4-space "blank" lines included).
EXAMPLE_TEMPLATE = (
    "Grade: {grade}\n    \nMath Topic(s): \n{math_topic}\n\nQuestion: {question}\n    \nSolution:\n{solution}"
)
EXAMPLE_SEPARATOR = "\n\n"
MAX_EXAMPLES = 8
DRAWS_PER_SUBSTANDARD = 30
SEED = 20261124
TOPIC_SEED = SEED + 1
ITEM_LETTER = re.compile(r"^([a-z])\)", re.MULTILINE)
STEM_COLUMNS = ("question", "solution", "grade", "math_topic", "standard", "substandard")


@dataclass(frozen=True)
class Source:
    """A pinned Hugging Face dataset snapshot and the CSV file in it."""

    repo_id: str
    revision: str
    filename: str


def standard_code(substandard: str) -> str:
    """The code before the first colon, for example ``5.MG.2`` from ``5.MG.2:\\ng) Solve ...``."""
    return substandard.split(":", 1)[0].strip()


def substandard_id(substandard: str) -> str:
    """The code plus the letters of its listed items, for example ``5.CE.1bc``; STEM's 38 substandards share codes."""
    return standard_code(substandard) + "".join(ITEM_LETTER.findall(substandard))


def format_example(row: dict[str, str]) -> str:
    return EXAMPLE_TEMPLATE.format(
        grade=row["grade"], math_topic=row["math_topic"], question=row["question"], solution=row["solution"]
    )


def draw_examples(rng: random.Random, stem: list[dict[str, str]], substandard: str) -> list[int]:
    """STEM row positions of one prompt's examples, in prompt order (generate.py's selection rule)."""
    own = [index for index, row in enumerate(stem) if row["substandard"] == substandard]
    grade = stem[own[0]]["grade"]
    count = min(MAX_EXAMPLES, len(own))
    picked: list[int] = []
    texts: set[str] = set()

    def pick(pool: list[int]) -> None:
        index = pool[rng.randint(0, len(pool) - 1)]
        text = format_example(stem[index])
        if text not in texts:
            texts.add(text)
            picked.append(index)

    if count < MAX_EXAMPLES:
        others = [
            index for index, row in enumerate(stem) if row["substandard"] != substandard and row["grade"] == grade
        ]
        if not others:
            raise ValueError(
                f"{substandard_id(substandard)} has {count} problems and no other grade {grade} substandard"
            )
        for _ in range(MAX_EXAMPLES - count):
            pick(others)
    for _ in range(count):
        pick(own)
    return picked


def build_rows(stem: list[dict[str, str]], variant: Variant) -> Iterator[dict[str, Any]]:
    """1,140 rows: draws 0-29, each over every substandard in STEM order."""
    substandards = list(dict.fromkeys(row["substandard"] for row in stem))
    ids = [substandard_id(substandard) for substandard in substandards]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Substandard ids are not unique: {ids}")
    prompt_config = load_prompt_config(PROMPT_CONFIGS[variant])
    rng = random.Random(SEED)
    topic_rng = random.Random(TOPIC_SEED)
    for draw in range(DRAWS_PER_SUBSTANDARD):
        for substandard, identifier in zip(substandards, ids, strict=True):
            first = next(row for row in stem if row["substandard"] == substandard)
            examples = draw_examples(rng, stem, substandard)
            topic = topic_rng.choice(INTEREST_TOPICS)  # drawn for both variants so their example draws stay identical
            task = {
                "task_id": f"{variant}/{identifier}/{draw}",
                "variant": variant,
                "draw": draw,
                "grade": int(first["grade"]),
                "standard": standard_code(substandard),
                "substandard_id": identifier,
                "substandard": substandard,
                "math_topic": first["math_topic"],
                "example_questions": [stem[index]["question"] for index in examples],
                "example_source_rows": examples,
                "topic": topic if variant == "interests" else None,
            }
            TaskData.model_validate(task)
            messages = fill_prompt(
                prompt_config,
                {
                    "formatted_examples": EXAMPLE_SEPARATOR.join(format_example(stem[index]) for index in examples),
                    "grade": first["grade"],
                    "math_topic": first["math_topic"],
                    "topic": topic,
                },
            )
            yield {"responses_create_params": {"input": messages}, "verifier_metadata": task}


def read_stem(path: Path) -> list[dict[str, str]]:
    """STEM rows as strings, in file order."""
    with open(path, encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or tuple(rows[0]) != STEM_COLUMNS:
        raise ValueError(f"{path}: expected columns {STEM_COLUMNS}")
    return rows


def load_source_rows(source: Source, *, token: str | None = None) -> list[dict[str, str]]:
    """Download the pinned CSV and return its rows."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(source.repo_id, source.filename, repo_type="dataset", revision=source.revision, token=token)
    return read_stem(Path(path))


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


def prepare_benchmark(source: Source, output: Path, *, variant: Variant) -> Path:
    """Download ``source``, build the ``variant`` rows, and write ``output``."""
    count = write_rows(build_rows(load_source_rows(source, token=_hf_token()), variant), output)
    print(f"Wrote {count} {variant} rows to {output}")
    return Path(output)
