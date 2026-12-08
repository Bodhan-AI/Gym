# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert the Math2Visual Hugging Face dataset into Gym rows for one prompt variant.

Shared by ``benchmarks/math2visual_{expr,noexpr}/prepare.py``. The dataset has 1,268 rows and no split. The 34 rows
whose problems are worked examples in the authors' prompt are left out, so each benchmark has 1,234 rows. The policy
prompt is the authors' (``benchmarks/prompts/eval/math2visual/<variant>.yaml``) as one user message. The dataset's
Formal PNG of each row rides along in verifier_metadata as the grader's reference image; the policy never sees it.
Policy sampling is not pinned: the run sets it.
"""

import base64
import json
import os
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data import fill_prompt, load_prompt_config
from resources_servers.math2visual.task_data import TaskData, Variant
from resources_servers.math2visual.vl_parse import operations, parse_vl, result_containers


PROMPT_CONFIGS: dict[Variant, str] = {
    "expr": "benchmarks/prompts/eval/math2visual/expr.yaml",
    "noexpr": "benchmarks/prompts/eval/math2visual/noexpr.yaml",
}
CSV_FILE = "final_annotated_visual_language_dataset_updated.csv"
PNG_ZIP = "formal_visual_png.zip"
# Dataset rows whose problems are the worked examples in generate_prompt() of generate_visual_language_with_gpt.py
# (eth-lre/math2visual@8c42a2c): 34 of its 35 examples. Matched on the problem text.
PROMPT_EXAMPLE_IDS = frozenset(
    f"nluds-{number}"
    for number in (
        "0002 0010 0030 0034 0046 0059 0076 0098 0102 0128 0146 0151 0159 0161 0164 0167 0168 0173 0246 0248 "
        "0273 0308 0348 0354 0362 0364 0382 0465 0541 0633 0701 1233 1259 1716"
    ).split()
)


@dataclass(frozen=True)
class Source:
    """A pinned Hugging Face dataset snapshot."""

    repo_id: str
    revision: str


def gold_defects(visual_language: str) -> list[str]:
    tree = parse_vl(visual_language)
    defects = []
    if visual_language.count("(") != visual_language.count(")") or visual_language.count("[") != visual_language.count(
        "]"
    ):
        defects.append("unbalanced_brackets")
    if tree.result is None:
        defects.append("no_top_result")
    if any(not result.quantity for result in result_containers(tree)):
        defects.append("empty_result_quantity")
    return defects


def task_data(source: dict[str, Any], variant: Variant, gold_image: str | None) -> dict[str, Any]:
    tree = parse_vl(source["visual_language"])
    count = len(operations(tree))
    fields = {
        "task_id": f"{variant}/{source['ID']}",
        "source_id": source["ID"],
        "variant": variant,
        "question": source["full-question"],
        "formula": source["Formula"],
        "answer": source["Answer"],
        "gold_visual_language": source["visual_language"],
        "gold_image": gold_image,
        "grade": str(source["Grade"]),
        "solution_type": " ".join(source["Solution-Type"].split()),
        "top_operation": tree.name,
        "num_operations": str(count) if count < 3 else "3+",
        "gold_defects": gold_defects(source["visual_language"]),
    }
    TaskData.model_validate(fields)
    return fields


def png_data_url(data: bytes) -> str:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected a PNG image, got first bytes {data[:12]!r}")
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def convert(source: dict[str, Any], variant: Variant, gold_image: str | None) -> dict[str, Any]:
    """One Gym row: the authors' prompt for the problem, as a single user message."""
    values = {"mwp": source["full-question"], "formula": source["Formula"]}
    messages = fill_prompt(load_prompt_config(PROMPT_CONFIGS[variant]), values)
    return {
        "responses_create_params": {"input": messages},
        "verifier_metadata": task_data(source, variant, gold_image),
    }


def iter_source_rows(source: Source, *, token: str | None = None) -> Iterator[tuple[dict[str, Any], str]]:
    """Download the pinned snapshot; yield (row, gold PNG data URL) in file order, without the prompt examples."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    def fetch(name: str) -> str:
        return hf_hub_download(source.repo_id, name, repo_type="dataset", revision=source.revision, token=token)

    frame = pd.read_csv(fetch(CSV_FILE), dtype=str, keep_default_na=False)
    missing = PROMPT_EXAMPLE_IDS - set(frame["ID"])
    if missing:
        raise ValueError(f"Prompt-example rows not in the dataset: {sorted(missing)}")
    with zipfile.ZipFile(fetch(PNG_ZIP)) as images:
        for row in frame.to_dict("records"):
            if row["ID"] in PROMPT_EXAMPLE_IDS:
                continue
            yield row, png_data_url(images.read(f"formal_visual_png/{row['ID']}.png"))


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
    """Download ``source``, convert every non-example row for ``variant``, and write ``output``."""
    rows = (convert(row, variant, image) for row, image in iter_source_rows(source, token=_hf_token()))
    count = write_rows(rows, output)
    print(f"Wrote {count} Math2Visual {variant} rows to {output}")
    return Path(output)
