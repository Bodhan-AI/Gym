# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert the ``ai4bharat/FERMAT`` Hugging Face dataset into Gym rows for one task (ED, EL or EC).

Shared by ``benchmarks/fermat_{ed,el,ec}/prepare.py``. Every source row becomes one Gym row per task, so each task
has all 2,244 rows. The policy prompt is the authors' system and user prompt for that task
(``benchmarks/prompts/eval/fermat/<task>.yaml``), and the user turn carries the handwritten image after the text, as
in the authors' code. The image is the original PNG bytes, not rotated or resized. Policy sampling is not pinned:
the run sets it.
"""

import base64
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data import fill_prompt, load_prompt_config
from resources_servers.fermat.task_data import Task, TaskData


PROMPT_CONFIGS: dict[Task, str] = {
    "ed": "benchmarks/prompts/eval/fermat/ed.yaml",
    "el": "benchmarks/prompts/eval/fermat/el.yaml",
    "ec": "benchmarks/prompts/eval/fermat/ec.yaml",
}
IMAGE_DETAIL = "auto"
ERROR_AXES = {"1": "CO", "2": "CP", "3": "NO", "4": "PR", "5": "SU"}
# Paper Table 2, in perturbation-code order.
PERTURBATIONS = {
    "1.1": "final_number",
    "1.2": "intermediate_calculation",
    "1.3": "non_propagated_step_error",
    "1.4": "propagated_step_error",
    "1.5": "copy_error",
    "2.1": "theorem_misapplication",
    "2.2": "misinterpret_question",
    "2.3": "invalid_assumption",
    "2.4": "outright_incorrect_fact",
    "2.5": "formula_misuse",
    "3.1": "symbol_error",
    "3.2": "operator_swap",
    "3.3": "misplaced_parentheses",
    "4.1": "format_ignored",
    "4.2": "terminology_swap",
    "4.3": "logic_disruption",
    "4.4": "contextual_swap",
    "4.5": "variable_misnaming",
    "4.6": "incorrect_units",
    "5.1": "superficial_var_change",
    "5.2": "step_omission",
    "5.3": "irrelevant_info",
}


@dataclass(frozen=True)
class Source:
    """A pinned Hugging Face dataset snapshot and the parquet file(s) of its split."""

    repo_id: str
    revision: str
    parquet_glob: str


def image_data_url(data: bytes) -> str:
    """Base64 PNG data URL of the original image bytes; FERMAT images are all PNG."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected a PNG image, got first bytes {data[:12]!r}")
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def task_data(source: dict[str, Any], task: Task) -> dict[str, Any]:
    """The verifier_metadata of one source row in ``task``."""
    perturbation_id = f"{source['new_pert_id']:.1f}"
    if perturbation_id not in PERTURBATIONS:
        raise ValueError(f"Unknown perturbation {perturbation_id} in {source['new_custom_id']}")
    task_fields = {
        "task_id": f"{task}/{source['new_custom_id']}",
        "task": task,
        "source_id": source["new_custom_id"],
        "img_id": source["img_id"],
        "annot_id": source["annot_id"],
        "has_error": source["has_error"],
        "question": source["orig_q"],
        "original_answer": source["orig_a"],
        "erroneous_answer": source["pert_a"],
        "perturbation_reasoning": source["pert_reasoning"],
        "perturbation_id": perturbation_id,
        "perturbation": PERTURBATIONS[perturbation_id],
        "error_axis": ERROR_AXES[perturbation_id[0]],
        "domain": source["domain_code"],
        "subdomain": source["subdomain_code"],
        "grade": source["grade"],
        "mcq": source["domain_code"] == "apt",
        "legible": source["handwriting_style"],
        "good_image_quality": source["image_quality"],
        "rotation": source["rotation"],
        "is_table": source["is_table"],
    }
    TaskData.model_validate(task_fields)
    return task_fields


def convert(source: dict[str, Any], task: Task) -> dict[str, Any]:
    """One Gym row: the task's system and user prompt, then the handwritten image."""
    messages = fill_prompt(load_prompt_config(PROMPT_CONFIGS[task]), {})
    messages[-1]["content"] = [
        {"type": "input_text", "text": messages[-1]["content"]},
        {"type": "input_image", "image_url": image_data_url(source["image"]["bytes"]), "detail": IMAGE_DETAIL},
    ]
    return {"responses_create_params": {"input": messages}, "verifier_metadata": task_data(source, task)}


def iter_source_rows(source: Source, *, token: str | None = None) -> Iterator[dict[str, Any]]:
    """Download the pinned snapshot and yield its rows in file order, one record batch at a time."""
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
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()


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


def prepare_benchmark(source: Source, output: Path, *, task: Task) -> Path:
    """Download ``source``, convert every row for ``task``, and write ``output``."""
    rows = (convert(row, task) for row in iter_source_rows(source, token=_hf_token()))
    count = write_rows(rows, output)
    print(f"Wrote {count} FERMAT {task} rows to {output}")
    return Path(output)
