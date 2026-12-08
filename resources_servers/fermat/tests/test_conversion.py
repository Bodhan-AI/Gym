# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import base64
import json
from pathlib import Path
from typing import Any

import pytest

from .. import conversion
from ..conversion import (
    PERTURBATIONS,
    Source,
    convert,
    image_data_url,
    iter_source_rows,
    prepare_benchmark,
    write_rows,
)


PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


def _source(custom_id: str = "img_7_pert_1.5", pert: float = 1.5, *, has_error: bool = True) -> dict[str, Any]:
    return {
        "new_custom_id": custom_id,
        "image": {"bytes": PNG, "path": f"{custom_id}.png"},
        "grade": "c08",
        "domain_code": "apt",
        "subdomain_code": "qap",
        "is_table": False,
        "handwriting_style": True,
        "image_quality": False,
        "rotation": "left",
        "new_pert_id": pert,
        "annot_id": 3,
        "img_id": 7,
        "orig_q": "What is {x}?",
        "orig_a": "Option A",
        "pert_a": "Option \\textcolor{red}{B}",
        "pert_reasoning": "Copied 45 as 54.",
        "has_error": has_error,
    }


@pytest.mark.parametrize("task", ["ed", "el", "ec"])
def test_convert_uses_the_task_prompt_and_the_original_image(task: str) -> None:
    row = convert(_source(), task)
    system, user = row["responses_create_params"]["input"]
    assert system["role"] == "system" and system["content"].startswith("You are a math assistant")
    text, image = user["content"]
    assert text["type"] == "input_text"
    assert image == {
        "type": "input_image",
        "image_url": "data:image/png;base64," + base64.b64encode(PNG).decode(),
        "detail": "auto",
    }
    assert set(row["responses_create_params"]) == {"input"}  # sampling is not pinned
    metadata = row["verifier_metadata"]
    assert metadata["task_id"] == f"{task}/img_7_pert_1.5" and metadata["task"] == task
    assert (metadata["perturbation_id"], metadata["perturbation"], metadata["error_axis"]) == (
        "1.5",
        "copy_error",
        "CO",
    )
    assert metadata["question"] == "What is {x}?" and metadata["erroneous_answer"] == "Option \\textcolor{red}{B}"
    assert (metadata["mcq"], metadata["legible"], metadata["good_image_quality"], metadata["rotation"]) == (
        True,
        True,
        False,
        "left",
    )


def test_task_prompts_differ() -> None:
    texts = {
        task: convert(_source(), task)["responses_create_params"]["input"][1]["content"][0]["text"]
        for task in ("ed", "el", "ec")
    }
    assert texts["ed"].endswith("**Error:** <0 or 1>")
    assert texts["el"].endswith("or 'NA' if no error>") and "**Error Localization:**" in texts["el"]
    assert "**Corrected Answer LaTeX:**" in texts["ec"]


def test_superficial_perturbation_and_unknown_code() -> None:
    metadata = convert(_source("img_7_pert_5.3", 5.3, has_error=False), "ed")["verifier_metadata"]
    assert (metadata["error_axis"], metadata["perturbation"], metadata["has_error"]) == (
        "SU",
        "irrelevant_info",
        False,
    )
    with pytest.raises(ValueError, match="Unknown perturbation 6.1"):
        convert(_source(pert=6.1), "ed")
    assert len(PERTURBATIONS) == 22


def test_image_must_be_png() -> None:
    with pytest.raises(ValueError, match="Expected a PNG"):
        image_data_url(b"\xff\xd8\xffjpeg")


def test_write_rows_validates_and_replaces(tmp_path: Path) -> None:
    output = tmp_path / "out" / "rows.jsonl"
    rows = [convert(_source(), "ed"), convert(_source("img_8_pert_1.5"), "ed")]
    assert write_rows(rows, output) == 2
    assert [json.loads(line)["verifier_metadata"]["task_id"] for line in output.read_text().splitlines()] == [
        "ed/img_7_pert_1.5",
        "ed/img_8_pert_1.5",
    ]
    with pytest.raises(ValueError, match="Duplicate task_id"):
        write_rows([rows[0], rows[0]], output)
    with pytest.raises(ValueError, match="No rows"):
        write_rows([], output)
    assert len(output.read_text().splitlines()) == 2  # a failed write leaves the previous file
    assert list(output.parent.glob("*.tmp")) == []


def test_iter_source_rows_reads_the_pinned_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist([_source()]), tmp_path / "data" / "train-0.parquet")
    pq.write_table(pa.Table.from_pylist([_source("img_9_pert_1.5")]), tmp_path / "data" / "train-1.parquet")
    calls = []

    def fake_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    source = Source(repo_id="org/ds", revision="abc", parquet_glob="data/train-*.parquet")
    rows = list(iter_source_rows(source, token=None))
    assert [row["new_custom_id"] for row in rows] == ["img_7_pert_1.5", "img_9_pert_1.5"]
    assert rows[0]["image"]["bytes"] == PNG
    assert calls[0][0] == "org/ds" and calls[0][1]["revision"] == "abc"
    with pytest.raises(ValueError, match="No files match"):
        list(iter_source_rows(Source(repo_id="org/ds", revision="abc", parquet_glob="none/*.parquet")))


def test_prepare_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        conversion, "iter_source_rows", lambda source, token: iter([_source(), _source("img_8_pert_1.5")])
    )
    monkeypatch.setattr(conversion, "_hf_token", lambda: None)
    output = prepare_benchmark(Source("org/ds", "abc", "x"), tmp_path / "rows.jsonl", task="el")
    assert [json.loads(line)["verifier_metadata"]["task"] for line in output.read_text().splitlines()] == ["el", "el"]
