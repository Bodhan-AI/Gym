# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from resources_servers.math2visual import conversion
from resources_servers.math2visual.conversion import (
    PROMPT_EXAMPLE_IDS,
    Source,
    convert,
    gold_defects,
    png_data_url,
    prepare_benchmark,
    write_rows,
)


GYM_ROOT = Path(__file__).resolve().parents[3]
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16
GOOD = (
    "addition(container1[entity_name: apple, entity_type: apple, entity_quantity: 7, container_name: basket], "
    "container2[entity_name: apple, entity_type: apple, entity_quantity: 2, container_name: basket], "
    "result_container[entity_name: apple, entity_type: apple, entity_quantity: 9])"
)


def source_row(row_id: str = "nluds-9001", visual_language: str = GOOD) -> dict[str, Any]:
    return {
        "ID": row_id,
        "Grade": "1",
        "Source": "x",
        "Body": "Seven apples and two apples.",
        "Question": "How many?",
        "Solution-Type": " Substraction,  Subgoal-1=Addition",
        "Answer": "9 (apples)",
        "Formula": "7+2=9",
        "full-question": "Seven apples and two apples. How many?",
        "visual_language": visual_language,
    }


@pytest.fixture(autouse=True)
def gym_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(GYM_ROOT)  # prompt paths resolve against the Gym root


def test_gold_defects() -> None:
    assert gold_defects(GOOD) == []
    no_result = "subtraction(container1[entity_quantity: 5], container2[entity_quantity: 2]"
    assert gold_defects(no_result) == ["unbalanced_brackets", "no_top_result"]
    empty = "comparison(container1[entity_quantity: 5], container2[entity_quantity: 2], result_container[entity_quantity: ])"
    assert gold_defects(empty) == ["empty_result_quantity"]


@pytest.mark.parametrize("variant", ["expr", "noexpr"])
def test_convert_builds_the_authors_prompt(variant: str) -> None:
    row = convert(source_row(), variant, png_data_url(PNG))
    [message] = row["responses_create_params"]["input"]
    assert message["role"] == "user"
    assert message["content"].endswith(
        "Question: Seven apples and two apples. How many?" + ("\n        Formula: 7+2=9" if variant == "expr" else "")
    )
    assert "visual_language:<the visual language result>" in message["content"]
    metadata = row["verifier_metadata"]
    assert metadata["task_id"] == f"{variant}/nluds-9001"
    assert metadata["solution_type"] == "Substraction, Subgoal-1=Addition"
    assert (metadata["top_operation"], metadata["num_operations"], metadata["grade"]) == ("addition", "1", "1")
    assert metadata["gold_image"].startswith("data:image/png;base64,")


def test_num_operations_bucket() -> None:
    three = f"addition(addition(addition({GOOD}, {GOOD}), {GOOD}), {GOOD})"
    assert convert(source_row(visual_language=three), "expr", None)["verifier_metadata"]["num_operations"] == "3+"


def test_prompt_files_have_only_the_expected_placeholders() -> None:
    for variant, fields in (("expr", {"mwp", "formula"}), ("noexpr", {"mwp"})):
        template = yaml.safe_load((GYM_ROOT / conversion.PROMPT_CONFIGS[variant]).read_text())["user"]
        import string

        assert {name for _, name, _, _ in string.Formatter().parse(template) if name} == fields


def test_png_data_url_rejects_other_formats() -> None:
    with pytest.raises(ValueError, match="PNG"):
        png_data_url(b"GIF89a")


def test_write_rows_validates(tmp_path: Path) -> None:
    row = convert(source_row(), "expr", None)
    output = tmp_path / "out" / "rows.jsonl"
    assert write_rows([row], output) == 1
    assert json.loads(output.read_text())["verifier_metadata"]["task_id"] == "expr/nluds-9001"
    with pytest.raises(ValueError, match="Duplicate"):
        write_rows([row, row], output)
    with pytest.raises(ValueError, match="No rows"):
        write_rows([], output)
    assert list(output.parent.iterdir()) == [output]


def _fake_hub(tmp_path: Path, ids: list[str]) -> Any:
    import pandas as pd

    csv = tmp_path / conversion.CSV_FILE
    pd.DataFrame([source_row(row_id) for row_id in ids]).to_csv(csv, index=False)
    with zipfile.ZipFile(tmp_path / conversion.PNG_ZIP, "w") as images:
        for row_id in ids:
            images.writestr(f"formal_visual_png/{row_id}.png", PNG)

    def download(repo_id: str, name: str, **kwargs: Any) -> str:
        assert kwargs["revision"] == "rev" and kwargs["repo_type"] == "dataset"
        return str(tmp_path / name)

    return download


def test_prepare_drops_prompt_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    ids = ["nluds-9001", *sorted(PROMPT_EXAMPLE_IDS), "nluds-9002"]
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hub(tmp_path, ids))
    monkeypatch.setattr(conversion, "_hf_token", lambda: None)
    output = prepare_benchmark(Source("repo", "rev"), tmp_path / "rows.jsonl", variant="noexpr")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["verifier_metadata"]["source_id"] for row in rows] == ["nluds-9001", "nluds-9002"]
    assert rows[0]["verifier_metadata"]["gold_image"] == png_data_url(PNG)


def test_prepare_requires_every_prompt_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hub(tmp_path, ["nluds-9001"]))
    with pytest.raises(ValueError, match="Prompt-example rows"):
        list(conversion.iter_source_rows(Source("repo", "rev")))


def test_hf_token_comes_from_the_gym_config(monkeypatch: pytest.MonkeyPatch) -> None:
    import nemo_gym.config

    monkeypatch.setattr(nemo_gym.config, "get_global_config_dict", lambda: {nemo_gym.config.HF_TOKEN_KEY_NAME: ""})
    assert conversion._hf_token() is None
