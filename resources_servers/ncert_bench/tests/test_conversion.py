# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from typing import Any

import pytest

from .. import conversion
from ..conversion import (
    FAILURE_STRING,
    LANGUAGES,
    Source,
    build_content,
    build_rows,
    convert,
    image_data_url,
    load_source_rows,
    prepare_benchmark,
    resolve_languages,
    write_rows,
)


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


def _source(**overrides: Any) -> dict[str, Any]:
    row = {
        "id": "q1",
        "board": "CBSE",
        "class": "7",
        "medium": "English",
        "subject": "Science",
        "topic": "",
        "question_type": "true_or_false",
        "question": "The sun is a star.",
        "solution": "True",
        "metadata": json.dumps({"chapter": "Ch 1", "exercise": "Ex 1", "official_q_no": "3", "pdf_paths": []}),
    }
    for language in LANGUAGES[1:]:
        row[f"question_{language}_translation"] = f"{language}: The sun is a star."
        row[f"solution_{language}_translation"] = f"{language}: True"
    row.update(overrides)
    return row


def test_convert_builds_prompt_and_metadata() -> None:
    row = convert(_source(), "Tamil", "Tamil/q1", [])
    assert row["responses_create_params"]["input"] == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Tamil: The sun is a star."},
    ]
    task = row["verifier_metadata"]
    # The judge's reference is the source solution, not the translation.
    assert task["reference"] == "True"
    assert task["question"] == "Tamil: The sun is a star."
    assert (task["language"], task["grade"], task["source_id"], task["num_images"]) == ("Tamil", "7", "q1", 0)
    assert (task["chapter"], task["exercise"], task["official_q_no"]) == ("Ch 1", "Ex 1", "3")
    assert "topic" not in task and "pdf_paths" not in task


def test_convert_attaches_images_after_the_question() -> None:
    url = image_data_url(PNG)
    row = convert(_source(metadata=None, medium=None), "English", "English/q1", [url])
    assert row["responses_create_params"]["input"][-1]["content"] == [
        {"type": "input_text", "text": "The sun is a star."},
        {"type": "input_image", "image_url": url, "detail": "auto"},
    ]
    assert row["verifier_metadata"]["num_images"] == 1 and "medium" not in row["verifier_metadata"]


@pytest.mark.parametrize(
    ("overrides", "language", "kept"),
    [
        ({"question_Hindi_translation": None}, "Hindi", False),
        ({"question_Hindi_translation": f" {FAILURE_STRING} "}, "Hindi", False),
        ({"question_Hindi_translation": "   "}, "Hindi", False),
        ({"solution_Hindi_translation": None}, "Hindi", False),
        ({"solution_Hindi_translation": FAILURE_STRING}, "Hindi", False),
        # The original pipeline only dropped a missing or marked solution translation, not an empty one.
        ({"solution_Hindi_translation": ""}, "Hindi", True),
        # English reads the source columns and never drops a row for its solution.
        ({"solution": None}, "English", True),
        ({"solution": ""}, "English", True),
        ({"question": ""}, "English", False),
        ({"question": None}, "English", False),
        ({"question": FAILURE_STRING}, "English", False),
    ],
)
def test_row_selection_matches_original_pipeline(overrides: dict[str, Any], language: str, kept: bool) -> None:
    row = convert(_source(**overrides), language, f"{language}/q1", [])
    assert (row is not None) is kept
    if row is not None and overrides.get("solution", "x") is None:
        assert row["verifier_metadata"]["reference"] == ""


def test_build_rows_orders_by_language_and_suffixes_duplicates() -> None:
    sources = [_source(), _source(id="q2", question_Hindi_translation=None), _source()]
    rows = list(build_rows(sources, ["English", "Hindi"]))
    assert [row["verifier_metadata"]["task_id"] for row in rows] == [
        "English/q1",
        "English/q2",
        "English/q1~2",
        "Hindi/q1",
        "Hindi/q1~2",
    ]


def test_build_rows_inlines_question_images() -> None:
    rows = list(build_rows([_source(question_images=[{"bytes": PNG}])], ["English"]))
    content = rows[0]["responses_create_params"]["input"][-1]["content"]
    assert content[1]["image_url"] == image_data_url(PNG)


@pytest.mark.parametrize(
    ("data", "mime"),
    [
        (PNG, "image/png"),
        (b"\xff\xd8\xff\xe0rest", "image/jpeg"),
        (b"GIF89a....", "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
    ],
)
def test_image_data_url_keeps_original_bytes(data: bytes, mime: str) -> None:
    import base64

    url = image_data_url(data)
    header, payload = url.split(",", 1)
    assert header == f"data:{mime};base64" and base64.b64decode(payload) == data


def test_image_data_url_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="Unrecognized image format"):
        image_data_url(b"not an image")


def test_build_content_plain_text_without_images() -> None:
    assert build_content("question", []) == "question"


def test_resolve_languages() -> None:
    assert resolve_languages(None) == list(LANGUAGES)
    assert resolve_languages("hindi, english") == ["English", "Hindi"]
    assert resolve_languages(["Tamil", "ODIYA"]) == ["Odiya", "Tamil"]
    with pytest.raises(ValueError, match="Unknown or empty"):
        resolve_languages(["Klingon"])
    with pytest.raises(ValueError, match="Unknown or empty"):
        resolve_languages("")


def test_write_rows(tmp_path: Path) -> None:
    rows = list(build_rows([_source()], ["English", "Hindi"]))
    output = tmp_path / "out" / "bench.jsonl"
    assert write_rows(rows, output) == {"English": 1, "Hindi": 1}
    assert [json.loads(line)["verifier_metadata"]["task_id"] for line in output.read_text().splitlines()] == [
        "English/q1",
        "Hindi/q1",
    ]
    with pytest.raises(ValueError, match="Duplicate task_id"):
        write_rows(rows + rows[:1], output)
    with pytest.raises(ValueError, match="No rows"):
        write_rows([], tmp_path / "empty.jsonl")
    assert not (tmp_path / "empty.jsonl").exists()
    assert len(output.read_text().splitlines()) == 2  # a failed write leaves the previous file intact


def test_load_source_rows_reads_the_pinned_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "all").mkdir()
    pq.write_table(pa.Table.from_pylist([_source()]), tmp_path / "all" / "data-00000-of-00001.parquet")
    calls = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    source = Source(repo_id="org/data", revision="abc", parquet_glob="all/*.parquet")
    rows = load_source_rows(source, token="tok")
    assert [row["id"] for row in rows] == ["q1"]
    assert calls == [
        ("org/data", {"repo_type": "dataset", "revision": "abc", "token": "tok", "allow_patterns": ["all/*.parquet"]})
    ]
    with pytest.raises(ValueError, match="No files match"):
        load_source_rows(Source(repo_id="org/data", revision="abc", parquet_glob="none/*.parquet"))


def test_prepare_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(conversion, "load_source_rows", lambda source, token: [_source(), _source(id="q2")])
    monkeypatch.setattr(conversion, "_hf_token", lambda: None)
    output = prepare_benchmark(Source("org/data", "abc", "all/*.parquet"), tmp_path / "b.jsonl", languages="Hindi")
    assert len(output.read_text().splitlines()) == 2
    assert "Wrote 2 rows" in capsys.readouterr().out


def test_hf_token_comes_from_gym_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_gym.config.get_global_config_dict", lambda: {"hf_token": "secret"})
    assert conversion._hf_token() == "secret"
    monkeypatch.setattr("nemo_gym.config.get_global_config_dict", lambda: {})
    assert conversion._hf_token() is None
