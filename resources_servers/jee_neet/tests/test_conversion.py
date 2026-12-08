# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import os
import stat
from pathlib import Path

import pytest

from .. import conversion
from ..conversion import (
    LANGUAGES,
    Source,
    build_content,
    build_rows,
    convert,
    has_image,
    image_data_url,
    load_source_rows,
    prepare_benchmark,
    resolve_languages,
    write_rows,
)
from ..task_data import TaskData


PNG = b"\x89PNG\r\n\x1a\n" + b"png-body"
JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-body"


def option_row(**overrides) -> dict:
    row = {
        "question_id": "JEEA-0007",
        "exam": "JEE_ADVANCED",
        "subject": "Chemistry",
        "year": "2025",
        "question_type": "msq",
        "answer": [2, 0],
        "question_images": [],
        "option_images": [],
        "solution_images": [{"bytes": PNG, "path": None}],
        "metadata": json.dumps({"paper": "P1", "section": "Chemistry", "marks": 4.0, "negative_marks": 1.0}),
    }
    for language in LANGUAGES:
        row[f"{language}_question"] = f"{language} question?"
        row[f"{language}_options"] = [f"{language} {letter}" for letter in "ABCD"]
    row.update(overrides)
    return row


def numerical_row(**overrides) -> dict:
    row = {
        "question_id": "JEEA-1401",
        "exam": "JEE_ADVANCED",
        "subject": "Chemistry",
        "year": "2022",
        "answer_min": 90.39,
        "answer_max": 90.39,
        "question_images": [],
        "solution_images": [],
        "metadata": None,
    }
    for language in LANGUAGES:
        row[f"{language}_question"] = f"{language} value is ____."
    row.update(overrides)
    return row


def urls(row: dict) -> dict[str, list[str]]:
    return {
        "Q": [image_data_url(image["bytes"]) for image in row.get("question_images") or []],
        "O": [image_data_url(image["bytes"]) for image in row.get("option_images") or []],
    }


def test_image_data_url_detects_formats() -> None:
    assert image_data_url(PNG) == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert image_data_url(JPEG).startswith("data:image/jpeg;base64,")
    assert image_data_url(b"GIF89a....").startswith("data:image/gif;base64,")
    assert image_data_url(b"RIFF\x00\x00\x00\x00WEBPVP8 ").startswith("data:image/webp;base64,")
    with pytest.raises(ValueError, match="Unrecognized image format"):
        image_data_url(b"BM not supported")


def test_option_row_without_images_is_plain_text() -> None:
    row = option_row()
    converted = convert(row, "mcq", "hindi", urls(row))
    content = converted["responses_create_params"]["input"][0]["content"]
    assert isinstance(content, str)
    assert "hindi question?\n\n(A) hindi A\n(B) hindi B\n(C) hindi C\n(D) hindi D\n\n" in content
    assert content.startswith("Answer the following question. One or more of the options may be correct.")
    assert content.endswith("e.g. \\boxed{B} or \\boxed{A,C}.")
    metadata = converted["verifier_metadata"]
    assert metadata["task_id"] == "hindi/JEEA-0007"
    assert metadata["expected_options"] == ["A", "C"]
    assert metadata["question_type"] == "msq"
    # Solution images are never shown to the model, so they do not make a row an image row.
    assert metadata["image_subset"] == "text_only"
    assert (metadata["paper"], metadata["marks"], metadata["negative_marks"]) == ("P1", 4.0, 1.0)
    TaskData.model_validate(metadata)


def test_images_are_inserted_at_their_tags() -> None:
    row = option_row(
        english_question="Look: <image 1> and <image 2>",
        english_options=["<image 1>", "text", "<image 2>", "both <image 1>"],
        question_images=[{"bytes": PNG}, {"bytes": JPEG}],
        option_images=[{"bytes": JPEG}, {"bytes": PNG}],
    )
    image_urls = urls(row)
    content = convert(row, "mcq", "english", image_urls)["responses_create_params"]["input"][0]["content"]
    kinds = [(part["type"], part.get("text") or part["image_url"]) for part in content]
    q1, q2 = image_urls["Q"]
    o1, o2 = image_urls["O"]
    assert kinds[1:] == [
        ("input_image", q1),
        ("input_text", " and "),
        ("input_image", q2),
        ("input_text", "\n\n(A) "),
        ("input_image", o1),
        ("input_text", "\n(B) text\n(C) "),
        ("input_image", o2),
        ("input_text", "\n(D) both "),
        ("input_image", o1),
        (
            "input_text",
            "\n\nPut the letter(s) of your final answer within \\boxed{}, e.g. \\boxed{B} or \\boxed{A,C}.",
        ),
    ]
    assert kinds[0][1].endswith("Select all the correct options.\n\nLook: ")
    assert all(part["detail"] == "high" for part in content if part["type"] == "input_image")


def test_adjacent_images_have_no_empty_text_between() -> None:
    content = build_content("\x00Q1\x00\x00Q2\x00", {"Q": ["u1", "u2"], "O": []})
    assert content == [
        {"type": "input_image", "image_url": "u1", "detail": "high"},
        {"type": "input_image", "image_url": "u2", "detail": "high"},
    ]


def test_out_of_range_image_tag_is_rejected() -> None:
    row = option_row(english_question="<image 2>", question_images=[{"bytes": PNG}])
    with pytest.raises(ValueError, match="<image 2> but only 1 image"):
        convert(row, "mcq", "english", urls(row))


def test_numerical_row() -> None:
    row = numerical_row(english_question="Find <image 1> ____.", question_images=[{"bytes": PNG}])
    converted = convert(row, "numerical", "english", urls(row))
    content = converted["responses_create_params"]["input"][0]["content"]
    assert content[0]["text"] == "Answer the following question. The answer is a numerical value.\n\nFind "
    assert content[-1]["text"].endswith("Put your final numerical answer within \\boxed{}.")
    metadata = converted["verifier_metadata"]
    assert (metadata["question_type"], metadata["answer_min"], metadata["answer_max"]) == ("nat", 90.39, 90.39)
    assert metadata["image_subset"] == "with_image"
    assert "paper" not in metadata  # metadata fields are copied only when the source has them


def test_wrong_option_count_and_unknown_subset_are_rejected() -> None:
    row = option_row(english_options=["a", "b", "c"])
    with pytest.raises(ValueError, match="expected 4 options"):
        convert(row, "mcq", "english", urls(row))
    with pytest.raises(ValueError, match="Unknown subset"):
        convert(option_row(), "other", "english", urls(option_row()))


def test_has_image() -> None:
    assert not has_image(option_row())
    assert has_image(option_row(question_images=[{"bytes": PNG}]))
    assert has_image(option_row(option_images=[{"bytes": PNG}]))
    assert not has_image(numerical_row())


def test_build_rows_orders_by_language_and_drops_image_rows_when_text_only() -> None:
    sources = [
        ("mcq", option_row()),
        ("mcq", option_row(question_id="JEEA-0008", question_images=[{"bytes": PNG}], english_question="<image 1>")),
        ("numerical", numerical_row()),
    ]
    rows = list(build_rows(sources, ["english", "urdu"], text_only=False))
    assert [row["verifier_metadata"]["task_id"] for row in rows] == [
        "english/JEEA-0007", "english/JEEA-0008", "english/JEEA-1401",
        "urdu/JEEA-0007", "urdu/JEEA-0008", "urdu/JEEA-1401",
    ]  # fmt: skip
    text_rows = list(build_rows(sources, ["english"], text_only=True))
    assert [row["verifier_metadata"]["task_id"] for row in text_rows] == ["english/JEEA-0007", "english/JEEA-1401"]


@pytest.mark.parametrize(
    ("languages", "expected"),
    [
        (None, list(LANGUAGES)),
        (["hindi", "english"], ["english", "hindi"]),
        ("urdu, tamil", ["tamil", "urdu"]),
    ],
)
def test_resolve_languages(languages, expected) -> None:
    assert resolve_languages(languages) == expected


@pytest.mark.parametrize("languages", [["klingon"], [], ""])
def test_resolve_languages_rejects_unknown_or_empty(languages) -> None:
    with pytest.raises(ValueError, match="Unknown or empty languages"):
        resolve_languages(languages)


def test_write_rows_is_atomic_and_world_readable(tmp_path: Path) -> None:
    output = tmp_path / "out" / "rows.jsonl"
    rows = list(build_rows([("mcq", option_row())], ["english", "hindi"], text_only=False))
    assert write_rows(rows, output) == 2
    assert [json.loads(line)["verifier_metadata"]["task_id"] for line in output.read_text().splitlines()] == [
        "english/JEEA-0007",
        "hindi/JEEA-0007",
    ]
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(output.stat().st_mode) == 0o666 & ~umask

    with pytest.raises(ValueError, match="Duplicate task_id"):
        write_rows(rows + rows[:1], output)
    with pytest.raises(ValueError, match="No rows"):
        write_rows([], output)
    # A failed write leaves the earlier file in place and no temporary files behind.
    assert len(output.read_text().splitlines()) == 2
    assert sorted(path.name for path in output.parent.iterdir()) == ["rows.jsonl"]


def write_snapshot(root: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "data" / "mcq").mkdir(parents=True)
    (root / "data" / "numerical").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([option_row(question_id="JEEA-0009"), option_row()]),
        root / "data" / "mcq" / "chemistry-00000-of-00001.parquet",
    )
    pq.write_table(pa.Table.from_pylist([numerical_row()]), root / "data" / "numerical" / "x.parquet")


def test_load_source_rows_and_prepare_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    snapshot = tmp_path / "snapshot"
    write_snapshot(snapshot)
    calls = []

    def fake_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    monkeypatch.setattr(conversion, "_hf_token", lambda: "token-from-config")
    source = Source(repo_id="org/bench", revision="abc123")

    rows = load_source_rows(source, token=None)
    assert [(subset, row["question_id"]) for subset, row in rows] == [
        ("mcq", "JEEA-0007"),
        ("mcq", "JEEA-0009"),
        ("numerical", "JEEA-1401"),
    ]

    output = tmp_path / "prepared.jsonl"
    assert prepare_benchmark(source, output, languages=["english"], text_only=True) == output
    assert len(output.read_text().splitlines()) == 3
    assert calls[-1] == (
        "org/bench",
        {"repo_type": "dataset", "revision": "abc123", "token": "token-from-config", "allow_patterns": ["data/*"]},
    )


def test_load_source_rows_rejects_empty_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, **kwargs: str(tmp_path))
    with pytest.raises(ValueError, match="No parquet files"):
        load_source_rows(Source(repo_id="org/bench", revision="abc123"))


def icb_row(**overrides) -> dict:
    row = option_row(question_id="ICB-0092", exam="GATE_CE", domain="General aptitude & reasoning")
    for key in ("subject", "year", "solution_images"):
        row.pop(key)
    row.update(
        in_icb_hard=True,
        english_language_question=True,
        metadata=json.dumps({"year": "2011", "paper": "GATE CE 2011", "answer_raw": "B"}),
    )
    row.update(overrides)
    return row


def test_icb_row_fields() -> None:
    row = icb_row()
    metadata = convert(row, "mcq", "hindi", urls(row))["verifier_metadata"]
    assert metadata["domain"] == "General aptitude & reasoning"
    assert "subject" not in metadata
    assert metadata["difficulty_tier"] == "hard"
    assert metadata["english_language_question"] is True
    assert metadata["year"] == "2011"  # ICB keeps the year inside metadata
    assert (metadata["paper"], metadata["answer_raw"]) == ("GATE CE 2011", "B")
    assert "marks" not in metadata
    TaskData.model_validate(metadata)
    standard = convert(icb_row(in_icb_hard=False), "mcq", "hindi", urls(row))["verifier_metadata"]
    assert standard["difficulty_tier"] == "standard"


def test_jee_rows_carry_no_icb_fields() -> None:
    metadata = convert(option_row(), "mcq", "english", urls(option_row()))["verifier_metadata"]
    assert not {"domain", "difficulty_tier", "english_language_question", "answer_raw"} & set(metadata)
    assert metadata["subject"] == "Chemistry"
    assert metadata["year"] == "2025"


def test_load_source_rows_filters_by_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "data" / "mcq").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([icb_row(question_id="ICB-0002")]), tmp_path / "data/mcq/icb-00000.parquet")
    pq.write_table(
        pa.Table.from_pylist([icb_row(question_id="ICB-0001")]), tmp_path / "data/mcq/icb_hard-00000.parquet"
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, **kwargs: str(tmp_path))

    def ids(split):
        return [row["question_id"] for _, row in load_source_rows(Source("org/icb", "rev", split=split))]

    assert ids("icb") == ["ICB-0002"]  # "icb-*" must not also match "icb_hard-*"
    assert ids("icb_hard") == ["ICB-0001"]
    assert ids(None) == ["ICB-0001", "ICB-0002"]
    with pytest.raises(ValueError, match="split missing"):
        ids("missing")
