# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import csv
import json
import random
from pathlib import Path
from typing import Any

import pytest

from .. import conversion
from ..conversion import (
    DRAWS_PER_SUBSTANDARD,
    EXAMPLE_TEMPLATE,
    STEM_COLUMNS,
    Source,
    build_rows,
    draw_examples,
    format_example,
    load_source_rows,
    prepare_benchmark,
    read_stem,
    substandard_id,
    write_rows,
)
from ..interest_topics import INTEREST_TOPICS, SOURCE_TOPICS


def _stem() -> list[dict[str, str]]:
    """Two grade-5 substandards (A: 9 problems, B: 2 problems) and one grade-3 substandard (8 problems)."""
    rows = []
    for index in range(9):
        rows.append(_row(f"A question {index}?", "5", "5.CE.1:\nb) Solve {x}.\nc) Interpret.", "1. Division"))
    for index in range(2):
        rows.append(_row(f"B question {index}?", "5", "5.MG.2:\ng) Area.", "1. Area"))
    for index in range(8):
        rows.append(_row(f"C question {index}?", "3", "3.CE.1:\ne) Add.", "1. Addition"))
    return rows


def _row(question: str, grade: str, substandard: str, topic: str) -> dict[str, str]:
    return {
        "question": question,
        "solution": f"Solve it.\nThe final answer is {len(question)}.",
        "grade": grade,
        "math_topic": topic,
        "standard": substandard.split(":")[0] + " The student will ...",
        "substandard": substandard,
    }


def test_substandard_id_adds_item_letters() -> None:
    assert substandard_id("5.CE.1:\nb) Solve.\n   i) sums\nc) Interpret.") == "5.CE.1bc"
    assert substandard_id("5.MG.2:\ng) Area.") == "5.MG.2g"


def test_draw_examples_follows_generate_py() -> None:
    stem = _stem()
    rng = random.Random(0)
    picked = draw_examples(rng, stem, stem[0]["substandard"])
    assert 1 <= len(picked) <= 8 and all(stem[index]["substandard"] == stem[0]["substandard"] for index in picked)
    assert len(set(picked)) == len(picked)  # duplicates are skipped, not redrawn

    # B has 2 problems: 6 top-up draws from same-grade substandards first, then 2 draws from B.
    rng = random.Random(0)
    reference = random.Random(0)
    picked = draw_examples(rng, stem, "5.MG.2:\ng) Area.")
    others = [
        index for index, row in enumerate(stem) if row["substandard"] != "5.MG.2:\ng) Area." and row["grade"] == "5"
    ]
    own = [9, 10]
    expected: list[int] = []
    for pool, count in ((others, 6), (own, 2)):
        for _ in range(count):
            index = pool[reference.randint(0, len(pool) - 1)]
            if index not in expected:
                expected.append(index)
    assert picked == expected
    assert all(stem[index]["grade"] == "5" for index in picked)  # the grade-3 problem is never a top-up


def test_rows_use_the_paper_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    rows = list(build_rows(_stem(), "standard"))
    assert len(rows) == 3 * DRAWS_PER_SUBSTANDARD
    assert [row["verifier_metadata"]["task_id"] for row in rows[:3]] == [
        "standard/5.CE.1bc/0",
        "standard/5.MG.2g/0",
        "standard/3.CE.1e/0",
    ]
    first = rows[0]
    metadata = first["verifier_metadata"]
    assert set(first["responses_create_params"]) == {"input"}  # no pinned sampling
    (message,) = first["responses_create_params"]["input"]
    content = message["content"]
    assert message["role"] == "user"
    assert content.startswith("You are an experienced teacher tasked with writing word problems")
    assert "Write a new question based on the grade level" in content
    assert content.endswith("Grade: 5\n    \nMath Topic(s): \n1. Division\n    \nQuestion: ")
    assert 'make sure to write "Question:" followed by your question and "Solution:\n" followed' in content
    assert "Solve {x}." not in content  # the substandard text is not shown; the math topic is
    for question, index in zip(metadata["example_questions"], metadata["example_source_rows"], strict=True):
        assert format_example(_stem()[index]) in content and _stem()[index]["question"] == question
    assert (metadata["grade"], metadata["standard"], metadata["topic"]) == (5, "5.CE.1", None)


def test_interest_rows_share_the_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    standard = list(build_rows(_stem(), "standard"))
    interests = list(build_rows(_stem(), "interests"))
    for plain, topical in zip(standard, interests, strict=True):
        topic = topical["verifier_metadata"]["topic"]
        assert topic in INTEREST_TOPICS
        assert topical["verifier_metadata"]["example_source_rows"] == plain["verifier_metadata"]["example_source_rows"]
        assert topical["responses_create_params"]["input"][0]["content"] == plain["responses_create_params"]["input"][
            0
        ]["content"].replace("Write a new question based on", f"Write a new question about {topic} based on")
    assert interests[0]["verifier_metadata"]["task_id"] == "interests/5.CE.1bc/0"


def test_duplicate_substandard_ids_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    stem = _stem() + [_row("D?", "5", "5.CE.1:\nb) Other.\nc) Text.", "1. X")]
    with pytest.raises(ValueError, match="not unique"):
        list(build_rows(stem, "standard"))


def test_top_up_needs_another_substandard_of_the_grade() -> None:
    stem = [_row("Only?", "4", "4.MG.1:\na) Measure.", "1. Measure")]
    with pytest.raises(ValueError, match="no other grade 4 substandard"):
        draw_examples(random.Random(0), stem, stem[0]["substandard"])


def test_interest_topics_are_the_sources_deduplicated_list() -> None:
    assert (len(SOURCE_TOPICS), len(INTEREST_TOPICS)) == (202, 188)
    assert INTEREST_TOPICS[:3] == ["Superman", "Batman", "Wonder Woman"] and "Dinosaurs" in INTEREST_TOPICS


def test_example_template_is_verbatim() -> None:
    assert EXAMPLE_TEMPLATE == (
        "Grade: {grade}\n    \nMath Topic(s): \n{math_topic}\n\nQuestion: {question}\n    \nSolution:\n{solution}"
    )


def _write_csv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...] = STEM_COLUMNS) -> None:
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def test_read_stem(tmp_path: Path) -> None:
    path = tmp_path / "stem.csv"
    _write_csv(path, _stem())
    assert read_stem(path) == _stem()
    _write_csv(path, [{"question": "q"}], columns=("question",))
    with pytest.raises(ValueError, match="expected columns"):
        read_stem(path)


def test_load_source_rows_downloads_the_pinned_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_csv(tmp_path / "stem.csv", _stem())
    calls: list[tuple[Any, ...]] = []

    def fake_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        calls.append((repo_id, filename, kwargs))
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    assert load_source_rows(Source("org/ds", "abc", "stem.csv"), token=None) == _stem()
    assert calls[0][:2] == ("org/ds", "stem.csv") and calls[0][2]["revision"] == "abc"
    assert calls[0][2]["repo_type"] == "dataset"


def test_write_rows_validates_and_replaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    output = tmp_path / "out" / "rows.jsonl"
    rows = list(build_rows(_stem(), "standard"))[:2]
    assert write_rows(rows, output) == 2
    assert [json.loads(line)["verifier_metadata"]["task_id"] for line in output.read_text().splitlines()] == [
        "standard/5.CE.1bc/0",
        "standard/5.MG.2g/0",
    ]
    with pytest.raises(ValueError, match="Duplicate task_id"):
        write_rows([rows[0], rows[0]], output)
    with pytest.raises(ValueError, match="No rows"):
        write_rows([], output)
    assert len(output.read_text().splitlines()) == 2  # a failed write leaves the previous file
    assert list(output.parent.glob("*.tmp")) == []


def test_prepare_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    monkeypatch.setattr(conversion, "load_source_rows", lambda source, token: _stem())
    monkeypatch.setattr(conversion, "_hf_token", lambda: None)
    output = prepare_benchmark(Source("org/ds", "abc", "stem.csv"), tmp_path / "rows.jsonl", variant="interests")
    assert len(output.read_text().splitlines()) == 3 * DRAWS_PER_SUBSTANDARD
