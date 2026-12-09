# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest

from ..app import (
    TutorReplyResourcesServer,
    answer_text,
    parse_final_answer,
    parse_first_int,
    parse_last_number,
    parse_yes_no,
    positive_f1,
    socratic_bleu,
    truncate_at_stop,
)


def _body(*items: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(response=SimpleNamespace(output=list(items)))


def _message(content: object) -> SimpleNamespace:
    return SimpleNamespace(type="message", role="assistant", content=content)


def test_answer_text_skips_reasoning_items_and_reads_parts() -> None:
    body = _body(
        SimpleNamespace(type="reasoning", role=None, content="Problem: hidden"),
        _message("first"),
        _message([SimpleNamespace(text="second"), SimpleNamespace(text=None)]),
    )
    assert answer_text(body) == "first\nsecond"


def test_answer_text_drops_closed_and_unclosed_think_blocks() -> None:
    assert answer_text(_body(_message("<think>a</think>b"))) == "b"
    assert answer_text(_body(_message("scratch</think> answer"))) == "answer"


def test_truncate_at_stop_cuts_at_earliest_stop() -> None:
    assert truncate_at_stop("Hint here.\n\nStudent: ok Teacher: x", ["Student:", "\n\n", "Teacher:"]) == "Hint here."
    assert truncate_at_stop("no stops", None) == "no stops"
    assert truncate_at_stop("", ["x"]) == ""


def test_number_parsers_follow_the_harness() -> None:
    assert parse_last_number("It is 3.5 then 26") == "26"
    assert parse_last_number("none") is None
    assert parse_final_answer("Final Answer: -1,200 then 7") == "-1,200"
    assert parse_final_answer("final answer: 9 and $1,000") == "1,000"
    assert parse_final_answer("nothing") is None


def test_label_parsers_follow_the_harness() -> None:
    assert parse_yes_no(" YES ") == "Yes"
    assert parse_yes_no("Not quite") == "No"
    assert parse_yes_no("???") == "Yes"
    assert parse_first_int("Step 03 and 4") == "3"
    assert parse_first_int("none") == "0"


def test_socratic_bleu_takes_best_line() -> None:
    refs = ["How many eggs does Janet sell?"]
    assert socratic_bleu("unrelated words here\nHow many eggs does Janet sell?", refs) == pytest.approx(1.0)
    assert socratic_bleu("zzz", refs) < 0.1


def test_positive_f1() -> None:
    pairs = [("Yes", "Yes"), ("Yes", "No"), ("No", "Yes"), ("No", "No")]
    assert positive_f1(pairs, "Yes") == pytest.approx(0.5)
    assert positive_f1([("No", "No")], "Yes") == 0.0


def _verify(**row: object) -> object:
    from ..app import TutorReplyVerifier, TutorReplyVerifyRequest

    text = row.pop("text")
    request = TutorReplyVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": "q"},
            "response": {
                "id": "r",
                "created_at": 0,
                "model": "m",
                "object": "response",
                "output": [
                    {
                        "id": "m",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
                "parallel_tool_calls": False,
                "tool_choice": "none",
                "tools": [],
            },
            **row,
        }
    )
    return asyncio.run(TutorReplyVerifier().verify(request))


def test_verify_records_answer_and_scores() -> None:
    out = _verify(text="Hint.\n\nStudent: hi", task="t", score_mode="none", stop=["\n\n"])
    assert out.answer == "Hint." and out.reward == 0.0
    assert out.scores == {"empty_answer": 0.0, "answer_chars": 5.0}
    out = _verify(text="", task="t", score_mode="last_number", expected_answer="3")
    assert out.reward == 0.0 and out.scores["empty_answer"] == 1.0 and out.extracted_answer is None


def test_verify_rejects_bad_rows() -> None:
    with pytest.raises(ValueError, match="references"):
        _verify(text="x", task="t", score_mode="socratic_bleu")
    with pytest.raises(ValueError, match="not a number"):
        _verify(text="1", task="t", score_mode="final_answer", expected_answer="abc")


def test_compute_metrics_averages_scores_and_reports_f1() -> None:
    server = TutorReplyResourcesServer.model_construct()
    rows = [
        {
            "task": "c",
            "score_mode": "yes_no",
            "expected_answer": "Yes",
            "extracted_answer": "Yes",
            "scores": {"accuracy": 1.0},
        },
        {
            "task": "c",
            "score_mode": "yes_no",
            "expected_answer": "No",
            "extracted_answer": "Yes",
            "scores": {"accuracy": 0.0},
        },
        {"task": "g", "score_mode": "none", "scores": {"empty_answer": 1.0}},
    ]
    out = server.compute_metrics([rows[:2], rows[2:]])
    assert out["c/n"] == 2 and out["c/accuracy"] == 0.5
    assert out["c/f1"] == pytest.approx(2 / 3)
    assert out["g/empty_answer"] == 1.0 and "g/f1" not in out
    key = server.get_key_metrics({**out, "c/answer_chars": 3.0})
    assert "c/f1" in key and "c/answer_chars" not in key


def test_knowledge_f1_uses_spacy_tokens_without_stop_words() -> None:
    from ..app import knowledge_f1, spacy_tokens

    assert spacy_tokens("The cat, and a Dog!") == ["cat", "dog"]
    assert knowledge_f1("the cat sat", "a cat sat down") == pytest.approx(1.0)
    assert knowledge_f1("", "cat") == 0.0


def test_reference_overlap_scores_and_corpus_bleu() -> None:
    out = _verify(
        text="How many spoons did Julia buy?\nStudent: four",
        task="mathdial/seen",
        score_mode="reference_overlap",
        references=["How many spoons did Julia buy?"],
        knowledge="Julia bought spoons.",
        stop=["Student:"],
    )
    assert out.answer == "How many spoons did Julia buy?"
    assert out.scores["sbleu_sentence"] == pytest.approx(1.0) and out.reward == pytest.approx(1.0)
    assert 0 < out.scores["kf1"] <= 1
    with pytest.raises(ValueError, match="knowledge"):
        _verify(text="x", task="t", score_mode="reference_overlap", references=["y"])

    server = TutorReplyResourcesServer.model_construct()
    rows = [
        {
            "task": "mathdial/seen",
            "score_mode": "reference_overlap",
            "answer": "a b c d",
            "references": ["a b c d"],
            "scores": {"kf1": 1.0},
        },
        {
            "task": "mathdial/unseen",
            "score_mode": "reference_overlap",
            "answer": "w x y z",
            "references": ["q r s t"],
            "scores": {"kf1": 0.0},
        },
    ]
    metrics = server.compute_metrics([rows])
    assert metrics["mathdial/seen/sbleu"] == pytest.approx(1.0)
    assert metrics["mathdial/unseen/sbleu"] == 0.0
    assert metrics["mathdial/all/n"] == 2 and metrics["mathdial/all/kf1"] == 0.5
    assert 0 < metrics["mathdial/all/sbleu"] < 1
