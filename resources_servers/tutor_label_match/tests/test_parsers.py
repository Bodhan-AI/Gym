# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from ..app import (
    NO_PREDICTION,
    TutorLabelMatchResourcesServer,
    TutorLabelMatchVerifier,
    TutorLabelMatchVerifyRequest,
    _answer_text,
    count_verdicts,
    grade_verdict_list,
    parse_first_line_step,
    parse_last_label,
    parse_last_line_step,
    parse_misconception_id,
    parse_verdict_int,
    parse_verdict_list,
)


def _body(*items: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(response=SimpleNamespace(output=list(items)))


def _message(content: object) -> SimpleNamespace:
    return SimpleNamespace(type="message", role="assistant", content=content)


def test_answer_text_reads_string_and_part_contents_and_skips_reasoning_items() -> None:
    body = _body(
        SimpleNamespace(type="reasoning", role=None, content="hidden thoughts"),
        _message("first part"),
        _message([SimpleNamespace(text="second part"), SimpleNamespace(text=None)]),
    )
    assert _answer_text(body) == "first part\nsecond part"


def test_answer_text_drops_closed_and_unclosed_think_blocks() -> None:
    assert _answer_text(_body(_message("<think>scratch</think>Verdict: 2"))) == "Verdict: 2"
    # A reasoning parser that did not split the thinking leaves only a closing tag behind.
    assert _answer_text(_body(_message("scratch work\n</think>\nVerdict: 3"))) == "Verdict: 3"


def test_verdict_list_reads_like_hard2verify() -> None:
    # Split on commas only; a part containing "yes" is 1, else one containing "no" is 0, else unreadable.
    assert parse_verdict_list("Verdict: yes, **, no, maybe.") == ["1", NO_PREDICTION, "0", NO_PREDICTION]
    assert parse_verdict_list("Verdict: yes no yes") == ["1"]
    # Only the last Verdict line counts; no Verdict line is one unreadable part.
    assert parse_verdict_list("Verdict: no\nReasoning: ...\nVerdict: yes,yes") == ["1", "1"]
    assert parse_verdict_list("no verdict line at all") == [NO_PREDICTION]
    assert count_verdicts("Verdict: yes, maybe, no") == 2


def test_verdict_int_needs_exactly_minus_one_or_a_plain_number() -> None:
    assert parse_verdict_int("Reasoning only") == NO_PREDICTION
    assert parse_verdict_int("Verdict: -1") == "-1"
    assert parse_verdict_int("Verdict: 3") == "3"
    # As in the authors' parser: anything around the number makes the verdict unreadable.
    assert parse_verdict_int("Verdict: 3.") == NO_PREDICTION
    assert parse_verdict_int("Verdict: step 3") == NO_PREDICTION


def test_grading_fills_missing_and_unreadable_steps_with_the_wrong_label() -> None:
    gold = ["1", "0", "1", "1"]
    # Too few verdicts: the solution verdict uses only those given; missing steps become wrong labels.
    assert grade_verdict_list(gold, ["1", "1"]) == (["1", "1", "0", "0"], "1")
    # An unreadable part becomes the wrong label first, and then counts for the solution verdict.
    assert grade_verdict_list(gold, ["1", NO_PREDICTION, "1", "1"]) == (["1", "1", "1", "1"], "1")
    assert grade_verdict_list(gold, [NO_PREDICTION, "0", "1", "1"]) == (["0", "0", "1", "1"], "0")
    # Extra verdicts are dropped before the solution verdict is read.
    assert grade_verdict_list(["1", "1"], ["1", "1", "0"]) == (["1", "1"], "1")


def _h2v_request(text: str, gold: str) -> TutorLabelMatchVerifyRequest:
    response = {
        "id": "r", "created_at": 0, "model": "m", "object": "response", "parallel_tool_calls": False,
        "tool_choice": "none", "tools": [],
        "output": [{"id": "o", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
    }  # fmt: skip
    return TutorLabelMatchVerifyRequest(
        responses_create_params={"input": "q"}, response=response, expected_answer=gold,
        parse_mode="verdict_list", task="h2v", positive_label="1", reask_input=[{"role": "user", "content": "r"}],
    )  # fmt: skip


def test_verify_flags_a_reask_when_the_verdict_count_is_wrong() -> None:
    import asyncio

    short = asyncio.run(TutorLabelMatchVerifier().verify(_h2v_request("Verdict: yes, yes", "1,0,1")))
    assert short.reask is True
    assert short.extracted_answer == "1,1"
    assert short.label_pairs["h2v"] == [["1", "1"], ["0", "1"], ["1", "0"]]
    assert short.label_pairs["h2v/response"] == [["0", "1"]]
    assert short.reward == 1 / 3

    right = asyncio.run(TutorLabelMatchVerifier().verify(_h2v_request("Verdict: yes, no, yes", "1,0,1")))
    assert right.reask is False and right.reward == 1.0


def test_first_line_step_skips_blank_lines_and_reads_no_as_zero() -> None:
    assert parse_first_line_step("\n\n  3\nlater 5") == "3"
    assert parse_first_line_step("\nNo, the solution is correct.") == "0"
    assert parse_first_line_step("Step two is wrong") == NO_PREDICTION
    assert parse_first_line_step("   \n  ") == NO_PREDICTION


def test_last_line_step_reads_the_last_non_empty_line() -> None:
    assert parse_last_line_step("The first error occurs in Step 2.\n\nA: 2\n") == "2"
    assert parse_last_line_step("Step 4 looks wrong.\n\n4") == "4"
    assert parse_last_line_step("Reasoning...\nNo error.") == "0"
    assert parse_last_line_step("Reasoning only") == NO_PREDICTION


def test_last_label_and_misconception_id_without_a_match() -> None:
    assert parse_last_label("nothing here", ["Correct", "Incorrect"], case_sensitive=True) == NO_PREDICTION
    assert parse_misconception_id("no id given") == NO_PREDICTION
    assert parse_misconception_id("1, MaE 7") == "MaE07"


def test_key_metrics_keep_scores_and_mean_reward_only() -> None:
    metrics = {
        "t/accuracy": 0.5,
        "t/macro_f1": 0.4,
        "t/balanced_f1": 0.3,
        "t/balanced_accuracy": 0.6,
        "t/positive_f1": 0.2,
        "t/n": 10.0,
        "t/no_answer": 0.1,
        "mean/reward": 0.5,
    }
    key = TutorLabelMatchResourcesServer.get_key_metrics(None, metrics)
    assert set(key) == {
        "t/accuracy",
        "t/macro_f1",
        "t/balanced_f1",
        "t/balanced_accuracy",
        "t/positive_f1",
        "mean/reward",
    }
    assert "mean/reward" not in TutorLabelMatchResourcesServer.get_key_metrics(None, {"t/accuracy": 1.0})


def test_parse_json_option_reads_first_value_quoted_or_not() -> None:
    from ..app import parse_json_option

    options = ["a", "b", "c"]
    assert parse_json_option('[{"answer": 1, "reason": "x"}, {"answer": 2}]', "answer", options) == "b"
    assert parse_json_option("[{'answer': '2'}]", "answer", options) == "c"
    assert parse_json_option('[{"answer": 7}]', "answer", options) == NO_PREDICTION
    assert parse_json_option('[{"answer": #}]', "answer", options) == NO_PREDICTION


def test_json_options_scores_each_field_in_its_own_group() -> None:
    import asyncio

    request = TutorLabelMatchVerifyRequest.model_validate(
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
                        "content": [
                            {"type": "output_text", "text": '[{"strategy": 1, "intention": 0}]', "annotations": []}
                        ],
                    }
                ],
                "parallel_tool_calls": False,
                "tool_choice": "none",
                "tools": [],
            },
            "expected_answer": "",
            "parse_mode": "json_options",
            "task": "bridge",
            "option_fields": [
                {"key": "strategy", "group": "strategy", "options": ["s0", "s1"], "gold": "s1"},
                {"key": "intention", "group": "intention", "options": ["i0", "i1"], "gold": "free_text"},
            ],
        }
    )
    out = asyncio.run(TutorLabelMatchVerifier().verify(request))
    assert out.reward == 0.5
    assert out.label_pairs == {"bridge/strategy": [["s1", "s1"]], "bridge/intention": [["free_text", "i0"]]}
    assert out.extracted_answer == "s1,i0"
    request.option_fields = None
    try:
        asyncio.run(TutorLabelMatchVerifier().verify(request))
    except ValueError as error:
        assert "option_fields" in str(error)
    else:
        raise AssertionError("json_options without option_fields must raise")


def test_json_scores_by_name_fenced_and_string_scores() -> None:
    from ..app import parse_json_scores

    text = (
        "Here is my evaluation.\n```json\n"
        '{"detailed_scores": [{"principle": "Basic Factual Accuracy", "score": "8/10", "reason": "ok"},'
        ' {"principle": "1. Instruction Following & Task Completion", "score": 9, "reason": ""}]}\n```'
    )
    scores = parse_json_scores(text, ["Instruction Following & Task Completion", "Basic Factual Accuracy"])
    assert scores == {"Instruction Following & Task Completion": 9.0, "Basic Factual Accuracy": 8.0}


def test_json_scores_positional_fallback_and_out_of_range() -> None:
    from ..app import parse_json_scores

    text = '{"detailed_scores": [{"principle": "principle 1", "score": 7}, {"principle": "principle 2", "score": 11}]}'
    scores = parse_json_scores(text, ["A criterion", "Another criterion"])
    assert scores == {"A criterion": 7.0, "Another criterion": None}


def test_json_scores_unreadable_answer() -> None:
    from ..app import parse_json_scores

    assert parse_json_scores("I would give it a 9.", ["Clarity"]) == {"Clarity": None}
    # A partial name match must not take a score meant for another criterion.
    text = '{"detailed_scores": [{"principle": "Clarity, Simplicity & Inspiration", "score": 6}]}'
    assert parse_json_scores(text, ["Clarity, Simplicity & Inspiration", "Role & Tone Consistency"]) == {
        "Clarity, Simplicity & Inspiration": 6.0,
        "Role & Tone Consistency": None,
    }


def test_first_line_step_records_the_last_line_fallback_variant() -> None:
    import asyncio

    def run(text: str):
        request = _h2v_request(text, "2")
        request.parse_mode, request.task = "first_line_step", "sv"
        request.positive_label = request.reask_input = None
        return asyncio.run(TutorLabelMatchVerifier().verify(request))

    last_only = run("Checking each step of the solution.\nThe doubling was missed.\n\nA: 2")
    assert last_only.reward == 0.0 and last_only.extracted_answer == NO_PREDICTION
    assert last_only.label_pairs == {"sv/last_line_fallback": [["2", "2"]], "sv": [["2", NO_PREDICTION]]}
    first = run("3\nlater: A: 2")  # a readable first line is kept, not overridden by the last line
    assert first.label_pairs["sv/last_line_fallback"] == [["2", "3"]]
