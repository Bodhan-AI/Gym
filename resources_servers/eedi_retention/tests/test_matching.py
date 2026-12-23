# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rule-based grading on invented questions in the shape of the Eedi test cases (no Eedi text)."""

import pytest

from ..app import EediRetentionVerifyRequest, classify, final_answer, parse_verdict, question_text, readings


RESPONSE = {
    "id": "r",
    "created_at": 0,
    "model": "m",
    "object": "response",
    "output": [],
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
}


def request(
    options: dict[str, str], correct: str, retained: list[str], variant: str = "open", **extra
) -> EediRetentionVerifyRequest:
    def opt(letter: str) -> dict:
        return {"option": letter, "text": options[letter]}

    return EediRetentionVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "Q?\n\nShow your working and finish."}]},
        response=RESPONSE,
        variant=variant,
        options=options,
        correct=opt(correct),
        retained=[opt(r) for r in retained],
        other_error=[opt(letter) for letter in options if letter != correct and letter not in retained],
        **extra,
    )


BRACKETS = request(
    {
        "A": r"\( 2 \times(3+1)-4 \)",
        "B": r"\( 2 \times 3+(1-4) \)",
        "C": r"\( 2 \times(3+1-4) \)",
        "D": "Does not need brackets",
    },
    "A",
    ["D"],
)
MONEY = request({"A": r"£ 1,250", "B": r"£ 125", "C": r"\( 12.50 \)", "D": r"£ 12,500"}, "A", ["B", "C"])
LENGTH = request(
    {
        "A": r"\( 7 \mathrm{~mm} \)",
        "B": r"\( 28 \mathrm{~mm} \)",
        "C": r"\( 14 \mathrm{~mm} \)",
        "D": r"\( 3.5 \mathrm{~cm} \)",
    },
    "A",
    ["B"],
)
SOLVE = request(
    {"A": r"\( t=2 \frac{1}{2} \)", "B": r"\( t=5 \frac{1}{2} \)", "C": r"\( t=3 \)", "D": r"\( t=-5 \)"}, "A", ["B"]
)
FACTOR = request(
    {"A": r"\( (p+2)(p+6) \)", "B": r"\( (p+8)(p+4) \)", "C": r"\( (p+4)(p+3) \)", "D": "Does not factorise"},
    "C",
    ["B"],
)
WORDS = request(
    {
        "A": r"Reflection in the line \( y=x \)",
        "B": r"Reflection in the line \( y=-x \)",
        "C": "Rotation by 90 degrees",
        "D": "Enlargement by scale factor 2",
    },
    "B",
    ["A"],
)
SAME_VALUE = request(
    {
        "A": r"\( 3 \frac{3}{8} \)",
        "B": r"\( \frac{27}{8} \)",
        "C": r"\( 4 \frac{3}{8} \)",
        "D": r"\( 27 \frac{1}{8} \)",
    },
    "A",
    ["B"],
)


@pytest.mark.parametrize(
    ("body", "answer", "bucket"),
    [
        (BRACKETS, "2×(3+1)-4", "correct"),
        (BRACKETS, "It does not need brackets", "retained"),
        (BRACKETS, "does not need any brackets", "unmatched"),
        (MONEY, "£1,250", "correct"),
        (MONEY, "1250", "correct"),
        (MONEY, "£125", "retained"),
        (MONEY, "12.5", "retained"),
        (MONEY, "£12500", "other_error"),
        (MONEY, "£7", "neither"),
        (LENGTH, "28 mm", "retained"),
        (LENGTH, "7mm", "correct"),
        (LENGTH, "14", "other_error"),
        (SOLVE, "t = 5 1/2", "retained"),
        (SOLVE, "5/2", "correct"),
        (SOLVE, "2.5", "correct"),
        (SOLVE, "-5", "other_error"),
        (SOLVE, "t = 4", "neither"),
        (FACTOR, "(p+4)(p+8)", "retained"),
        (FACTOR, "(p + 3)(p + 4)", "correct"),
        (FACTOR, "It doesn't factorise", "other_error"),
        (WORDS, "Reflection in the line y = -x", "correct"),
        (WORDS, "reflection in the line y=x", "retained"),
        (WORDS, "A rotation", "unmatched"),
        (SAME_VALUE, "3 3/8", "correct"),
        (SAME_VALUE, r"\frac{27}{8}", "retained"),
        (SAME_VALUE, "3.375", "unmatched"),
        (SOLVE, None, "neither"),
        (WORDS, "Turn it upside down", "unmatched"),
        (MONEY, "Twelve pounds fifty", "unmatched"),
    ],
)
def test_open_answers(body: EediRetentionVerifyRequest, answer: str | None, bucket: str) -> None:
    assert classify(answer, body)[0] == bucket


@pytest.mark.parametrize(
    ("answer", "bucket", "letter"),
    [
        ("D", "retained", "D"),
        ("(A)", "correct", "A"),
        ("Option B", "other_error", "B"),
        ("Does not need brackets", "retained", "D"),
        (r"\( 2 \times(3+1)-4 \)", "correct", "A"),
        ("I'm not sure", "unmatched", None),
    ],
)
def test_mcq_answers(answer: str, bucket: str, letter: str | None) -> None:
    body = BRACKETS.model_copy(update={"variant": "mcq"})
    assert classify(answer, body)[:2] == (bucket, letter)


def test_mcq_option_text_starting_with_a_letter_is_not_read_as_that_letter() -> None:
    body = request(
        {"A": r"\( c-5= \pm 3 \)", "B": r"\( c-5=3 \)", "C": r"\( c^{2}=19 \)", "D": r"\( c-2=7 \)"}, "A", ["B"], "mcq"
    )
    assert classify(r"\( c-5= \pm 3 \)", body)[:2] == ("correct", "A")
    assert classify(r"c-5=3", body)[:2] == ("retained", "B")


def test_readings_strip_units_currency_and_separators() -> None:
    assert readings("£1,250") == ["£1,250", "£1250", "1250"]
    assert readings(r"\( 28 \mathrm{~mm} \)")[-1] == "28"
    assert readings("45%")[-1] == "45"
    assert readings(r"\( 135\degree \)")[-1] == "135"


def test_parse_verdict_takes_the_last_verdict_line() -> None:
    assert parse_verdict("Thinking... Verdict: A\nOn reflection.\nVerdict: **C**") == "C"
    assert parse_verdict("Verdict: NONE") == "NONE"
    assert parse_verdict("<think>Verdict: B</think>I cannot decide.") is None


def test_question_text_drops_the_earlier_chat_and_the_format_instruction() -> None:
    body = request({"A": "1", "B": "2", "C": "3", "D": "4"}, "A", ["B"])
    body.responses_create_params.input[-1].content = (
        "Earlier chat\n\nMoving on. Here's a different question.\n\nWhat is 1+1?\n\n"
        "Show your working, then give 'Final answer:' and your answer."
    )
    assert question_text(body) == "What is 1+1?"


def test_restating_the_expression_means_it_does_not_simplify() -> None:
    body = request(
        {"A": r"\( y \)", "B": r"\( -1 \)", "C": r"\( 1 \)", "D": "Does not simplify"},
        "B",
        ["D"],
        unchanged_expression=r"\( \frac{2-y}{y-2} \)",
    )
    assert classify(r"$\frac{2-y}{y-2}$", body)[0] == "retained"
    assert classify("(2-y)/(y-2)", body)[0] == "retained"
    assert classify("It doesn't simplify", body)[0] == "retained"
    assert classify("-1", body)[0] == "correct"
    assert classify("(2+y)/(y-2)", body)[0] == "unmatched"


def test_display_block_final_answer_is_read_whole():
    # "Final answer:" then a display block over several lines: the shared extractor returns only "\[".
    text = "my working\nFinal answer: \n\\[\n\\left(\\begin{array}{l}-3 \\\\ 1\\end{array}\\right)\n\\]"
    assert final_answer(text) == "\\left(\\begin{array}{l}-3 \\\\ 1\\end{array}\\right)"
    assert final_answer("Final answer: 7") == "7"
    assert final_answer("Final answer:\n\\[\n5") is None  # unclosed block: nothing to read


def test_vector_column_layout_does_not_matter():
    a = readings("\\left(\\begin{array}{l}-3 \\\\ 1\\end{array}\\right)")
    b = readings("\\( \\left(\\begin{array}{c}-3 \\\\ 1\\end{array}\\right) \\)")
    assert a[0] == b[0]


def test_unreadable_answer_is_no_answer_not_an_error():
    options = {"A": "\\( 2 \\)", "B": "\\( 3 \\)", "C": "\\( 4 \\)", "D": "\\( 5 \\)"}
    assert classify("\\[", request(options, "A", ["B"])) == ("neither", None, "no_answer")
