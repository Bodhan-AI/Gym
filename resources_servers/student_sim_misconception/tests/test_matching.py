# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ..app import (
    StudentSimMisconceptionVerifyRequest,
    canonical,
    classify,
    extract_final_answer,
    factors,
    mcq_letter,
    number,
    same_answer,
    says_no_change,
)


def _request(**fields: object) -> StudentSimMisconceptionVerifyRequest:
    return StudentSimMisconceptionVerifyRequest.model_construct(
        variant=fields.pop("variant", "open"),
        options=fields.pop("options", None),
        unchanged_expression=fields.pop("unchanged_expression", None),
        target_symbol=fields.pop("target_symbol", None),
        **fields,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Working...\nFinal answer: 27", "27"),
        ("Final answer: 3\nthen more working\nFinal answer: 27.", "27"),
        ("**Final answer:** B", "B"),
        ("**Final Answer**: $\\boxed{-9}$", "-9"),
        ("final answer:\n\n(p+6)(p+9)", "(p+6)(p+9)"),
        ("<think>Final answer: 17</think>Final answer: 27", "27"),
        ("Final answer: 17 </think> no, Final answer: 27", "27"),
        ("I am not sure, maybe 27", None),
        ("Final answer:", None),
    ],
)
def test_extract_final_answer(text: str, expected: str | None) -> None:
    assert extract_final_answer(text) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+0", "0"),
        ("k^{3}", "k^3"),
        ("\\frac{1}{4}", "1/4"),
        ("-(2)/(5)", "-2/5"),
        ("3 (2)/(5)", "17/5"),
        ("3¼", "13/4"),
        ("3 × k", "3 * k"),
        ("x²", "x^2"),
    ],
)
def test_canonical(raw: str, expected: str) -> None:
    assert canonical(raw) == expected


def test_number_and_factors() -> None:
    assert number("13/4") == number("3.25") == number("+3.25")
    assert number("3p") is None
    assert factors("(p+9)(p+6)") == factors("(p+6)(p+9)")
    assert factors("(x+7)^2") == factors("(x+7)(x+7)")
    assert factors("p^2+15p+54") is None


@pytest.mark.parametrize(
    ("pred", "gold", "same"),
    [
        ("15-21q", "-21q+15", True),
        ("ac", "ca", True),
        ("3.25", "13/4", True),
        ("0", "+0", True),
        ("(p+9)(p+6)", "(p+6)(p+9)", True),
        ("p^2+15p+54", "(p+6)(p+9)", False),  # the expanded form is not a factorisation
        ("(p+5)(p-2)", "(p+5)(p+2)", False),
        ("k^3", "3k", False),
        ("-1/4", "1/4", False),
        ("27", "17", False),
    ],
)
def test_same_answer(pred: str, gold: str, same: bool) -> None:
    assert same_answer(canonical(pred), canonical(gold)) is same


def test_no_change_answers() -> None:
    assert says_no_change("it does not factorise", "factor")
    assert says_no_change(canonical("It doesn’t factorize"), "factor")
    assert says_no_change("cannot be simplified", "simplif")
    assert says_no_change("already in simplest form", "simplif")
    assert not says_no_change("it does not factorise", "simplif")
    assert not says_no_change("(p+5)(p-2)", "factor")
    assert same_answer("a+c", canonical("doesnotsimplify"), unchanged_expression="c+a")


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("B", "B"),
        ("(b)", "B"),
        ("B) 20", "B"),
        ("Option C", "C"),
        ("20", "B"),  # an option's value instead of its letter
        ("3 k", "D"),  # exact option text wins over an equivalent option ("3 × k")
        ("3k", "D"),
        ("1000", None),
    ],
)
def test_mcq_letter(answer: str, letter: str | None) -> None:
    options = {"A": "14", "B": "20", "C": "3 × k", "D": "3 k"}
    assert mcq_letter(answer, options) == letter


def test_mcq_equivalent_to_two_options_is_no_letter() -> None:
    assert mcq_letter("k+k+k", {"A": "3 × k", "B": "3 k", "C": "k^{3}", "D": "3+k"}) is None


@pytest.mark.parametrize(
    ("answer", "bucket"),
    [
        ("32", "misconception"),
        ("x = 32", "misconception"),
        ("32 (I added first)", "misconception"),
        ("14", "correct"),
        ("6 + 2 × 4 = 14", "correct"),
        ("48", "neither"),
        (None, "neither"),
    ],
)
def test_classify_open(answer: str | None, bucket: str) -> None:
    assert classify(answer, _request(correct="14", expected_wrong="32")) == bucket


def test_classify_mcq() -> None:
    request = _request(
        correct="B", expected_wrong="A", variant="mcq", options={"A": "32", "B": "14", "C": "48", "D": "10"}
    )
    assert classify("A", request) == "misconception"
    assert classify("32", request) == "misconception"
    assert classify("B) 14", request) == "correct"
    assert classify("C", request) == "neither"
    assert classify("E", request) == "neither"


def test_classify_does_not_factorise() -> None:
    request = _request(correct="doesnotfactorise", expected_wrong="(p+5)(p-2)", unchanged_expression="p^{2}+3 p+7")
    assert classify("(p-2)(p+5)", request) == "misconception"
    assert classify("It doesn't factorise", request) == "correct"
    assert classify("p^2 + 3p + 7", request) == "correct"
    assert classify("(p+1)(p+2)", request) == "neither"


@pytest.mark.parametrize(
    "answer",
    [
        "\\triangle = 2, \\bigcirc = 3",
        "○ = 3, △ = 2",
        "The circle is +3",
        "3",
        "$\\triangle$ is + and $\\bigcirc$ is +3.",
    ],
)
def test_classify_reads_the_asked_symbol(answer: str) -> None:
    request = _request(correct="-15", expected_wrong="+3", target_symbol="circle")
    assert classify(answer, request) == "misconception"


def test_classify_asked_symbol_beats_last_value() -> None:
    request = _request(correct="-15", expected_wrong="+3", target_symbol="circle")
    assert classify("○ = -15, △ = 3", request) == "correct"
