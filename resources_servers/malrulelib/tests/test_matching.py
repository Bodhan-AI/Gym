# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ..app import canonical, extract_response, grade, polynomial, quantity


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"Response": "14"}', "14"),
        ('```json\n{"Response": 14}\n```', "14"),
        ('First guess {"Response": "x^2"}. On reflection: {"Response": "14"}', "14"),
        ('{"Response": "\\frac{4}{3}"}', "\\frac{4}{3}"),
        ('{"Response": "say \\"yes\\""}', 'say "yes"'),
        ('<think>{"Response": "1"}</think>{"Response": "2"}', "2"),
        ('reasoning left unsplit</think>\n{"Response": "3"}', "3"),
        ('{"response": "5"}', "5"),
        ("The answer is 5.", None),
        ("", None),
    ],
)
def test_extract_response(text: str, expected: str | None) -> None:
    assert extract_response(text) == expected


def test_canonical_normalises_unicode_and_latex() -> None:
    assert canonical("x² − 26x + 169") == "x^2 - 26x + 169"
    assert canonical("\\frac{3}{4}") == "3/4"
    assert canonical("x \\le -38") == "x <= -38"
    assert canonical("x ≤ -38") == "x <= -38"
    assert canonical("$x^{2}$") == "x^2"
    assert canonical("1,000 Points.") == "1000 points"


def test_quantity_reads_signs_currency_and_units() -> None:
    assert quantity("-$41")[:2] == quantity("$-41")[:2]
    assert quantity("59m")[1] == quantity("59 meters")[1] == "meter"
    assert quantity("2^31")[0] == 2**31
    assert quantity("3x + 1") is None
    assert quantity("3x^5y^4") is None
    assert quantity("13 and 29") is None


def test_polynomial_ignores_term_and_factor_order() -> None:
    assert polynomial("x^2-26x+169") == polynomial("169-26x+x^2")
    assert polynomial("3y^4x^5") == polynomial("3x^5y^4")
    assert polynomial("x^2+169") != polynomial("x^2-169")
    assert polynomial("x<5") is None


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ("x^2 - 26x + 169", "x² - 26x + 169"),
        ("169 - 26x + x^2", "x² - 26x + 169"),
        ("1.33", "1.3333333333333333"),
        ("4/3", "1.3333333333333333"),
        ("4.5 cups", "4.50 cups"),
        ("4.5", "4.50 cups"),
        ("-$41", "$-41"),
        ("59 meters", "59m"),
        ("\\frac{3}{4}", "3/4"),
        ("0.75", "3/4"),
        ("3", "3/1"),
        ("x = 2", "2"),
        ("2", "x = 2"),
        ("(6,17)", "(6, 17)"),
        ("1/9,3/6,3/4", "1/9, 3/6, 3/4"),
        ("2147483648", "2^31"),
        ("x < -11 or x > 11", "x < -11 OR x > 11"),
        ("yes", "YES"),
        ("-52 degrees", "-52°"),
        ("71°F", "71°"),
        ("1,000", "1000"),
    ],
)
def test_grade_accepts_equivalent_forms(predicted: str, expected: str) -> None:
    assert grade(predicted, expected)


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ("33", "33.07"),  # rounding is accepted only for unrounded floats
        ("1.3", "1.3333333333333333"),  # and only to two or more decimals
        ("4.5 liters", "4.50 cups"),
        ("71°F", "71°C"),
        ("(17, 6)", "(6, 17)"),
        ("3/4, 3/6, 1/9", "1/9, 3/6, 3/4"),  # order matters
        ("x^2 + 169", "x^2 - 169"),
        ("0.26 cubic meters", "0.256000 cubic meters"),
        ("", "5"),
        (None, "5"),
    ],
)
def test_grade_rejects_different_answers(predicted: str | None, expected: str) -> None:
    assert not grade(predicted, expected)


@pytest.mark.parametrize(
    ("correct", "malrule"),
    [("8.0", "8"), ("3/3", "15/15"), ("0.02450", "0.0245")],
)
def test_grade_requires_exact_form_when_the_answers_differ_only_in_form(correct: str, malrule: str) -> None:
    # Correct-answer task: the student's form is not credited, the correct form is.
    assert grade(correct, correct, contrast=malrule)
    assert not grade(malrule, correct, contrast=malrule)
    # Student-answer task: the reverse.
    assert grade(malrule, malrule, contrast=correct)
    assert not grade(correct, malrule, contrast=correct)


def test_grade_prefers_the_contrasting_answer_on_a_tie() -> None:
    # 1.33 rounds the unrounded expected answer but is exactly the contrasting answer: not credited.
    assert not grade("1.33", "1.3333333333333333", contrast="1.33")
    assert grade("1.33", "1.3333333333333333", contrast="2")


@pytest.mark.parametrize(
    ("predicted", "expected", "lenient", "units_required"),
    [
        ("6", "6 meters", True, False),
        ("6 m", "6 meters", True, True),
        ("12", "$12", True, False),
        ("$12", "$12", True, True),
        ("x = 4", "x = 4", True, True),  # no unit in the gold: nothing to require
        ("71", "71°", True, False),
        ("6 meters", "6", True, True),  # a unit the gold does not give is still accepted
        ("6 feet", "6 meters", False, False),
        ("2, 3", "2 cm, 3 cm", True, False),
    ],
)
def test_units_required(predicted: str, expected: str, lenient: bool, units_required: bool) -> None:
    assert grade(predicted, expected) is lenient
    assert grade(predicted, expected, require_units=True) is units_required


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ("0.3", "3.0 × 10^-1"),  # standard form in the expected answer
        ("830", "8.3 × 10^2"),
        ("2.71", "2.71 × 10^0"),
        ("2.5 × 10^-1", "1/4"),  # and in the answer
        ("1.2345 \\times 10^{8}", "123450000.0"),
        ("$27", "+$27"),  # a plus sign before or after the currency
        ("27", "+$27"),
        ("+27", "27"),
        ("123,450,000 (1.2345 × 10^8)", "123450000.0"),  # the same value restated in brackets
        ("$225,500 (median)", "$225500"),  # a gloss without a number
    ],
)
def test_grade_reads_standard_form_plus_signs_and_restatements(predicted: str, expected: str) -> None:
    assert grade(predicted, expected)


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ("5 (or 6)", "5"),  # brackets with another value: a hedge, not a restatement
        ("4(a + b)", "4"),  # no space before the bracket: an expression
        ("2.5 × 10^-2", "1/4"),
        ("-$27", "+$27"),
        ("8.3 × 10^3", "8.3 × 10^2"),
    ],
)
def test_grade_still_rejects_other_values(predicted: str, expected: str) -> None:
    assert not grade(predicted, expected)


def test_standard_form_keeps_the_exact_form_rule() -> None:
    # A correct answer in standard form and a malrule answer of equal value in another form: only the exact form counts.
    assert grade("8.3 × 10^2", "8.3 × 10^2", contrast="83 × 10^1")
    assert not grade("83 × 10^1", "8.3 × 10^2", contrast="83 × 10^1")


def test_a_bracketed_note_that_tells_the_answers_apart_is_kept() -> None:
    # Some problems' correct answer is the malrule answer plus a note; neither earns the other's credit.
    correct, malrule = "21.35 (Note: the sample is small)", "21.35"
    assert grade(correct, correct, contrast=malrule)
    assert not grade(malrule, correct, contrast=malrule)
    assert grade(malrule, malrule, contrast=correct)
    assert not grade(correct, malrule, contrast=correct)
