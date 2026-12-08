# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse
from nemo_gym.verification import exercise_verifier_fixture

from ..app import (
    VERIFIER_FIXTURE,
    JeeNeetResourcesServer,
    JeeNeetResourcesServerConfig,
    JeeNeetVerifier,
    JeeNeetVerifyRequest,
    extract_answer,
    format_number,
    last_boxed_content,
    matches_numeric_key,
    parse_number,
    parse_options,
    read_number,
    strip_reasoning,
)
from ..numeric import evaluate_number
from ..task_data import TaskData


BASE = {
    "task_id": "hindi/JEEM-0001",
    "question_id": "JEEM-0001",
    "exam": "JEE_MAIN",
    "language": "hindi",
    "subject": "Chemistry",
    "image_subset": "with_image",
}


def response(text: str | None) -> NeMoGymResponse:
    output = []
    if text is not None:
        output = [
            {
                "id": "message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ]
    return NeMoGymResponse(
        id="test", created_at=0, model="test", object="response", output=output,
        parallel_tool_calls=False, tool_choice="none", tools=[],
    )  # fmt: skip


def verify(text: str | None, **metadata) -> dict:
    request = JeeNeetVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "Question"}]},
        response=response(text),
        verifier_metadata={**BASE, **metadata},
    )
    return asyncio.run(JeeNeetVerifier().verify(request)).model_dump()


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="unknown"
        )
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>scratch \\boxed{A}</think>final \\boxed{B}", "final \\boxed{B}"),
        ("<thinking>x</thinking>y", "y"),
        ("reasoning without an opening tag</think>answer", "answer"),
        ("<think>never closed \\boxed{A}", ""),
        ("plain", "plain"),
    ],
)
def test_strip_reasoning(text: str, expected: str) -> None:
    assert strip_reasoning(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\\boxed{A}", "A"),
        ("\\boxed{\\frac{1}{2}} then \\boxed{ C }", " C "),
        ("\\boxed {\\text{A}, \\text{C}}", "\\text{A}, \\text{C}"),
        ("\\boxed{unclosed", None),
        ("\\boxed{A} and \\boxed{unclosed", "A"),
        ("no box", None),
    ],
)
def test_last_boxed_content(text: str, expected: str | None) -> None:
    assert last_boxed_content(text) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("B", "B"),
        ("A,C", "A,C"),
        ("C, A", "A,C"),
        ("AC", "A,C"),
        ("A and C", "A,C"),
        ("(A), (C)", "A,C"),
        ("A; C & D", "A,C,D"),
        ("\\text{A}, \\textbf{C}", "A,C"),
        ("\\mathrm{\\text{B}}", "B"),
        ("$A$, $D$", "A,D"),
        ("[B]", "B"),
        ("A, A", "A"),
        ("", None),
        ("E", None),
        ("a", None),
        ("Option A", None),
        ("A.", None),
        ("2", None),
        ("A/C", None),
    ],
)
def test_parse_options(content: str, expected: str | None) -> None:
    assert parse_options(content) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("90.39", "90.39"),
        ("90.390", "90.39"),
        ("-2", "-2"),
        ("−2.5", "-2.5"),
        ("+0.5", "0.5"),
        (".5", "0.5"),
        ("5.", "5"),
        ("1791", "1791"),
        ("2500", "2500"),
        ("0", "0"),
        ("-0.0", "0"),
        ("$6.25$", "6.25"),
        ("2.38 \\text{ g}", "2.38"),
        ("2.38\\,\\mathrm{g}", "2.38"),
        ("90.39 kJ/mol", "90.39"),
        ("45%", "45"),
        ("30^\\circ", "30"),
        ("30^{\\circ}", "30"),
        ("5 eV", "5"),
        ("3/2", None),
        ("\\frac{3}{2}", None),
        ("2.5 \\times 10^{3}", None),
        ("2.5e3", None),
        ("2.5 E-3", None),
        ("1,791", None),
        ("5^{2}", None),
        ("2+3", None),
        ("\\sqrt{2}", None),
        ("x = 5", None),
        ("approximately 5", None),
        ("5 \\pm 0.1", None),
        ("", None),
    ],
)
def test_parse_number(content: str, expected: str | None) -> None:
    parsed = parse_number(content)
    assert (None if parsed is None else format_number(parsed)) == expected


def test_format_number_avoids_exponent_notation() -> None:
    assert format_number(Decimal("1.5E+3")) == "1500"
    assert format_number(Decimal("0.00010")) == "0.0001"


@pytest.mark.parametrize(
    ("text", "question_type", "expected"),
    [
        ("\\boxed{C,A}", "msq", ("A,C", "ok")),
        ("\\boxed{none}", "mcq", (None, "unparseable")),
        ("B", "mcq", (None, "no_boxed")),
        ("\\boxed{7.0}", "nat", ("7", "ok")),
        ("\\boxed{7/1}", "nat", ("7", "ok")),
        ("\\boxed{\\frac{5}{3}}", "nat", ("1.66666666666667", "ok")),
        ("\\boxed{x}", "nat", (None, "unparseable")),
        ("<think>\\boxed{7}</think>", "nat", (None, "no_boxed")),
    ],
)
def test_extract_answer(text: str, question_type: str, expected: tuple) -> None:
    assert extract_answer(text, question_type) == expected


def test_verify_option_response_fields() -> None:
    result = verify("\\boxed{C, A}", question_type="msq", expected_options=["A", "C"])
    assert result["reward"] == 1.0
    assert result["predicted_answer"] == "A,C"
    assert result["expected_answer"] == "A,C"
    assert result["extraction_status"] == "ok"
    assert {key: result[key] for key in ("task_id", "language", "question_type", "image_subset", "exam")} == {
        "task_id": "hindi/JEEM-0001",
        "language": "hindi",
        "question_type": "msq",
        "image_subset": "with_image",
        "exam": "JEE_MAIN",
    }


def test_verify_mcq_rejects_extra_option() -> None:
    # The prompt allows several options; picking a second one on a single-correct question is wrong.
    result = verify("\\boxed{B,D}", question_type="mcq", expected_options=["B"])
    assert result["reward"] == 0.0
    assert result["predicted_answer"] == "B,D"


@pytest.mark.parametrize(
    ("text", "low", "high", "reward", "expected"),
    [
        ("\\boxed{90.39}", 90.39, 90.39, 1.0, "90.39"),
        ("\\boxed{90.38999}", 90.39, 90.39, 1.0, "90.39"),
        ("\\boxed{90.384}", 90.39, 90.39, 0.0, "90.39"),
        ("\\boxed{72.56}", 72.56, 73.0, 1.0, "72.56..73"),
        ("\\boxed{73}", 72.56, 73.0, 1.0, "72.56..73"),
        ("\\boxed{72.559}", 72.56, 73.0, 0.0, "72.56..73"),
        ("\\boxed{-0.5}", -0.5, -0.5, 1.0, "-0.5"),
        ("\\boxed{0.1}", 0.1, 0.1, 1.0, "0.1"),
    ],
)
def test_verify_nat_matching(text: str, low: float, high: float, reward: float, expected: str) -> None:
    result = verify(text, question_type="nat", answer_min=low, answer_max=high)
    assert result["reward"] == reward
    assert result["expected_answer"] == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("\\frac{1}{2}", "0.5"),
        ("\\frac12", "0.5"),
        ("\\dfrac{29}{200}", "0.145"),
        ("1/2", "0.5"),
        ("-\\frac{3}{4}", "-0.75"),
        ("\\frac{3\\pi}{4}", "2.35619449019234"),
        ("\\pi/6", "0.523598775598299"),
        ("10^{1/3}", "2.15443469003188"),
        ("10^-2", "0.01"),
        ("2 \\times 10^{-6}", "0.000002"),
        ("2.5e3", "2500"),
        ("6\\sqrt{7}", "15.8745078663875"),
        ("\\sqrt[3]{8}", "2"),
        ("\\sqrt[3]{-8}", "-2"),
        ("\\left(\\frac{1}{2}\\right)^2", "0.25"),
        ("e^{2/e}", "2.08706522863453"),
        ("\\ln 2", "0.693147180559945"),
        ("\\log_{2} 8", "3"),
        ("\\log 100", "2"),
        ("\\exp(0)", "1"),
        ("\\sin^2(\\pi/4)", "0.5"),
        ("\\cos 0 + \\tan 0", "1"),
        ("(2+3)*4 - 1", "19"),
        ("\\frac{1}{2}\\text{ m}", "0.5"),
        ("\\frac{1}{2}\\%", "0.5"),
        ("x", None),
        ("2 3", None),
        ("1,791", None),
        ("4.1666...", None),
        ("\\sqrt{-1}", None),
        ("(-8)^{1/3}", None),
        ("\\frac{1}{0}", None),
        ("0^{-1}", None),
        ("10^{10^{10}}", None),
        ("2^{101}", None),
        ("1e999", None),
        ("\\sqrt[2.5]{2}", None),
        ("\\exp(1000)", None),
        ("(1+2", None),
        ("\\text{undetermined}", None),
        ("", None),
        ("1" * 201, None),
    ],
)
def test_evaluate_number(content: str, expected: str | None) -> None:
    value = evaluate_number(content)
    assert (None if value is None else format_number(value)) == expected


def test_evaluate_number_keeps_large_rationals_exact_until_the_digit_limit() -> None:
    assert evaluate_number("2^{100}") == Decimal("1.26765060022823E+30")
    assert evaluate_number("12345678901234567890^{100}") is not None  # falls back to a float


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("90.39", "90.39"),
        ("\\alpha = \\frac{5}{3}", "1.66666666666667"),
        ("\\frac{4b^2}{a^2}=\\frac{17}{4}", "4.25"),
        ("n = \\frac{23}{10} = 2.3", "2.3"),
        ("x=\\frac{\\pi}{6}\\approx 0.524", "0.523598775598299"),
        ("\\approx 0.524", "0.524"),
        ("n \\approx 5.0", "5"),
        ("\\frac{5}{3} (approx)", None),
        ("5 \\pm 0.1", None),
    ],
)
def test_read_number(content: str, expected: str | None) -> None:
    value = read_number(content)
    assert (None if value is None else format_number(value)) == expected


@pytest.mark.parametrize(
    ("value", "exam", "low", "high", "expected"),
    [
        # JEE Main keys are integers: the exam asks for the nearest integer.
        ("266.67", "JEE_MAIN", 267.0, 267.0, True),
        ("266.5", "JEE_MAIN", 267.0, 267.0, True),
        ("266.49", "JEE_MAIN", 267.0, 267.0, False),
        ("-2.5", "JEE_MAIN", -3.0, -3.0, True),
        ("4.25", "JEE_MAIN", 4.3, 4.3, True),
        # JEE Advanced: at least two decimals, even when the stored key shows fewer.
        ("2.331", "JEE_ADVANCED", 2.33, 2.33, True),
        ("2.336", "JEE_ADVANCED", 2.33, 2.33, False),
        ("1.504", "JEE_ADVANCED", 1.5, 1.5, True),
        ("1.54", "JEE_ADVANCED", 1.5, 1.5, False),
        ("0.75", "JEE_ADVANCED", 1.0, 1.0, False),
        ("0.145", "JEE_ADVANCED", 0.15, 0.15, True),
        # Other exams: the key's own decimal places.
        ("3.14159", "GATE_CE", 3.14, 3.14, True),
        ("12.4", "GATE_CS", 12.0, 12.0, True),
        # Ranges are matched as they are, without rounding.
        ("72.559", "JEE_ADVANCED", 72.56, 73.0, False),
        ("73", "JEE_ADVANCED", 72.56, 73.0, True),
        ("1E+40", "JEE_MAIN", 5.0, 5.0, False),
    ],
)
def test_matches_numeric_key(value: str, exam: str, low: float, high: float, expected: bool) -> None:
    metadata = TaskData.model_validate(
        {**BASE, "exam": exam, "question_type": "nat", "answer_min": low, "answer_max": high}
    )
    assert matches_numeric_key(Decimal(value), metadata) is expected


def test_matches_numeric_key_too_many_digits_to_round() -> None:
    metadata = TaskData.model_validate(
        {**BASE, "exam": "JEE_ADVANCED", "question_type": "nat", "answer_min": 5.0, "answer_max": 5.0}
    )
    assert matches_numeric_key(Decimal("1" * 40), metadata) is False


def test_verify_empty_response_scores_zero() -> None:
    result = verify(None, question_type="mcq", expected_options=["A"])
    assert result["reward"] == 0.0
    assert result["extraction_status"] == "no_boxed"
    assert result["predicted_answer"] is None


@pytest.mark.parametrize(
    "metadata",
    [
        {"question_type": "mcq"},
        {"question_type": "mcq", "expected_options": ["A", "C"]},
        {"question_type": "msq", "expected_options": ["C", "A"]},
        {"question_type": "msq", "expected_options": ["E"]},
        {"question_type": "msq", "expected_options": ["A"], "answer_min": 1.0},
        {"question_type": "nat", "answer_min": 1.0},
        {"question_type": "nat", "answer_min": 2.0, "answer_max": 1.0},
        {"question_type": "nat", "answer_min": 1.0, "answer_max": 1.0, "expected_options": ["A"]},
        {"question_type": "nat", "answer_min": float("inf"), "answer_max": float("inf")},
        {"question_type": "true_false", "expected_options": ["A"]},
    ],
)
def test_task_data_rejects_inconsistent_answers(metadata: dict) -> None:
    with pytest.raises(ValidationError):
        TaskData.model_validate({**BASE, **metadata})


def make_server() -> JeeNeetResourcesServer:
    config = JeeNeetResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
    return JeeNeetResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def rollout(reward: float, answer: str | None, status: str, **fields) -> dict:
    row = {"language": "english", "question_type": "mcq", "subject": "Physics", "image_subset": "text_only"}
    return {**row, **fields, "reward": reward, "predicted_answer": answer, "extraction_status": status}


def test_compute_metrics_breakdowns() -> None:
    tasks = [
        [rollout(1.0, "A", "ok")],
        [rollout(0.0, None, "no_boxed", language="hindi")],
        [rollout(1.0, "1.5", "ok", language="hindi", question_type="nat", image_subset="with_image")],
        [rollout(0.0, None, "unparseable", subject="Chemistry", image_subset="with_image")],
    ]
    metrics = make_server().compute_metrics(tasks)
    assert metrics["pass@1/accuracy"] == pytest.approx(50.0)
    assert metrics["by_language/english/pass@1/accuracy"] == pytest.approx(50.0)
    assert metrics["by_language/hindi/pass@1/accuracy"] == pytest.approx(50.0)
    assert metrics["by_question_type/nat/pass@1/accuracy"] == pytest.approx(100.0)
    assert metrics["by_subject/Chemistry/pass@1/accuracy"] == pytest.approx(0.0)
    assert metrics["by_image_subset/text_only/pass@1/accuracy"] == pytest.approx(50.0)
    assert metrics["by_image_subset/with_image/pass@1/accuracy"] == pytest.approx(50.0)
    assert metrics["by_language_text_only/english/pass@1/accuracy"] == pytest.approx(100.0)
    assert metrics["by_language_text_only/hindi/pass@1/accuracy"] == pytest.approx(0.0)
    assert metrics["extraction/no_boxed_total"] == 1
    assert metrics["extraction/unparseable_total"] == 1


def test_compute_metrics_repeats_and_key_metrics() -> None:
    tasks = [
        [rollout(1.0, "A", "ok"), rollout(0.0, "B", "ok")],
        [
            rollout(0.0, "C", "ok", image_subset="with_image"),
            rollout(0.0, None, "no_boxed", image_subset="with_image"),
        ],
    ]
    server = make_server()
    metrics = server.compute_metrics(tasks)
    assert metrics["pass@1[avg-of-2]/accuracy"] == pytest.approx(25.0)
    assert metrics["pass@2/accuracy"] == pytest.approx(50.0)
    assert metrics["by_image_subset/text_only/pass@1[avg-of-2]/accuracy"] == pytest.approx(50.0)
    key = server.get_key_metrics(metrics)
    assert key["pass@1[avg-of-2]/accuracy"] == pytest.approx(25.0)
    assert key["by_image_subset/text_only/pass@1[avg-of-2]/accuracy"] == pytest.approx(50.0)
    assert key["extraction/no_boxed_total"] == 1
    assert "by_language/english/pass@1[avg-of-2]/accuracy" not in key


def test_compute_metrics_single_repeat_key_metrics() -> None:
    server = make_server()
    metrics = server.compute_metrics([[rollout(1.0, "A", "ok")], [rollout(0.0, "B", "ok")]])
    key = server.get_key_metrics(metrics)
    assert key["pass@1/accuracy"] == pytest.approx(50.0)
    assert key["by_image_subset/text_only/pass@1/accuracy"] == pytest.approx(50.0)


def test_verify_icb_fields() -> None:
    result = verify(
        "\\boxed{0.095}",
        subject=None,
        domain="Civil engg.",
        difficulty_tier="hard",
        question_type="nat",
        answer_min=0.09,
        answer_max=0.1,
    )
    assert result["reward"] == 1.0
    assert (result["subject"], result["domain"], result["difficulty_tier"]) == (None, "Civil engg.", "hard")


def test_compute_metrics_icb_breakdowns() -> None:
    def icb(reward, tier, domain, exam):
        return rollout(reward, "A", "ok", subject=None, domain=domain, exam=exam, difficulty_tier=tier)

    tasks = [
        [icb(1.0, "hard", "Civil engg.", "GATE_CE")],
        [icb(0.0, "hard", "Physics", "JEE_MAIN")],
        [icb(1.0, "standard", "Physics", "JEE_MAIN")],
        [icb(1.0, "standard", "Civil engg.", "GATE_CE")],
    ]
    server = make_server()
    metrics = server.compute_metrics(tasks)
    assert metrics["pass@1/accuracy"] == pytest.approx(75.0)
    assert metrics["by_difficulty_tier/hard/pass@1/accuracy"] == pytest.approx(50.0)
    assert metrics["by_difficulty_tier/standard/pass@1/accuracy"] == pytest.approx(100.0)
    assert metrics["by_domain/Physics/pass@1/accuracy"] == pytest.approx(50.0)
    assert metrics["by_exam/GATE_CE/pass@1/accuracy"] == pytest.approx(100.0)
    assert not any(key.startswith("by_subject/") for key in metrics)
    key = server.get_key_metrics(metrics)
    assert key["by_difficulty_tier/hard/pass@1/accuracy"] == pytest.approx(50.0)


def test_compute_metrics_jee_has_no_icb_breakdowns() -> None:
    metrics = make_server().compute_metrics([[rollout(1.0, "A", "ok", exam="JEE_MAIN")]])
    assert not any(key.startswith(("by_domain/", "by_difficulty_tier/")) for key in metrics)
    assert metrics["by_subject/Physics/pass@1/accuracy"] == pytest.approx(100.0)
