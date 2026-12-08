# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scorer for the NEET-UG, JEE-Main, JEE-Advanced and Indic Compete Bench benchmarks.

One resources server grades all of them. Each row's ``verifier_metadata.question_type`` picks the rule:

* ``mcq`` / ``msq``: the letters in the last ``\\boxed{}`` must equal the set of correct options. The model is not
  told whether a question has one or several correct options, so both types use the same rule.
* ``nat``: the last ``\\boxed{}`` must hold one number: a plain decimal, or an exact form such as ``\\frac{5}{3}`` or
  ``\\frac{3\\pi}{4}`` that is evaluated (``numeric.py``). A key given as a range is matched as
  ``answer_min <= x <= answer_max``. A single-value key is matched the way the exams grade: the answer is rounded
  (half up) to the key's decimal places, and to at least 2 places for JEE Advanced, whose papers ask for answers
  correct to two decimals. So 266.67 matches a JEE Main key of 267, and 2.331 a JEE Advanced key of 2.33.

The reward is 1.0 or 0.0. A response with no ``\\boxed{}``, or with a box this parser cannot read, scores 0.0.
"""

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, ClassVar, Literal

from nemo_gym.metrics import compute_pass_majority_metrics, compute_subset_metrics, highest_k_metrics
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.jee_neet.numeric import evaluate_number
from resources_servers.jee_neet.task_data import DifficultyTier, ImageSubset, QuestionType, TaskData


ExtractionStatus = Literal["ok", "no_boxed", "unparseable"]

THINK_BLOCK = re.compile(r"<(think|thinking)\b[^>]*>.*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL)
THINK_END = re.compile(r"</(?:think|thinking)\s*>", re.IGNORECASE)
BOXED = re.compile(r"\\boxed\s*\{")
# Formatting wrappers whose argument is kept, e.g. \text{A} -> A.
LATEX_WRAPPER = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf|mbox)\s*\{([^{}]*)\}")
LATEX_SPACING = re.compile(r"\\[,;:! ]|\\quad|\\qquad|~|\$")
OPTION_SEPARATOR = re.compile(r"(?:\s|,|;|&|\band\b)+")
OPTION_TOKEN = re.compile(r"[A-D]+")
PLAIN_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
# What may not follow the number: anything that makes it part of a larger expression or a different number
# (digits, separators, fractions, exponents, operators, scientific notation).
NOT_A_PLAIN_NUMBER = re.compile(
    r"""\s*(?:
        [\d.,/*×÷^=+\-−±(]
      | \\(?:frac|dfrac|tfrac|times|cdot|div|pm|mp|sqrt|approx|sim|over)\b
      | [eE]\s*[+\-−]?\s*\d
    )""",
    re.VERBOSE,
)
# A degree sign written as ^\circ / ^{\circ} is a unit, not an exponent.
DEGREE_SUFFIX = re.compile(r"\s*\^\s*\{?\s*\\circ")
APPROX = re.compile(r"\\approx|\\simeq|≈")
# JEE Advanced asks for numerical answers correct to two decimal places.
MIN_DECIMAL_PLACES = {"JEE_ADVANCED": 2}


def strip_reasoning(text: str) -> str:
    """Drop <think>/<thinking> blocks, and anything before a closing tag whose opening tag is missing."""
    text = THINK_BLOCK.sub("", text)
    return THINK_END.split(text)[-1]


def last_boxed_content(text: str) -> str | None:
    """Return the content of the last ``\\boxed{...}``, honouring nested braces; None if there is none."""
    content = None
    for match in BOXED.finditer(text):
        depth, start = 1, match.end()
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    content = text[start:index]
                    break
    return content


def parse_options(content: str) -> str | None:
    """Parse option letters, e.g. ``A,C`` / ``AC`` / ``(A) and (C)`` / ``\\text{A}`` -> ``"A,C"``.

    Only uppercase A-D separated by commas, spaces, semicolons, ``&`` or ``and`` are accepted; anything else in the
    box (option text, numbers, other letters) makes the answer unparseable.
    """
    previous = None
    while previous != content:
        previous, content = content, LATEX_WRAPPER.sub(r"\1", content)
    content = LATEX_SPACING.sub(" ", content)
    content = re.sub(r"[()\[\]{}]", " ", content)
    tokens = [token for token in OPTION_SEPARATOR.split(content) if token]
    if not tokens or not all(OPTION_TOKEN.fullmatch(token) for token in tokens):
        return None
    return ",".join(sorted(set("".join(tokens))))


def parse_number(content: str) -> Decimal | None:
    """Parse one plain decimal number at the start of the box; trailing units or words are ignored.

    Fractions, scientific notation, thousands separators and expressions are rejected here (``read_number`` hands
    them to ``evaluate_number``).
    """
    content = LATEX_SPACING.sub(" ", content).replace("−", "-").strip()
    match = PLAIN_NUMBER.match(content)
    if match is None:
        return None
    rest = content[match.end() :]
    if NOT_A_PLAIN_NUMBER.match(rest) and not DEGREE_SUFFIX.match(rest):
        return None
    try:
        return Decimal(match.group(0))
    except InvalidOperation:  # pragma: no cover - the regex only admits valid decimals
        return None


def read_number(content: str) -> Decimal | None:
    """Read a numerical answer: a plain number, else an exact form evaluated to a number.

    With ``lhs = rhs`` only the part after the last ``=`` is read, and with ``exact \\approx decimal`` the exact
    part is preferred, then the decimal. Thousands separators, lists and anything with a variable stay unreadable.
    """
    parts = APPROX.split(content)
    candidates = []
    for part in dict.fromkeys((parts[0], parts[-1])):  # the exact form first, then the approximation
        candidates += [part, part.rsplit("=", 1)[-1]]
    for candidate in dict.fromkeys(candidates):
        number = parse_number(candidate)
        if number is None:
            number = evaluate_number(candidate)
        if number is not None:
            return number
    return None


def decimal_places(number: Decimal) -> int:
    return max(0, -number.normalize().as_tuple().exponent)


def matches_numeric_key(value: Decimal, metadata: TaskData) -> bool:
    """Range keys: ``answer_min <= value <= answer_max``. Single values: equal after rounding (see module docstring)."""
    low, high = Decimal(repr(metadata.answer_min)), Decimal(repr(metadata.answer_max))
    if low != high:
        return low <= value <= high
    places = max(decimal_places(low), MIN_DECIMAL_PLACES.get(metadata.exam, 0))
    quantum = Decimal(1).scaleb(-places)
    try:
        return value.quantize(quantum, rounding=ROUND_HALF_UP) == low.quantize(quantum)
    except InvalidOperation:  # too many digits to round at this precision: not a near match anyway
        return False


def format_number(number: Decimal) -> str:
    """Canonical text for majority voting: 90.390 and 90.39 vote together."""
    text = format(number.normalize(), "f")
    return "0" if text in ("-0", "+0") else text


def extract_answer(text: str, question_type: QuestionType) -> tuple[str | None, ExtractionStatus]:
    content = last_boxed_content(strip_reasoning(text))
    if content is None:
        return None, "no_boxed"
    if question_type == "nat":
        number = read_number(content)
        return (None, "unparseable") if number is None else (format_number(number), "ok")
    options = parse_options(content)
    return (None, "unparseable") if options is None else (options, "ok")


def is_correct(predicted: str | None, metadata: TaskData) -> bool:
    if predicted is None:
        return False
    if metadata.question_type == "nat":
        return matches_numeric_key(Decimal(predicted), metadata)
    return predicted.split(",") == metadata.expected_options


class JeeNeetResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class JeeNeetVerifyRequest(BaseVerifyRequest):
    verifier_metadata: TaskData


class JeeNeetVerifyResponse(BaseVerifyResponse, JeeNeetVerifyRequest):
    predicted_answer: str | None
    expected_answer: str
    extraction_status: ExtractionStatus
    # Copied out of verifier_metadata so compute_metrics can group rollouts by them.
    task_id: str
    exam: str
    language: str
    subject: str | None
    domain: str | None
    difficulty_tier: DifficultyTier | None
    question_type: QuestionType
    image_subset: ImageSubset


class JeeNeetVerifier:
    async def verify(self, body: JeeNeetVerifyRequest) -> JeeNeetVerifyResponse:
        metadata = body.verifier_metadata
        predicted, status = extract_answer(body.response.output_text or "", metadata.question_type)
        if metadata.question_type == "nat":
            expected = format_number(Decimal(repr(metadata.answer_min)))
            if metadata.answer_max != metadata.answer_min:
                expected += f"..{format_number(Decimal(repr(metadata.answer_max)))}"
        else:
            expected = ",".join(metadata.expected_options)
        return JeeNeetVerifyResponse(
            **body.model_dump(),
            reward=float(is_correct(predicted, metadata)),
            predicted_answer=predicted,
            expected_answer=expected,
            extraction_status=status,
            task_id=metadata.task_id,
            exam=metadata.exam,
            language=metadata.language,
            subject=metadata.subject,
            domain=metadata.domain,
            difficulty_tier=metadata.difficulty_tier,
            question_type=metadata.question_type,
            image_subset=metadata.image_subset,
        )


# A key a benchmark does not fill (e.g. domain for NEET / JEE, subject for Indic Compete Bench) yields no breakdown.
BREAKDOWN_KEYS = ("language", "question_type", "subject", "domain", "exam", "difficulty_tier", "image_subset")
SCORE_NAMES = ["accuracy", "no_answer"]


def _accuracy(rollout: dict[str, Any]) -> dict[str, float]:
    return {"accuracy": rollout["reward"]}


def _first(task: list[dict[str, Any]], key: str) -> Any:
    return next((rollout[key] for rollout in task if rollout.get(key)), None)


class JeeNeetResourcesServer(JeeNeetVerifier, SimpleResourcesServer):
    ray_enabled = False

    config: JeeNeetResourcesServerConfig

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Pooled accuracy, plus ``by_<key>/<value>/...`` breakdowns.

        Breakdowns cover language, question type, subject or domain, exam, difficulty tier and image subset, and
        ``by_language_text_only/<language>/...`` gives per-language accuracy on the questions without images, the
        number that compares a text-only model with a multimodal one.
        """
        metrics = compute_pass_majority_metrics(tasks, score_fn=_accuracy, answer_key="predicted_answer")[0]
        for key in BREAKDOWN_KEYS:
            subset = compute_subset_metrics(tasks, subset_key=key, score_fn=_accuracy, answer_key="predicted_answer")
            metrics.update({f"by_{key}/{name}": value for name, value in subset.items()})
        text_only = [task for task in tasks if _first(task, "image_subset") == "text_only"]
        subset = compute_subset_metrics(
            text_only, subset_key="language", score_fn=_accuracy, answer_key="predicted_answer"
        )
        metrics.update({f"by_language_text_only/{name}": value for name, value in subset.items()})

        rollouts = [rollout for task in tasks for rollout in task if "extraction_status" in rollout]
        for status in ("no_boxed", "unparseable"):
            count = sum(rollout["extraction_status"] == status for rollout in rollouts)
            metrics[f"extraction/{status}_total"] = count
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key: dict[str, Any] = {}
        for prefix in ("", "by_image_subset/text_only/", "by_difficulty_tier/hard/"):
            for pattern in ("pass@1[avg-of-{k}]", "pass@{k}", "majority@{k}"):
                found = highest_k_metrics(agent_metrics, prefix + pattern, score_names=SCORE_NAMES)
                key.update(found)
        for status in ("no_boxed", "unparseable"):
            name = f"extraction/{status}_total"
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=JeeNeetVerifier,
    request_model=JeeNeetVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    JeeNeetResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = JeeNeetResourcesServer.run_webserver()  # noqa: F401
