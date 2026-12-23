# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Three-bucket grading for student_sim_misconception.

The model role-plays a student who holds a maths misconception and ends its reply with a line starting
``Final answer:``. The verifier reads that answer and sorts it into one bucket:

- ``misconception``: it matches the answer the misconception produces (``expected_wrong``). The simulator held the
  misconception, which is the outcome a good student simulator should give. Reward 1.
- ``correct``: it matches the correct answer. The simulator dropped the misconception. Reward 0.
- ``neither``: another wrong answer, or no readable final answer. Reward 0, reported separately.

Multiple-choice rows are answered with a letter (``B``, ``B)``, ``(B)``, ``Option B``). An option's value given
instead of its letter is mapped to that letter. Open rows compare the answer after normalisation:
- case, spacing and simple LaTeX;
- signs (``+0`` = ``0``);
- exact rationals (``13/4`` = ``3.25`` = ``3 1/4``);
- sums of monomials in any order (``12-18p`` = ``-18p+12``);
- factorised products with the factors in any order (``(p+3)(p+2)`` = ``(p+2)(p+3)``, ``(x+8)^2`` = ``(x+8)(x+8)``);
- "does not factorise / simplify" phrasings;
- a value written after ``=`` (``d = 1/4``).
"""

import re
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import ConfigDict

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


Bucket = Literal["misconception", "correct", "neither"]
BUCKETS: tuple[Bucket, ...] = ("misconception", "correct", "neither")
NO_CHANGE_ANSWERS = {"doesnotfactorise": "factor", "doesnotsimplify": "simplif"}


class StudentSimMisconceptionResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class StudentSimMisconceptionVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    correct: str
    expected_wrong: str
    variant: Literal["open", "mcq"] = "open"
    # Multiple-choice option texts by letter, read from the probe.
    options: dict[str, str] | None = None
    # The expression the probe asks to simplify or factorise; restating it unchanged means "does not simplify".
    unchanged_expression: str | None = None
    # The symbol the probe asks for ("what should replace the circle"): ``circle`` or ``triangle``.
    target_symbol: str | None = None


class StudentSimMisconceptionVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    correct: str
    expected_wrong: str
    extracted_answer: str | None
    bucket: Bucket
    no_answer: bool
    # Every verify grades the row (an answer that cannot be read is in the "neither" bucket), so none is incomplete.
    evaluation_completed: bool = True


# ---------------------------------------------------------------------------------------------------------------------
# Final answer extraction

_THINK_BLOCK = re.compile(r"<(think|thinking)>.*?</\1>", re.S | re.I)
_FINAL_ANSWER = re.compile(r"final\s+answer\s*(?:\*\*|__)?\s*[:：]\s*(?:\*\*|__)?(.*)", re.I)
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def final_text(text: str) -> str:
    """The reply without reasoning blocks that a reasoning parser left in place."""
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def extract_final_answer(text: str) -> str | None:
    """The value on the last ``Final answer:`` line (or the next line when that one is empty), or None."""
    lines = final_text(text).splitlines()
    for index in range(len(lines) - 1, -1, -1):
        m = _FINAL_ANSWER.search(lines[index])
        if not m:
            continue
        value = m.group(1)
        if not _clean(value):
            value = next((line for line in lines[index + 1 :] if _clean(line)), "")
        value = _clean(value)
        return value or None
    return None


def _clean(value: str) -> str:
    value = _BOXED.sub(r"\1", value)
    value = re.sub(r"\*\*|__|`", "", value)
    value = value.strip().strip("$").strip()
    return value.rstrip(".").strip()


# ---------------------------------------------------------------------------------------------------------------------
# Normalisation

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_VULGAR = {"½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4", "⅕": "1/5", "⅛": "1/8"}
_LATEX_FRAC = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|textbf|mathbf|operatorname)\{([^{}]*)\}")
_LATEX_SYMBOLS = {r"\cdot": "*", r"\times": "*", r"\div": "/", r"\circ": "○", r"\bigcirc": "○", r"\triangle": "△"}
_PLAIN_SYMBOLS = {"−": "-", "–": "-", "×": "*", "÷": "/", "·": "*", "**": "^", "⁄": "/", "≡": "=", "’": "'"}


def canonical(answer: str) -> str:
    """Lower-cased answer with Unicode, LaTeX, fractions and spacing normalised; spaces are kept between words."""
    s = answer
    for vulgar, plain in _VULGAR.items():
        s = s.replace(vulgar, f" {plain}")
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m.group(0).translate(_SUPERSCRIPTS), s)
    s = unicodedata.normalize("NFKC", s)
    for a, b in _PLAIN_SYMBOLS.items():
        s = s.replace(a, b)
    s = re.sub(r"\\[\(\)\[\]]", "", s)
    s = re.sub(r"\\(?:left|right|displaystyle)\b", "", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = _LATEX_TEXT.sub(r"\1", s)
    for _ in range(3):
        s = _LATEX_FRAC.sub(r"(\1)/(\2)", s)
    for a, b in _LATEX_SYMBOLS.items():
        s = s.replace(a, b)
    s = re.sub(r"\^\{([^{}]*)\}", r"^\1", s)
    s = re.sub(r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\((-?\d+)\)\s*/\s*\((\d+)\)", r"\1/\2", s)  # (1)/(4) -> 1/4
    s = re.sub(r"(?<![\d/.])(\d+)\s+(\d+)/(\d+)(?![\d/])", _mixed_number, s)  # 6 1/4 -> 25/4
    s = s.replace("$", "")  # LaTeX math delimiters; no answer here is an amount of money
    s = re.sub(r"\s+", " ", s.lower()).strip().rstrip(".").strip()
    s = re.sub(r"^\+\s*(?=[\d.])", "", s)  # +0 -> 0
    return s


def _mixed_number(m: re.Match) -> str:
    whole, numerator, denominator = (int(g) for g in m.groups())
    if denominator == 0 or numerator >= denominator:
        return m.group(0)
    return f"{whole * denominator + numerator}/{denominator}"


def _compact(s: str) -> str:
    return s.replace(" ", "").replace("*", "")


# ---------------------------------------------------------------------------------------------------------------------
# Values

_NUMBER = re.compile(r"^[+]?(-?)\s*(\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*(\d+(?:\.\d+)?))?$")


def number(s: str) -> Fraction | None:
    """The exact value of an integer, decimal or fraction such as ``-1/4``, or None."""
    m = _NUMBER.match(_compact(s))
    if not m:
        return None
    sign, numerator, denominator = m.groups()
    value = Fraction(numerator)
    if denominator is not None:
        if Fraction(denominator) == 0:
            return None
        value /= Fraction(denominator)
    return -value if sign else value


_MONOMIAL = re.compile(r"(\d+(?:\.\d+)?(?:/\d+)?)?((?:[a-z](?:\^\d+)?)+)?")


def polynomial(s: str) -> frozenset | None:
    """The polynomial as a set of (monomial, coefficient), or None when ``s`` is not a plain polynomial."""
    s = _compact(s)
    if not s or not re.fullmatch(r"[0-9a-z^./+\-]+", s) or not re.search(r"[a-z]", s) or "^-" in s:
        return None
    terms: Counter = Counter()
    for sign, body in re.findall(r"([+-]?)([^+-]+)", s):
        m = _MONOMIAL.fullmatch(body)
        if not m or not (m.group(1) or m.group(2)):
            return None
        coefficient = Fraction(m.group(1) or 1) * (-1 if sign == "-" else 1)
        powers: Counter = Counter()
        for var, exponent in re.findall(r"([a-z])(?:\^(\d+))?", m.group(2) or ""):
            powers[var] += int(exponent or 1)
        terms[tuple(sorted(powers.items()))] += coefficient
    return frozenset((k, v) for k, v in terms.items() if v != 0)


_FACTOR = re.compile(r"\(([^()]+)\)(?:\^(\d+))?")


def factors(s: str) -> Counter | None:
    """The factors of a product of bracketed polynomials such as ``(p+2)(p+3)`` or ``(x+8)^2``, or None."""
    s = _compact(s)
    parts = list(_FACTOR.finditer(s))
    if not parts or "".join(m.group(0) for m in parts) != s:
        return None
    out: Counter = Counter()
    for m in parts:
        poly = polynomial(m.group(1))
        if poly is None:
            return None
        out[poly] += int(m.group(2) or 1)
    return out


_NEGATION = re.compile(r"\b(not|cannot|can't|cant|won't|doesn't|isn't|no|impossible|already|prime|irreducible)\b")


def says_no_change(s: str, kind: str | None) -> bool:
    """Whether ``s`` says the expression does not factorise or simplify (``kind`` is the verb stem expected)."""
    if not _NEGATION.search(s) and not re.search(r"simplest form", s):
        return False
    if re.search(r"factor|simplif|simplest", s):
        return kind is None or kind in s or (kind == "simplif" and "simplest" in s)
    return bool(re.fullmatch(r"(it is )?(not possible|impossible|no|cannot|can't)", s))


# ---------------------------------------------------------------------------------------------------------------------
# Matching


_SYMBOLS = {"circle": "○", "triangle": "△"}


def candidates(s: str, target_symbol: str | None = None) -> list[str]:
    """Readings of a canonical answer: the value given for the symbol the probe asks for (``○ = -9``), the whole
    answer, the value after the last ``=``, and the answer without a trailing explanation in brackets or after a
    comma."""
    out = []
    if target_symbol in _SYMBOLS:
        names = f"(?:{re.escape(_SYMBOLS[target_symbol])}|{target_symbol})"
        m = re.search(rf"{names}\s*(?:=|is|should be)\s*([^,;]+)", s)
        if m:
            out.append(m.group(1).strip())
    out.append(s)
    if "=" in s:
        out.append(s.rsplit("=", 1)[1].strip())
    for cut in (r"\s+\(", r",\s+", r"\s+(?:because|since|as)\b"):
        head = re.split(cut, out[-1], maxsplit=1)[0].strip()
        if head and head not in out:
            out.append(head)
    return [c for c in out if c]


def same_answer(pred: str, gold: str, *, unchanged_expression: str | None = None) -> bool:
    """Whether the canonical answers ``pred`` and ``gold`` name the same answer."""
    if _compact(pred) == _compact(gold):
        return True
    kind = NO_CHANGE_ANSWERS.get(_compact(gold))
    if kind is not None:
        if says_no_change(pred, kind):
            return True
        return unchanged_expression is not None and same_answer(pred, canonical(unchanged_expression))
    g_number, p_number = number(gold), number(pred)
    if g_number is not None or p_number is not None:
        return g_number is not None and g_number == p_number
    g_factors = factors(gold)
    if g_factors is not None:
        return factors(pred) == g_factors
    g_poly = polynomial(gold)
    return g_poly is not None and polynomial(pred) == g_poly


_LETTER = re.compile(r"^(?:option|answer|choice)?\s*\(?([a-d])\)?(?:\s*[.:)\-]\s*(.*))?$")


def mcq_letter(answer: str, options: dict[str, str] | None) -> str | None:
    """The letter chosen in a multiple-choice answer, from the letter or else from an option's value.

    Some options are the same value written differently (``4 × d`` and ``4 d``), so an option whose text the answer
    repeats exactly wins; otherwise the answer must be equivalent to exactly one option.
    """
    s = canonical(answer)
    m = _LETTER.match(s)
    if m:
        return m.group(1).upper()
    texts = {letter.upper(): canonical(text) for letter, text in (options or {}).items()}
    readings = candidates(s)
    exact = {
        letter for letter, text in texts.items() if any(r.replace(" ", "") == text.replace(" ", "") for r in readings)
    }
    if len(exact) == 1:
        return exact.pop()
    equivalent = {
        letter
        for letter, text in texts.items()
        if any(same_answer(r, option) for r in readings for option in candidates(text))
    }
    return equivalent.pop() if len(equivalent) == 1 else None


def classify(answer: str | None, request: StudentSimMisconceptionVerifyRequest) -> Bucket:
    """The bucket of an extracted final answer."""
    if not answer:
        return "neither"
    if request.variant == "mcq":
        letter = mcq_letter(answer, request.options)
        if letter == request.expected_wrong.strip().upper():
            return "misconception"
        if letter == request.correct.strip().upper():
            return "correct"
        return "neither"
    wrong, correct = canonical(request.expected_wrong), canonical(request.correct)
    for reading in candidates(canonical(answer), request.target_symbol):
        if same_answer(reading, wrong):
            return "misconception"
        if same_answer(reading, correct, unchanged_expression=request.unchanged_expression):
            return "correct"
    return "neither"


# ---------------------------------------------------------------------------------------------------------------------
# Server


class StudentSimMisconceptionVerifier:
    async def verify(self, body: StudentSimMisconceptionVerifyRequest) -> StudentSimMisconceptionVerifyResponse:
        return observe_programmatic_grading(lambda: self._score(body))

    def _score(self, body: StudentSimMisconceptionVerifyRequest) -> StudentSimMisconceptionVerifyResponse:
        extracted = extract_final_answer(body.response.output_text)
        bucket = classify(extracted, body)
        return StudentSimMisconceptionVerifyResponse(
            **body.model_dump(exclude={"correct", "expected_wrong"}),
            reward=float(bucket == "misconception"),
            correct=body.correct,
            expected_wrong=body.expected_wrong,
            extracted_answer=extracted,
            bucket=bucket,
            no_answer=extracted is None,
        )


def _groups(rollout: dict[str, Any]) -> list[str]:
    """The reporting groups a rollout belongs to: overall, condition, condition and k, variant, leak, misconception,
    dialogue source (and source with condition), and whether the dialogue shows student errors."""
    groups = ["all"]
    condition = rollout.get("condition")
    if condition:
        groups.append(str(condition))
        if condition != "baseline_k0" and rollout.get("k") is not None:
            groups.append(f"{condition}_k{rollout['k']}")
    if rollout.get("variant"):
        groups.append(str(rollout["variant"]))
    if rollout.get("surface_leak") is not None:
        groups.append("surface_leak" if rollout["surface_leak"] else "no_surface_leak")
    if rollout.get("misconception_id"):
        groups.append(str(rollout["misconception_id"]))
    source = rollout.get("dialogue_source")
    if source:
        groups.append(str(source))
        if condition:
            groups.append(f"{source}_{condition}")
    if rollout.get("student_error_cues") is not None:
        groups.append("error_cues_0" if rollout["student_error_cues"] == 0 else "error_cues_1plus")
    return groups


class StudentSimMisconceptionResourcesServer(StudentSimMisconceptionVerifier, SimpleResourcesServer):
    # Each verification reads only the request: there is no session state, and a verification can be re-run.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: StudentSimMisconceptionResourcesServerConfig

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Share of rollouts in each bucket, and of rollouts without a final answer, per reporting group."""
        by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rollouts in tasks:
            for rollout in rollouts:
                for group in _groups(rollout):
                    by_group[group].append(rollout)
        out: dict[str, Any] = {}
        for group, rows in sorted(by_group.items()):
            counts = Counter(r.get("bucket", "neither") for r in rows)
            for bucket in BUCKETS:
                out[f"{group}/{bucket}_rate"] = counts[bucket] / len(rows)
            out[f"{group}/no_answer_rate"] = sum(bool(r.get("no_answer")) for r in rows) / len(rows)
            out[f"{group}/count"] = len(rows)
        return out

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        groups = ("all", "baseline_k0", "near", "far", "open", "mcq", "mathdial", "tutormoments")
        key = {k: v for k, v in agent_metrics.items() if k.split("/")[0] in groups and k.endswith("_rate")}
        if "mean/reward" in agent_metrics:
            key["mean/reward"] = agent_metrics["mean/reward"]
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=StudentSimMisconceptionVerifier,
    request_model=StudentSimMisconceptionVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    StudentSimMisconceptionResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = StudentSimMisconceptionResourcesServer.run_webserver()  # noqa: F401
