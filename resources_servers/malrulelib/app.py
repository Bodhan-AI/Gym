# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Answer matching for MalruleLib (arXiv 2601.03217).

The model answers in JSON, ``{"Response": "<answer>"}``. The verifier reads the last ``Response`` value of the final
answer and compares it with the expected answer: the correct answer for CRA, the student's (malrule) answer for FMRA and
MRA. The paper's scoring is "normalized matching for algebraic expressions and numerical matching with tolerance for
decimal answers"; its repository ships no scorer, so this is an independent implementation of that description:

- text is normalised (case, spacing, Unicode superscripts and signs, simple LaTeX, ``x = `` before a value);
- numbers compare exactly as rationals (``3/1`` = ``3`` = ``3.0``), with currency and units; units must agree when
  both answers give one. Each answer gets two verdicts: ``reward`` accepts a bare number for an answer with a unit
  (``6`` for ``6 meters``), and ``reward_units_required`` does not. The paper's scorer is unpublished, so both are
  reported (``<task>/accuracy`` and ``<task>/accuracy_units_required``);
- an unrounded float (six or more decimals, e.g. ``1.3333333333333333``) also accepts the same value within 1e-6 or
  rounded to two or more decimals (``1.33``, ``4/3``);
- polynomials compare as sums of monomials (``x² - 26x + 169`` = ``169 - 26x + x^2``);
- comma lists and coordinate pairs compare item by item, in order.

Every row also carries the contrasting answer of the same problem (the correct answer for a malrule target, and the
reverse). A prediction that the matcher also equates with the contrasting answer counts only when it has the expected
answer's exact normalised form. This keeps a student's answer that differs from the correct one only in form
(``8`` vs ``8.0``, ``15/15`` vs ``3/3``) from being credited for the other.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar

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


class MalrulelibResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class MalrulelibVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    expected_answer: str
    contrast_answer: str | None = None
    task: str | None = None


class MalrulelibVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    expected_answer: str
    extracted_answer: str | None
    # The verdict when an answer must also give the unit the expected answer gives (``reward`` accepts a bare number).
    reward_units_required: float
    # Every verify grades the row (an answer that cannot be read scores 0), so none is incomplete.
    evaluation_completed: bool = True


# ---------------------------------------------------------------------------------------------------------------------
# Answer extraction

_THINK_BLOCK = re.compile(r"<(think|thinking)>.*?</\1>", re.S | re.I)
_RESPONSE_STRING = re.compile(r'"(?i:response)"\s*:\s*"((?:[^"\\]|\\.)*)"')
_RESPONSE_NUMBER = re.compile(r'"(?i:response)"\s*:\s*(-?\d[\d.,/eE+\-]*)')


def final_text(text: str) -> str:
    """The answer text without reasoning blocks that a reasoning parser left in place."""
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def extract_response(text: str) -> str | None:
    """The value of the last ``"Response"`` key in the answer, or None when there is none.

    Read with a pattern rather than a JSON parser: models often write LaTeX with single backslashes (``"\\frac{4}{3}"``),
    which JSON would decode as control characters.
    """
    text = final_text(text)
    matches = [(m.start(), m.group(1), True) for m in _RESPONSE_STRING.finditer(text)]
    matches += [(m.start(), m.group(1), False) for m in _RESPONSE_NUMBER.finditer(text)]
    if not matches:
        return None
    _, value, quoted = max(matches)
    if quoted:
        value = re.sub(r'\\(["\\/])', r"\1", value)
    return value.strip()


# ---------------------------------------------------------------------------------------------------------------------
# Normalisation

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_LATEX_FRAC = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|textbf|mathbf|operatorname)\{([^{}]*)\}")
_LATEX_SYMBOLS = {
    r"\leq": "<=",
    r"\le": "<=",
    r"\geq": ">=",
    r"\ge": ">=",
    r"\cdot": "*",
    r"\times": "*",
    r"\div": "/",
    r"\%": "%",
    r"\$": "$",
    r"\circ": "°",
    r"\degree": "°",
}
_PLAIN_SYMBOLS = {"−": "-", "–": "-", "≤": "<=", "≥": ">=", "×": "*", "÷": "/", "·": "*", "**": "^"}


def canonical(answer: str) -> str:
    """Lower-cased answer with Unicode, LaTeX and spacing normalised; spaces are kept between words."""
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m.group(0).translate(_SUPERSCRIPTS), answer)
    s = unicodedata.normalize("NFKC", s)
    for a, b in _PLAIN_SYMBOLS.items():
        s = s.replace(a, b)
    s = re.sub(r"\\[\(\)\[\]]", "", s)
    s = re.sub(r"\\(?:left|right|displaystyle)\b", "", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = _LATEX_TEXT.sub(r"\1", s)
    for _ in range(3):
        s = _LATEX_FRAC.sub(lambda m: _frac_text(m.group(1), m.group(2)), s)
    for a, b in sorted(_LATEX_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(a, b)
    s = re.sub(r"\^\{([^{}]*)\}", r"^\1", s)
    s = re.sub(r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # thousands separators
    s = re.sub(r"\s+", " ", s.lower()).strip().rstrip(".").strip()
    if len(s) >= 2 and s[0] == s[-1] == "$" and s.count("$") == 2:
        s = s[1:-1].strip()  # $...$ math delimiters around a whole answer
    return s


def _frac_text(numerator: str, denominator: str) -> str:
    simple = re.compile(r"-?[\w.]+")
    numerator = numerator if simple.fullmatch(numerator) else f"({numerator})"
    denominator = denominator if simple.fullmatch(denominator) else f"({denominator})"
    return f"{numerator}/{denominator}"


def _compact(s: str) -> str:
    return s.replace(" ", "")


# ---------------------------------------------------------------------------------------------------------------------
# Quantities: a number with optional sign, currency and unit

_UNIT_WORDS = {
    "m": "meter",
    "km": "kilometer",
    "cm": "centimeter",
    "mm": "millimeter",
    "ft": "foot",
    "feet": "foot",
    "in": "inch",
    "inches": "inch",
    "mi": "mile",
    "l": "liter",
    "ml": "milliliter",
    "g": "gram",
    "kg": "kilogram",
    "lb": "pound",
    "lbs": "pound",
    "oz": "ounce",
    "pts": "point",
    "hr": "hour",
    "hrs": "hour",
    "h": "hour",
    "min": "minute",
    "mins": "minute",
    "sec": "second",
    "secs": "second",
    "s": "second",
    "degree": "°",
    "degrees": "°",
    "dollar": "$",
    "dollars": "$",
    "sq": "square",
    "cu": "cubic",
}
_NUMBER = r"\d+\^\d+|\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?|\.\d+"
_QUANTITY = re.compile(rf"^([+-]?)\s*(\$?)\s*([+-]?)\s*({_NUMBER})\s*(.*)$")
# Standard form after `canonical` (which writes × as *): "3.0 * 10^-1", "1.2345 * 10^(8)".
_STANDARD_FORM = re.compile(r"^([+-]?\s*\$?\s*[+-]?)\s*(\d+(?:\.\d+)?)\s*\*\s*10\s*\^\s*\(?([+-]?\d+)\)?\s*(.*)$")


def _unit(text: str) -> str:
    words = re.findall(r"[a-z]+|°[a-z]?|%|\$|\^\d+|²|³", text)
    out = []
    for word in words:
        word = _UNIT_WORDS.get(word, word)
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = _UNIT_WORDS.get(word[:-1], word[:-1])
        out.append(word)
    return " ".join(out)


def _number(text: str) -> Fraction | None:
    if "^" in text:
        base, exponent = text.split("^")
        if int(exponent) > 200:
            return None
        return Fraction(int(base)) ** int(exponent)
    if "/" in text:
        numerator, denominator = text.split("/")
        if Fraction(denominator) == 0:
            return None
        return Fraction(numerator) / Fraction(denominator)
    return Fraction(text)


def quantity(s: str) -> tuple[Fraction, str, str] | None:
    """(value, unit, number text) of an answer like ``-$41``, ``+$27``, ``4.50 cups``, ``3/4`` or ``3.0 * 10^-1``,
    or None."""
    standard = _STANDARD_FORM.match(s)
    if standard and abs(int(standard.group(3))) <= 50:
        prefix, mantissa, exponent, rest = standard.groups()
        # The same number written out as a decimal, so value, unit and rounding are read as for any other number.
        s = f"{prefix}{Decimal(mantissa).scaleb(int(exponent)):f} {rest}".strip()
    m = _QUANTITY.match(s)
    if not m:
        return None
    sign_before, dollar, sign_after, number, rest = m.groups()
    rest = rest.strip()
    if rest and not re.fullmatch(r"[a-z°%$ ^²³\d]*", rest):
        return None  # an expression such as "3x + 1", not a unit
    if re.match(r"\^", rest) or re.search(r"(?<!\^)\d", rest):
        return None  # a power or further numbers ("13 and 29"), not a unit
    if any(len(word) == 1 and word not in _UNIT_WORDS for word in re.findall(r"[a-z]+", re.sub(r"°[a-z]", "°", rest))):
        return None  # "2x", "3x^5y^4": a monomial, not a number with a unit
    value = _number(number)
    if value is None:
        return None
    if (sign_before == "-") != (sign_after == "-"):
        value = -value
    unit = _unit(rest)
    if dollar:
        unit = ("$ " + unit).strip()
    return value, unit, number


def _is_unrounded(number_text: str) -> bool:
    """A decimal printed with six or more significant decimals, such as a Python float of 4/3."""
    if "." not in number_text or "/" in number_text:
        return False
    return len(number_text.split(".")[1].rstrip("0")) >= 6


def _decimals(number_text: str) -> int:
    return len(number_text.split(".")[1]) if "." in number_text and "/" not in number_text else 0


def _degree_units(a: str, b: str) -> bool:
    """A bare degree sign is compatible with a named scale (``71°`` and ``71°F``)."""
    return "°" in (a, b) and a.startswith("°") and b.startswith("°")


def _same_value(
    pred: tuple[Fraction, str, str], gold: tuple[Fraction, str, str], *, require_units: bool = False
) -> bool:
    p, p_unit, p_text = pred
    g, g_unit, g_text = gold
    if require_units and g_unit and not p_unit:
        return False
    if p_unit and g_unit and p_unit != g_unit and not _degree_units(p_unit, g_unit):
        return False
    if p == g:
        return True
    if not _is_unrounded(g_text):
        return False
    if abs(p - g) <= Fraction(1, 10**6) * max(1, abs(g)):
        return True
    places = _decimals(p_text)
    return places >= 2 and round(g, places) == p


# ---------------------------------------------------------------------------------------------------------------------
# Polynomials: sums of monomials with integer exponents

_MONOMIAL = re.compile(r"(\d+(?:\.\d+)?)?((?:[a-z](?:\^\d+)?)+)?")


def polynomial(s: str) -> frozenset | None:
    """The polynomial as a set of (monomial, coefficient), or None when ``s`` is not a plain polynomial."""
    s = _compact(s).replace("*", "")
    if not s or not re.fullmatch(r"[0-9a-z^.+\-]+", s) or not re.search(r"[a-z]", s) or "^-" in s:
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


# ---------------------------------------------------------------------------------------------------------------------
# Matching

_ASSIGNMENT = re.compile(r"^[a-z]\s*=\s*(.+)$")


def _split_items(s: str) -> list[str]:
    """Top-level comma items of ``s`` (commas inside parentheses stay)."""
    items, depth, current = [], 0, []
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            items.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    items.append("".join(current).strip())
    return items


def _atom_equal(pred: str, gold: str, *, require_units: bool = False) -> bool:
    if _compact(pred) == _compact(gold):
        return True
    p_assign, g_assign = _ASSIGNMENT.match(pred), _ASSIGNMENT.match(gold)
    if p_assign and not g_assign and "=" not in gold:
        return _atom_equal(p_assign.group(1), gold, require_units=require_units)
    if g_assign and not p_assign and "=" not in pred:
        return _atom_equal(pred, g_assign.group(1), require_units=require_units)
    p_quantity, g_quantity = quantity(pred), quantity(gold)
    if p_quantity is not None and g_quantity is not None:
        return _same_value(p_quantity, g_quantity, require_units=require_units)
    if re.search(r"[\d^+\-]", gold):
        p_poly, g_poly = polynomial(pred), polynomial(gold)
        if p_poly is not None and g_poly is not None:
            return p_poly == g_poly
    return False


def equivalent(pred: str, gold: str, *, require_units: bool = False) -> bool:
    """Whether two canonical answers name the same answer (with ``require_units``, a unit the gold gives must be
    given)."""
    if _compact(pred) == _compact(gold):
        return True
    pair = re.compile(r"^\((.*)\)$")
    p_pair, g_pair = pair.match(pred), pair.match(gold)
    if p_pair and g_pair:
        pred, gold = p_pair.group(1), g_pair.group(1)
    p_items, g_items = _split_items(pred), _split_items(gold)
    if len(p_items) != len(g_items):
        return False
    return all(_atom_equal(p, g, require_units=require_units) for p, g in zip(p_items, g_items))


def grade(predicted: str | None, expected: str, contrast: str | None = None, *, require_units: bool = False) -> bool:
    """Whether ``predicted`` is the expected answer and not (only) the contrasting answer of the same problem.

    With ``require_units``, an answer that leaves out the unit the expected answer gives (``6`` for ``6 meters``,
    ``12`` for ``$12``) is wrong; otherwise a bare number is accepted.

    An answer followed by a restatement in brackets (``123,450,000 (1.2345 × 10^8)``, ``$225,500 (median)``) is read
    as the answer before the brackets, provided the brackets give the same value or no number at all; ``5 (or 6)``
    stays wrong.
    """
    if predicted is None or not predicted.strip():
        return False
    pred, gold = canonical(predicted), canonical(expected)
    if contrast is not None and _compact(pred) != _compact(gold) and equivalent(pred, canonical(contrast)):
        return False  # the whole answer is the contrasting one (some problems differ only by a bracketed note)
    for candidate in _answer_readings(pred):
        if not equivalent(candidate, gold, require_units=require_units):
            continue
        if contrast is None or _compact(candidate) == _compact(gold):
            return True
        return not equivalent(candidate, canonical(contrast))
    return False


_RESTATED = re.compile(r"^(.+?)\s+\(([^()]*)\)$")  # a space before the bracket: "4(a + b)" is an expression


def _answer_readings(pred: str) -> list[str]:
    """The canonical answer, then (for ``<answer> (<restatement>)``) the answer before the brackets."""
    readings = [pred]
    m = _RESTATED.match(pred)
    if m and not pred.startswith("("):
        head, inner = m.group(1).strip(), m.group(2).strip()
        if head and (not re.search(r"\d", inner) or equivalent(inner, head)):
            readings.append(head)
    return readings


# ---------------------------------------------------------------------------------------------------------------------
# Server


class MalrulelibVerifier:
    async def verify(self, body: MalrulelibVerifyRequest) -> MalrulelibVerifyResponse:
        return observe_programmatic_grading(lambda: self._score(body))

    def _score(self, body: MalrulelibVerifyRequest) -> MalrulelibVerifyResponse:
        extracted = extract_response(body.response.output_text)
        reward = float(grade(extracted, body.expected_answer, body.contrast_answer))
        reward_units_required = float(grade(extracted, body.expected_answer, body.contrast_answer, require_units=True))
        return MalrulelibVerifyResponse(
            **body.model_dump(exclude={"expected_answer", "reward_units_required"}),
            reward=reward,
            reward_units_required=reward_units_required,
            expected_answer=body.expected_answer,
            extracted_answer=extracted,
        )


class MalrulelibResourcesServer(MalrulelibVerifier, SimpleResourcesServer):
    # Each verification reads only the request: there is no session state, and a verification can be re-run.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: MalrulelibResourcesServerConfig

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Accuracy (bare numbers accepted, and with units required) and the share of answers without a readable
        ``Response``, per task and overall."""
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rollouts in tasks:
            for rollout in rollouts:
                by_task[rollout.get("task") or "all"].append(rollout)
                if rollout.get("task"):
                    by_task["all"].append(rollout)
        out: dict[str, Any] = {}
        for task, rows in sorted(by_task.items()):
            out[f"{task}/accuracy"] = sum(float(r["reward"]) for r in rows) / len(rows)
            out[f"{task}/accuracy_units_required"] = sum(
                float(r.get("reward_units_required", r["reward"])) for r in rows
            ) / len(rows)
            out[f"{task}/no_answer"] = sum(r.get("extracted_answer") is None for r in rows) / len(rows)
            out[f"{task}/count"] = len(rows)
        return out

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key = {
            k: v
            for k, v in agent_metrics.items()
            if k.endswith(("/accuracy", "/accuracy_units_required", "/no_answer"))
        }
        if "mean/reward" in agent_metrics:
            key["mean/reward"] = agent_metrics["mean/reward"]
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=MalrulelibVerifier,
    request_model=MalrulelibVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    MalrulelibResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = MalrulelibResourcesServer.run_webserver()  # noqa: F401
