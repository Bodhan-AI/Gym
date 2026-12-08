# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate an exact numerical answer written in LaTeX, e.g. ``\\frac{5}{3}``, ``\\frac{3\\pi}{4}``, ``10^{1/3}``.

A small recursive-descent parser over a fixed grammar: numbers, ``+ - * /``, ``\\times``, ``\\cdot``, ``^``,
``\\frac``, ``\\sqrt`` (and ``\\sqrt[n]``), ``\\pi``, ``e``, ``\\ln``, ``\\log`` (``\\log_{b}``), ``\\exp``,
``\\sin``, ``\\cos``, ``\\tan`` (radians), and parentheses or braces. Rational arithmetic stays exact (``Fraction``),
so a value such as 29/200 rounds the way it is written; anything irrational is computed as a float. Any other symbol,
a variable, a list, an interval or an expression that does not evaluate to one finite real number is rejected.

Exponents and input length are bounded, so a hostile answer such as ``10^{10^{10}}`` is rejected rather than computed.
"""

import math
import re
from decimal import Decimal, localcontext
from fractions import Fraction


Value = Fraction | float

MAX_LENGTH = 200
MAX_EXPONENT = 100
# Rational powers are kept exact only while the result stays small; larger ones fall back to floats.
MAX_EXACT_DIGITS = 2000
SIGNIFICANT_DIGITS = 15

_REWRITES = (
    (re.compile(r"\\(?:left|right|displaystyle|bigl?|bigr?|Bigl?|Bigr?)(?![a-zA-Z])"), ""),
    (re.compile(r"\\[,;:! ]|\\q?quad(?![a-zA-Z])|~|\$"), " "),
    (re.compile(r"\\[dt]frac(?![a-zA-Z])"), r"\\frac"),
    (re.compile(r"\\(?:times|cdot|ast)(?![a-zA-Z])|×|·"), "*"),
    (re.compile(r"\\div(?![a-zA-Z])|÷"), "/"),
    (re.compile(r"−"), "-"),
    (re.compile(r"π"), r"\\pi "),
)
# Units after the value: \text{ m}, \mathrm{kJ}, degrees, percent.
_TRAILING_UNIT = re.compile(
    r"(?:\s*(?:\\(?:text|textrm|mathrm|mbox|operatorname)\s*\{[^{}]*\}|\^\s*\{?\s*\\circ\s*\}?|°|\\?%))+\s*$"
)
_TOKEN = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|(?P<command>\\[a-zA-Z]+)|(?P<char>.))"
)
_FUNCTIONS = {"\\ln", "\\log", "\\exp", "\\sin", "\\cos", "\\tan"}
_ATOM_START = {"(", "{", "\\frac", "\\sqrt", "\\pi", "e"} | _FUNCTIONS


class _Reject(ValueError):
    """The text is not one evaluable number."""


def evaluate_number(content: str) -> Decimal | None:
    """Return the value of ``content`` rounded to 15 significant digits, or None if it is not one real number."""
    text = content
    for pattern, replacement in _REWRITES:
        text = pattern.sub(replacement, text)
    text = _TRAILING_UNIT.sub("", text).strip()
    if not text or len(text) > MAX_LENGTH:
        return None
    try:
        value = _Parser(_tokenize(text)).parse()
    except (_Reject, ArithmeticError, ValueError):
        return None
    with localcontext() as context:
        context.prec = SIGNIFICANT_DIGITS
        if isinstance(value, Fraction):
            return Decimal(value.numerator) / Decimal(value.denominator)
        if not math.isfinite(value):
            return None
        return +Decimal(repr(value))


def _tokenize(text: str) -> list[str]:
    tokens, position = [], 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        position = match.end()
        token = match.group("number") or match.group("command") or match.group("char")
        if token is not None and not token.isspace():
            tokens.append(token)
    return tokens


def _is_number(token: str | None) -> bool:
    return token is not None and (token[0].isdigit() or token[0] == ".")


def _number(token: str) -> Value:
    if "e" in token.lower():
        mantissa, exponent = re.split("[eE]", token)
        if abs(int(exponent)) > MAX_EXPONENT:
            raise _Reject(token)
        return Fraction(mantissa) * Fraction(10) ** int(exponent)
    return Fraction(token)


def _add(a: Value, b: Value) -> Value:
    return a + b if isinstance(a, Fraction) and isinstance(b, Fraction) else float(a) + float(b)


def _multiply(a: Value, b: Value) -> Value:
    return a * b if isinstance(a, Fraction) and isinstance(b, Fraction) else float(a) * float(b)


def _divide(a: Value, b: Value) -> Value:
    if b == 0:
        raise _Reject("division by zero")
    return a / b if isinstance(a, Fraction) and isinstance(b, Fraction) else float(a) / float(b)


def _power(base: Value, exponent: Value) -> Value:
    if abs(exponent) > MAX_EXPONENT:
        raise _Reject("exponent too large")
    if isinstance(base, Fraction) and isinstance(exponent, Fraction) and exponent.denominator == 1:
        digits = max(len(str(abs(base.numerator))), len(str(base.denominator)))
        if base == 0 and exponent < 0:
            raise _Reject("zero to a negative power")
        if digits * abs(exponent) <= MAX_EXACT_DIGITS:
            return base ** int(exponent)
    result = float(base) ** float(exponent)
    if isinstance(result, complex):
        raise _Reject("complex result")
    return result


def _root(value: Value, degree: Value) -> Value:
    if degree != int(degree) or int(degree) < 2:
        raise _Reject("root degree must be an integer >= 2")
    degree = int(degree)
    if isinstance(value, Fraction) and value >= 0:
        numerator, denominator = (_exact_root(part, degree) for part in (value.numerator, value.denominator))
        if numerator is not None and denominator is not None:
            return Fraction(numerator, denominator)
    if value < 0:
        if degree % 2 == 0:
            raise _Reject("even root of a negative number")
        return -(float(-value) ** (1 / degree))
    return float(value) ** (1 / degree)


def _exact_root(number: int, degree: int) -> int | None:
    guess = round(number ** (1 / degree))
    return next((c for c in (guess - 1, guess, guess + 1) if c >= 0 and c**degree == number), None)


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def parse(self) -> Value:
        value = self.expression()
        if self.peek() is not None:
            raise _Reject(f"unexpected {self.peek()!r}")
        return value

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise _Reject(f"expected {expected or 'a token'}, found {token!r}")
        self.position += 1
        return token

    def expression(self) -> Value:
        value = self.term()
        while self.peek() in ("+", "-"):
            sign = self.take()
            right = self.term()
            value = _add(value, right if sign == "+" else -right)
        return value

    def term(self) -> Value:
        value = self.unary()
        while True:
            token = self.peek()
            if token in ("*", "/"):
                self.take()
                right = self.unary()
                value = _multiply(value, right) if token == "*" else _divide(value, right)
            elif token in _ATOM_START:  # implicit product: 3\pi, 2\sqrt{3}, 2(1+x); never two bare numbers
                value = _multiply(value, self.power())
            else:
                return value

    def unary(self) -> Value:
        if self.peek() in ("+", "-"):
            sign = self.take()
            value = self.unary()
            return value if sign == "+" else -value
        return self.power()

    def power(self) -> Value:
        base = self.atom()
        if self.peek() == "^":
            self.take()
            sign = -1 if self.peek() == "-" and self.take() else 1
            return _power(base, sign * self.argument(whole_number=True))
        return base

    def argument(self, *, whole_number: bool = False) -> Value:
        """A braced group, or (LaTeX shorthand) one token: ``\\frac12`` reads 1 and 2, ``10^3`` reads 3."""
        token = self.peek()
        if token == "{":
            self.take()
            value = self.expression()
            self.take("}")
            return value
        if _is_number(token) and not whole_number and len(token) > 1 and token[0].isdigit():
            self.tokens[self.position] = token[1:]
            return Fraction(token[0])
        return self.atom()

    def atom(self) -> Value:
        token = self.take()
        if _is_number(token):
            return _number(token)
        if token in ("(", "{", "["):
            closing = {"(": ")", "{": "}", "[": "]"}[token]
            value = self.expression()
            self.take(closing)
            return value
        if token == "\\pi":
            return math.pi
        if token == "e":
            return math.e
        if token == "\\frac":
            numerator = self.argument()
            return _divide(numerator, self.argument())
        if token == "\\sqrt":
            degree: Value = Fraction(2)
            if self.peek() == "[":
                self.take()
                degree = self.expression()
                self.take("]")
            return _root(self.argument(), degree)
        if token in _FUNCTIONS:
            return self.function(token)
        raise _Reject(f"unsupported {token!r}")

    def function(self, name: str) -> Value:
        base: Value | None = None
        if name == "\\log" and self.peek() == "_":
            self.take()
            base = self.argument()
        exponent: Value | None = None
        if self.peek() == "^":  # \sin^2 x
            self.take()
            exponent = self.argument(whole_number=True)
        argument = float(self.power())
        if name == "\\ln":
            result = math.log(argument)
        elif name == "\\log":
            result = math.log(argument, float(base)) if base is not None else math.log10(argument)
        elif name == "\\exp":
            result = math.exp(argument)
        else:
            result = {"\\sin": math.sin, "\\cos": math.cos, "\\tan": math.tan}[name](argument)
        return _power(result, exponent) if exponent is not None else result
