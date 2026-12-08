# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parser for Math2Visual "visual language" (VL) expressions.

A VL expression is a tree ``op(container1[...], container2[...], result_container[...])`` whose inputs may be nested
operations. Each container carries up to seven ``key: value`` attributes (entity_name, entity_type, entity_quantity,
container_name, container_type, attr_name, attr_type).

The parser keeps the leniency of the authors' ``parse_dsl`` (eth-lre/math2visual@8c42a2c,
``generate_visual_formal.py``): an operation is any ``word(`` ... up to the LAST ``)`` of its text, inputs are split
at top-level commas, a container is ``word[`` ... up to its first ``]``, missing closing brackets are tolerated, and
unknown attributes are kept. These fixes are applied on top:

- ``<think>`` blocks and code fences are dropped, and the expression is taken after the LAST ``visual_language:``
  marker (case-insensitive; ``visual language:`` and markdown bold also count). Without a marker the answer is
  unparseable, as in the authors' ``extract_visual_language``. Text after the expression's closing parenthesis is
  ignored, and ``<...>`` around the expression (the prompt's placeholder syntax) is removed.
- ``comparison`` may be nested (the authors' list of nestable operations omits it).
- Attributes are split only at commas that start a new ``key:``, so ``entity_quantity: 1,000`` stays one value (the
  authors' split turns it into 1).
- A container slot whose name starts with ``result`` (``result_container``, ``result_entity``) is a result; the
  authors' parser treats only ``result_container`` as one.
- Quantities stay strings. A non-numeric quantity is compared as written (never silently 0.0, as in the authors'
  parser); see ``vl_metrics``.
"""

import re
from dataclasses import dataclass, field


ATTRIBUTES = (
    "entity_name",
    "entity_type",
    "entity_quantity",
    "container_name",
    "container_type",
    "attr_name",
    "attr_type",
)
OPERATIONS = (
    "addition",
    "subtraction",
    "multiplication",
    "division",
    "surplus",
    "unittrans",
    "area",
    "comparison",
)
COMMUTATIVE = frozenset({"addition", "multiplication"})

THINK_BLOCK = re.compile(r"<(think|thinking)\b[^>]*>.*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL)
THINK_END = re.compile(r"</(?:think|thinking)\s*>", re.IGNORECASE)
MARKER = re.compile(r"visual[ _]language[*_\s]*:", re.IGNORECASE)
OPERATION_START = re.compile(r"(\w+)\s*\(")
CONTAINER = re.compile(r"(\w+)\[(.*?)\]", re.DOTALL)
CONTAINER_OPEN = re.compile(r"(\w+)\[(.*)", re.DOTALL)
ATTRIBUTE_SPLIT = re.compile(r",(?=\s*\w+\s*:)")


class VLParseError(ValueError):
    """The text holds no parseable visual-language expression. ``kind`` names the reason."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Container:
    slot: str
    attributes: dict[str, str] = field(hash=False)

    @property
    def quantity(self) -> str:
        return self.attributes.get("entity_quantity", "")


@dataclass(frozen=True)
class Operation:
    name: str
    inputs: tuple["Operation | Container", ...]
    result: Container | None = None


Node = Operation | Container


def strip_reasoning(text: str) -> str:
    """Drop <think>/<thinking> blocks, and anything before a closing tag whose opening tag is missing."""
    return THINK_END.split(THINK_BLOCK.sub("", text))[-1]


def extract_expression(text: str) -> str:
    """The VL expression in a model answer: from the operation after the last marker to its closing parenthesis.

    Raises ``VLParseError`` (kind ``no_marker`` or ``no_expression``).
    """
    text = strip_reasoning(text or "")
    markers = list(MARKER.finditer(text))
    if not markers:
        raise VLParseError("no_marker", "no 'visual_language:' marker in the answer")
    tail = text[markers[-1].end() :]
    start = OPERATION_START.search(tail)
    if start is None:
        raise VLParseError("no_expression", "no 'operation(' after the last 'visual_language:' marker")
    expression = tail[start.start() :]
    depth = 0
    for index, char in enumerate(expression):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return expression[: index + 1]
    # Unbalanced: keep everything, as the authors' greedy pattern does, minus trailing fences and placeholder '>'.
    return re.sub(r"[\s`>*]+$", "", expression)


def _split_top_level(inside: str) -> list[str]:
    """Split at commas outside parentheses and square brackets (the authors' ``split_entities``)."""
    pieces, buffer, parens, brackets = [], [], 0, 0
    for char in inside:
        if char == "(":
            parens += 1
        elif char == ")":
            parens -= 1
        elif char == "[":
            brackets += 1
        elif char == "]":
            brackets -= 1
        if char == "," and parens == 0 and brackets == 0:
            pieces.append("".join(buffer).strip())
            buffer = []
        else:
            buffer.append(char)
    if buffer:
        pieces.append("".join(buffer).strip())
    return pieces


def _parse_container(piece: str) -> Container:
    match = CONTAINER.match(piece) or CONTAINER_OPEN.match(piece)
    if match is None:
        raise VLParseError("bad_container", f"not an operation or a container: {piece[:200]!r}")
    slot, content = match.groups()
    attributes: dict[str, str] = {}
    for part in ATTRIBUTE_SPLIT.split(content):
        if ":" in part:
            key, value = part.split(":", 1)
            attributes[key.strip()] = value.strip()
    return Container(slot=slot, attributes=attributes)


def _parse_operation(text: str, depth: int, budget: list[int]) -> Operation:
    if depth > 64:
        raise VLParseError("too_deep", "visual language nested more than 64 levels")
    text = " ".join(text.strip().split())
    match = re.match(r"(\w+)\s*\((.*)\)", text) or re.match(r"(\w+)\s*\((.*)", text)
    if match is None:
        raise VLParseError("bad_operation", f"not an operation: {text[:200]!r}")
    name, inside = match.groups()
    inputs: list[Node] = []
    result = None
    for piece in _split_top_level(inside):
        if not piece:
            continue
        budget[0] -= 1
        if budget[0] < 0:
            raise VLParseError("too_large", "visual language has too many nodes")
        if any(piece.startswith(operation) for operation in OPERATIONS) and not CONTAINER.match(piece):
            inputs.append(_parse_operation(piece, depth + 1, budget))
            continue
        container = _parse_container(piece)
        if container.slot.lower().startswith("result"):
            result = container
        else:
            inputs.append(container)
    return Operation(name=name.lower(), inputs=tuple(inputs), result=result)


def parse_vl(expression: str, max_nodes: int = 256) -> Operation:
    """Parse one VL expression (no marker). Raises ``VLParseError``."""
    expression = expression.strip().strip("`").strip()
    if expression.startswith("<") and expression.endswith(">"):
        expression = expression[1:-1].strip()
    return _parse_operation(expression, 0, [max_nodes])


def parse_answer(text: str, max_nodes: int = 256) -> Operation:
    """Extract and parse the VL expression from a model answer. Raises ``VLParseError``."""
    return parse_vl(extract_expression(text), max_nodes=max_nodes)


def leaves(node: Node) -> list[Container]:
    """Input containers in left-to-right order (results excluded)."""
    if isinstance(node, Container):
        return [node]
    return [leaf for child in node.inputs for leaf in leaves(child)]


def operations(node: Node) -> list[str]:
    """Operation names in pre-order."""
    if isinstance(node, Container):
        return []
    return [node.name, *(name for child in node.inputs for name in operations(child))]


def result_containers(node: Node) -> list[Container]:
    if isinstance(node, Container):
        return []
    found = [result for child in node.inputs for result in result_containers(child)]
    return [*found, node.result] if node.result is not None else found
