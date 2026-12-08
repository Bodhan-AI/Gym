# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Logic Match and tree edit distance between a predicted and a gold visual-language tree.

The paper (Math2Visual, ACL 2025 Findings, Section 5.1) reports a Logic Match ratio ("operations and quantities exactly
match") and the Zhang-Shasha tree edit distance, but released neither the scoring code nor its exact definitions. The
readings computed here (chosen for this Gym port; see the benchmark README):

Logic Match, result containers excluded from all three:

- ``lm_multiset`` (a): the multisets of operation names are equal, and the input quantities can be paired one-to-one
  with the gold input quantities.
- ``lm_ordered`` (b): same tree shape, same operation at every node, equal quantities at every aligned input.
- ``lm_commutative`` (c, the headline and the reward): as (b), but the inputs of ``addition`` and ``multiplication``
  may appear in any order. Regrouping, e.g. (a+b)+c against a+(b+c), is a different shape and fails (c).

Quantities are compared by a caller-supplied ``equal(gold, predicted)``; the server backs it with math-verify.

Tree edit distance (``zss``, unit insert/delete/relabel costs):

- ``ed`` (headline): operation nodes labelled by name; input containers labelled by all seven attributes, normalised;
  result containers left out.
- ``ed_type_quantity``: input containers labelled by entity_type and entity_quantity only.
- ``ed_with_result``: as ``ed``, plus each result container as the last child of its operation.
"""

import re
from collections import Counter
from collections.abc import Callable, Iterable
from decimal import Decimal, InvalidOperation

import zss

from resources_servers.math2visual.vl_parse import ATTRIBUTES, COMMUTATIVE, Container, Node, leaves


Equal = Callable[[str, str], bool]
ED_VARIANTS = ("ed", "ed_type_quantity", "ed_with_result")
LM_VARIANTS = ("lm_multiset", "lm_ordered", "lm_commutative")


def _perfect_matching(rows: int, columns: int, edge: Callable[[int, int], bool]) -> bool:
    """Whether a one-to-one pairing of all rows with all columns exists (Kuhn's augmenting paths)."""
    if rows != columns:
        return False
    adjacency = [[column for column in range(columns) if edge(row, column)] for row in range(rows)]
    owner: list[int | None] = [None] * columns

    def augment(row: int, seen: set[int]) -> bool:
        for column in adjacency[row]:
            if column in seen:
                continue
            seen.add(column)
            if owner[column] is None or augment(owner[column], seen):
                owner[column] = row
                return True
        return False

    return all(augment(row, set()) for row in range(rows))


def quantity_pairs(gold: Node, predicted: Node) -> set[tuple[str, str]]:
    """Every (gold, predicted) input-quantity pair Logic Match may compare."""
    return {(g.quantity, p.quantity) for g in leaves(gold) for p in leaves(predicted)}


def lm_multiset(gold: Node, predicted: Node, equal: Equal) -> bool:
    if Counter(_operation_names(gold)) != Counter(_operation_names(predicted)):
        return False
    gold_leaves, predicted_leaves = leaves(gold), leaves(predicted)
    return _perfect_matching(
        len(gold_leaves),
        len(predicted_leaves),
        lambda i, j: equal(gold_leaves[i].quantity, predicted_leaves[j].quantity),
    )


def _tree_match(gold: Node, predicted: Node, equal: Equal, *, commutative: bool) -> bool:
    if isinstance(gold, Container) or isinstance(predicted, Container):
        return (
            isinstance(gold, Container)
            and isinstance(predicted, Container)
            and equal(gold.quantity, predicted.quantity)
        )
    if gold.name != predicted.name or len(gold.inputs) != len(predicted.inputs):
        return False
    if commutative and gold.name in COMMUTATIVE:
        return _perfect_matching(
            len(gold.inputs),
            len(predicted.inputs),
            lambda i, j: _tree_match(gold.inputs[i], predicted.inputs[j], equal, commutative=True),
        )
    return all(_tree_match(g, p, equal, commutative=commutative) for g, p in zip(gold.inputs, predicted.inputs))


def lm_ordered(gold: Node, predicted: Node, equal: Equal) -> bool:
    return _tree_match(gold, predicted, equal, commutative=False)


def lm_commutative(gold: Node, predicted: Node, equal: Equal) -> bool:
    return _tree_match(gold, predicted, equal, commutative=True)


def logic_match(gold: Node, predicted: Node, equal: Equal) -> dict[str, bool]:
    return {
        "lm_multiset": lm_multiset(gold, predicted, equal),
        "lm_ordered": lm_ordered(gold, predicted, equal),
        "lm_commutative": lm_commutative(gold, predicted, equal),
    }


def _operation_names(node: Node) -> list[str]:
    if isinstance(node, Container):
        return []
    return [node.name, *(name for child in node.inputs for name in _operation_names(child))]


def normalize_text(value: str) -> str:
    """Lowercase, collapse whitespace and drop surrounding quotes."""
    return " ".join(value.strip().strip("\"'").split()).lower()


def normalize_quantity(value: str) -> str:
    """A plain number in canonical form (``9.0`` -> ``9``, ``.50`` -> ``0.5``, ``1,000`` -> ``1000``); else text."""
    text = normalize_text(value)
    candidate = re.sub(r"^\$|,", "", text)
    try:
        number = Decimal(candidate)
    except InvalidOperation:
        return text
    if not number.is_finite():
        return text
    return format(number.normalize(), "f") if number != 0 else "0"


def _container_label(container: Container, variant: str) -> tuple[str, ...]:
    attributes = container.attributes
    if variant == "ed_type_quantity":
        return (
            "container",
            normalize_text(attributes.get("entity_type", "")),
            normalize_quantity(attributes.get("entity_quantity", "")),
        )
    values = tuple(
        normalize_quantity(attributes.get(key, ""))
        if key == "entity_quantity"
        else normalize_text(attributes.get(key, ""))
        for key in ATTRIBUTES
    )
    return ("container", *values)


def zss_tree(node: Node, variant: str) -> zss.Node:
    """The labelled tree for one edit-distance variant."""
    if isinstance(node, Container):
        return zss.Node(_container_label(node, variant))
    tree = zss.Node(("operation", node.name))
    for child in node.inputs:
        tree.addkid(zss_tree(child, variant))
    if variant == "ed_with_result" and node.result is not None:
        tree.addkid(zss.Node(("result", *_container_label(node.result, variant)[1:])))
    return tree


def tree_size(node: Node, variant: str) -> int:
    return _count(zss_tree(node, variant))


def _count(tree: zss.Node) -> int:
    return 1 + sum(_count(child) for child in tree.children)


def _label_distance(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    return 0 if a == b else 1


def edit_distances(gold: Node, predicted: Node, variants: Iterable[str] = ED_VARIANTS) -> dict[str, float]:
    return {
        variant: float(
            zss.simple_distance(zss_tree(gold, variant), zss_tree(predicted, variant), label_dist=_label_distance)
        )
        for variant in variants
    }
