# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Any

import pytest

from resources_servers.math2visual.vl_metrics import (
    ED_VARIANTS,
    _perfect_matching,
    edit_distances,
    logic_match,
    normalize_quantity,
    quantity_pairs,
    tree_size,
)
from resources_servers.math2visual.vl_parse import parse_vl


def box(quantity: str, name: str = "apple", slot: str = "container1", owner: str = "Jo") -> str:
    return f"{slot}[entity_name: {name}, entity_type: {name}, entity_quantity: {quantity}, container_name: {owner}]"


def op(name: str, *inputs: str, result: str = "9") -> str:
    return f"{name}({', '.join(inputs)}, {box(result, slot='result_container')})"


def same(gold: str, predicted: str) -> bool:
    return normalize_quantity(gold) == normalize_quantity(predicted)


def test_every_example_matches_itself(examples: dict[str, dict[str, Any]]) -> None:
    for row in examples.values():
        tree = parse_vl(row["verifier_metadata"]["gold_visual_language"])
        assert logic_match(tree, tree, same) == {"lm_multiset": True, "lm_ordered": True, "lm_commutative": True}
        assert edit_distances(tree, tree) == {variant: 0.0 for variant in ED_VARIANTS}


def test_swapped_addition_operands_pass_commutative_reading() -> None:
    gold = parse_vl(op("addition", box("3"), box("2", slot="container2")))
    swapped = parse_vl(op("addition", box("2"), box("3", slot="container2")))
    assert logic_match(gold, swapped, same) == {"lm_multiset": True, "lm_ordered": False, "lm_commutative": True}


def test_reversed_subtraction_fails_tree_readings() -> None:
    gold = parse_vl(op("subtraction", box("9"), box("4", slot="container2")))
    reversed_ = parse_vl(op("subtraction", box("4"), box("9", slot="container2")))
    assert logic_match(gold, reversed_, same) == {"lm_multiset": True, "lm_ordered": False, "lm_commutative": False}


def test_regrouped_addition_is_a_different_shape() -> None:
    gold = parse_vl(op("addition", op("addition", box("1"), box("2")), box("3")))
    regrouped = parse_vl(op("addition", box("1"), op("addition", box("2"), box("3"))))
    swapped_inner = parse_vl(op("addition", box("3"), op("addition", box("2"), box("1"))))
    assert logic_match(gold, regrouped, same) == {"lm_multiset": True, "lm_ordered": False, "lm_commutative": False}
    assert logic_match(gold, swapped_inner, same)["lm_commutative"] is True


def test_wrong_quantity_operation_or_arity_fails_everything() -> None:
    gold = parse_vl(op("multiplication", box("6"), box("8", slot="container2")))
    for predicted in (
        op("multiplication", box("6"), box("7", slot="container2")),
        op("addition", box("6"), box("8", slot="container2")),
        op("multiplication", box("6"), box("8"), box("1")),
        op("multiplication", op("addition", box("6"), box("0")), box("8")),
    ):
        assert not any(logic_match(gold, parse_vl(predicted), same).values()), predicted


def test_result_quantities_are_ignored_by_logic_match() -> None:
    gold = parse_vl(op("addition", box("3"), box("2"), result="5"))
    predicted = parse_vl(op("addition", box("3"), box("2"), result="6"))
    assert all(logic_match(gold, predicted, same).values())
    assert edit_distances(gold, predicted) == {"ed": 0.0, "ed_type_quantity": 0.0, "ed_with_result": 1.0}


def test_container_label_variants() -> None:
    gold = parse_vl(op("addition", box("3"), box("2")))
    renamed = parse_vl(op("addition", box("3", owner="Al"), box("2.0")))
    assert edit_distances(gold, renamed) == {"ed": 1.0, "ed_type_quantity": 0.0, "ed_with_result": 1.0}
    assert edit_distances(gold, parse_vl(op("addition", box("3"), box("2"), box("4")))) == {
        "ed": 1.0,
        "ed_type_quantity": 1.0,
        "ed_with_result": 1.0,
    }
    assert tree_size(gold, "ed") == 3 and tree_size(gold, "ed_with_result") == 4


def test_quantity_pairs() -> None:
    gold = parse_vl(op("addition", box("3"), box("2")))
    predicted = parse_vl(op("addition", box("3"), box("x")))
    assert quantity_pairs(gold, predicted) == {("3", "3"), ("3", "x"), ("2", "3"), ("2", "x")}


@pytest.mark.parametrize(
    ("value", "expected"),
    [("9.0", "9"), (".50", "0.5"), ("1,000", "1000"), ("$5", "5"), ("0.00", "0"), (" Nine ", "nine"), ("nan", "nan")],
)
def test_normalize_quantity(value: str, expected: str) -> None:
    assert normalize_quantity(value) == expected


def test_perfect_matching_needs_augmenting_paths() -> None:
    edges = {(0, 0), (0, 1), (1, 0)}
    assert _perfect_matching(2, 2, lambda i, j: (i, j) in edges)
    assert not _perfect_matching(2, 2, lambda i, j: j == 0)
    assert not _perfect_matching(2, 3, lambda i, j: True)
