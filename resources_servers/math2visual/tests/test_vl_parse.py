# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from resources_servers.math2visual.vl_parse import (
    Container,
    Operation,
    VLParseError,
    extract_expression,
    leaves,
    operations,
    parse_answer,
    parse_vl,
    result_containers,
)


def box(quantity: str, name: str = "apple", slot: str = "container1") -> str:
    return (
        f"{slot}[entity_name: {name}, entity_type: {name}, entity_quantity: {quantity}, container_name: Jo, "
        "container_type: girl, attr_name:, attr_type:]"
    )


SIMPLE = f"addition({box('3')}, {box('2', slot='container2')}, {box('5', slot='result_container')})"


def test_parse_simple_tree() -> None:
    tree = parse_vl(SIMPLE)
    assert tree.name == "addition"
    assert [leaf.quantity for leaf in tree.inputs] == ["3", "2"]
    assert tree.result is not None and tree.result.quantity == "5"
    assert tree.inputs[0].attributes == {
        "entity_name": "apple",
        "entity_type": "apple",
        "entity_quantity": "3",
        "container_name": "Jo",
        "container_type": "girl",
        "attr_name": "",
        "attr_type": "",
    }


@pytest.mark.parametrize(
    "answer",
    [
        f"Reasoning first.\nvisual_language:{SIMPLE}",
        f"<think>visual_language: subtraction({box('1')})</think>visual_language: {SIMPLE}",
        f"thinking leaked</think>\nVisual Language: {SIMPLE}\nThat is my answer.",
        f"**visual_language:** `{SIMPLE}`",
        f"visual_language:<{SIMPLE}>",
        f"visual_language:\n```\n{SIMPLE}\n```",
        f"visual_language: wrong(x)\n\nfinal visual_language: {SIMPLE}",
    ],
)
def test_extracts_the_expression_after_the_last_marker(answer: str) -> None:
    assert extract_expression(answer) == SIMPLE
    assert parse_answer(answer).name == "addition"


def test_marker_is_required() -> None:
    with pytest.raises(VLParseError) as error:
        parse_answer(SIMPLE)
    assert error.value.kind == "no_marker"


def test_marker_without_operation() -> None:
    with pytest.raises(VLParseError) as error:
        extract_expression("visual_language: I could not do it")
    assert error.value.kind == "no_expression"


def test_unbalanced_expression_is_kept_to_the_end() -> None:
    truncated = SIMPLE[:-1] + "\n```"
    expression = extract_expression("visual_language: " + truncated)
    assert expression == SIMPLE[:-1]
    tree = parse_vl(expression)
    assert [leaf.quantity for leaf in tree.inputs] == ["3", "2"] and tree.result.quantity == "5"


def test_nested_operations_and_comparison() -> None:
    inner = f"subtraction({box('9')}, {box('4', slot='container2')}, {box('5', slot='result_container')})"
    tree = parse_vl(
        f"comparison(addition({box('1')}, {box('1', slot='container2')}), {inner}, {box('', slot='result_container')})"
    )
    assert operations(tree) == ["comparison", "addition", "subtraction"]
    assert [leaf.quantity for leaf in leaves(tree)] == ["1", "1", "9", "4"]
    assert [result.quantity for result in result_containers(tree)] == ["5", ""]
    nested = parse_vl(
        f"addition(comparison({box('1')}, {box('2', slot='container2')}), {box('3', slot='container2')})"
    )
    assert isinstance(nested.inputs[0], Operation) and nested.inputs[0].name == "comparison"


def test_commas_inside_values_and_result_entity_slot() -> None:
    text = (
        "addition(container1[entity_name: total candy after Bob, Mary, and Sue, entity_quantity: 1,000], "
        "container2[entity_quantity: 2], result_entity[entity_quantity: 1002], )"
    )
    tree = parse_vl(text)
    assert tree.inputs[0].attributes["entity_name"] == "total candy after Bob, Mary, and Sue"
    assert tree.inputs[0].quantity == "1,000"
    assert tree.result == Container("result_entity", {"entity_quantity": "1002"})
    assert len(tree.inputs) == 2


def test_unknown_attributes_are_kept_and_missing_bracket_tolerated() -> None:
    tree = parse_vl("ADDITION(container1[colour: red, entity_quantity: 3], container2[entity_quantity: 4")
    assert tree.name == "addition"
    assert tree.inputs[0].attributes == {"colour": "red", "entity_quantity": "3"}
    assert tree.inputs[1].quantity == "4"
    assert Container("c", {}).quantity == ""


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("addition(3, 4)", "bad_container"),
        ("just words", "bad_operation"),
        ("addition(" + ", ".join(box(str(i)) for i in range(300)) + ")", "too_large"),
        ("addition(" * 70 + box("1") + ")" * 70, "too_deep"),
    ],
)
def test_parse_errors(text: str, kind: str) -> None:
    with pytest.raises(VLParseError) as error:
        parse_vl(text)
    assert error.value.kind == kind


def test_helpers_on_a_bare_container() -> None:
    container = Container("container1", {"entity_quantity": "2"})
    assert leaves(container) == [container]
    assert operations(container) == []
    assert result_containers(container) == []
