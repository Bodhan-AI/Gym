# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from benchmarks.pedagogy_cdpk_send.breakdown import compute_breakdown


def _input(index: int, category: str) -> dict:
    return {
        "_ng_task_index": index,
        "metadata": {
            "secondary_category": category,
            "pedagogical_subdomain": "Assessment",
            "age_group": "Primary",
            "year": 2019,
        },
    }


INPUTS = [_input(0, "Maths"), _input(1, "Maths"), _input(2, "Science")]


def test_accuracy_and_no_answer_are_grouped_by_metadata_field() -> None:
    rollouts = [
        {"_ng_task_index": 0, "reward": 1.0, "extracted_answer": "A"},
        {"_ng_task_index": 1, "reward": 0.0, "extracted_answer": None},
        {"_ng_task_index": 2, "reward": 1.0, "extracted_answer": "C"},
    ]

    breakdown = compute_breakdown(rollouts, INPUTS)["breakdown"]

    assert breakdown["secondary_category"]["Maths"] == {"n": 2, "accuracy": 0.5, "no_answer": 0.5}
    assert breakdown["secondary_category"]["Science"] == {"n": 1, "accuracy": 1.0, "no_answer": 0.0}
    assert breakdown["overall"]["overall"]["accuracy"] == pytest.approx(2 / 3)
    assert breakdown["year"]["2019"]["n"] == 3


def test_masked_and_failed_rollouts_leave_every_count() -> None:
    rollouts = [
        {"_ng_task_index": 0, "reward": 1.0, "extracted_answer": "A"},
        {"_ng_task_index": 1, "reward": 0.0, "mask_sample": True},
        {"_ng_task_index": 2, "failure_kind": "simple_agent:provider_unavailable"},
    ]

    result = compute_breakdown(rollouts, INPUTS)

    assert result["num_rollouts_excluded"] == 2
    assert result["num_tasks_scored"] == 1
    assert result["breakdown"]["overall"]["overall"] == {"n": 1, "accuracy": 1.0, "no_answer": 0.0}


def test_repeated_rollouts_of_a_task_each_count() -> None:
    rollouts = [
        {"_ng_task_index": 0, "reward": 1.0, "extracted_answer": "A"},
        {"_ng_task_index": 0, "reward": 0.0, "extracted_answer": "B"},
    ]

    result = compute_breakdown(rollouts, INPUTS)

    assert result["num_tasks_scored"] == 1
    assert result["breakdown"]["secondary_category"]["Maths"] == {"n": 2, "accuracy": 0.5, "no_answer": 0.0}
