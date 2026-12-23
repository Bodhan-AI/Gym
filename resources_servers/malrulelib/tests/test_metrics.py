# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..app import MalrulelibResourcesServer


def _row(task: str, reward: float, extracted: str | None = "1") -> dict:
    return {"task": task, "reward": reward, "extracted_answer": extracted}


def test_compute_metrics_reports_each_task_and_the_pool() -> None:
    tasks = [
        [_row("cra", 1.0)],
        [_row("cra", 0.0, None)],
        [_row("mra_cross_answer_only", 1.0)],
        [_row("mra_cross_answer_only", 1.0)],
        [_row("mra_cross_answer_only", 0.0)],
    ]
    metrics = MalrulelibResourcesServer.compute_metrics(None, tasks)
    assert metrics["cra/accuracy"] == 0.5
    assert metrics["cra/no_answer"] == 0.5
    assert metrics["cra/count"] == 2
    assert metrics["mra_cross_answer_only/accuracy"] == 2 / 3
    assert metrics["mra_cross_answer_only/no_answer"] == 0.0
    assert metrics["all/accuracy"] == 3 / 5
    assert metrics["all/count"] == 5


def test_get_key_metrics_keeps_accuracy_and_no_answer() -> None:
    agent_metrics = {"cra/accuracy": 0.5, "cra/no_answer": 0.1, "cra/count": 2, "mean/reward": 0.5, "other": 1}
    key = MalrulelibResourcesServer.get_key_metrics(None, agent_metrics)
    assert key == {"cra/accuracy": 0.5, "cra/no_answer": 0.1, "mean/reward": 0.5}


def test_compute_metrics_reports_units_required_accuracy() -> None:
    tasks = [
        [{"task": "cra", "reward": 1.0, "reward_units_required": 0.0, "extracted_answer": "6"}],
        [{"task": "cra", "reward": 1.0, "reward_units_required": 1.0, "extracted_answer": "6 m"}],
    ]
    metrics = MalrulelibResourcesServer.compute_metrics(None, tasks)
    assert metrics["cra/accuracy"] == 1.0
    assert metrics["cra/accuracy_units_required"] == 0.5
    key = MalrulelibResourcesServer.get_key_metrics(None, metrics)
    assert key["cra/accuracy_units_required"] == 0.5
