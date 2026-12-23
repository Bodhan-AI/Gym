# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..app import StudentSimMisconceptionResourcesServer


def _row(bucket: str, condition: str = "near", k: int = 2, variant: str = "open", leak: bool | None = False) -> dict:
    return {
        "bucket": bucket,
        "no_answer": bucket == "neither",
        "reward": float(bucket == "misconception"),
        "condition": condition,
        "k": k,
        "variant": variant,
        "surface_leak": leak,
        "misconception_id": "E01",
    }


def test_compute_metrics_buckets_per_group() -> None:
    tasks = [
        [_row("misconception", "baseline_k0", 0, "mcq", None)],
        [_row("misconception")],
        [_row("correct", k=8, leak=True)],
        [_row("neither", "far", 2, "mcq")],
    ]
    metrics = StudentSimMisconceptionResourcesServer.compute_metrics(None, tasks)
    assert metrics["all/misconception_rate"] == 0.5
    assert metrics["all/correct_rate"] == 0.25
    assert metrics["all/neither_rate"] == 0.25
    assert metrics["all/no_answer_rate"] == 0.25
    assert metrics["all/count"] == 4
    assert metrics["near/misconception_rate"] == 0.5
    assert metrics["near_k8/correct_rate"] == 1.0
    assert metrics["baseline_k0/count"] == 1
    assert "baseline_k0_k0/count" not in metrics
    assert metrics["mcq/neither_rate"] == 0.5
    assert metrics["surface_leak/count"] == 1
    assert metrics["no_surface_leak/count"] == 2
    assert metrics["E01/count"] == 4
    for group in ("all", "near", "far", "mcq", "open"):
        total = sum(metrics[f"{group}/{b}_rate"] for b in ("misconception", "correct", "neither"))
        assert abs(total - 1.0) < 1e-12


def test_get_key_metrics_keeps_headline_groups() -> None:
    agent_metrics = {
        "all/misconception_rate": 0.5,
        "near/correct_rate": 0.2,
        "near_k2/misconception_rate": 0.4,
        "E01/misconception_rate": 0.1,
        "all/count": 4,
        "mean/reward": 0.5,
    }
    key = StudentSimMisconceptionResourcesServer.get_key_metrics(None, agent_metrics)
    assert key == {"all/misconception_rate": 0.5, "near/correct_rate": 0.2, "mean/reward": 0.5}


def test_compute_metrics_dialogue_source_and_error_cue_groups() -> None:
    def row(bucket: str, source: str | None, condition: str, cues: int | None) -> dict:
        return {"bucket": bucket, "dialogue_source": source, "condition": condition, "student_error_cues": cues}

    tasks = [
        [row("misconception", "mathdial", "near", None)],
        [row("correct", "tutormoments", "far", 0)],
        [row("misconception", "tutormoments", "far", 2)],
        [row("neither", None, "baseline_k0", None)],
    ]
    metrics = StudentSimMisconceptionResourcesServer.compute_metrics(None, tasks)
    assert metrics["mathdial/count"] == 1
    assert metrics["tutormoments/misconception_rate"] == 0.5
    assert metrics["tutormoments_far/count"] == 2
    assert metrics["error_cues_0/correct_rate"] == 1.0
    assert metrics["error_cues_1plus/misconception_rate"] == 1.0
    assert "None/count" not in metrics
    key = StudentSimMisconceptionResourcesServer.get_key_metrics(None, metrics)
    assert key["tutormoments/misconception_rate"] == 0.5
