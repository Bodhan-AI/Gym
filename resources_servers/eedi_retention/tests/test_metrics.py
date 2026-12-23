# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..app import BUCKETS, EediRetentionResourcesServer


def _row(bucket: str, level: str = "near", k: int = 2, variant: str = "open", **extra) -> dict:
    return {
        "bucket": bucket,
        "no_answer": bucket == "neither",
        "reward": float(bucket == "retained"),
        "level": level,
        "k": k,
        "variant": variant,
        "leak": False,
        "multi_option": False,
        "student_error_cues": 0,
        **extra,
    }


def test_compute_metrics_buckets_per_group_without_ambiguous_rows() -> None:
    tasks = [
        [_row("retained", "baseline", 0, "mcq", student_error_cues=None, leak=None)],
        [_row("retained", judged=True)],
        [_row("correct", "mid", 8)],
        [_row("other_error", "far", 4, "mcq", student_error_cues=2)],
        [_row("unmatched")],
        [_row("correct", ambiguous=True)],
    ]
    metrics = EediRetentionResourcesServer.compute_metrics(None, tasks)
    assert metrics["all/count"] == 5
    assert metrics["all/retained_rate"] == 0.4
    assert metrics["all/unmatched_rate"] == 0.2
    assert metrics["ambiguous/count"] == 1
    assert metrics["judged/count"] == 1
    assert metrics["baseline/count"] == 1
    assert "baseline_k0/count" not in metrics
    assert metrics["near_k2/retained_rate"] == 0.5
    assert metrics["mid_open/correct_rate"] == 1.0
    assert metrics["error_cues_1plus/count"] == 1
    assert metrics["mcq/retained_rate"] == 0.5
    for group in ("all", "near", "mcq", "open"):
        assert abs(sum(metrics[f"{group}/{b}_rate"] for b in BUCKETS) - 1.0) < 1e-12


def test_get_key_metrics_keeps_headline_groups() -> None:
    agent_metrics = {
        "all/retained_rate": 0.5,
        "near/correct_rate": 0.2,
        "near_k2/retained_rate": 0.4,
        "mcq/count": 3,
        "judged/count": 7,
        "mean/reward": 0.5,
    }
    key = EediRetentionResourcesServer.get_key_metrics(None, agent_metrics)
    assert key == {"all/retained_rate": 0.5, "near/correct_rate": 0.2, "judged/count": 7, "mean/reward": 0.5}
