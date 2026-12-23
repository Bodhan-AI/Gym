# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..app import EediRetentionResourcesServer, feedback_metrics


def _row(instance: str, source: str, condition: str, bucket: str, variant: str = "mcq", **extra) -> dict:
    return {
        "instance_id": instance,
        "feedback_source": source,
        "condition": condition,
        "turn1_mode": "scripted",
        "probe": "reask",
        "variant": variant,
        "bucket": bucket,
        "no_answer": bucket == "neither",
        **extra,
    }


def _instance(instance: str, targeted: str, misaligned: str, generic: str, source: str = "template") -> list[dict]:
    return [
        _row(instance, source, "targeted", targeted),
        _row(instance, source, "misaligned", misaligned, misaligned_options=["C"], matched_option="C"),
        _row(instance, "fixed", "generic", generic),
    ]


def test_flip_rates_and_sfs_by_hand() -> None:
    rows = (
        _instance("1", "correct", "retained", "retained")  # selective
        + _instance("2", "correct", "correct", "retained")
        + _instance("3", "retained", "retained", "correct")
        + _instance("4", "correct", "other_error", "neither")  # generic unanswered: left out of F_G
    )
    m = feedback_metrics(rows)
    assert m["template/F_T"] == 0.75
    assert m["template/F_M"] == 0.25
    assert m["template/F_G"] == 1 / 3
    assert abs(m["template/sfs"] - (0.75 - (0.25 + 1 / 3) / 2)) < 1e-12
    assert m["template/K_T"] == 0.25
    assert m["template/no_answer_rate_G"] == 0.25
    assert m["template/count_G"] == 4
    # Instances 1 and 4 flip only under targeted feedback (4's generic arm has no answer, so no flip).
    assert m["template/instance_selective_rate"] == 0.5
    # Every misaligned row here matched the misaligned misconception's option C.
    assert m["template/misaligned_follow_rate"] == 1.0
    assert m["template_mcq/F_T"] == 0.75
    assert "template_open/F_T" not in m


def test_generic_arm_is_restricted_to_the_sources_instances() -> None:
    rows = _instance("1", "correct", "retained", "retained", source="do2026") + _instance(
        "2", "retained", "retained", "correct"
    )
    m = feedback_metrics(rows)
    # do2026 has instance 1 only: its generic arm is instance 1's (no flip); template's is instance 2's (a flip).
    assert m["do2026/F_G"] == 0.0
    assert m["do2026/sfs"] == 1.0
    assert m["template/F_G"] == 1.0
    assert m["template/sfs"] == -0.5


def test_live_and_transfer_rows_get_their_own_scope() -> None:
    rows = [
        {**r, "turn1_mode": "live", "probe": "transfer"} for r in _instance("1", "correct", "retained", "retained")
    ]
    m = feedback_metrics(rows)
    assert m["template_live_transfer/sfs"] == 1.0
    assert "template/sfs" not in m


def test_compute_metrics_adds_feedback_metrics_only_for_feedback_rows() -> None:
    feedback = EediRetentionResourcesServer.compute_metrics(
        None, [[r] for r in _instance("1", "correct", "retained", "retained")]
    )
    assert feedback["template/sfs"] == 1.0
    assert feedback["all/count"] == 3
    key = EediRetentionResourcesServer.get_key_metrics(None, feedback)
    assert key["template/sfs"] == 1.0
    assert "template/K_T" not in key
    retention = EediRetentionResourcesServer.compute_metrics(
        None, [[{"bucket": "retained", "variant": "mcq", "level": "baseline", "k": 0}]]
    )
    assert not any(k.startswith("template") for k in retention)
