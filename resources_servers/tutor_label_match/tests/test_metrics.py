# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

from ..app import NO_PREDICTION, TutorLabelMatchResourcesServer, label_metrics


def test_balanced_metrics_binary() -> None:
    # 2 positives (1 found), 2 negatives (2 found).
    m = label_metrics([("1", "1"), ("1", "0"), ("0", "0"), ("0", "0")], positive="1")
    assert m["tpr"] == 0.5 and m["tnr"] == 1.0
    assert math.isclose(m["balanced_accuracy"], 0.75)
    assert math.isclose(m["balanced_f1"], 2 * 0.5 / 1.5)
    assert m["accuracy"] == 0.75


def test_error_id_negative_side_needs_exact_step() -> None:
    m = label_metrics([("-1", "-1"), ("3", "3"), ("3", "2"), ("4", NO_PREDICTION)], positive="-1")
    assert m["tpr"] == 1.0
    assert math.isclose(m["tnr"], 1 / 3)
    assert m["no_answer"] == 0.25


def test_compute_metrics_pools_steps_and_response_group() -> None:
    rollouts = [
        [{"reward": 1.0, "positive_label": "1", "label_pairs": {"h2v": [["1", "1"], ["0", "0"]], "h2v/response": [["0", "0"]]}}],
        [{"reward": 0.5, "positive_label": "1", "label_pairs": {"h2v": [["1", "1"], ["1", "0"]], "h2v/response": [["1", "0"]]}}],
    ]
    out = TutorLabelMatchResourcesServer.compute_metrics(None, rollouts)
    assert out["h2v/n"] == 4.0
    assert out["h2v/accuracy"] == 0.75
    assert out["h2v/response/tpr"] == 0.0 and out["h2v/response/tnr"] == 1.0


def test_lenient_group_merges_partial_into_yes() -> None:
    import asyncio

    from ..app import TutorLabelMatchVerifier, TutorLabelMatchVerifyRequest

    response = {
        "id": "r", "created_at": 0, "model": "m", "object": "response", "parallel_tool_calls": False,
        "tool_choice": "none", "tools": [],
        "output": [{"id": "o", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "Reasoning...\nLabel: To some extent", "annotations": []}]}],
    }
    body = TutorLabelMatchVerifyRequest(
        responses_create_params={"input": "q"}, response=response, expected_answer="Yes", parse_mode="last_label",
        task="mr/x", labels=["Yes", "To some extent", "No"], case_sensitive=False, answer_prefix="Label:",
        lenient_map={"To some extent": "Yes"},
    )
    out = asyncio.run(TutorLabelMatchVerifier().verify(body))
    assert out.reward == 0.0
    assert out.label_pairs["mr/x"] == [["Yes", "To some extent"]]
    assert out.label_pairs["mr/x/lenient"] == [["Yes", "Yes"]]


def test_error_id_from_step_level_uses_graded_steps() -> None:
    # Gold first error at step 1; the model's verdicts put it at step 2. A correct solution judged correct.
    rollouts = [
        [{"task": "h2v/step_level", "parse_mode": "verdict_list",
          "label_pairs": {"h2v/step_level": [["1", "1"], ["0", "1"], ["1", "0"]], "h2v/step_level/response": [["0", "0"]]}}],
        [{"task": "h2v/step_level", "parse_mode": "verdict_list",
          "label_pairs": {"h2v/step_level": [["1", "1"], ["1", "1"]], "h2v/step_level/response": [["1", "1"]]}}],
    ]
    out = TutorLabelMatchResourcesServer.compute_metrics(None, rollouts)
    assert out["h2v/error_id_from_step_level/n"] == 2.0
    assert out["h2v/error_id_from_step_level/tpr"] == 1.0  # the correct solution: -1 predicted
    assert out["h2v/error_id_from_step_level/tnr"] == 0.0  # step 1 is the error, the model says step 2


def test_label_analysis_correlation_and_ranking() -> None:
    import types

    from ..app import LabelAnalysis

    spec = LabelAnalysis(tasks=["mr/x"], scores={"Yes": 1.0, "To some extent": 0.5, "No": 0.0}, desired="Yes")
    server = types.SimpleNamespace(config=types.SimpleNamespace(label_analysis=[spec]))
    labels = ["Yes", "To some extent", "No"]
    # Three tutors; the model agrees with the gold labels except one A row; one row is unreadable.
    data = [("A", "Yes", "Yes"), ("A", "Yes", "No"), ("A", "No", "No"),
            ("B", "Yes", "Yes"), ("B", "To some extent", "To some extent"), ("B", "No", NO_PREDICTION),
            ("C", "No", "No"), ("C", "No", "No"), ("C", "Yes", "Yes")]
    rows = [[{"task": "mr/x", "tutor": t, "expected_answer": g, "extracted_answer": p, "labels": labels}]
            for t, g, p in data]
    out = TutorLabelMatchResourcesServer.compute_metrics(server, rows)
    # Pearson over the 8 readable rows, gold vs. prediction mapped to 1 / 0.5 / 0.
    gold = [1, 1, 0, 1, 0.5, 0, 0, 1]
    pred = [1, 0, 0, 1, 0.5, 0, 0, 1]
    mg, mp = sum(gold) / 8, sum(pred) / 8
    expected = sum((g - mg) * (p - mp) for g, p in zip(gold, pred)) / math.sqrt(
        sum((g - mg) ** 2 for g in gold) * sum((p - mp) ** 2 for p in pred))
    assert math.isclose(out["mr/x/pearson"], expected)
    # Desired-label rate per tutor, gold vs. model: A 2/3 vs 1/3, B 1/3 vs 1/3, C 1/3 vs 1/3.
    assert math.isclose(out["mr/x/desired_rate_max_abs_gap"], 1 / 3)
    assert "mr/x/tutor_ranking_spearman" not in out  # the model's rates are all equal: undefined
    assert math.isclose(out["mr/x/gold_share/Yes"], 4 / 9)
    assert math.isclose(out["mr/x/predicted_share/No"], 4 / 9)
    assert math.isclose(out["mr/x/majority_baseline_accuracy"], 4 / 9)  # "No" and "Yes" tie at 4; "No" sorts first
    # A model that copies the gold labels ranks the tutors exactly as the gold labels do.
    perfect = [[{**r[0], "extracted_answer": r[0]["expected_answer"]}] for r in rows]
    exact = TutorLabelMatchResourcesServer.compute_metrics(server, perfect)
    assert math.isclose(exact["mr/x/tutor_ranking_spearman"], 1.0)
    assert math.isclose(exact["mr/x/pearson"], 1.0) and exact["mr/x/desired_rate_max_abs_gap"] == 0.0
    # Tasks not named in the config get none of it.
    other = [[{**r[0], "task": "other"}] for r in rows]
    assert not any(k.startswith("other/pearson") for k in TutorLabelMatchResourcesServer.compute_metrics(server, other))


def _score_rows() -> list[dict]:
    # Two items x 3 generation models, one criterion; the judge equals reference "a" and is reversed from "b".
    rows = []
    for item, base in (("en/0", 5.0), ("en/1", 6.0)):
        for k, gen in enumerate(["g1", "g2", "g3"]):
            s = base + k
            rows.append(
                {
                    "task": f"ej/en/{'s1' if k < 2 else 's2'}",
                    "parse_mode": "json_scores",
                    "criteria": ["C"],
                    "scores": {"C": s},
                    "reference_scores": {"a": {"C": s}, "b": {"C": base + 2 - k}},
                    "gen_model": gen,
                    "scenario": "s1" if k < 2 else "s2",
                    "item": item,
                    "language": "en",
                }
            )
    return rows


def test_score_analysis_agreement_with_reference_judges() -> None:
    from ..app import ScoreAnalysis, score_analysis_metrics

    m = score_analysis_metrics(_score_rows(), ScoreAnalysis(benchmark="ej"))
    assert m["ej/criteria_scored"] == 1.0
    assert math.isclose(m["ej/judge_vs_a/pearson"], 1.0) and m["ej/judge_vs_a/mae"] == 0.0
    assert math.isclose(m["ej/judge_vs_b/within_item_spearman_mean"], -1.0)
    assert math.isclose(m["ej/judge_vs_b/mean_diff"], 0.0)
    # The mean of a and b is constant within each item, so its within-item ranking is undefined and left out.
    assert "ej/judge_vs_paper_judges_mean/within_item_spearman_mean" not in m


def test_score_analysis_human_tables_and_compute_metrics() -> None:
    from types import SimpleNamespace

    from ..app import ScoreAnalysis

    spec = ScoreAnalysis(
        benchmark="ej",
        # Human means rise g1 < g2 < g3 like the judge's; the offset is judge minus human.
        human_criterion_table={"g1": {"C": 4.0}, "g2": {"C": 5.0}, "g3": {"C": 7.0}},
        human_scenario_table={"g1": {"s1": 4.0}, "g2": {"s1": 5.0}, "g3": {"s2": 7.0}},
    )
    server = SimpleNamespace(config=SimpleNamespace(label_analysis=[], score_analysis=[spec]))
    out = TutorLabelMatchResourcesServer.compute_metrics(server, [[r] for r in _score_rows()])
    assert math.isclose(out["ej/judge/human_model_ranking_spearman"], 1.0)
    assert math.isclose(out["ej/judge/human_criterion_table_spearman"], 1.0)
    # Judge means per model: 5.5, 6.5, 7.5 against 4, 5, 7.
    assert math.isclose(out["ej/judge/human_mean_offset"], ((5.5 - 4) + (6.5 - 5) + (7.5 - 7)) / 3)
    # Reference "b" ranks the models the other way.
    assert math.isclose(out["ej/paper_b/human_model_ranking_spearman"], -1.0)
    # No label groups for json_scores rows.
    assert not any(k.endswith("/accuracy") for k in out)
