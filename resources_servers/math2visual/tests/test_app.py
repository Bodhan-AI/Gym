# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.core import JUDGE_UNPARSEABLE
from nemo_gym.verification import exercise_verifier_fixture, is_judge_failure
from resources_servers.math2visual import app as app_module
from resources_servers.math2visual.app import (
    VERIFIER_FIXTURE,
    Math2VisualResourcesServer,
    Math2VisualVerifyRequest,
    compare_quantities,
    parse_grader_verdict,
    rollout_means,
    verdict_schema,
)
from resources_servers.math2visual.isolation import ChildResult
from resources_servers.math2visual.setup_icons import DEFAULT_ICONS_DIR, ICONS_DIGEST, _directory_digest
from resources_servers.math2visual.verifier_fixture import create_fixture_server, mock_judge_replies


ICONS_READY = _directory_digest(DEFAULT_ICONS_DIR) == ICONS_DIGEST
needs_icons = pytest.mark.skipif(not ICONS_READY, reason="the Math2Visual icon set could not be fetched")
VERDICT = {
    "reasoning": "fine",
    "accuracy": 5,
    "completeness": 4,
    "clarity": 4,
    "cognitive_load": 3,
    "quantity_error": False,
    "relation_error": False,
    "structural_misalignment": False,
    "missing_visual_item": True,
    "missing_contextual_cue": False,
}


def _response(text: str) -> dict[str, Any]:
    return {
        "id": "policy",
        "created_at": 0,
        "model": "policy",
        "object": "response",
        "output": [
            {
                "id": "message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }


def _request(row: dict[str, Any], answer: str) -> Math2VisualVerifyRequest:
    return Math2VisualVerifyRequest.model_validate({**row, "response": _response(answer)})


def _gold_answer(row: dict[str, Any]) -> str:
    return "Thinking...\nvisual_language: " + row["verifier_metadata"]["gold_visual_language"]


@pytest.fixture
def server() -> Any:
    return create_fixture_server(judge_model_server=None, judge_chat_create_params=None)


# --- quantity comparison and grader parsing ---


def test_compare_quantities() -> None:
    pairs = [("9", "9.0"), ("5", "5 cents"), ("0.5", "1/2"), ("9", "nine"), ("9", "9"), ("", ""), ("3", "4")]
    assert compare_quantities(pairs, 5) == {
        ("9", "9.0"): "equal",
        ("5", "5 cents"): "equal",
        ("0.5", "1/2"): "equal",
        ("9", "nine"): "different",
        ("9", "9"): "equal",
        ("", ""): "different",
        ("3", "4"): "different",
    }


def test_compare_quantities_reports_timeouts_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout(*args: Any, **kwargs: Any) -> bool:
        raise app_module.TimeoutException("slow")

    monkeypatch.setattr(app_module, "math_verify_verify", timeout)
    assert compare_quantities([("1", "2")], 1) == {("1", "2"): "timeout"}
    monkeypatch.setattr(app_module, "math_verify_parse", MagicMock(side_effect=ValueError("bad")))
    assert compare_quantities([("1", "2")], 1) == {("1", "2"): "different"}


@pytest.mark.parametrize(
    "reply",
    [
        json.dumps(VERDICT),
        "```json\n" + json.dumps(VERDICT) + "\n```",
        "<think>{}</think>Here: " + json.dumps(VERDICT) + " done",
        json.dumps(
            {**VERDICT, "accuracy": "5", "completeness": 4.0, "missing_visual_item": "yes", "relation_error": "False"}
        ),
    ],
)
def test_parse_grader_verdict(reply: str) -> None:
    verdict = parse_grader_verdict(reply)
    assert verdict is not None
    assert (
        verdict["accuracy"],
        verdict["completeness"],
        verdict["missing_visual_item"],
        verdict["relation_error"],
    ) == (
        5,
        4,
        True,
        False,
    )


@pytest.mark.parametrize(
    "reply",
    [
        "no json here",
        "{broken",
        json.dumps({k: v for k, v in VERDICT.items() if k != "clarity"}),
        json.dumps({**VERDICT, "clarity": 6}),
        json.dumps({**VERDICT, "clarity": True}),
        json.dumps({**VERDICT, "clarity": 2.5}),
        json.dumps({**VERDICT, "quantity_error": "maybe"}),
        json.dumps({**VERDICT, "quantity_error": 1}),
    ],
)
def test_parse_grader_verdict_rejects(reply: str) -> None:
    assert parse_grader_verdict(reply) is None


def test_verdict_without_reasoning_and_schema() -> None:
    verdict = parse_grader_verdict(json.dumps({**VERDICT, "reasoning": 7}))
    assert verdict is not None and verdict["reasoning"] == ""
    schema = verdict_schema()
    assert schema["required"][0] == "reasoning" and len(schema["required"]) == 10


# --- structure scoring (no grader) ---


def test_gold_answer_scores_one(server: Any, examples: dict[str, Any]) -> None:
    for row in examples.values():
        result = asyncio.run(server.verify(_request(row, _gold_answer(row))))
        assert result.reward == 1.0 and result.parsed, row["verifier_metadata"]["task_id"]
        assert (result.lm_multiset, result.lm_ordered, result.ed, result.ed_all, result.ed_with_result) == (
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
        )
        assert result.quantity_check == "ok" and result.rendered is None and result.visual_score is None
        assert result.grade == row["verifier_metadata"]["grade"]


def test_equivalent_quantity_forms_match(server: Any, examples: dict[str, Any]) -> None:
    row = examples["nluds-0001"]
    answer = (
        _gold_answer(row)
        .replace("entity_quantity: 7,", "entity_quantity: 7.0,")
        .replace("entity_quantity: 2,", "entity_quantity: 2 apples,")
    )
    result = asyncio.run(server.verify(_request(row, answer)))
    assert result.reward == 1.0 and result.ed == 1.0 and result.ed_type_quantity == 1.0


def test_wrong_answer_is_an_unmasked_zero(server: Any, examples: dict[str, Any]) -> None:
    row = examples["nluds-0145"]
    answer = _gold_answer(row).replace("entity_quantity: 8,", "entity_quantity: 7,")
    result = asyncio.run(server.verify(_request(row, answer)))
    assert result.reward == 0.0 and not result.mask_sample and result.parsed
    assert result.lm_multiset == 0.0 and result.ed == 1.0


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ("", "empty_response"),
        ("<think>visual_language: addition()</think>", "empty_response"),
        ("I don't know", "no_marker"),
        ("visual_language: 3 + 4", "no_expression"),
        ("visual_language: addition(3, 4)", "bad_container"),
    ],
)
def test_unparseable_answers(server: Any, examples: dict[str, Any], answer: str, kind: str) -> None:
    row = examples["nluds-0118"]
    result = asyncio.run(server.verify(_request(row, answer)))
    assert result.reward == 0.0 and not result.parsed and result.parse_failure == kind
    assert result.ed is None and result.ed_all == 5.0 and result.ed_with_result_all == 7.0
    assert result.quantity_check == "not_run"


def test_quantity_check_timeout_is_a_flagged_mismatch(
    server: Any, examples: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def timeout(*args: Any, **kwargs: Any) -> ChildResult:
        return ChildResult("timeout", detail="slow")

    monkeypatch.setattr(app_module, "run_in_child", timeout)
    row = examples["nluds-0001"]
    result = asyncio.run(server.verify(_request(row, _gold_answer(row))))
    assert result.reward == 0.0 and result.quantity_check == "timeout" and result.quantity_check_timeouts == 4
    assert result.ed == 0.0


# --- visual track (grader) ---


@needs_icons
def test_rendered_visual_is_graded(examples: dict[str, Any]) -> None:
    grader = create_fixture_server()
    row = examples["nluds-0491"]
    post = mock_judge_replies(grader, [json.dumps(VERDICT)])
    result = asyncio.run(grader.verify(_request(row, _gold_answer(row))))
    assert result.reward == 1.0 and result.rendered and result.render_failure is None
    assert result.visual_score == result.visual_score_rendered == pytest.approx((4 - 1) / 4)
    assert (result.accuracy, result.cognitive_load, result.missing_visual_item, result.judge_attempts) == (
        5,
        3,
        True,
        1,
    )
    assert result.judge_reasoning == "fine" and len(result.rendered_png_sha256) == 64
    sent = post.await_args_list[0].kwargs["json"].model_dump(mode="json", exclude_none=True)
    content = sent["messages"][0]["content"]
    assert [part["type"] for part in content] == ["text", "text", "image_url", "text", "image_url", "text"]
    assert row["verifier_metadata"]["question"] in content[0]["text"]
    assert content[2]["image_url"]["url"] == row["verifier_metadata"]["gold_image"]
    assert content[4]["image_url"]["url"].startswith("data:image/png;base64,")
    assert '{"reasoning"' in content[5]["text"] and sent["response_format"]["type"] == "json_schema"
    assert sent["temperature"] == 0.0


@needs_icons
def test_grader_retry_then_unparseable_masks_the_row(examples: dict[str, Any]) -> None:
    grader = create_fixture_server(judge_structured_output=False)
    row = examples["nluds-0001"]
    mock_judge_replies(grader, ["nonsense", json.dumps(VERDICT)])
    retried = asyncio.run(grader.verify(_request(row, _gold_answer(row))))
    assert retried.judge_attempts == 2 and not retried.mask_sample
    post = mock_judge_replies(grader, ["nonsense", "still nonsense"])
    masked = asyncio.run(grader.verify(_request(row, _gold_answer(row))))
    assert masked.mask_sample and masked.failure_kind == JUDGE_UNPARSEABLE and masked.judge_attempts == 2
    assert "still nonsense" in masked.failure_reason and post.await_count == 2
    assert "response_format" not in post.await_args_list[0].kwargs["json"].model_dump(exclude_none=True)


@needs_icons
def test_grader_outage_is_a_judge_failure(examples: dict[str, Any]) -> None:
    grader = create_fixture_server()

    async def post(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("grader unreachable")

    grader.server_client.post = post
    row = examples["nluds-0001"]
    with pytest.raises(Exception) as error:
        asyncio.run(grader.verify(_request(row, _gold_answer(row))))
    assert is_judge_failure(error.value)


def test_unparseable_or_unrendered_answers_score_zero_without_a_grader_call(
    examples: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    grader = (
        create_fixture_server(icons_dir=str(DEFAULT_ICONS_DIR), icons_auto_download=False) if ICONS_READY else None
    )
    if grader is None:
        pytest.skip("the Math2Visual icon set could not be fetched")
    post = mock_judge_replies(grader, [])
    row = examples["nluds-0001"]
    unparsed = asyncio.run(grader.verify(_request(row, "no idea")))
    assert (unparsed.rendered, unparsed.render_failure, unparsed.visual_score) == (False, "unparseable", 0.0)

    async def crashed(*args: Any, **kwargs: Any) -> ChildResult:
        return ChildResult("crashed", detail="exit code -9")

    async def compare(self: Any, gold: Any, predicted: Any) -> Any:
        return {}, "ok"

    monkeypatch.setattr(type(grader), "_compare_quantities", compare)
    monkeypatch.setattr(app_module, "run_in_child", crashed)
    failed = asyncio.run(grader.verify(_request(row, _gold_answer(row))))
    assert (failed.rendered, failed.render_failure, failed.render_detail, failed.visual_score) == (
        False,
        "render_crashed",
        "exit code -9",
        0.0,
    )
    assert post.await_count == 0


@needs_icons
def test_render_failure_kind_from_the_renderer(examples: dict[str, Any]) -> None:
    grader = create_fixture_server(max_svg_bytes=10)
    row = examples["nluds-0001"]
    result = asyncio.run(grader.verify(_request(row, _gold_answer(row))))
    assert result.render_failure == "too_large" and result.visual_score == 0.0 and result.reward == 1.0


@needs_icons
def test_missing_gold_image_is_a_data_error(examples: dict[str, Any]) -> None:
    grader = create_fixture_server()
    row = json.loads(json.dumps(examples["nluds-0001"]))
    row["verifier_metadata"]["gold_image"] = None
    with pytest.raises(ValueError, match="gold_image"):
        asyncio.run(grader.verify(_request(row, _gold_answer(row))))


def test_grader_needs_chat_params() -> None:
    with pytest.raises(ValueError, match="judge_chat_create_params"):
        create_fixture_server(judge_chat_create_params=None)


def test_fixture_cases() -> None:
    if not ICONS_READY:
        pytest.skip("the Math2Visual icon set could not be fetched")
    results = asyncio.run(
        exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=[0.0, 1.0], determinism="stochastic")
    )
    assert {result.kind for result in results} == {"full_reward", "zero_reward", "malformed"}


# --- metrics ---


def _rollout(task: str, reward: float, **fields: Any) -> dict[str, Any]:
    base = {
        "task_id": task,
        "reward": reward,
        "parsed": True,
        "lm_multiset": reward,
        "lm_ordered": reward,
        "lm_commutative": reward,
        "ed": 1.0 - reward,
        "ed_all": 1.0 - reward,
        "ed_type_quantity": 0.0,
        "ed_type_quantity_all": 0.0,
        "ed_with_result": 1.0,
        "ed_with_result_all": 1.0,
        "grade": "1",
        "top_operation": "addition",
        "num_operations": "1",
        "solution_type": "Addition",
        "quantity_check_timeouts": 0,
    }
    base.update(fields)
    return base


def test_compute_metrics_structure_only() -> None:
    tasks = [
        [_rollout("a", 1.0)],
        [_rollout("b", 0.0, grade="2", top_operation="subtraction")],
        [
            _rollout(
                "c",
                0.0,
                parsed=False,
                ed=None,
                ed_all=5.0,
                ed_type_quantity=None,
                ed_type_quantity_all=5.0,
                ed_with_result=None,
                ed_with_result_all=7.0,
                parse_failure="no_marker",
                quantity_check_timeouts=0,
            )
        ],
        [_rollout("d", 1.0, mask_sample=True)],
    ]
    server = MagicMock(spec=Math2VisualResourcesServer)
    metrics = Math2VisualResourcesServer.compute_metrics(server, tasks)
    assert metrics["pass@1[avg-of-1]/accuracy"] == pytest.approx(100 / 3)
    assert metrics["parse_rate"] == pytest.approx(200 / 3)
    assert metrics["ed_all"] == pytest.approx(6 / 3) and metrics["ed_parsed"] == pytest.approx(0.5)
    assert metrics["ed_with_result_all"] == pytest.approx(3.0)
    assert metrics["by_grade/2/pass@1[avg-of-1]/accuracy"] == 0.0 and metrics["by_grade/1/count"] == 2
    assert metrics["by_top_operation/addition/ed_all"] == pytest.approx(2.5)
    assert metrics["parse_failure/no_marker_total"] == 1 and metrics["quantity_check_timeout_total"] == 0
    assert "render_rate" not in metrics and "pass@1[avg-of-1]/visual_score" not in metrics
    key = Math2VisualResourcesServer.get_key_metrics(server, metrics)
    assert key["pass@1[avg-of-1]/accuracy"] == pytest.approx(100 / 3) and key["ed_all"] == pytest.approx(2.0)
    assert Math2VisualResourcesServer.compute_metrics(server, [[_rollout("x", 1.0, mask_sample=True)]]) == {}


def test_visual_metrics() -> None:
    graded = {
        "rendered": True,
        "visual_score": 0.75,
        "visual_score_rendered": 0.75,
        **{k: 4 for k in app_module.CRITERIA},
    }
    flags = {key: key == "relation_error" for key in app_module.ERROR_FLAGS}
    rollouts = [
        _rollout("a", 1.0, **graded, **flags),
        _rollout("b", 0.0, rendered=False, render_failure="too_large", visual_score=0.0),
    ]
    metrics = rollout_means(rollouts)
    assert metrics["render_rate"] == 50.0 and metrics["visual_score_all"] == pytest.approx(37.5)
    assert metrics["visual_score_rendered"] == pytest.approx(75.0) and metrics["clarity_rendered"] == 4
    assert metrics["relation_error_rate"] == 100.0 and metrics["quantity_error_rate"] == 0.0
    server = MagicMock(spec=Math2VisualResourcesServer)
    full = Math2VisualResourcesServer.compute_metrics(server, [[r] for r in rollouts])
    assert full["pass@1[avg-of-1]/visual_score"] == pytest.approx(37.5)
    assert full["pass@1[avg-of-1]/visual_score_rendered"] == pytest.approx(75.0)
    assert full["render_failure/too_large_total"] == 1
    key = Math2VisualResourcesServer.get_key_metrics(server, full)
    assert key["visual_score_all"] == pytest.approx(37.5) and key["render_rate"] == 50.0


def test_server_startup_runs_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    from resources_servers.math2visual.app import Math2VisualResourcesServerConfig

    config = Math2VisualResourcesServerConfig(host="127.0.0.1", port=0, entrypoint="app.py", name="m2v")
    server = Math2VisualResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    assert server._icons_dir is None and server._subprocess_sem._value == 16
