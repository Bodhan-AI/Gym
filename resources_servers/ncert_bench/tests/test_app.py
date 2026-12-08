# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from nemo_gym.client import ServerClient
from nemo_gym.core import JUDGE_UNPARSEABLE
from nemo_gym.verification import exercise_verifier_fixture, is_judge_failure

from ..app import (
    VERIFIER_FIXTURE,
    NcertBenchResourcesServer,
    NcertBenchVerifyRequest,
    judge_user_content,
    parse_verdict,
    policy_images,
    strip_reasoning,
)
from ..verifier_fixture import create_fixture_server, mock_judge_replies


SERVER_DIR = Path(__file__).resolve().parents[1]
EXAMPLES = [
    json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines()
]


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


def _request(row: dict[str, Any], answer: str) -> NcertBenchVerifyRequest:
    return NcertBenchVerifyRequest.model_validate({**row, "response": _response(answer)})


def _verdict(score: Any, feedback: str = "ok") -> str:
    return json.dumps({"feedback": feedback, "score": score})


def _sent_judge_body(post: AsyncMock, call: int = 0) -> dict[str, Any]:
    payload = post.await_args_list[call].kwargs["json"]
    return payload.model_dump(mode="json", exclude_none=True)


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="stochastic",
        )
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"feedback": "fine", "score": 5}', (5, "fine")),
        ('```json\n{"feedback": "fine", "score": 4}\n```', (4, "fine")),
        ('Reasoning first. {"feedback": "x", "score": "3"} trailing', (3, "x")),
        ('{"score": 2}', (2, "")),
        ('{"feedback": "a", "score": 2} then {"feedback": "b", "score": 5}', (5, "b")),
        ('<think>{"score": 1}</think>{"feedback": "final", "score": 4}', (4, "final")),
        ('{"feedback": "x", "score": 6}', None),
        ('{"feedback": "x", "score": 0}', None),
        ('{"feedback": "x", "score": true}', None),
        ('{"feedback": "x", "score": 4.5}', None),
        ('{"feedback": "x"}', None),
        ("Score: 5", None),
        ("", None),
    ],
)
def test_parse_verdict(text: str, expected: tuple[int, str] | None) -> None:
    assert parse_verdict(text) == expected


def test_strip_reasoning() -> None:
    assert strip_reasoning("<think>scratch</think>Answer") == "Answer"
    assert strip_reasoning("scratch without opening</think>Answer") == "Answer"
    assert strip_reasoning("<thinking>never closed") == ""
    assert strip_reasoning("plain") == "plain"


def test_judge_user_content() -> None:
    assert judge_user_content("rubric", []) == "rubric"
    assert judge_user_content("rubric", ["data:image/png;base64,AA"]) == [
        {"type": "text", "text": "rubric"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
    ]


def test_policy_images_reads_user_input_images_only() -> None:
    vision = next(row for row in EXAMPLES if row["verifier_metadata"]["num_images"])
    request = _request(vision, "answer")
    urls = policy_images(request)
    assert len(urls) == 1 and urls[0].startswith("data:image/png;base64,")
    assert policy_images(_request(EXAMPLES[0], "answer")) == []
    as_string = {**EXAMPLES[0], "responses_create_params": {"input": "just text"}}
    assert policy_images(_request(as_string, "answer")) == []


def test_judge_prompt_has_rubric_fields_and_structured_output() -> None:
    server = create_fixture_server()
    row = EXAMPLES[0]
    post = mock_judge_replies(server, [_verdict(5)])
    result = asyncio.run(server.verify(_request(row, "<think>hmm</think>True, it is.")))
    body = _sent_judge_body(post)
    prompt = body["messages"][0]["content"]
    assert isinstance(prompt, str)
    assert row["verifier_metadata"]["question"] in prompt
    assert f"Reference answer:\n{row['verifier_metadata']['reference']}" in prompt
    assert prompt.rstrip().endswith("True, it is.") and "hmm" not in prompt
    assert body["response_format"]["json_schema"]["schema"]["properties"]["score"]["enum"] == [1, 2, 3, 4, 5]
    assert body["temperature"] == 0.0
    assert result.reward == 1.0 and result.judge_score == 5 and result.judge_attempts == 1
    assert (result.language, result.subject, result.task_id) == (
        "English",
        row["verifier_metadata"]["subject"],
        row["verifier_metadata"]["task_id"],
    )


def test_judge_sees_question_images() -> None:
    server = create_fixture_server()
    vision = next(row for row in EXAMPLES if row["verifier_metadata"]["num_images"])
    post = mock_judge_replies(server, [_verdict(4)])
    result = asyncio.run(server.verify(_request(vision, "Figure (c) has order 1.")))
    content = _sent_judge_body(post)["messages"][0]["content"]
    assert [part["type"] for part in content] == ["text", "image_url"]
    assert content[1]["image_url"]["url"] == vision["responses_create_params"]["input"][-1]["content"][1]["image_url"]
    assert result.reward == 1.0


def test_unstructured_judge_and_custom_threshold() -> None:
    server = create_fixture_server()
    server.config.judge_structured_output = False
    server.config.pass_threshold = 5
    post = mock_judge_replies(server, ['Verdict: {"feedback": "minor slip", "score": 4}'])
    result = asyncio.run(server.verify(_request(EXAMPLES[0], "True")))
    assert "response_format" not in _sent_judge_body(post)
    assert result.judge_score == 4 and result.reward == 0.0 and result.pass_threshold == 5


def test_unparseable_reply_is_retried_then_scored() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, ["no json here", _verdict(2, "wrong")])
    result = asyncio.run(server.verify(_request(EXAMPLES[0], "False")))
    assert post.await_count == 2
    assert result.judge_attempts == 2 and result.judge_score == 2 and result.reward == 0.0
    assert not result.mask_sample


def test_never_parseable_reply_masks_the_row() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, ["garbage", '{"score": 9}'])
    result = asyncio.run(server.verify(_request(EXAMPLES[0], "True")))
    assert post.await_count == server.config.judge_parse_attempts == 2
    assert result.mask_sample is True
    assert result.failure_kind == JUDGE_UNPARSEABLE
    assert result.reward == 0.0 and result.judge_score is None and result.judge_output == '{"score": 9}'


def test_empty_judge_choices_count_as_unparseable() -> None:
    server = create_fixture_server()
    server.config.judge_parse_attempts = 1
    reply = MagicMock(ok=True, status=200)
    reply.read = AsyncMock(
        return_value=json.dumps(
            {"id": "judge", "object": "chat.completion", "created": 0, "model": "judge", "choices": []}
        ).encode()
    )
    server.server_client.post = AsyncMock(return_value=reply)
    result = asyncio.run(server.verify(_request(EXAMPLES[0], "True")))
    assert result.mask_sample is True and result.failure_kind == JUDGE_UNPARSEABLE and result.judge_output == ""


def test_judge_outage_raises_a_typed_judge_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda attempt: 0)
    server = create_fixture_server()
    server.server_client.post = AsyncMock(side_effect=ConnectionError("judge down"))
    with pytest.raises(Exception) as caught:
        asyncio.run(server.verify(_request(EXAMPLES[0], "True")))
    assert is_judge_failure(caught.value)


def test_empty_answer_needs_no_judge() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, [])
    result = asyncio.run(server.verify(_request(EXAMPLES[0], "<think>only thinking</think>   ")))
    assert post.await_count == 0
    assert result.reward == 0.0 and result.judge_score == 1 and result.empty_response is True


def _rollout(language: str, reward: float, score: int | None, **extra: Any) -> dict[str, Any]:
    return {
        "reward": reward,
        "judge_score": score,
        "language": language,
        "grade": "10",
        "subject": "Maths",
        "question_type": "subjective",
        **extra,
    }


def _metrics_server() -> NcertBenchResourcesServer:
    return NcertBenchResourcesServer.model_construct(config=create_fixture_server().config)


def test_compute_metrics_breakdowns_and_masking() -> None:
    tasks = [
        [_rollout("English", 1.0, 5), _rollout("English", 0.0, 3)],
        [_rollout("Hindi", 1.0, 4), _rollout("Hindi", 0.0, None, mask_sample=True)],
        [_rollout("Hindi", 0.0, 1, empty_response=True)],
        [_rollout("Tamil", 0.0, None, mask_sample=True)],
    ]
    metrics = _metrics_server().compute_metrics(tasks)
    assert metrics["mean_judge_score"] == pytest.approx((5 + 3 + 4 + 1) / 4)
    assert metrics["by_language/English/mean_judge_score"] == 4.0
    assert metrics["by_language/Hindi/mean_judge_score"] == 2.5
    assert not any(name.startswith("by_language/Tamil/") for name in metrics)
    assert metrics["judge_score/5_total"] == 1 and metrics["judge_score/2_total"] == 0
    assert metrics["empty_response_total"] == 1
    assert metrics["by_language/English/pass@1[avg-of-2]/accuracy"] == 50.0
    assert any(name.startswith("by_grade/10/") for name in metrics)
    assert any(name.startswith("by_subject/Maths/") for name in metrics)
    assert any(name.startswith("by_question_type/subjective/") for name in metrics)

    key = _metrics_server().get_key_metrics(metrics)
    assert key["mean_judge_score"] == metrics["mean_judge_score"]
    assert "pass@1[avg-of-2]/accuracy" in key
    assert "by_language/English/pass@1[avg-of-2]/accuracy" in key
    # Masking leaves the Hindi tasks with one rollout each, so their headline is at k=1.
    assert any(name.startswith("by_language/Hindi/pass@1") for name in key)


def test_compute_metrics_without_scores() -> None:
    metrics = _metrics_server().compute_metrics([[_rollout("English", 0.0, None, mask_sample=True)]])
    assert "mean_judge_score" not in metrics
    assert "mean_judge_score" not in _metrics_server().get_key_metrics(metrics)


def test_server_loads_judge_prompt_from_config(tmp_path: Path) -> None:
    prompt = tmp_path / "judge.yaml"
    prompt.write_text(yaml.safe_dump({"user": "Q={question} R={reference} A={response}"}), encoding="utf-8")
    config = {
        **create_fixture_server().config.model_dump(),
        "judge_prompt_fpath": str(prompt),
        "judge_endpoint_max_concurrency": None,
    }
    server = NcertBenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    post = mock_judge_replies(server, [_verdict(5)])
    asyncio.run(server.verify(_request(EXAMPLES[0], "True")))
    assert _sent_judge_body(post)["messages"][0]["content"].startswith("Q=Hallmark")


def test_configs_parse() -> None:
    config = yaml.safe_load((SERVER_DIR / "configs" / "ncert_bench.yaml").read_text(encoding="utf-8"))
    server = config["ncert_bench_resources_server"]["resources_servers"]["ncert_bench"]
    assert server["judge_model_server"]["name"] in yaml.safe_load(
        (SERVER_DIR / "configs" / "ncert_bench_judge_model.yaml").read_text(encoding="utf-8")
    )
    assert (SERVER_DIR / server["judge_prompt_fpath"]).is_file()
    assert server["pass_threshold"] == 4
