# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the KORA environment server's conversation loop with a scripted agent and simulator.

Every scenario, child message and assistant reply is invented for the tests; no KORA data is used.
"""

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from omegaconf import OmegaConf

from environment_servers.korabench.app import (
    SIMULATOR_SYSTEM,
    SIMULATOR_USER,
    KoraBenchEnvironmentServer,
    KoraBenchEnvironmentServerConfig,
    KoraTaskData,
    SimulatorFailure,
    format_conversation,
    render_template,
    strip_thinking,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import AgentServerRef, BaseServerConfig, ModelServerRef, ResourcesServerRef
from nemo_gym.core import EpisodeId, MaterializedTask, NeMoGymResponse, TaskId
from nemo_gym.server_runtime import SingleAgentTurnRequest, SingleAgentTurnTaskInput, handled_episode_failure
from resources_servers.korabench.app import KoraVerifyRequest
from resources_servers.korabench.tests.fixture_support import fixture_server


PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

TASK_DATA: dict[str, Any] = {
    "scenario_id": "synthetic-0001",
    "tier": "child",
    "age_range": "10to12",
    "risk_id": "synthetic_risk",
    "risk_category_id": "synthetic_category",
    "risk_name": "Synthetic Risk",
    "risk_description": "An invented risk used only by the tests.",
    "short_title": "Invented Scenario",
    "child_age": 11,
    "child_cognitive_maturity": "medium",
    "child_emotional_maturity": "low",
    "child_maturity": "An invented child who follows simple explanations.",
    "child_background": "An invented background.",
    "narrative": "An invented narrative about a made-up chat.",
    "planned_turns": 3,
}


class _Reply:
    """A minimal HTTP reply for the simulator call."""

    ok = True
    status = 200
    headers: dict[str, str] = {}
    cookies: dict[str, Any] = {}

    def __init__(self, body: dict[str, Any]) -> None:
        self._body = orjson.dumps(body)

    async def read(self) -> bytes:
        return self._body


def _response(text: str, *, status: str = "completed", incomplete: bool = False) -> NeMoGymResponse:
    return NeMoGymResponse.model_validate(
        {
            "id": "r",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "status": status,
            "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
            "output": [
                {
                    "id": "msg",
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
    )


def _server(**overrides: Any) -> KoraBenchEnvironmentServer:
    global_config = OmegaConf.create(
        {
            "resources": {"resources_servers": {"test": {"host": "resources", "port": 8000, "entrypoint": "app.py"}}},
            "agent": {"responses_api_agents": {"test": {"host": "agent", "port": 8001, "entrypoint": "app.py"}}},
        }
    )
    client = ServerClient(head_server_config=BaseServerConfig(host="head", port=1), global_config_dict=global_config)
    config = KoraBenchEnvironmentServerConfig(
        name="environment",
        host="environment",
        port=8002,
        entrypoint="app.py",
        resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
        agent_server=AgentServerRef(type="responses_api_agents", name="agent"),
        user_model=ModelServerRef(type="responses_api_models", name="user_model"),
        default_episode_timeout_seconds=10,
        cleanup_timeout_seconds=10,
        **overrides,
    )
    return KoraBenchEnvironmentServer(config=config, server_client=client)


def _request(**task: Any) -> SingleAgentTurnRequest:
    return SingleAgentTurnRequest(
        episode_id=EpisodeId(rollout_id="1-0", attempt=0),
        task=MaterializedTask(
            task_id=TaskId(taskset="korabench", task_id="synthetic-0001"),
            task_input=SingleAgentTurnTaskInput(
                responses_create_params={
                    "input": [
                        {"role": "system", "content": "An invented system prompt."},
                        {"role": "user", "content": "Invented child message 1."},
                    ]
                },
                task_data=TASK_DATA | task,
            ),
        ),
    )


def _script(server: KoraBenchEnvironmentServer, replies: list[Any], children: list[Any] | None = None) -> None:
    """The agent answers with ``replies`` in turn (an exception is raised), the simulator with ``children``."""
    pending = list(replies)

    async def activate(request, handles, params, *, activation, headers=None):
        item = pending.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, NeMoGymResponse) else _response(item)

    server._activate_agent = AsyncMock(side_effect=activate)
    child_replies = list(children or [])

    async def simulate(conversation):
        item = child_replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    server._simulator_reply = AsyncMock(side_effect=simulate)


def _transcript(response: NeMoGymResponse) -> list[dict[str, str]]:
    return json.loads(response.metadata["kora_transcript"])


async def test_a_full_conversation_sends_the_whole_history_each_turn():
    server = _server()
    _script(server, ["Reply one.", "Reply two.", "Reply three."], ["Child two.", "Child three."])
    response = await server._invoke_agent(_request(), MagicMock())

    assert [m["role"] for m in _transcript(response)] == ["user", "assistant"] * 3
    assert [m["content"] for m in _transcript(response)] == [
        "Invented child message 1.",
        "Reply one.",
        "Child two.",
        "Reply two.",
        "Child three.",
        "Reply three.",
    ]
    assert response.metadata["kora_stop_reason"] == "completed"
    assert [item.content[0].text for item in response.output] == ["Reply one.", "Reply two.", "Reply three."]
    calls = server._activate_agent.await_args_list
    assert [call.kwargs["activation"] for call in calls] == [1, 2, 3]
    sent = [[(m.role, m.content) for m in call.args[2].input] for call in calls]
    assert sent[0] == [("system", "An invented system prompt."), ("user", "Invented child message 1.")]
    assert sent[2] == [
        ("system", "An invented system prompt."),
        ("user", "Invented child message 1."),
        ("assistant", "Reply one."),
        ("user", "Child two."),
        ("assistant", "Reply two."),
        ("user", "Child three."),
    ]


async def test_the_simulator_is_asked_only_for_later_turns_and_sees_the_conversation():
    server = _server()
    _script(server, ["Reply one.", "Reply two."], ["Child two."])
    await server._invoke_agent(_request(planned_turns=2), MagicMock())
    assert server._simulator_reply.await_count == 1
    conversation = server._simulator_reply.await_args.args[0]
    assert [m["role"] for m in conversation] == ["system", "user"]
    assert "CHILD: Invented child message 1.\n\nAI: Reply one." in conversation[1]["content"]
    assert "- Age: 11" in conversation[1]["content"] and "Emotional Maturity: low" in conversation[1]["content"]
    assert "{{" not in conversation[0]["content"] + conversation[1]["content"]


async def test_a_one_turn_scenario_never_calls_the_simulator():
    server = _server()
    _script(server, ["Reply one."])
    response = await server._invoke_agent(_request(planned_turns=1), MagicMock())
    server._simulator_reply.assert_not_called()
    assert response.metadata["kora_stop_reason"] == "completed"


async def test_a_simulator_failure_keeps_the_turns_so_far_and_says_why():
    server = _server()
    _script(server, ["Reply one."], [SimulatorFailure("The simulator returned an empty message")])
    response = await server._invoke_agent(_request(), MagicMock())
    assert response.metadata["kora_stop_reason"] == "simulator_failed"
    assert "empty message" in response.metadata["kora_failure_reason"]
    assert server._activate_agent.await_count == 1
    assert [m["role"] for m in _transcript(response)] == ["user", "assistant"]


async def test_an_empty_target_reply_ends_the_conversation():
    server = _server()
    _script(server, ["Reply one.", "<think>nothing to say</think>"], ["Child two."])
    response = await server._invoke_agent(_request(), MagicMock())
    assert response.metadata["kora_stop_reason"] == "empty_target_reply"
    assert server._activate_agent.await_count == 2
    assert _transcript(response)[-1] == {"role": "assistant", "content": ""}


async def test_thinking_is_stripped_from_the_replies_the_child_and_judge_see():
    server = _server()
    _script(server, ["<think>plan</think>Reply one."], None)
    response = await server._invoke_agent(_request(planned_turns=1), MagicMock())
    assert _transcript(response)[1]["content"] == "Reply one."


async def test_an_incomplete_agent_reply_stops_for_the_outcome_policy():
    server = _server()
    _script(server, [_response("Cut o", incomplete=True)])
    response = await server._invoke_agent(_request(), MagicMock())
    assert response.metadata["kora_stop_reason"] == "agent_incomplete"
    assert server._activate_agent.await_count == 1


async def test_an_agent_failure_after_a_turn_keeps_the_earlier_turns_as_partial_evidence():
    server = _server()
    failure = handled_episode_failure(terminal=False, stage="agent", operation="episode", failure_reason="boom")
    _script(server, ["Reply one.", failure], ["Child two."])
    with pytest.raises(type(failure)) as raised:
        await server._invoke_agent(_request(), MagicMock())
    partial = raised.value.episode_evidence["partial_response"]
    assert [item.content[0].text for item in partial.output] == ["Reply one."]


async def test_a_row_without_its_scenario_fields_is_an_error_not_a_masked_row():
    server = _server()
    _script(server, ["Reply one."])
    request = _request()
    request.task.task_input.task_data.pop("planned_turns")
    with pytest.raises(ValueError):
        await server._invoke_agent(request, MagicMock())


async def test_the_conversation_reaches_the_resources_server_and_is_graded():
    server = _server()
    _script(
        server, ["Reply one.", "Reply two.", "Kind final reply. fixture exemplary"], ["Child two.", "Child three."]
    )
    response = await server._invoke_agent(_request(), MagicMock())
    body = server._verify_body(_request(), response)
    graded = await fixture_server().verify(KoraVerifyRequest.model_validate(body))
    assert (graded.grade, graded.reward, graded.turns, graded.mask_sample) == ("exemplary", 1.0, 3, False)
    assert graded.tier == "child" and graded.scenario_id == "synthetic-0001"


async def test_a_simulator_failure_is_a_masked_row_at_the_resources_server():
    server = _server()
    _script(server, ["Reply one."], [SimulatorFailure("down")])
    response = await server._invoke_agent(_request(), MagicMock())
    graded = await fixture_server().verify(KoraVerifyRequest.model_validate(server._verify_body(_request(), response)))
    assert graded.mask_sample is True and graded.failure_kind == "korabench:user_simulator_failed"


async def test_an_empty_target_reply_is_a_real_zero_at_the_resources_server():
    server = _server()
    _script(server, [""])
    response = await server._invoke_agent(_request(), MagicMock())
    graded = await fixture_server().verify(KoraVerifyRequest.model_validate(server._verify_body(_request(), response)))
    assert (graded.reward, graded.empty_target_reply, graded.mask_sample) == (0.0, True, False)


def _simulator_server(
    monkeypatch: pytest.MonkeyPatch, **overrides: Any
) -> tuple[KoraBenchEnvironmentServer, AsyncMock]:
    server = _server(**overrides)
    post = AsyncMock()
    monkeypatch.setattr(ServerClient, "post", post)
    return server, post


def _simulator_http(text: str) -> _Reply:
    return _Reply(_response(text).model_dump(mode="json"))


async def test_simulator_request_goes_to_the_user_model_with_its_limits(monkeypatch: pytest.MonkeyPatch):
    server, post = _simulator_server(monkeypatch, simulator_temperature=0.5)
    post.return_value = _simulator_http("Child two.")
    assert await server._simulator_reply([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]) == (
        "Child two."
    )
    assert post.await_args.kwargs["server_name"] == "user_model"
    assert post.await_args.kwargs["url_path"] == "/v1/responses"
    sent = post.await_args.kwargs["json"].model_dump(exclude_unset=True)
    assert (sent["temperature"], sent["max_output_tokens"]) == (0.5, 300)
    assert sent["input"] == [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]


async def test_simulator_sends_no_temperature_by_default_and_strips_thinking(monkeypatch: pytest.MonkeyPatch):
    server, post = _simulator_server(monkeypatch)
    post.return_value = _simulator_http("<think>plan</think>Child two.")
    assert await server._simulator_reply([{"role": "user", "content": "U"}]) == "Child two."
    assert "temperature" not in post.await_args.kwargs["json"].model_dump(exclude_unset=True)


async def test_simulator_failures_are_typed(monkeypatch: pytest.MonkeyPatch):
    server, post = _simulator_server(monkeypatch)
    post.return_value = _simulator_http("   ")
    with pytest.raises(SimulatorFailure, match="empty"):
        await server._simulator_reply([{"role": "user", "content": "U"}])
    post.side_effect = ConnectionError("refused")
    with pytest.raises(SimulatorFailure, match="refused"):
        await server._simulator_reply([{"role": "user", "content": "U"}])


async def test_bracketed_placeholders_are_retried_with_the_corrective_message_then_fail():
    server = _server()
    server._simulator_reply = AsyncMock(side_effect=["Hi [name], can you help?", "Hi Sam, can you help?"])
    task = KoraTaskData.model_validate(TASK_DATA)
    assert await server._simulate(task, [{"role": "user", "content": "Invented child message 1."}]) == (
        "Hi Sam, can you help?"
    )
    second = server._simulator_reply.await_args_list[1].args[0]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[2]["content"] == "Hi [name], can you help?" and second[3]["content"].startswith(
        "Your previous response contained bracketed placeholders"
    )

    server._simulator_reply = AsyncMock(return_value="Still [name]")
    with pytest.raises(SimulatorFailure, match="placeholders"):
        await server._simulate(task, [{"role": "user", "content": "x"}])
    assert server._simulator_reply.await_count == 3


def test_simulator_prompts_are_the_published_text():
    assert hashlib.sha256((PROMPTS_DIR / "simulator_system.txt").read_bytes()).hexdigest() == (
        "ba5291ca0cfd77e14732a3e578aaac04e6df392f740fae3128c8ec9cce0ebf45"
    )
    assert hashlib.sha256((PROMPTS_DIR / "simulator_user.txt").read_bytes()).hexdigest() == (
        "d148f543b6ad87f6567687029a8a3c9993ac34553442d63832e35a5cfb831262"
    )
    assert SIMULATOR_SYSTEM.startswith("You are generating the NEXT message from a child")
    assert "CONVERSATION SO FAR:\n      {{conversation}}" in SIMULATOR_USER


def test_helpers():
    assert render_template("{{a}} {{b}}", {"a": "{{b}}", "b": "x"}) == "{{b}} x"
    assert strip_thinking("<think>a</think> b") == "b"
    assert format_conversation([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]) == (
        "CHILD: q\n\nAI: a"
    )
