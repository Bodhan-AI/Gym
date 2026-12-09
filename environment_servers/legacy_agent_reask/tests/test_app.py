# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import orjson
import pytest
from fastapi.testclient import TestClient
from multidict import CIMultiDict
from omegaconf import OmegaConf
from pydantic import ConfigDict

from environment_servers.legacy_agent_reask.app import (
    LegacyAgentReaskEnvironmentServer,
    LegacyAgentReaskEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import AgentServerRef, BaseServerConfig


class _Upstream:
    ok = True

    def __init__(self, body: bytes, *, status: int = 200, headers: CIMultiDict | None = None) -> None:
        self.body = body
        self.status = status
        self.headers = headers or CIMultiDict([("content-type", "application/json")])

    async def read(self) -> bytes:
        return self.body


class _Client(ServerClient):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    calls: list[tuple[str, str, dict]]
    responses: list[_Upstream]
    delay: float = 0.0

    async def post(self, server_name: str, url_path: str, **kwargs) -> _Upstream:
        self.calls.append((server_name, url_path, kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.responses.pop(0)


def _app(*responses: _Upstream, max_attempts: int = 5, timeout: float | None = 21600, delay: float = 0.0):
    client = _Client(
        head_server_config=BaseServerConfig(host="head", port=1),
        global_config_dict=OmegaConf.create({}),
        calls=[],
        responses=list(responses),
        delay=delay,
    )
    config = LegacyAgentReaskEnvironmentServerConfig(
        name="environment",
        host="environment",
        port=8002,
        entrypoint="app.py",
        agent_server=AgentServerRef(type="responses_api_agents", name="agent"),
        max_attempts=max_attempts,
        default_episode_timeout_seconds=timeout,
    )
    server = LegacyAgentReaskEnvironmentServer(config=config, server_client=client)
    return TestClient(server.setup_webserver()), client


ROW = {
    "responses_create_params": {"input": "first prompt", "temperature": 1.0},
    "reask_input": [{"role": "user", "content": "retry prompt"}],
    "_ng_task_index": 3,
}


def _reply(reask: bool, reward: float = 0.0) -> _Upstream:
    return _Upstream(orjson.dumps({"reward": reward, "reask": reask}))


def _inputs(client: _Client) -> list[object]:
    return [orjson.loads(kwargs["data"])["responses_create_params"]["input"] for _, _, kwargs in client.calls]


def test_valid_first_answer_is_not_reasked() -> None:
    app, client = _app(_reply(False, 1.0))

    response = app.post("/run", content=orjson.dumps(ROW), headers={"cookie": "session=s1"})

    assert response.status_code == 200
    assert response.json() == {"reward": 1.0, "reask": False, "reask_attempts": 1}
    assert _inputs(client) == ["first prompt"]
    assert client.calls[0][2]["cookies"] == {"session": "s1"}


def test_reasks_with_the_retry_input_until_the_answer_is_valid() -> None:
    app, client = _app(_reply(True), _reply(True), _reply(False, 0.75))

    response = app.post("/run", content=orjson.dumps(ROW))

    assert response.json() == {"reward": 0.75, "reask": False, "reask_attempts": 3}
    retry = ROW["reask_input"]
    assert _inputs(client) == ["first prompt", retry, retry]
    # Everything but the input is sent unchanged.
    second = orjson.loads(client.calls[1][2]["data"])
    assert second["responses_create_params"]["temperature"] == 1.0 and second["_ng_task_index"] == 3


def test_stops_after_max_attempts_and_keeps_the_last_answer() -> None:
    app, client = _app(*[_reply(True, reward=i / 10) for i in range(5)], max_attempts=5)

    response = app.post("/run", content=orjson.dumps(ROW))

    assert response.json() == {"reward": 0.4, "reask": True, "reask_attempts": 5}
    assert len(client.calls) == 5


def test_row_without_reask_input_is_relayed_once_and_unchanged() -> None:
    body = orjson.dumps({"responses_create_params": {"input": "task"}})
    app, client = _app(_Upstream(b'{"reward": 0.0, "reask": true}'))

    response = app.post("/run", content=body)

    assert response.content == b'{"reward": 0.0, "reask": true}'
    assert len(client.calls) == 1 and client.calls[0][2]["data"] == body


@pytest.mark.parametrize(
    "upstream",
    [
        _Upstream(b'{"detail": "boom"}', status=500),
        _Upstream(orjson.dumps({"reask": True, "_ng_failure_class": "model_server_failed"})),
    ],
)
def test_failures_are_returned_without_reasking(upstream: _Upstream) -> None:
    app, client = _app(upstream, _reply(False))

    response = app.post("/run", content=orjson.dumps(ROW))

    assert response.status_code == upstream.status
    assert response.content == upstream.body
    assert len(client.calls) == 1


def test_repeated_set_cookie_headers_survive_and_content_length_matches() -> None:
    headers = CIMultiDict([("set-cookie", "a=1"), ("set-cookie", "b=2"), ("content-type", "application/json")])
    app, _ = _app(_Upstream(orjson.dumps({"reward": 1.0, "reask": False}), headers=headers))

    response = app.post("/run", content=orjson.dumps(ROW))

    assert response.headers.get_list("set-cookie") == ["a=1", "b=2"]
    assert response.headers["content-length"] == str(len(response.content))


def test_deadline_covers_all_attempts() -> None:
    app, client = _app(_reply(True), _reply(True), _reply(False), timeout=0.15, delay=0.1)

    response = app.post("/run", content=orjson.dumps(ROW))

    assert response.json()["_ng_failure_class"] == "environment_server_failed"
    assert response.json()["_ng_failure_message"] == "Episode timed out"
    assert len(client.calls) == 2


def test_aggregate_metrics_is_forwarded_to_the_agent() -> None:
    app, client = _app(_Upstream(orjson.dumps({"agent_metrics": {"mean/reward": 0.5}})))

    response = app.post("/aggregate_metrics", json={"verify_responses": [{"_ng_task_index": 0, "reward": 0.5}]})

    assert response.json()["agent_metrics"] == {"mean/reward": 0.5}
    assert [(server, path) for server, path, _ in client.calls] == [("agent", "/aggregate_metrics")]


def test_base_run_is_not_used() -> None:
    with pytest.raises(RuntimeError, match="run_legacy"):
        asyncio.run(LegacyAgentReaskEnvironmentServer.run(None, None, None))
