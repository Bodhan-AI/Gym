# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relay `/run` to an unmigrated agent server, and re-ask when the verifier says the answer has the wrong shape.

Like `legacy_agent`, this server relays each rollout-collection `/run` call to one agent server. When the
reply's verifier result carries `reask: true` and the row carries `reask_input`, it runs the episode again as a
fresh conversation whose input is `reask_input`, up to `max_attempts` calls in all, and returns the last reply.
This reproduces benchmark harnesses that ask again when an answer cannot be graded as given, such as
Hard2Verify's step-count re-ask. The reply records how many calls were made in `reask_attempts`.
"""

import asyncio
from collections.abc import Iterable
from typing import Any

import orjson
from fastapi import Body, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ConfigDict, PositiveFloat, PositiveInt

from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import AgentServerRef, AggregateMetrics, AggregateMetricsRequest
from nemo_gym.core import (
    BaseEpisodeRequest,
    BaseEpisodeResponse,
    FailureReportRow,
    NgFailureEvent,
    reply_failure_report,
)
from nemo_gym.server_runtime import BaseEnvironmentServer, BaseEnvironmentServerConfig, CleanupContext
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


# Headers that describe a connection or a body, not the payload. Each hop frames its own, and
# `cookie` is carried separately so aiohttp does not send it twice.
_SKIPPED_HEADERS = frozenset(
    {
        "connection",
        "content-encoding",
        "content-length",
        "cookie",
        "host",
        "keep-alive",
        "transfer-encoding",
        "upgrade",
    }
)

REASK_INPUT_KEY = "reask_input"
REASK_FLAG_KEY = "reask"
REASK_ATTEMPTS_KEY = "reask_attempts"


def _relayed_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(name, value) for name, value in headers if name.lower() not in _SKIPPED_HEADERS]


def reask_body(row: dict[str, Any]) -> dict[str, Any]:
    """The row with its input replaced by `reask_input`, everything else unchanged."""
    params = {**row["responses_create_params"], "input": row[REASK_INPUT_KEY]}
    return {**row, "responses_create_params": params}


class LegacyAgentReaskEnvironmentServerConfig(BaseEnvironmentServerConfig):
    """Bind one agent server and the number of calls an episode may make."""

    model_config = ConfigDict(extra="forbid")

    agent_server: AgentServerRef
    # Calls per episode, the first one included. Hard2Verify's harness makes up to 5.
    max_attempts: PositiveInt = 5

    # As for `legacy_agent`: only the episode deadline applies, and it bounds all attempts together.
    max_concurrent_episodes: PositiveInt | None = None
    queue_timeout_seconds: PositiveFloat | None = None
    default_episode_timeout_seconds: PositiveFloat | None = 21600
    cleanup_timeout_seconds: PositiveFloat = 180


class LegacyAgentReaskEnvironmentServer(BaseEnvironmentServer):
    """Relay `/run` to one agent server, re-asking while the verifier asks for it."""

    config: LegacyAgentReaskEnvironmentServerConfig

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        app.post("/run")(self.run_legacy)
        app.post("/aggregate_metrics")(self.aggregate_metrics)
        return app

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Forward to the agent server, which aggregates its own rollouts."""
        response = await self.server_client.post(
            server_name=self.config.agent_server.name,
            url_path="/aggregate_metrics",
            json=body,
        )
        await raise_for_status(response)
        return AggregateMetrics.model_validate(await get_response_json(response))

    async def run(self, request: BaseEpisodeRequest[Any], cleanup: CleanupContext) -> BaseEpisodeResponse[Any]:
        raise RuntimeError(
            "legacy_agent_reask relays /run to its agent server and has no typed episode protocol. "
            "Reaching this means /run was bound to the base lifecycle instead of run_legacy."
        )

    async def run_legacy(self, request: Request) -> Response:
        """Relay `/run`, then re-ask with the row's `reask_input` while the reply asks for it.

        A reply that is not a successful JSON object (an error status, a failure row) is returned as it is:
        a model or infrastructure failure is not a reason to re-ask. The episode deadline covers every attempt.
        """
        data = await request.body()
        headers = dict(_relayed_headers(request.headers.items()))
        row = orjson.loads(data) if data else {}
        can_reask = isinstance(row, dict) and REASK_INPUT_KEY in row
        deadline = asyncio.timeout(self.config.default_episode_timeout_seconds)
        try:
            async with deadline:
                for attempt in range(1, self.config.max_attempts + 1):
                    payload = data if attempt == 1 else orjson.dumps(reask_body(row))
                    upstream = await self.server_client.post(
                        server_name=self.config.agent_server.name,
                        url_path="/run",
                        data=payload,
                        headers=headers,
                        cookies=request.cookies,
                    )
                    body = await upstream.read()
                    if not can_reask or upstream.status != 200:
                        break
                    reply = orjson.loads(body)
                    if not isinstance(reply, dict) or "_ng_failure_class" in reply:
                        break
                    reply[REASK_ATTEMPTS_KEY] = attempt
                    body = orjson.dumps(reply)
                    if not reply.get(REASK_FLAG_KEY):
                        break
        except TimeoutError as error:
            if not deadline.expired():
                raise
            failure = NgFailureEvent(
                boundary="environment",
                failure_kind="environment_server_failed",
                failure_reason="Episode timed out",
                operation="episode.deadline",
            )
            failure.__cause__ = error
            report = reply_failure_report(failure)
            return JSONResponse(
                {
                    **FailureReportRow.fields(report),
                    "_ng_failure_class": "environment_server_failed",
                    "_ng_failure_terminal": False,
                    "_ng_failure_message": "Episode timed out",
                    "_ng_failure_stage": None,
                    "agent_ref": {"name": self.config.agent_server.name},
                }
            )
        response = Response(content=body, status_code=upstream.status)
        # raw_headers rather than `headers=`, so repeated fields such as Set-Cookie survive.
        response.raw_headers = [
            (name.lower().encode("latin-1"), value.encode("latin-1"))
            for name, value in _relayed_headers(upstream.headers.items())
        ]
        response.raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))
        return response


if __name__ == "__main__":
    LegacyAgentReaskEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = LegacyAgentReaskEnvironmentServer.run_webserver()  # noqa: F401
