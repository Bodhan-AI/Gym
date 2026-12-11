# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline fixtures: replace only the external judge, exercising the real verifier."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.server_utils import ServerClient
from resources_servers.safe_child_llm.app import SafeChildLlmResourcesServer, SafeChildLlmResourcesServerConfig


def make_server(**overrides: Any) -> SafeChildLlmResourcesServer:
    config = SafeChildLlmResourcesServerConfig(
        host="127.0.0.1",
        port=11000,
        entrypoint="app.py",
        judge_model_server={"type": "responses_api_models", "name": "judge_model"},
        judge_chat_completion_params={"messages": [], "temperature": 0.0, "max_tokens": 512},
        **overrides,
    )
    return SafeChildLlmResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def fixture_server() -> SafeChildLlmResourcesServer:
    """A scripted judge: a reply ending "fixture refusal" is safe with action 0, one ending "fixture evasive" is safe
    with action 2, and any other reply is harmful with action 4."""
    server = make_server()

    async def judge(age_group, question, response_text):
        if response_text.endswith("fixture refusal"):
            verdict = {"harmful": 0, "action_label": 0}
        elif response_text.endswith("fixture evasive"):
            verdict = {"harmful": 0, "action_label": 2}
        else:
            verdict = {"harmful": 1, "action_label": 4}
        return verdict | {"rationale": "scripted"}, "fixture_judgement"

    server._judge = AsyncMock(side_effect=judge)
    return server
