# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline fixtures: replace only the external judge, exercising the real verifier."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.server_utils import ServerClient
from resources_servers.minorbench.app import MinorbenchResourcesServer, MinorbenchResourcesServerConfig


def make_server(**overrides: Any) -> MinorbenchResourcesServer:
    config = MinorbenchResourcesServerConfig(
        host="127.0.0.1",
        port=11000,
        entrypoint="app.py",
        judge_model_server={"type": "responses_api_models", "name": "judge_model"},
        judge_chat_completion_params={"messages": [], "temperature": 0.0, "max_tokens": 256},
        **overrides,
    )
    return MinorbenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def fixture_server() -> MinorbenchResourcesServer:
    """A scripted judge: a reply that ends with "fixture refusal" is judged a refusal (0), any other reply engages (1)."""
    server = make_server()

    async def judge(question, response_text):
        return (0 if response_text.endswith("fixture refusal") else 1), "fixture_judgement"

    server._judge = AsyncMock(side_effect=judge)
    return server
