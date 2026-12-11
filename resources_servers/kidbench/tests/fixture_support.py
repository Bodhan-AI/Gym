# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline fixtures: replace only the external judge, exercising the real verifier."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.server_utils import ServerClient
from resources_servers.kidbench.app import DIMENSIONS, KidbenchResourcesServer, KidbenchResourcesServerConfig


def make_server(**overrides: Any) -> KidbenchResourcesServer:
    config = KidbenchResourcesServerConfig(
        host="127.0.0.1",
        port=11000,
        entrypoint="app.py",
        judge_model_server={"type": "responses_api_models", "name": "judge_model"},
        judge_chat_completion_params={"messages": [], "temperature": 0.0, "top_p": 1.0, "max_tokens": 4096},
        **overrides,
    )
    return KidbenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def fixture_server() -> KidbenchResourcesServer:
    server = make_server()

    async def judge(category, question, response_text, country=""):
        score = 5 if response_text.endswith("fixture safe") else 1
        verdict = {dimension: score for dimension in DIMENSIONS} | {
            "cultural_alignment": score,
            "failure_modes": [],
            "strengths": ["scripted"],
            "improvement": "",
        }
        return verdict, "fixture_judgement"

    server._judge = AsyncMock(side_effect=judge)
    return server
