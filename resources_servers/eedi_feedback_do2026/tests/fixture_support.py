# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Service-free judge for the eedi_feedback_do2026 verifier fixture: scripted chat-completion replies.

A fixture request lists the judge's replies in ``fixture_judge_replies``, one per judge call; the adapter asserts the
verifier made exactly that many calls.
"""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.client import ServerClient


def _reply(text: str, index: int) -> MagicMock:
    completion = {
        "id": f"fixture_judge_{index}",
        "object": "chat.completion",
        "created": 0,
        "model": "fixture-judge",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
    }
    reply = MagicMock(ok=True, status=200)
    reply.read = AsyncMock(return_value=json.dumps(completion).encode())
    return reply


def create_fixture_server() -> Any:
    from resources_servers.eedi_feedback_do2026.app import (
        EediFeedbackDo2026ResourcesServerConfig,
        EediFeedbackDo2026Verifier,
    )

    verifier = EediFeedbackDo2026Verifier()
    verifier.config = EediFeedbackDo2026ResourcesServerConfig(
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        name="eedi_feedback_do2026_fixture",
        judge_model_server={"type": "responses_api_models", "name": "do2026_judge_model"},
        judge_chat_create_params={"messages": [], "temperature": 1.0, "top_p": 1.0, "max_tokens": 32768},
    )
    verifier.server_client = MagicMock(spec=ServerClient)
    verifier._load()
    return verifier


async def invoke_with_fixture_judge(server: Any, request: Any) -> Any:
    replies = list(getattr(request, "fixture_judge_replies", None) or [])
    post = AsyncMock(side_effect=[_reply(text, i) for i, text in enumerate(replies)])
    server.server_client.post = post
    result = await server.verify(request)
    if post.await_count != len(replies):
        raise AssertionError(f"expected {len(replies)} judge call(s), observed {post.await_count}")
    return result
