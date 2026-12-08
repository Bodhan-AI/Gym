# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Service-free Math2Visual verifier checks: the grader is replaced by scripted chat-completion replies.

A fixture request names the grader's replies in ``fixture_judge_replies`` (one per grader call, in order). The adapter
asserts that the verifier made exactly that many grader calls. The fixture server has the grader enabled, so it
renders visuals; it needs the icon set (``setup_icons.ensure_icons``).
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymChatCompletion


def fixture_judge_completion(text: str, index: int = 0) -> NeMoGymChatCompletion:
    """A minimal grader chat completion whose message content is ``text``."""
    return NeMoGymChatCompletion.model_validate(
        {
            "id": f"fixture_judge_{index}",
            "object": "chat.completion",
            "created": 0,
            "model": "fixture-judge",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}},
            ],
        }
    )


def mock_judge_replies(server: Any, replies: list[str]) -> AsyncMock:
    """Make ``server.server_client.post`` answer with ``replies`` in order; returns the mock."""
    responses = []
    for index, text in enumerate(replies):
        reply = MagicMock(ok=True, status=200)
        reply.read = AsyncMock(return_value=fixture_judge_completion(text, index).model_dump_json().encode())
        responses.append(reply)
    post = AsyncMock(side_effect=responses)
    server.server_client.post = post
    return post


def create_fixture_server(**overrides: Any) -> Any:
    from resources_servers.math2visual.app import Math2VisualResourcesServerConfig, Math2VisualVerifier

    verifier = Math2VisualVerifier()
    settings: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 0,
        "entrypoint": "app.py",
        "name": "math2visual_fixture",
        "judge_model_server": {"type": "responses_api_models", "name": "math2visual_judge_model"},
        "judge_chat_create_params": {"messages": [], "temperature": 0.0, "max_tokens": 4096},
    }
    settings.update(overrides)
    verifier.config = Math2VisualResourcesServerConfig(**settings)
    verifier.server_client = MagicMock(spec=ServerClient)
    verifier._setup()
    return verifier


async def invoke_with_fixture_judge(server: Any, request: Any) -> Any:
    replies = list(getattr(request, "fixture_judge_replies", None) or [])
    post = mock_judge_replies(server, replies)
    result = await server.verify(request)
    if post.await_count != len(replies):
        raise AssertionError(f"expected {len(replies)} grader call(s), observed {post.await_count}")
    return result
