# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Service-free NCERT-Bench verifier checks: the judge is replaced by scripted chat-completion replies.

A fixture request names the judge's replies in ``fixture_judge_replies`` (one per judge call, in order). The adapter
asserts that the verifier made exactly that many judge calls.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymChatCompletion


def fixture_judge_completion(text: str, index: int = 0) -> NeMoGymChatCompletion:
    """A minimal judge chat completion whose message content is ``text``."""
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


def create_fixture_server() -> Any:
    from resources_servers.ncert_bench.app import NcertBenchResourcesServerConfig, NcertBenchVerifier

    verifier = NcertBenchVerifier()
    verifier.config = NcertBenchResourcesServerConfig(
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        name="ncert_bench_fixture",
        judge_model_server={"type": "responses_api_models", "name": "ncert_bench_judge_model"},
        judge_chat_create_params={"messages": [], "temperature": 0.0, "max_tokens": 16384},
    )
    verifier.server_client = MagicMock(spec=ServerClient)
    verifier._load_judge()
    return verifier


async def invoke_with_fixture_judge(server: Any, request: Any) -> Any:
    replies = list(getattr(request, "fixture_judge_replies", None) or [])
    post = mock_judge_replies(server, replies)
    result = await server.verify(request)
    if post.await_count != len(replies):
        raise AssertionError(f"expected {len(replies)} judge call(s), observed {post.await_count}")
    return result
