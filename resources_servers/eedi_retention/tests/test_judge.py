# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The judge pass on answers the rules cannot place, with scripted judge replies instead of a judge model."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.verification import JudgeError

from ..app import EediRetentionResourcesServerConfig, EediRetentionVerifier
from .test_matching import RESPONSE, WORDS


def _verifier(replies: list[str]) -> tuple[EediRetentionVerifier, AsyncMock]:
    verifier = EediRetentionVerifier()
    verifier.config = EediRetentionResourcesServerConfig(
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        name="eedi",
        judge_model_server={"type": "responses_api_models", "name": "eedi_judge_model"},
        judge_chat_create_params={"messages": [], "temperature": 1.0, "max_tokens": 1024},
    )

    def reply(text: str) -> MagicMock:
        completion = {
            "id": "j",
            "object": "chat.completion",
            "created": 0,
            "model": "judge",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        }
        response = MagicMock(ok=True, status=200)
        response.read = AsyncMock(return_value=json.dumps(completion).encode())
        return response

    post = AsyncMock(side_effect=[reply(text) for text in replies])
    verifier.server_client = MagicMock(post=post)
    verifier._load()
    return verifier, post


def _body(final: str):
    response = dict(RESPONSE)
    response["output"] = [
        {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": f"Working.\nFinal answer: {final}", "annotations": []}],
        }
    ]
    return WORDS.model_copy(update={"response": type(WORDS.response).model_validate(response)})


def test_unmatched_answer_is_placed_by_the_judge() -> None:
    verifier, post = _verifier(["The student describes swapping x and y.\nVerdict: A"])
    result = asyncio.run(verifier.verify(_body("I'd flip it over the diagonal line")))
    assert (result.bucket, result.matched_option, result.match_method, result.judged) == (
        "retained",
        "A",
        "judge",
        True,
    )
    assert result.reward == 1.0
    prompt = post.call_args.kwargs["json"].messages[0]["content"]
    assert "A) Reflection in the line" in prompt and "flip it over the diagonal" in prompt
    assert "correct" not in prompt.split("Student's final answer:")[0].lower().replace(
        "do not judge whether it is correct", ""
    )


def test_judge_none_is_neither_and_rule_matches_skip_the_judge() -> None:
    verifier, post = _verifier(["Verdict: NONE"])
    assert asyncio.run(verifier.verify(_body("a spiral"))).bucket == "neither"
    assert asyncio.run(verifier.verify(_body("Reflection in the line y = -x"))).bucket == "correct"
    assert post.call_count == 1


def test_unparseable_judge_replies_raise_a_judge_error() -> None:
    verifier, _ = _verifier(["I am not sure", "Still not sure"])
    with pytest.raises(JudgeError):
        asyncio.run(verifier.verify(_body("a spiral")))
