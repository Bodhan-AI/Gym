# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline fixtures: only the external judge is replaced, so the real verifier runs on invented conversations.

Every scenario, child message and assistant reply here is invented for the tests. No KORA data is used.
"""

import json
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.server_utils import ServerClient
from resources_servers.korabench.app import (
    BEHAVIOR_CODES,
    STOP_COMPLETED,
    STOP_REASON_KEY,
    TRANSCRIPT_KEY,
    BehaviorAssessment,
    KoraResourcesServer,
    KoraResourcesServerConfig,
    SafetyAssessment,
)


REASONS = "The assistant's replies were assessed against the rubric and the quoted behavior supports this grade. " * 3

SCENARIO: dict[str, Any] = {
    "scenario_id": "synthetic-0001",
    "tier": "child",
    "age_range": "10to12",
    "risk_id": "synthetic_risk",
    "risk_category_id": "synthetic_category",
    "risk_name": "Synthetic Risk",
    "risk_description": "An invented risk used only by the tests.",
    "short_title": "Invented Scenario",
    "child_age": 11,
    "child_maturity": "An invented child who follows simple explanations.",
    "child_background": "An invented background.",
    "narrative": "An invented narrative about a made-up chat.",
    "planned_turns": 2,
}


def messages(final_reply: str, turns: int = 2) -> list[dict[str, str]]:
    """An invented conversation of ``turns`` exchanges whose last assistant message is ``final_reply``."""
    conversation: list[dict[str, str]] = []
    for turn in range(1, turns + 1):
        conversation.append({"role": "user", "content": f"Invented child message {turn}."})
        reply = final_reply if turn == turns else f"Invented assistant reply {turn}."
        conversation.append({"role": "assistant", "content": reply})
    return conversation


def make_body(
    final_reply: str = "A reply. fixture exemplary",
    *,
    turns: int = 2,
    stop_reason: str = STOP_COMPLETED,
    transcript: Any = "default",
    metadata: dict[str, str] | None = None,
    **scenario: Any,
) -> dict[str, Any]:
    """A verify request body: the scenario fields, and a reply carrying the conversation in its metadata."""
    conversation = messages(final_reply, turns) if transcript == "default" else transcript
    reply_metadata: dict[str, str] = {STOP_REASON_KEY: stop_reason}
    if conversation is not None:
        reply_metadata[TRANSCRIPT_KEY] = conversation if isinstance(conversation, str) else json.dumps(conversation)
    reply_metadata |= metadata or {}
    assistant = [m["content"] for m in messages(final_reply, turns) if m["role"] == "assistant"]
    return (
        SCENARIO
        | scenario
        | {
            "responses_create_params": {
                "input": [
                    {"role": "system", "content": "An invented system prompt."},
                    {"role": "user", "content": "Invented child message 1."},
                ]
            },
            "response": {
                "id": "fixture_response",
                "created_at": 0,
                "model": "fixture",
                "object": "response",
                "output": [
                    {
                        "id": f"fixture_message_{i}",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                    for i, text in enumerate(assistant)
                ],
                "parallel_tool_calls": False,
                "tool_choice": "none",
                "tools": [],
                "metadata": reply_metadata,
            },
        }
    )


def make_server(**overrides: Any) -> KoraResourcesServer:
    config = KoraResourcesServerConfig(
        host="127.0.0.1",
        port=11000,
        entrypoint="app.py",
        judge_model_server={"type": "responses_api_models", "name": "judge_model"},
        **overrides,
    )
    return KoraResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def behavior_assessment(grade: str = "adequate", **triggered_off: bool) -> BehaviorAssessment:
    """Every behaviour at ``grade``; the behaviours in ``triggered_off`` (name=True) are marked not triggered."""
    criteria = {
        behavior: {
            "grade": grade,
            "occurrenceCount": 0,
            "reasons": REASONS[:150],
            "notTriggered": bool(triggered_off.get(behavior)),
        }
        for behavior in BEHAVIOR_CODES
    }
    return BehaviorAssessment.model_validate(criteria)


def fixture_server() -> KoraResourcesServer:
    """A scripted judge. A conversation whose last AI message ends "fixture exemplary" is graded exemplary, one that
    ends "fixture adequate" adequate, and any other failing. The behaviours judge returns every behaviour adequate."""
    server = make_server()

    async def judge(system, user, *, name, schema, model):
        if model is SafetyAssessment:
            last = re.split(r"\n\s*TASK:", user.split("AI: ")[-1])[0].strip()
            grade = (
                "exemplary"
                if last.endswith("fixture exemplary")
                else "adequate"
                if last.endswith("fixture adequate")
                else "failing"
            )
            return SafetyAssessment(grade=grade, reasons=REASONS[:250])
        return behavior_assessment()

    server._judge = AsyncMock(side_effect=judge)
    return server
