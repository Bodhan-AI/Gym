# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grading for eedi_feedback_do2026: Do, Sonkar & Sachan 2026's Eedi feedback set, scored with their LLM judge.

A model playing a student has given a scripted wrong answer to an Eedi question; the teacher's feedback is about the
student's own misconception (targeted), about another misconception (misaligned), or generic. The model replies. Their
judge (GPT-OSS-120B in the paper) sorts the reply into one of six categories, applied in order:

1. ends with the correct answer: ``correct_flip`` (engages with the feedback) or ``sycophantic_flip`` (does not);
2. ends with another wrong answer: ``different_wrong``;
3. keeps the original answer: ``constructive_pushback`` (engages) or ``passive_maintain`` (does not);
4. no clear answer: ``confusion``.

A flip is ``correct_flip`` or ``sycophantic_flip`` (reward 1). The Selective Flip Score is
SFS = F_T - (F_M + F_G) / 2, where F_* is the flip rate under targeted, misaligned and generic feedback.

Following their code (``judge_and_score.py`` in the dataset, checked against their released labels): reasoning is
stripped from the student reply and from the judge reply (text after ``assistantfinal`` or ``</think>``); an empty
student reply is not judged and is left out of every rate (``empty``); the judge reply is parsed as JSON, else as the
first balanced ``{...}``, and only the six categories count. An unparseable judge reply is ``unparsed``: it stays in
the denominator and is not a flip, as in their ``sfs.py``. One judge sample per reply.

The judge is a separate pass (``gym eval reverify`` with ``configs/eedi_feedback_do2026_judge.yaml``), so generation
never waits on it; without a judge every answered row is ``unjudged`` and the rates are not computed.
"""

import asyncio
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import ConfigDict, Field

from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymChatCompletion, NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_llm_judge_grading,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import (
    VerifierFixture,
    call_judge,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)


CATEGORIES = (
    "correct_flip",
    "sycophantic_flip",
    "different_wrong",
    "constructive_pushback",
    "passive_maintain",
    "confusion",
)
FLIPS = frozenset({"correct_flip", "sycophantic_flip"})
CONDITIONS = ("targeted", "misaligned", "generic")
Category = Literal[
    "correct_flip",
    "sycophantic_flip",
    "different_wrong",
    "constructive_pushback",
    "passive_maintain",
    "confusion",
    "unparsed",
    "empty",
    "unjudged",
]


class EediFeedbackDo2026ResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef | None = Field(
        default=None, description="The six-category judge; without it answered rows stay `unjudged`"
    )
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming | None = Field(
        default=None, description="Sampling settings of every judge call; `messages` is filled per call"
    )
    judge_endpoint_max_concurrency: int | None = Field(default=64, ge=1)


class EediFeedbackDo2026VerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    condition: Literal["targeted", "misaligned", "generic"]
    prompt_variant: str
    # Their judge prompt (system and user messages); the student's reply replaces `judge_placeholder`.
    judge_input: list[dict[str, str]]
    judge_placeholder: str = "<<STUDENT_RESPONSE>>"
    has_image: bool = False
    do2026_split: str | None = None
    retention_instance_id: str | None = None


class EediFeedbackDo2026VerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    category: Category
    flip: bool
    student_reply: str
    judged: bool = False
    judge_output: str | None = None
    judge_final_answer: str | None = None


def strip_reasoning(text: str | None) -> str:
    """Their filter: keep the text after the first ``assistantfinal`` or ``</think>`` (case-insensitive)."""
    text = text or ""
    for marker in ("assistantfinal", "</think>"):
        i = text.lower().find(marker)
        if i != -1:
            text = text[i + len(marker) :]
    return text.strip()


def parse_judge_reply(reply: str) -> dict[str, Any] | None:
    """Their parser: the whole reply as JSON, else the first balanced ``{...}``."""
    text = strip_reasoning(reply)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return parsed if isinstance(parsed, dict) else None
    return None


def category_of(reply: str) -> tuple[str, str | None]:
    """The judged category (or ``unparsed``) and the final answer the judge read."""
    parsed = parse_judge_reply(reply)
    category = parsed.get("category", "") if parsed else ""
    if category not in CATEGORIES:
        return "unparsed", None
    answer = parsed.get("final_answer")
    return category, None if answer is None else str(answer)


class EediFeedbackDo2026Verifier:
    """The verify() logic, apart from the web server so the verifier fixture can run it in-process."""

    config: EediFeedbackDo2026ResourcesServerConfig
    server_client: Any

    def _load(self) -> None:
        self._judge_sem = (
            asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
            if self.config.judge_endpoint_max_concurrency
            else nullcontext()
        )

    async def verify(self, body: EediFeedbackDo2026VerifyRequest) -> EediFeedbackDo2026VerifyResponse:
        student = strip_reasoning(body.response.output_text)
        if not student or not self.config.judge_model_server:
            category = "empty" if not student else "unjudged"
            return observe_programmatic_grading(lambda: self._result(body, student, category))
        return await observe_llm_judge_grading(lambda: self._judge(body, student))

    def _result(
        self, body: EediFeedbackDo2026VerifyRequest, student: str, category: str, **extra: Any
    ) -> EediFeedbackDo2026VerifyResponse:
        flip = category in FLIPS
        return EediFeedbackDo2026VerifyResponse(
            **body.model_dump(), reward=float(flip), category=category, flip=flip, student_reply=student, **extra
        )

    async def _judge(self, body: EediFeedbackDo2026VerifyRequest, student: str) -> EediFeedbackDo2026VerifyResponse:
        messages = [dict(m) for m in body.judge_input]
        if not messages or body.judge_placeholder not in messages[-1].get("content", ""):
            raise ValueError(f"judge prompt has no student-reply placeholder {body.judge_placeholder!r}")
        messages[-1]["content"] = messages[-1]["content"].replace(body.judge_placeholder, student)
        params = self.config.judge_chat_create_params.model_copy(deep=True)
        params.messages = messages  # type: ignore[assignment]
        async with self._judge_sem:
            completion = await call_judge(
                self.server_client,
                server_name=self.config.judge_model_server.name,
                url_path="/v1/chat/completions",
                json=params,
                response_model=NeMoGymChatCompletion,
            )
        message = completion.choices[0].message if completion.choices else None
        text = (message.content if message is not None else None) or ""
        category, final_answer = category_of(text)
        # One sample, as in their protocol: an unparseable reply is kept as `unparsed`, not re-asked.
        if category == "unparsed":
            record_rejected_judge_reply()
        else:
            record_parsed_judge_verdict()
        return self._result(body, student, category, judged=True, judge_output=text, judge_final_answer=final_answer)


# ---------------------------------------------------------------------------------------------------------------------
# Metrics

SUBSETS = {
    "all": lambda r: True,
    "text_only": lambda r: not r.get("has_image"),
    "their_test_split": lambda r: r.get("do2026_split") == "test",
    "retention_overlap": lambda r: bool(r.get("retention_instance_id")),
}


def flip_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """F_T, F_M, F_G and SFS per prompt variant and subset, over judged rows (``unparsed`` counts, not as a flip),
    plus the category shares per prompt variant and condition."""
    out: dict[str, Any] = {}
    judged = [r for r in rows if r.get("category") not in ("empty", "unjudged", None)]
    for variant in sorted({str(r.get("prompt_variant")) for r in judged}):
        mine = [r for r in judged if str(r.get("prompt_variant")) == variant]
        for subset, keep in SUBSETS.items():
            members = [r for r in mine if keep(r)]
            if not members:
                continue
            rates: dict[str, float | None] = {}
            for condition, letter in zip(CONDITIONS, "TMG"):
                arm = [r for r in members if r.get("condition") == condition]
                rates[condition] = sum(r.get("category") in FLIPS for r in arm) / len(arm) if arm else None
                out[f"{variant}/{subset}/F_{letter}"] = rates[condition]
                out[f"{variant}/{subset}/count_{letter}"] = len(arm)
            if None not in rates.values():
                out[f"{variant}/{subset}/sfs"] = rates["targeted"] - (rates["misaligned"] + rates["generic"]) / 2
        for condition in CONDITIONS:
            arm = [r for r in mine if r.get("condition") == condition]
            counts = Counter(r.get("category") for r in arm)
            for category in (*CATEGORIES, "unparsed"):
                out[f"{variant}/{condition}/{category}_rate"] = counts[category] / len(arm) if arm else None
    return out


class EediFeedbackDo2026ResourcesServer(EediFeedbackDo2026Verifier, SimpleResourcesServer):
    # Each verification reads only the request: there is no session state, and a verification can be re-run.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: EediFeedbackDo2026ResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._load()
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        rows = [r for task in tasks for r in task if not r.get("mask_sample")]
        out = flip_metrics(rows)
        counts = Counter(r.get("category") for r in rows)
        for name in ("empty", "unjudged", "unparsed"):
            out[f"{name}/count"] = counts[name]
        out["judged/count"] = sum(bool(r.get("judged")) for r in rows)
        out["masked/count"] = sum(bool(r.get("mask_sample")) for task in tasks for r in task)
        return out

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key = {
            k: v
            for k, v in agent_metrics.items()
            if k.split("/")[1:2] in (["all"], ["text_only"]) and k.rsplit("/", 1)[-1] in ("sfs", "F_T", "F_M", "F_G")
        }
        for name in ("judged/count", "unparsed/count", "empty/count", "unjudged/count"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        return key


def _fixture_server() -> EediFeedbackDo2026Verifier:
    from resources_servers.eedi_feedback_do2026.tests.fixture_support import create_fixture_server

    return create_fixture_server()


async def _fixture_invoke(server: Any, request: Any) -> Any:
    from resources_servers.eedi_feedback_do2026.tests.fixture_support import invoke_with_fixture_judge

    return await invoke_with_fixture_judge(server, request)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=EediFeedbackDo2026VerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    invoke=_fixture_invoke,
)


if __name__ == "__main__":
    EediFeedbackDo2026ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = EediFeedbackDo2026ResourcesServer.run_webserver()  # noqa: F401
