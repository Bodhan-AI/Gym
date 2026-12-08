# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM-judge scorer for TutorEval and TutorEval-ClosedBook.

The judge reads the student's question, the expert key points, the policy's answer and, for the open-book setting,
the textbook chapter (``prompts/judge.yaml``, the paper's rubric). It grades PRESENTATION and CORRECTNESS from 0 to 3
in half points. The reward is ``correctness / 3``, so the mean reward x 100 is the paper's TutorEval score; the
presentation grade is reported as a secondary metric.

Grading is recorded with ``observe_llm_judge_grading``. A judge outage propagates to the base class's
``judge_failsafe`` (masked ``judge_failed`` row); a judge reply that never parses is returned as a masked
``judge_unparseable`` row. Neither is a zero for the model. An answer that is empty once ``<think>`` blocks are
removed is graded 0 / 0 without a judge call.
"""

import asyncio
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import ConfigDict, Field

from nemo_gym.config import ModelServerRef
from nemo_gym.core import JUDGE_UNPARSEABLE, NeMoGymChatCompletion, NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.metrics import compute_pass_majority_metrics, compute_subset_metrics, highest_k_metrics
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
from resources_servers.tutoreval.task_data import TaskData
from resources_servers.tutoreval.verifier_fixture import create_fixture_server, invoke_with_fixture_judge


SERVER_DIR = Path(__file__).resolve().parent
MAX_GRADE = 3.0
GRADES = tuple(step / 2 for step in range(int(MAX_GRADE * 2) + 1))  # 0, 0.5, ..., 3
GRADE_KEYS = ("presentation", "correctness")
THINK_BLOCK = re.compile(r"<(think|thinking)\b[^>]*>.*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL)
THINK_END = re.compile(r"</(?:think|thinking)\s*>", re.IGNORECASE)
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "presentation_explanation": {"type": "string"},
        "presentation": {"type": "number", "enum": list(GRADES)},
        "correctness_explanation": {"type": "string"},
        "correctness": {"type": "number", "enum": list(GRADES)},
    },
    "required": ["presentation_explanation", "presentation", "correctness_explanation", "correctness"],
    "additionalProperties": False,
}


def strip_reasoning(text: str) -> str:
    """Drop <think>/<thinking> blocks, and anything before a closing tag whose opening tag is missing."""
    return THINK_END.split(THINK_BLOCK.sub("", text))[-1]


def _grade(value: Any) -> float | None:
    """A grade from 0 to 3 in half points, from a number or numeric string; None otherwise."""
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if float(value) in GRADES else None


def parse_verdict(text: str) -> dict[str, Any] | None:
    """Return the grades and explanations from a judge reply, or None when it holds no valid verdict.

    Accepts a bare JSON object, one wrapped in a code fence, or the last JSON object with both grades embedded in
    prose. Both grades must be 0-3 in steps of 0.5. Explanations default to empty strings.
    """
    text = CODE_FENCE.sub("", strip_reasoning(text).strip()).strip()
    decoder = json.JSONDecoder()
    found = None
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            candidate, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and all(key in candidate for key in GRADE_KEYS):
            found = candidate
    if found is None:
        return None
    verdict: dict[str, Any] = {}
    for key in GRADE_KEYS:
        grade = _grade(found[key])
        if grade is None:
            return None
        explanation = found.get(f"{key}_explanation")
        verdict[f"{key}_grade"] = grade
        verdict[f"{key}_explanation"] = explanation if isinstance(explanation, str) else ""
    return verdict


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


class TutorEvalResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming
    judge_prompt_fpath: str = Field(
        default="prompts/judge.yaml",
        description="YAML with `open_book` and `closed_book` rubrics ({chapter}, {question}, {key_points}, {output}); "
        "relative to the server",
    )
    judge_structured_output: bool = Field(
        default=True, description="Constrain the judge reply with a JSON-schema response_format (guided decoding)"
    )
    judge_parse_attempts: int = Field(
        default=2, ge=1, le=5, description="Judge calls per rollout before an unparseable reply masks the row"
    )
    judge_endpoint_max_concurrency: int | None = Field(default=64, ge=1)


class TutorEvalVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: TaskData


class TutorEvalVerifyResponse(BaseVerifyResponse, TutorEvalVerifyRequest):
    presentation_grade: float | None = None
    correctness_grade: float | None = None
    presentation_explanation: str | None = None
    correctness_explanation: str | None = None
    judge_output: str | None = None
    judge_attempts: int = 0
    empty_response: bool = False
    # Copied out of verifier_metadata so compute_metrics can group rollouts by them. Boolean tags are "yes"/"no":
    # subset grouping skips falsy values.
    task_id: str
    setting: str
    domain: str
    difficulty: str
    closed_book: str
    answer_in_chapter: str
    misleading: str


class TutorEvalVerifier:
    """The verify() logic, separate from the web server so the verifier fixture can run it in-process."""

    config: TutorEvalResourcesServerConfig

    def _load_judge(self) -> None:
        path = Path(self.config.judge_prompt_fpath)
        prompt = yaml.safe_load((path if path.is_absolute() else SERVER_DIR / path).read_text(encoding="utf-8"))
        self._judge_templates: dict[str, str] = {setting: prompt[setting] for setting in ("open_book", "closed_book")}
        self._judge_sem = (
            asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
            if self.config.judge_endpoint_max_concurrency
            else nullcontext()
        )

    def _result(self, body: TutorEvalVerifyRequest, **fields: Any) -> TutorEvalVerifyResponse:
        metadata = body.verifier_metadata
        return TutorEvalVerifyResponse(
            **body.model_dump(),
            task_id=metadata.task_id,
            setting=metadata.setting,
            domain=metadata.domain,
            difficulty=metadata.difficulty,
            closed_book=_yes_no(metadata.closed_book),
            answer_in_chapter=_yes_no(metadata.answer_in_chapter),
            misleading=_yes_no(metadata.misleading_question),
            **fields,
        )

    async def verify(self, body: TutorEvalVerifyRequest) -> TutorEvalVerifyResponse:
        answer = strip_reasoning(body.response.output_text or "").strip()
        if not answer:
            return observe_programmatic_grading(
                lambda: self._result(
                    body, reward=0.0, presentation_grade=0.0, correctness_grade=0.0, empty_response=True
                )
            )
        return await observe_llm_judge_grading(lambda: self._grade(body, answer))

    async def _grade(self, body: TutorEvalVerifyRequest, answer: str) -> TutorEvalVerifyResponse:
        metadata = body.verifier_metadata
        prompt = self._judge_templates[metadata.setting].format(
            chapter=metadata.chapter, question=metadata.question, key_points=metadata.key_points, output=answer
        )
        judge_text = ""
        for attempt in range(1, self.config.judge_parse_attempts + 1):
            judge_text = await self._call_judge(prompt)
            verdict = parse_verdict(judge_text)
            if verdict is not None:
                record_parsed_judge_verdict()
                return self._result(
                    body,
                    reward=verdict["correctness_grade"] / MAX_GRADE,
                    judge_output=judge_text,
                    judge_attempts=attempt,
                    **verdict,
                )
            record_rejected_judge_reply()
        return self._result(
            body,
            reward=0.0,
            mask_sample=True,
            failure_kind=JUDGE_UNPARSEABLE,
            failure_reason=f"no valid 0-3 grades in {self.config.judge_parse_attempts} judge replies; "
            f"last: {judge_text[:500]}",
            judge_output=judge_text,
            judge_attempts=self.config.judge_parse_attempts,
        )

    async def _call_judge(self, prompt: str) -> str:
        params = self.config.judge_chat_create_params.model_copy(deep=True)
        params.messages = [{"role": "user", "content": prompt}]  # type: ignore[assignment]
        if self.config.judge_structured_output:
            params.response_format = {  # type: ignore[assignment]
                "type": "json_schema",
                "json_schema": {"name": "tutoreval_verdict", "strict": True, "schema": VERDICT_SCHEMA},
            }
        async with self._judge_sem:
            response = await call_judge(
                self.server_client,
                server_name=self.config.judge_model_server.name,
                url_path="/v1/chat/completions",
                json=params,
                response_model=NeMoGymChatCompletion,
            )
        message = response.choices[0].message if response.choices else None
        return (message.content or "") if message is not None else ""


BREAKDOWN_KEYS = ("domain", "difficulty", "misleading", "answer_in_chapter", "closed_book")
SCORE_NAMES = ["correctness", "presentation"]


def _scores(rollout: dict[str, Any]) -> dict[str, float]:
    """Correctness is the reward; presentation is its 0-3 grade on the same 0-1 scale (0 when absent)."""
    return {"correctness": rollout["reward"], "presentation": (rollout.get("presentation_grade") or 0.0) / MAX_GRADE}


class TutorEvalResourcesServer(TutorEvalVerifier, SimpleResourcesServer):
    ray_enabled = False

    config: TutorEvalResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._load_judge()
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Correctness (the headline) and presentation as percentages, with ``by_<key>/<value>/...`` breakdowns.

        ``pass@1[avg-of-k]/correctness`` is the paper's TutorEval score (mean of correctness / 3, x 100). Breakdowns
        follow the paper's Table 5: domain, difficulty, misleading questions, answer in chapter, and (open-book)
        closed-book questions. Masked rollouts (judge failures) are left out.
        """
        tasks = [kept for task in tasks if (kept := [rollout for rollout in task if not rollout.get("mask_sample")])]
        metrics = compute_pass_majority_metrics(tasks, score_fn=_scores)[0]
        for key in BREAKDOWN_KEYS:
            subset = compute_subset_metrics(tasks, subset_key=key, score_fn=_scores)
            metrics.update({f"by_{key}/{name}": value for name, value in subset.items()})
        rollouts = [rollout for task in tasks for rollout in task]
        for grade in GRADES:
            metrics[f"correctness_grade/{grade:g}_total"] = sum(
                rollout.get("correctness_grade") == grade for rollout in rollouts
            )
        metrics["empty_response_total"] = sum(bool(rollout.get("empty_response")) for rollout in rollouts)
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key: dict[str, Any] = {}
        for pattern in ("pass@1[avg-of-{k}]", "pass@{k}"):
            key.update(highest_k_metrics(agent_metrics, pattern, score_names=SCORE_NAMES))
        domains = sorted(
            {name.split("/")[1] for name in agent_metrics if name.startswith("by_domain/") and name.count("/") >= 2}
        )
        for domain in domains:
            key.update(
                highest_k_metrics(
                    agent_metrics, f"by_domain/{domain}/pass@1[avg-of-{{k}}]", score_names=["correctness"]
                )
            )
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=TutorEvalVerifyRequest,
    cases_path=SERVER_DIR / "tests" / "verifier_cases.jsonl",
    invoke=invoke_with_fixture_judge,
)


if __name__ == "__main__":
    TutorEvalResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = TutorEvalResourcesServer.run_webserver()  # noqa: F401
