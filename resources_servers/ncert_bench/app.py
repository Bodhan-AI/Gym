# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM-judge scorer for NCERT-Bench and NCERT-Bench-Vision.

An LLM judge compares the policy's free-form answer with the textbook reference and returns a 1-5 score
(``prompts/judge.yaml``). The reward is 1.0 when the score is at least ``pass_threshold`` (default 4), else 0.0.
Question images travel in the policy prompt as ``input_image`` parts; the judge receives the same images after the
rubric text, so it sees what the policy saw.

Grading is recorded with ``observe_llm_judge_grading``. A judge outage propagates to the base class's
``judge_failsafe`` (masked ``judge_failed`` row); a judge reply that never parses is returned as a masked
``judge_unparseable`` row. Neither is a zero for the model. An empty policy answer is graded without a judge call:
score 1, reward 0.0.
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
from resources_servers.ncert_bench.task_data import TaskData
from resources_servers.ncert_bench.verifier_fixture import create_fixture_server, invoke_with_fixture_judge


SERVER_DIR = Path(__file__).resolve().parent
MIN_SCORE, MAX_SCORE = 1, 5
THINK_BLOCK = re.compile(r"<(think|thinking)\b[^>]*>.*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL)
THINK_END = re.compile(r"</(?:think|thinking)\s*>", re.IGNORECASE)
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "feedback": {"type": "string"},
        "score": {"type": "integer", "enum": list(range(MIN_SCORE, MAX_SCORE + 1))},
    },
    "required": ["feedback", "score"],
    "additionalProperties": False,
}


def strip_reasoning(text: str) -> str:
    """Drop <think>/<thinking> blocks, and anything before a closing tag whose opening tag is missing."""
    return THINK_END.split(THINK_BLOCK.sub("", text))[-1]


def parse_verdict(text: str) -> tuple[int, str] | None:
    """Return ``(score, feedback)`` from a judge reply, or None when it holds no valid verdict.

    Accepts a bare JSON object, one wrapped in a code fence, or the last JSON object embedded in prose. The score
    must be an integer (or integer string) from 1 to 5.
    """
    text = CODE_FENCE.sub("", strip_reasoning(text).strip()).strip()
    decoder = json.JSONDecoder()
    found = None
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            candidate, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "score" in candidate:
            found = candidate
    if found is None:
        return None
    score = found["score"]
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if isinstance(score, bool) or not isinstance(score, int) or not MIN_SCORE <= score <= MAX_SCORE:
        return None
    feedback = found.get("feedback")
    return score, feedback if isinstance(feedback, str) else ""


def policy_images(body: BaseVerifyRequest) -> list[str]:
    """The ``image_url`` of every ``input_image`` part in the policy's user messages, in prompt order."""
    messages = body.responses_create_params.model_dump(mode="json", exclude_none=True).get("input")
    if not isinstance(messages, list):
        return []
    urls = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user" or not isinstance(message["content"], list):
            continue
        for part in message["content"]:
            if isinstance(part, dict) and part.get("type") == "input_image" and isinstance(part.get("image_url"), str):
                urls.append(part["image_url"])
    return urls


def judge_user_content(prompt: str, image_urls: list[str]) -> str | list[dict[str, Any]]:
    """Chat content for the judge: the rubric text, then the question images; plain text when there are none."""
    if not image_urls:
        return prompt
    return [
        {"type": "text", "text": prompt},
        *({"type": "image_url", "image_url": {"url": url}} for url in image_urls),
    ]


class NcertBenchResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming
    judge_prompt_fpath: str = Field(
        default="prompts/judge.yaml",
        description="YAML with the rubric under `user` ({question}, {reference}, {response}); relative to the server",
    )
    pass_threshold: int = Field(default=4, ge=MIN_SCORE, le=MAX_SCORE, description="Reward is 1.0 at score >= this")
    judge_structured_output: bool = Field(
        default=True, description="Constrain the judge reply with a JSON-schema response_format (vLLM guided decoding)"
    )
    judge_parse_attempts: int = Field(
        default=2, ge=1, le=5, description="Judge calls per rollout before an unparseable reply masks the row"
    )
    judge_endpoint_max_concurrency: int | None = Field(default=64, ge=1)


class NcertBenchVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: TaskData


class NcertBenchVerifyResponse(BaseVerifyResponse, NcertBenchVerifyRequest):
    judge_score: int | None = None
    judge_feedback: str | None = None
    judge_output: str | None = None
    judge_attempts: int = 0
    pass_threshold: int
    empty_response: bool = False
    # Copied out of verifier_metadata so compute_metrics can group rollouts by them.
    task_id: str
    language: str
    grade: str
    subject: str
    question_type: str


class NcertBenchVerifier:
    """The verify() logic, separate from the web server so the verifier fixture can run it in-process."""

    config: NcertBenchResourcesServerConfig

    def _load_judge(self) -> None:
        path = Path(self.config.judge_prompt_fpath)
        prompt = yaml.safe_load((path if path.is_absolute() else SERVER_DIR / path).read_text(encoding="utf-8"))
        self._judge_template: str = prompt["user"]
        self._judge_sem = (
            asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
            if self.config.judge_endpoint_max_concurrency
            else nullcontext()
        )

    def _result(self, body: NcertBenchVerifyRequest, **fields: Any) -> NcertBenchVerifyResponse:
        metadata = body.verifier_metadata
        return NcertBenchVerifyResponse(
            **body.model_dump(),
            pass_threshold=self.config.pass_threshold,
            task_id=metadata.task_id,
            language=metadata.language,
            grade=metadata.grade,
            subject=metadata.subject,
            question_type=metadata.question_type,
            **fields,
        )

    async def verify(self, body: NcertBenchVerifyRequest) -> NcertBenchVerifyResponse:
        answer = strip_reasoning(body.response.output_text or "").strip()
        if not answer:
            return observe_programmatic_grading(
                lambda: self._result(body, reward=0.0, judge_score=MIN_SCORE, empty_response=True)
            )
        return await observe_llm_judge_grading(lambda: self._grade(body, answer))

    async def _grade(self, body: NcertBenchVerifyRequest, answer: str) -> NcertBenchVerifyResponse:
        metadata = body.verifier_metadata
        prompt = self._judge_template.format(question=metadata.question, reference=metadata.reference, response=answer)
        content = judge_user_content(prompt, policy_images(body))
        judge_text = ""
        for attempt in range(1, self.config.judge_parse_attempts + 1):
            judge_text = await self._call_judge(content)
            verdict = parse_verdict(judge_text)
            if verdict is not None:
                record_parsed_judge_verdict()
                score, feedback = verdict
                return self._result(
                    body,
                    reward=float(score >= self.config.pass_threshold),
                    judge_score=score,
                    judge_feedback=feedback,
                    judge_output=judge_text,
                    judge_attempts=attempt,
                )
            record_rejected_judge_reply()
        return self._result(
            body,
            reward=0.0,
            mask_sample=True,
            failure_kind=JUDGE_UNPARSEABLE,
            failure_reason=f"no 1-5 verdict in {self.config.judge_parse_attempts} judge replies; last: {judge_text[:500]}",
            judge_output=judge_text,
            judge_attempts=self.config.judge_parse_attempts,
        )

    async def _call_judge(self, content: str | list[dict[str, Any]]) -> str:
        params = self.config.judge_chat_create_params.model_copy(deep=True)
        params.messages = [{"role": "user", "content": content}]  # type: ignore[assignment]
        if self.config.judge_structured_output:
            params.response_format = {  # type: ignore[assignment]
                "type": "json_schema",
                "json_schema": {"name": "ncert_bench_verdict", "strict": True, "schema": VERDICT_SCHEMA},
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


BREAKDOWN_KEYS = ("language", "grade", "subject", "question_type")


def _accuracy(rollout: dict[str, Any]) -> dict[str, float]:
    return {"accuracy": rollout["reward"]}


def _mean_judge_score(rollouts: list[dict[str, Any]]) -> float | None:
    scores = [rollout["judge_score"] for rollout in rollouts if rollout.get("judge_score") is not None]
    return sum(scores) / len(scores) if scores else None


class NcertBenchResourcesServer(NcertBenchVerifier, SimpleResourcesServer):
    ray_enabled = False

    config: NcertBenchResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._load_judge()
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Pooled accuracy (score >= pass_threshold), ``by_<key>/<value>/...`` breakdowns, and mean judge score.

        Masked rollouts (judge failures) are left out. ``mean_judge_score`` is the 1-5 judge score averaged over
        scored rollouts, overall and per language, for comparison with the original ncert-bench results.
        """
        tasks = [kept for task in tasks if (kept := [rollout for rollout in task if not rollout.get("mask_sample")])]
        metrics = compute_pass_majority_metrics(tasks, score_fn=_accuracy)[0]
        for key in BREAKDOWN_KEYS:
            subset = compute_subset_metrics(tasks, subset_key=key, score_fn=_accuracy)
            metrics.update({f"by_{key}/{name}": value for name, value in subset.items()})

        rollouts = [rollout for task in tasks for rollout in task]
        if (mean := _mean_judge_score(rollouts)) is not None:
            metrics["mean_judge_score"] = mean
        for language in sorted({rollout.get("language") for rollout in rollouts if rollout.get("language")}):
            selected = [rollout for rollout in rollouts if rollout.get("language") == language]
            if (mean := _mean_judge_score(selected)) is not None:
                metrics[f"by_language/{language}/mean_judge_score"] = mean
        for score in range(MIN_SCORE, MAX_SCORE + 1):
            metrics[f"judge_score/{score}_total"] = sum(rollout.get("judge_score") == score for rollout in rollouts)
        metrics["empty_response_total"] = sum(bool(rollout.get("empty_response")) for rollout in rollouts)
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key: dict[str, Any] = {}
        for pattern in ("pass@1[avg-of-{k}]", "pass@{k}"):
            key.update(highest_k_metrics(agent_metrics, pattern, score_names=["accuracy"]))
        if "mean_judge_score" in agent_metrics:
            key["mean_judge_score"] = agent_metrics["mean_judge_score"]
        languages = sorted(
            {name.split("/")[1] for name in agent_metrics if name.startswith("by_language/") and name.count("/") >= 2}
        )
        for language in languages:
            key.update(
                highest_k_metrics(
                    agent_metrics, f"by_language/{language}/pass@1[avg-of-{{k}}]", score_names=["accuracy"]
                )
            )
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=NcertBenchVerifyRequest,
    cases_path=SERVER_DIR / "tests" / "verifier_cases.jsonl",
    invoke=invoke_with_fixture_judge,
)


if __name__ == "__main__":
    NcertBenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = NcertBenchResourcesServer.run_webserver()  # noqa: F401
