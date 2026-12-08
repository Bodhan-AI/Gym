# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scorer for FERMAT error detection (ED), error localization (EL) and error correction (EC).

The policy sees one handwritten math solution image and the authors' prompt for the task.

- ED: the policy's 0/1 ``Error`` verdict is compared with ``has_error``; the reward is 1 for a match. The paper's
  headline is the balanced accuracy over all rows, computed in ``compute_metrics``. Grading is programmatic.
- EL and EC: a grader model (not the model under test) applies the paper's rubric for the row (Fig. 29-32 of
  arXiv:2501.07244, ``prompts/judge.yaml``), chosen by whether the solution has an error. It sees the question, the
  gold and perturbed solutions, the perturbation explanation, the policy's prediction and reasoning, and the
  handwritten image, and returns 0 or 1, which is the reward. One deviation from the paper: on a solution that has an
  error, an EL or EC prediction of "NA" (the prompt's "no error" answer) scores 0 without a grader call, whatever
  the reasoning says. The paper's rubrics let the grader award 1 there when the reasoning covers the error, and in
  practice graders used that clause to overrule the dataset's error label.

Policy output is parsed leniently: ``<think>`` blocks are dropped, labels match with or without bold, and for ED a
``\\boxed{0|1}`` or a bare 0/1 last line also counts. An ED answer with no 0/1 scores 0. An EL/EC answer without its
field is graded as a whole. An answer that is empty once thinking is removed scores 0 with no grader call.

A grader outage propagates to the base class's ``judge_failsafe`` (masked ``judge_failed`` row); a grader reply that
never parses is returned as a masked ``judge_unparseable`` row. Neither is a zero for the model.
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
from resources_servers.fermat.task_data import TASKS, TaskData
from resources_servers.fermat.verifier_fixture import create_fixture_server, invoke_with_fixture_judge


SERVER_DIR = Path(__file__).resolve().parent
THINK_BLOCK = re.compile(r"<(think|thinking)\b[^>]*>.*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL)
THINK_END = re.compile(r"</(?:think|thinking)\s*>", re.IGNORECASE)
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
# "**Error:** 1", "Error: 0", "**Error**: <1>", "error = 1"; the digit must stand alone (not 10 or 0.5).
ED_LABELLED = re.compile(r"\berror\b[*_\s]*[:=][*_\s\[(<`$]*([01])(?![\d.])", re.IGNORECASE)
ED_BOXED = re.compile(r"\\boxed\{\s*([01])\s*\}")
ED_BARE_LINE = re.compile(r"^[\W_]*([01])[\W_]*$")
# The field each task's prompt asks for, with or without bold, "Corrected Answer" with or without "LaTeX".
FIELD_LABELS = {
    "el": re.compile(r"[*_#\s]*\berror\s+locali[sz]ation[*_\s]*:[*_]*", re.IGNORECASE),
    "ec": re.compile(r"[*_#\s]*\bcorrected\s+answer(?:\s*\(?\s*latex\s*\)?)?[*_\s]*:[*_]*", re.IGNORECASE),
}
REASONING_LABEL = re.compile(r"^[*_#\s]*reasoning[*_\s]*:[*_]*\s*", re.IGNORECASE)
NO_SEPARATE_REASONING = "(The response has no separate reasoning; the full response is given above.)"
# The prompts' "no error" answer: NA or N/A, optionally in bold, code, math or \text{} markup, with a final period.
NO_ERROR_PREDICTION = re.compile(r"[\s*_`$]*(?:\\text\{\s*)?N/?A\s*\}?[\s*_`$.]*", re.IGNORECASE)
VERDICT_KEYS = {"el": "is_error_location_correct", "ec": "is_error_correction_accurate"}


def strip_reasoning(text: str) -> str:
    """Drop <think>/<thinking> blocks, and anything before a closing tag whose opening tag is missing."""
    return THINK_END.split(THINK_BLOCK.sub("", text))[-1]


def parse_error_flag(answer: str) -> int | None:
    """The ED verdict (1 = error, 0 = no error), or None when the answer holds none.

    The last labelled ``Error: 0|1`` wins; failing that the last ``\\boxed{0|1}``; failing that a last non-empty line
    that is only 0 or 1 (with punctuation or markup).
    """
    for pattern in (ED_LABELLED, ED_BOXED):
        matches = pattern.findall(answer)
        if matches:
            return int(matches[-1])
    lines = [line for line in answer.splitlines() if line.strip()]
    if lines and (bare := ED_BARE_LINE.match(lines[-1].strip())):
        return int(bare.group(1))
    return None


def split_prediction(answer: str, task: str) -> tuple[str, str, bool]:
    """``(prediction, reasoning, format_followed)`` for an EL or EC answer.

    The prediction is the text after the last field label (``Error Localization:`` or ``Corrected Answer LaTeX:``)
    and the reasoning is the text before it, without its ``Reasoning:`` label. Without the label, the whole answer is
    the prediction.
    """
    matches = list(FIELD_LABELS[task].finditer(answer))
    if not matches:
        return answer, NO_SEPARATE_REASONING, False
    last = matches[-1]
    prediction = answer[last.end() :].strip()
    reasoning = REASONING_LABEL.sub("", answer[: last.start()].strip()).strip()
    return prediction, reasoning, True


def predicts_no_error(prediction: str) -> bool:
    """Whether an EL or EC prediction is the prompt's "NA" (no error found) answer."""
    return NO_ERROR_PREDICTION.fullmatch(prediction) is not None


def parse_verdict(text: str, key: str) -> tuple[int, str] | None:
    """``(score, reasoning)`` from a grader reply, or None when it holds no valid verdict.

    Accepts a bare JSON object, one wrapped in a code fence, or the last JSON object with ``key`` embedded in prose.
    The score must be 0 or 1 (an integer or the strings "0"/"1"; not a boolean).
    """
    text = CODE_FENCE.sub("", strip_reasoning(text).strip()).strip()
    decoder = json.JSONDecoder()
    found = None
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            candidate, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and key in candidate:
            found = candidate
    if found is None:
        return None
    score = found[key]
    if isinstance(score, str) and score.strip() in ("0", "1"):
        score = int(score.strip())
    if isinstance(score, bool) or score not in (0, 1):
        return None
    reasoning = found.get("reasoning")
    return int(score), reasoning if isinstance(reasoning, str) else ""


def verdict_schema(key: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"reasoning": {"type": "string"}, key: {"type": "integer", "enum": [0, 1]}},
        "required": ["reasoning", key],
        "additionalProperties": False,
    }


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


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


class FermatResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef | None = Field(
        default=None, description="Grader model for EL and EC rows; ED rows need none"
    )
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming | None = None
    judge_prompt_fpath: str = Field(
        default="prompts/judge.yaml",
        description="YAML with the el_no_error, el_error, ec_no_error and ec_error rubrics; relative to the server",
    )
    judge_sends_image: bool = Field(default=True, description="Attach the handwritten image to the grader prompt")
    judge_structured_output: bool = Field(
        default=True, description="Constrain the grader reply with a JSON-schema response_format (guided decoding)"
    )
    judge_parse_attempts: int = Field(
        default=2, ge=1, le=5, description="Grader calls per rollout before an unparseable reply masks the row"
    )
    judge_endpoint_max_concurrency: int | None = Field(default=64, ge=1)


class FermatVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: TaskData


class FermatVerifyResponse(BaseVerifyResponse, FermatVerifyRequest):
    predicted_error: int | None = None
    prediction: str | None = None
    reasoning: str | None = None
    format_followed: bool = False
    predicted_no_error: bool = False
    empty_response: bool = False
    judge_output: str | None = None
    judge_reasoning: str | None = None
    judge_attempts: int = 0
    # Copied out of verifier_metadata so compute_metrics can group rollouts by them. Boolean tags are "yes"/"no":
    # subset grouping skips falsy values.
    task_id: str
    task: str
    has_error: str
    error_axis: str
    perturbation: str
    domain: str
    grade: str
    mcq: str
    legible: str
    good_image_quality: str
    rotation: str


class FermatVerifier:
    """The verify() logic, separate from the web server so the verifier fixture can run it in-process."""

    config: FermatResourcesServerConfig

    def _load_judge(self) -> None:
        path = Path(self.config.judge_prompt_fpath)
        prompt = yaml.safe_load((path if path.is_absolute() else SERVER_DIR / path).read_text(encoding="utf-8"))
        self._judge_templates: dict[str, str] = {
            f"{task}_{case}": prompt[f"{task}_{case}"] for task in VERDICT_KEYS for case in ("error", "no_error")
        }
        self._judge_sem = (
            asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
            if self.config.judge_endpoint_max_concurrency
            else nullcontext()
        )

    def _result(self, body: FermatVerifyRequest, **fields: Any) -> FermatVerifyResponse:
        metadata = body.verifier_metadata
        return FermatVerifyResponse(
            **body.model_dump(),
            task_id=metadata.task_id,
            task=metadata.task,
            has_error=_yes_no(metadata.has_error),
            error_axis=metadata.error_axis,
            perturbation=f"{metadata.perturbation_id}_{metadata.perturbation}",
            domain=metadata.domain,
            grade=metadata.grade,
            mcq=_yes_no(metadata.mcq),
            legible=_yes_no(metadata.legible),
            good_image_quality=_yes_no(metadata.good_image_quality),
            rotation=metadata.rotation,
            **fields,
        )

    async def verify(self, body: FermatVerifyRequest) -> FermatVerifyResponse:
        answer = strip_reasoning(body.response.output_text or "").strip()
        task = body.verifier_metadata.task
        if not answer:
            return observe_programmatic_grading(lambda: self._result(body, reward=0.0, empty_response=True))
        if task == "ed":
            return observe_programmatic_grading(lambda: self._detect(body, answer))
        if self.config.judge_model_server is None or self.config.judge_chat_create_params is None:
            raise ValueError(
                f"FERMAT {task} rows need a grader: set judge_model_server and judge_chat_create_params "
                "(see benchmarks/fermat_el or fermat_ec)"
            )
        prediction, reasoning, format_followed = split_prediction(answer, task)
        fields = {
            "prediction": prediction,
            "reasoning": reasoning,
            "format_followed": format_followed,
            "predicted_no_error": predicts_no_error(prediction),
        }
        if body.verifier_metadata.has_error and fields["predicted_no_error"]:
            # "NA" on a solution with an error is wrong whatever the reasoning says; the grader is not asked.
            return observe_programmatic_grading(lambda: self._result(body, reward=0.0, **fields))
        return await observe_llm_judge_grading(lambda: self._grade(body, fields))

    def _detect(self, body: FermatVerifyRequest, answer: str) -> FermatVerifyResponse:
        predicted = parse_error_flag(answer)
        correct = predicted is not None and predicted == int(body.verifier_metadata.has_error)
        return self._result(
            body, reward=float(correct), predicted_error=predicted, format_followed=predicted is not None
        )

    async def _grade(self, body: FermatVerifyRequest, fields: dict[str, Any]) -> FermatVerifyResponse:
        metadata = body.verifier_metadata
        case = "error" if metadata.has_error else "no_error"
        prompt = self._judge_templates[f"{metadata.task}_{case}"].format(
            question=metadata.question,
            original_answer=metadata.original_answer,
            erroneous_answer=metadata.erroneous_answer,
            gt_error_location=(
                metadata.perturbation_reasoning if metadata.has_error else "There is no error in the solution."
            ),
            prediction=fields["prediction"] or "(empty)",
            reasoning=fields["reasoning"] or "(empty)",
        )
        images = policy_images(body) if self.config.judge_sends_image else []
        key = VERDICT_KEYS[metadata.task]
        judge_text = ""
        for attempt in range(1, self.config.judge_parse_attempts + 1):
            judge_text = await self._call_judge(prompt, images, key)
            verdict = parse_verdict(judge_text, key)
            if verdict is not None:
                record_parsed_judge_verdict()
                score, judge_reasoning = verdict
                return self._result(
                    body,
                    reward=float(score),
                    judge_output=judge_text,
                    judge_reasoning=judge_reasoning,
                    judge_attempts=attempt,
                    **fields,
                )
            record_rejected_judge_reply()
        return self._result(
            body,
            reward=0.0,
            mask_sample=True,
            failure_kind=JUDGE_UNPARSEABLE,
            failure_reason=f"no valid 0/1 {key} in {self.config.judge_parse_attempts} grader replies; "
            f"last: {judge_text[:500]}",
            judge_output=judge_text,
            judge_attempts=self.config.judge_parse_attempts,
            **fields,
        )

    async def _call_judge(self, prompt: str, images: list[str], key: str) -> str:
        params = self.config.judge_chat_create_params.model_copy(deep=True)
        content: str | list[dict[str, Any]] = prompt
        if images:
            content = [
                {"type": "text", "text": prompt},
                *({"type": "image_url", "image_url": {"url": url}} for url in images),
            ]
        params.messages = [{"role": "user", "content": content}]  # type: ignore[assignment]
        if self.config.judge_structured_output:
            params.response_format = {  # type: ignore[assignment]
                "type": "json_schema",
                "json_schema": {"name": "fermat_verdict", "strict": True, "schema": verdict_schema(key)},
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


BREAKDOWN_KEYS = ("error_axis", "perturbation", "domain", "grade", "legible", "good_image_quality", "rotation", "mcq")
# Breakdowns that hold rows of both classes, so a balanced accuracy is defined (error axes and perturbations are
# all-error or all-superficial).
BALANCED_BREAKDOWN_KEYS = ("domain", "grade", "legible", "good_image_quality", "rotation", "mcq")


def _percent(numerator: float, denominator: float) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def detection_metrics(rollouts: list[dict[str, Any]]) -> dict[str, float]:
    """Balanced accuracy, accuracy, precision, recall, specificity and F1 (percentages) over ED rollouts.

    "Error" is the positive class. A rollout without a parseable verdict counts as a wrong prediction: a false
    negative on an erroneous solution, a false positive on a correct one. Pooled over every rollout, so with k
    repeats per task each counts once. Undefined ratios (an empty class) are left out.
    """
    tp = sum(r.get("has_error") == "yes" and r.get("reward") == 1.0 for r in rollouts)
    fn = sum(r.get("has_error") == "yes" and r.get("reward") != 1.0 for r in rollouts)
    tn = sum(r.get("has_error") == "no" and r.get("reward") == 1.0 for r in rollouts)
    fp = sum(r.get("has_error") == "no" and r.get("reward") != 1.0 for r in rollouts)
    recall, specificity = _percent(tp, tp + fn), _percent(tn, tn + fp)
    precision = _percent(tp, tp + fp)
    values = {
        "accuracy": _percent(tp + tn, tp + tn + fp + fn),
        "recall": recall,
        "specificity": specificity,
        "precision": precision,
        "f1": _percent(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (recall + specificity) / 2 if recall is not None and specificity is not None else None,
    }
    return {name: value for name, value in values.items() if value is not None}


class FermatResourcesServer(FermatVerifier, SimpleResourcesServer):
    ray_enabled = False

    config: FermatResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._load_judge()
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Per-task metrics under ``<task>/`` (ed, el, ec), with ``by_<key>/<value>/...`` breakdowns.

        ``pass@1[avg-of-k]/accuracy`` is the mean reward (EL and EC: the paper's accuracy). ED adds
        ``ed/balanced_accuracy`` (the paper's headline), plus accuracy, precision, recall, specificity and F1, overall
        and per breakdown where both classes occur. Masked rollouts (grader failures) are left out.
        """
        tasks = [kept for task in tasks if (kept := [rollout for rollout in task if not rollout.get("mask_sample")])]
        metrics: dict[str, Any] = {}
        for name in TASKS:
            group = [task for task in tasks if next((r.get("task") for r in task if r.get("task")), None) == name]
            if not group:
                continue
            metrics.update({f"{name}/{key}": value for key, value in self._task_metrics(name, group).items()})
        return metrics

    def _task_metrics(self, name: str, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        metrics = compute_pass_majority_metrics(tasks)[0]
        for key in (*BREAKDOWN_KEYS, "has_error"):
            subset = compute_subset_metrics(tasks, subset_key=key)
            metrics.update({f"by_{key}/{value}": score for value, score in subset.items()})
        rollouts = [rollout for task in tasks for rollout in task]
        if name == "ed":
            metrics.update(detection_metrics(rollouts))
            for key in BALANCED_BREAKDOWN_KEYS:
                for value in sorted({rollout[key] for rollout in rollouts if rollout.get(key)}):
                    scores = detection_metrics([rollout for rollout in rollouts if rollout.get(key) == value])
                    if "balanced_accuracy" in scores:
                        metrics[f"by_{key}/{value}/balanced_accuracy"] = scores["balanced_accuracy"]
            metrics["no_verdict_total"] = sum(rollout.get("predicted_error") is None for rollout in rollouts)
        else:
            metrics["format_not_followed_total"] = sum(not rollout.get("format_followed") for rollout in rollouts)
            metrics["predicted_no_error_total"] = sum(bool(rollout.get("predicted_no_error")) for rollout in rollouts)
        metrics["empty_response_total"] = sum(bool(rollout.get("empty_response")) for rollout in rollouts)
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key: dict[str, Any] = {}
        for name in TASKS:
            if f"{name}/balanced_accuracy" in agent_metrics:
                for metric in ("balanced_accuracy", "f1", "recall", "specificity"):
                    if f"{name}/{metric}" in agent_metrics:
                        key[f"{name}/{metric}"] = agent_metrics[f"{name}/{metric}"]
            for pattern in ("pass@1[avg-of-{k}]", "pass@{k}"):
                key.update(highest_k_metrics(agent_metrics, f"{name}/{pattern}", score_names=["accuracy"]))
            for axis in sorted(
                {m.split("/")[2] for m in agent_metrics if m.startswith(f"{name}/by_error_axis/") and m.count("/") > 3}
            ):
                key.update(
                    highest_k_metrics(
                        agent_metrics, f"{name}/by_error_axis/{axis}/pass@1[avg-of-{{k}}]", score_names=["accuracy"]
                    )
                )
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=FermatVerifyRequest,
    cases_path=SERVER_DIR / "tests" / "verifier_cases.jsonl",
    invoke=invoke_with_fixture_judge,
)


if __name__ == "__main__":
    FermatResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = FermatResourcesServer.run_webserver()  # noqa: F401
