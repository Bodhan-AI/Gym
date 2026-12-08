# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scorer for Math2Visual: math word problem -> visual language (VL) -> optional Formal visual.

The policy gets the authors' prompt and must end its answer with ``visual_language:<expression>``. Each rollout is
scored two ways:

1. Structure (programmatic, always). The expression is parsed (``vl_parse``) and compared with the gold VL
   (``vl_metrics``): three Logic Match readings and three tree edit distances. The reward is Logic Match (c), tree
   shape and operations equal with addition/multiplication inputs in any order, and every input quantity equal under
   math-verify. Quantity checks run in a forked child with a deadline; a check that times out counts as unequal and
   is reported. An answer that does not parse scores 0, and its edit distance counts as the gold tree size in the
   ``*_all`` averages.
2. Visual (only when a grader model is configured). The parsed VL is drawn with the authors' Formal renderer (vendored
   with fixes, ``renderer/formal.py``) and rasterised on white; a grader model scores the picture 1-5 on the paper's
   four criteria and flags five error types, seeing the problem, the dataset's gold Formal visual and the candidate.
   ``visual_score`` is the mean criterion rescaled to [0, 1]. An answer that does not parse or render scores 0 there
   without a grader call. A grader outage masks the row (``judge_failed``, via the base class); a grader reply that
   never parses masks it as ``judge_unparseable``. Neither is a zero for the model. The reward stays Logic Match.
"""

import asyncio
import hashlib
import json
import logging
import re
from contextlib import nullcontext
from pathlib import Path
from statistics import mean
from typing import Any, ClassVar

import yaml
from math_verify import parse as math_verify_parse
from math_verify import verify as math_verify_verify
from math_verify.errors import TimeoutException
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
from nemo_gym.verification import VerifierFixture, call_judge, record_parsed_judge_verdict, record_rejected_judge_reply
from resources_servers.math2visual.isolation import run_in_child
from resources_servers.math2visual.render import RenderLimits, png_data_url, render_visual
from resources_servers.math2visual.setup_icons import ensure_icons
from resources_servers.math2visual.task_data import TaskData
from resources_servers.math2visual.verifier_fixture import create_fixture_server, invoke_with_fixture_judge
from resources_servers.math2visual.vl_metrics import (
    ED_VARIANTS,
    edit_distances,
    logic_match,
    quantity_pairs,
    tree_size,
)
from resources_servers.math2visual.vl_parse import (
    Operation,
    VLParseError,
    extract_expression,
    parse_vl,
    strip_reasoning,
)


SERVER_DIR = Path(__file__).resolve().parent
CRITERIA = ("accuracy", "completeness", "clarity", "cognitive_load")
ERROR_FLAGS = (
    "quantity_error",
    "relation_error",
    "structural_misalignment",
    "missing_visual_item",
    "missing_contextual_cue",
)
BREAKDOWN_KEYS = ("grade", "top_operation", "num_operations", "solution_type")
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
TRUE_WORDS = {"true": True, "yes": True, "false": False, "no": False}


def compare_quantities(pairs: list[tuple[str, str]], timeout_seconds: int) -> dict[tuple[str, str], str]:
    """``equal``, ``different`` or ``timeout`` for each (gold, predicted) quantity pair, via math-verify.

    Identical non-empty strings are equal without a math-verify call; an empty quantity equals nothing.
    Runs in a forked child (math-verify's own timeouts use SIGALRM, which needs the main thread).
    """
    logging.getLogger("math_verify").setLevel(logging.CRITICAL)
    outcome = {}
    for gold, predicted in pairs:
        g, p = gold.strip(), predicted.strip()
        if not g or not p:
            outcome[(gold, predicted)] = "different"
            continue
        if g == p:
            outcome[(gold, predicted)] = "equal"
            continue
        try:
            equal = math_verify_verify(
                math_verify_parse(g, parsing_timeout=timeout_seconds, raise_on_error=True),
                math_verify_parse(p, parsing_timeout=timeout_seconds, raise_on_error=True),
                timeout_seconds=timeout_seconds,
                raise_on_error=True,
            )
        except TimeoutException:
            outcome[(gold, predicted)] = "timeout"
            continue
        except Exception:  # math-verify raises assorted SymPy/parse errors on text that is not a number
            equal = False
        outcome[(gold, predicted)] = "equal" if equal else "different"
    return outcome


def parse_grader_verdict(text: str) -> dict[str, Any] | None:
    """The four 1-5 scores, five flags and reasoning from a grader reply, or None when it holds no valid verdict.

    Accepts a bare JSON object, one in a code fence, or the last JSON object with all the keys embedded in prose.
    Scores may be integers or integer strings; flags may be booleans or "true"/"false"/"yes"/"no".
    """
    text = CODE_FENCE.sub("", strip_reasoning(text).strip()).strip()
    decoder = json.JSONDecoder()
    found = None
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            candidate, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and all(key in candidate for key in (*CRITERIA, *ERROR_FLAGS)):
            found = candidate
    if found is None:
        return None
    verdict: dict[str, Any] = {}
    for key in CRITERIA:
        score = found[key]
        if isinstance(score, str) and score.strip().isdigit():
            score = int(score.strip())
        if isinstance(score, float) and score.is_integer():
            score = int(score)
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            return None
        verdict[key] = score
    for key in ERROR_FLAGS:
        flag = found[key]
        if isinstance(flag, str):
            flag = TRUE_WORDS.get(flag.strip().lower())
        if not isinstance(flag, bool):
            return None
        verdict[key] = flag
    reasoning = found.get("reasoning")
    verdict["reasoning"] = reasoning if isinstance(reasoning, str) else ""
    return verdict


def verdict_schema() -> dict[str, Any]:
    properties: dict[str, Any] = {"reasoning": {"type": "string"}}
    properties.update({key: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for key in CRITERIA})
    properties.update({key: {"type": "boolean"} for key in ERROR_FLAGS})
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


class Math2VisualResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    max_vl_nodes: int = Field(default=256, ge=8, description="An answer with more VL nodes is unparseable")
    max_concurrent_subprocesses: int = Field(default=16, ge=1, description="Forked quantity-check/render children")
    quantity_check_timeout_seconds: float = Field(default=60.0, gt=0, description="Deadline for one row's checks")
    math_verify_timeout_seconds: int = Field(default=5, ge=1, description="math-verify parse/verify timeout per pair")

    judge_model_server: ModelServerRef | None = Field(
        default=None, description="Grader model for the visual track; without it only the structure is scored"
    )
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming | None = None
    judge_prompt_fpath: str = Field(default="prompts/grader.yaml", description="Relative to the server directory")
    judge_structured_output: bool = Field(
        default=True, description="Constrain the grader reply with a JSON-schema response_format (guided decoding)"
    )
    judge_parse_attempts: int = Field(
        default=2, ge=1, le=5, description="Grader calls per rollout before an unparseable reply masks the row"
    )
    judge_endpoint_max_concurrency: int | None = Field(default=64, ge=1)

    icons_dir: str | None = Field(
        default=None, description="Directory with the pinned svg_dataset/ icons; default: a cache in the server dir"
    )
    icons_auto_download: bool = Field(default=True, description="Download the pinned icon set when it is missing")
    render_timeout_seconds: float = Field(default=120.0, gt=0, description="Deadline for rendering one visual")
    max_svg_bytes: int = Field(default=256_000_000, ge=1, description="Larger rendered SVGs are a render failure")
    max_render_side_pixels: int = Field(default=8192, ge=1)
    max_render_pixels: int = Field(default=33_554_432, ge=1)
    grader_image_max_side: int = Field(default=4096, ge=64, description="Rendered PNGs are downscaled to this side")


class Math2VisualVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: TaskData


class Math2VisualVerifyResponse(BaseVerifyResponse, Math2VisualVerifyRequest):
    predicted_visual_language: str | None = None
    parsed: bool = False
    parse_failure: str | None = None
    lm_multiset: float = 0.0
    lm_ordered: float = 0.0
    lm_commutative: float = 0.0
    ed: float | None = None
    ed_all: float
    ed_type_quantity: float | None = None
    ed_type_quantity_all: float
    ed_with_result: float | None = None
    ed_with_result_all: float
    quantity_check: str = "not_run"
    quantity_check_timeouts: int = 0
    # Visual track; None when no grader is configured.
    rendered: bool | None = None
    render_failure: str | None = None
    render_detail: str | None = None
    rendered_png_sha256: str | None = None
    visual_score: float | None = None
    visual_score_rendered: float | None = None
    accuracy: int | None = None
    completeness: int | None = None
    clarity: int | None = None
    cognitive_load: int | None = None
    quantity_error: bool | None = None
    relation_error: bool | None = None
    structural_misalignment: bool | None = None
    missing_visual_item: bool | None = None
    missing_contextual_cue: bool | None = None
    judge_output: str | None = None
    judge_reasoning: str | None = None
    judge_attempts: int = 0
    # Copied out of verifier_metadata so compute_metrics can group rollouts by them.
    task_id: str
    grade: str
    top_operation: str
    num_operations: str
    solution_type: str


class Math2VisualVerifier:
    """The verify() logic, separate from the web server so the verifier fixture can run it in-process."""

    config: Math2VisualResourcesServerConfig

    def _setup(self) -> None:
        self._subprocess_sem = asyncio.Semaphore(self.config.max_concurrent_subprocesses)
        self._icons_dir: str | None = None
        if self.config.judge_model_server is None:
            return
        if self.config.judge_chat_create_params is None:
            raise ValueError("judge_model_server is set but judge_chat_create_params is not")
        path = Path(self.config.judge_prompt_fpath)
        self._grader_prompt: dict[str, str] = yaml.safe_load(
            (path if path.is_absolute() else SERVER_DIR / path).read_text(encoding="utf-8")
        )
        self._judge_sem = (
            asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
            if self.config.judge_endpoint_max_concurrency
            else nullcontext()
        )
        self._icons_dir = str(ensure_icons(self.config.icons_dir, download=self.config.icons_auto_download))
        self._limits = RenderLimits(
            max_svg_bytes=self.config.max_svg_bytes,
            max_side_pixels=self.config.max_render_side_pixels,
            max_pixels=self.config.max_render_pixels,
            output_max_side=self.config.grader_image_max_side,
        )

    def _result(self, body: Math2VisualVerifyRequest, **fields: Any) -> Math2VisualVerifyResponse:
        metadata = body.verifier_metadata
        return Math2VisualVerifyResponse(
            **body.model_dump(),
            task_id=metadata.task_id,
            grade=metadata.grade,
            top_operation=metadata.top_operation,
            num_operations=metadata.num_operations,
            solution_type=metadata.solution_type,
            **fields,
        )

    async def verify(self, body: Math2VisualVerifyRequest) -> Math2VisualVerifyResponse:
        gold = parse_vl(body.verifier_metadata.gold_visual_language)
        answer = body.response.output_text or ""
        predicted: Operation | None = None
        fields: dict[str, Any] = {}
        if not strip_reasoning(answer).strip():
            fields["parse_failure"] = "empty_response"
        else:
            try:
                fields["predicted_visual_language"] = extract_expression(answer)
                predicted = parse_vl(fields["predicted_visual_language"], max_nodes=self.config.max_vl_nodes)
            except VLParseError as error:
                fields["parse_failure"] = error.kind
        outcome: dict[tuple[str, str], str] = {}
        if predicted is not None:
            outcome, fields["quantity_check"] = await self._compare_quantities(gold, predicted)
            fields["quantity_check_timeouts"] = sum(value == "timeout" for value in outcome.values())
        fields.update(observe_programmatic_grading(lambda: structure_scores(gold, predicted, outcome)))

        if self.config.judge_model_server is None:
            return self._result(body, **fields)
        if predicted is None:
            return self._result(body, rendered=False, render_failure="unparseable", visual_score=0.0, **fields)
        render = await self._render(predicted)
        if render["status"] != "ok":
            return self._result(
                body,
                rendered=False,
                render_failure=render["status"],
                render_detail=render["detail"],
                visual_score=0.0,
                **fields,
            )
        fields.update(rendered=True, render_detail=render["detail"])
        fields["rendered_png_sha256"] = hashlib.sha256(render["png"]).hexdigest()
        return await observe_llm_judge_grading(lambda: self._grade_visual(body, png_data_url(render["png"]), fields))

    async def _compare_quantities(
        self, gold: Operation, predicted: Operation
    ) -> tuple[dict[tuple[str, str], str], str]:
        pairs = sorted(quantity_pairs(gold, predicted))
        async with self._subprocess_sem:
            result = await run_in_child(
                compare_quantities,
                (pairs, self.config.math_verify_timeout_seconds),
                timeout_seconds=self.config.quantity_check_timeout_seconds,
            )
        if result.status == "ok":
            return result.value, "ok"
        return {pair: "timeout" for pair in pairs}, result.status

    async def _render(self, predicted: Operation) -> dict[str, Any]:
        async with self._subprocess_sem:
            result = await run_in_child(
                render_visual,
                (predicted, self._icons_dir, self._limits),
                timeout_seconds=self.config.render_timeout_seconds,
            )
        if result.status == "ok":
            return result.value
        return {"status": f"render_{result.status}", "png": None, "detail": result.detail}

    async def _grade_visual(
        self, body: Math2VisualVerifyRequest, candidate_image: str, fields: dict[str, Any]
    ) -> Math2VisualVerifyResponse:
        metadata = body.verifier_metadata
        if not metadata.gold_image:
            raise ValueError(f"{metadata.task_id} has no gold_image; re-run the benchmark's prepare script")
        values = {"question": metadata.question}
        content = [
            {"type": "text", "text": self._grader_prompt["before_images"].format_map(values)},
            {"type": "text", "text": self._grader_prompt["reference_label"]},
            {"type": "image_url", "image_url": {"url": metadata.gold_image}},
            {"type": "text", "text": self._grader_prompt["candidate_label"]},
            {"type": "image_url", "image_url": {"url": candidate_image}},
            {"type": "text", "text": self._grader_prompt["after_images"].format_map(values)},
        ]
        judge_text = ""
        for attempt in range(1, self.config.judge_parse_attempts + 1):
            judge_text = await self._call_judge(content)
            verdict = parse_grader_verdict(judge_text)
            if verdict is not None:
                record_parsed_judge_verdict()
                reasoning = verdict.pop("reasoning")
                score = (mean(verdict[key] for key in CRITERIA) - 1) / 4
                return self._result(
                    body,
                    visual_score=score,
                    visual_score_rendered=score,
                    judge_output=judge_text,
                    judge_reasoning=reasoning,
                    judge_attempts=attempt,
                    **verdict,
                    **fields,
                )
            record_rejected_judge_reply()
        return self._result(
            body,
            mask_sample=True,
            failure_kind=JUDGE_UNPARSEABLE,
            failure_reason=f"no valid verdict in {self.config.judge_parse_attempts} grader replies; "
            f"last: {judge_text[:500]}",
            judge_output=judge_text,
            judge_attempts=self.config.judge_parse_attempts,
            **fields,
        )

    async def _call_judge(self, content: list[dict[str, Any]]) -> str:
        params = self.config.judge_chat_create_params.model_copy(deep=True)
        params.messages = [{"role": "user", "content": content}]  # type: ignore[assignment]
        if self.config.judge_structured_output:
            params.response_format = {  # type: ignore[assignment]
                "type": "json_schema",
                "json_schema": {"name": "math2visual_verdict", "strict": True, "schema": verdict_schema()},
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


def structure_scores(
    gold: Operation, predicted: Operation | None, outcome: dict[tuple[str, str], str]
) -> dict[str, Any]:
    """Reward, Logic Match readings and edit distances of one rollout (``predicted`` None: unparseable)."""
    if predicted is None:
        scores: dict[str, Any] = {"reward": 0.0, "parsed": False}
        for variant in ED_VARIANTS:
            scores[f"{variant}_all"] = float(tree_size(gold, variant))
        return scores
    matches = logic_match(gold, predicted, lambda g, p: outcome.get((g, p)) == "equal")
    distances = edit_distances(gold, predicted)
    scores = {"reward": float(matches["lm_commutative"]), "parsed": True}
    scores.update({name: float(value) for name, value in matches.items()})
    for variant, distance in distances.items():
        scores[variant] = distance
        scores[f"{variant}_all"] = distance
    return scores


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def _score_fn(rollout: dict[str, Any]) -> dict[str, float]:
    scores = {
        "accuracy": rollout["reward"],
        "lm_multiset": rollout.get("lm_multiset", 0.0),
        "lm_ordered": rollout.get("lm_ordered", 0.0),
    }
    for key in ("visual_score", "visual_score_rendered"):
        if rollout.get(key) is not None:
            scores[key] = rollout[key]
    return scores


def rollout_means(rollouts: list[dict[str, Any]]) -> dict[str, float]:
    """Plain means over rollouts: edit distances, parse/render rates, grader criteria and error-flag rates."""
    metrics: dict[str, float | None] = {"parse_rate": 100.0 * mean(bool(r.get("parsed")) for r in rollouts)}
    for variant in ED_VARIANTS:
        metrics[f"{variant}_all"] = _mean(
            [r[f"{variant}_all"] for r in rollouts if r.get(f"{variant}_all") is not None]
        )
        metrics[f"{variant}_parsed"] = _mean([r[variant] for r in rollouts if r.get(variant) is not None])
    graded = [r for r in rollouts if r.get("rendered") is not None]
    if graded:
        rendered = [r for r in graded if r["rendered"] and r.get("visual_score") is not None]
        metrics["render_rate"] = 100.0 * mean(bool(r["rendered"]) for r in graded)
        metrics["visual_score_all"] = 100.0 * mean(r.get("visual_score") or 0.0 for r in graded)
        metrics["visual_score_rendered"] = _mean([100.0 * r["visual_score"] for r in rendered])
        for key in CRITERIA:
            metrics[f"{key}_rendered"] = _mean([r[key] for r in rendered])
        for key in ERROR_FLAGS:
            metrics[f"{key}_rate"] = _mean([100.0 * r[key] for r in rendered])
    return {name: value for name, value in metrics.items() if value is not None}


class Math2VisualResourcesServer(Math2VisualVerifier, SimpleResourcesServer):
    ray_enabled = False

    config: Math2VisualResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._setup()
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Logic Match as ``pass@1[avg-of-k]/accuracy`` (reading (c), the reward), ``lm_multiset`` and ``lm_ordered``;
        edit distances (``ed*_all``: unparseable = gold tree size; ``ed*_parsed``: parsed rows only); parse rate;
        with a grader, ``visual_score`` (all rows, 0 for parse/render failures) and ``visual_score_rendered``, render
        rate, mean criteria (1-5) and error-flag rates. ``by_<key>/<value>/...`` breakdowns by grade, top operation,
        number of operations and ASDiv solution type. Masked rollouts (grader failures) are left out.
        """
        tasks = [kept for task in tasks if (kept := [rollout for rollout in task if not rollout.get("mask_sample")])]
        if not tasks:
            return {}
        metrics: dict[str, Any] = compute_pass_majority_metrics(tasks, score_fn=_score_fn)[0]
        rollouts = [rollout for task in tasks for rollout in task]
        metrics.update(rollout_means(rollouts))
        for key in BREAKDOWN_KEYS:
            subset = compute_subset_metrics(tasks, subset_key=key, score_fn=_score_fn)
            metrics.update({f"by_{key}/{value}": score for value, score in subset.items()})
            for value in sorted({rollout[key] for rollout in rollouts if rollout.get(key)}):
                group = [rollout for rollout in rollouts if rollout.get(key) == value]
                metrics[f"by_{key}/{value}/ed_all"] = mean(rollout["ed_all"] for rollout in group)
                metrics[f"by_{key}/{value}/count"] = len(group)
        for field in ("parse_failure", "render_failure"):
            for kind in sorted({rollout[field] for rollout in rollouts if rollout.get(field)}):
                metrics[f"{field}/{kind}_total"] = sum(rollout.get(field) == kind for rollout in rollouts)
        metrics["quantity_check_timeout_total"] = sum(
            rollout.get("quantity_check_timeouts", 0) for rollout in rollouts
        )
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key: dict[str, Any] = {}
        names = ["accuracy", "lm_multiset", "lm_ordered", "visual_score", "visual_score_rendered"]
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=names))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", score_names=["accuracy"]))
        for name in ("parse_rate", "ed_all", "ed_parsed", "render_rate", "visual_score_all"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=Math2VisualVerifyRequest,
    cases_path=SERVER_DIR / "tests" / "verifier_cases.jsonl",
    invoke=invoke_with_fixture_judge,
)


if __name__ == "__main__":
    Math2VisualResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = Math2VisualResourcesServer.run_webserver()  # noqa: F401
