# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MathVDiagram: draw a MATH-Vision figure from its text description; the drawing is scored against the original.

The policy answers a "Draw ..." description with TikZ, SVG or Python (matplotlib) code. ``verify()``:

1. takes the visible answer (no reasoning text) and extracts its code and format with the authors' rules
   (``extraction.py``); an empty answer is a compile failure;
2. compiles it in a fresh isolated sandbox (``sandbox.py``, ``renderer.py``), trying the other compilers when the
   detected one fails (only those whose format markers the code carries);
3. scores the rendered PNG against the reference figure with CLIP, DISTS, Edge IoU and Edge F1 (``metrics.py``).

``reward`` is the CLIP cosine similarity (rounded to 6 decimals, clamped to [0, 1]), or 0 when nothing rendered. All
metrics are returned per row; ``compute_metrics`` reports the compile rate, the paper's means over compiled rows
only, and means over all rows with failures at the worst value (CLIP 0, DISTS 1, edge 0).

A compile failure is the model's failure: an unmasked zero. A sandbox that reports no result, or a scorer error, is
an infrastructure failure: the row is masked (``mask_sample``) with ``failure_kind`` ``mathvdiagram:sandbox_failed``
or ``mathvdiagram:scoring_failed``, after ``inconclusive_verification_retries`` fresh-sandbox retries.
"""

import asyncio
import base64
import hashlib
import json
import logging
import math
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from nemo_gym.metrics import compute_pass_majority_metrics
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.mathvdiagram.extraction import extract_code
from resources_servers.mathvdiagram.metrics import METRIC_NAMES, WORST_VALUES
from resources_servers.mathvdiagram.sandbox import RenderLimits, RenderOutcome, check_rootfs, preflight, render


LOGGER = logging.getLogger(__name__)
SERVER_DIR = Path(__file__).resolve().parent
SANDBOX_FAILED = "mathvdiagram:sandbox_failed"
SCORING_FAILED = "mathvdiagram:scoring_failed"
CODE_SUFFIX = {"tikz": "tex", "svg": "svg", "python": "py", "unknown": "txt"}
# The four metrics the paper reports; edge precision and recall are reported too but are not headline metrics.
PAPER_METRICS = ("clip_sim", "dists", "edge_iou", "edge_f1")


class MathvdiagramResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    renderer_rootfs: str = Field(description="Directory holding the unpacked renderer image (sandbox_image/README.md)")
    run_preflight: bool = Field(default=True, description="Render one answer per compiler in the sandbox at startup")
    render_concurrency: int = Field(default=4, ge=1, description="Sandboxes running at once")
    metrics_concurrency: int = Field(default=2, ge=1, description="Renders scored at once (each in a thread)")
    torch_threads: int = Field(default=4, ge=1)
    clip_model: str = "openai/clip-vit-base-patch32"
    clip_revision: str = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    tikz_timeout_s: float = Field(default=60.0, gt=0, description="pdflatex limit (paper: 60 s)")
    pdftoppm_timeout_s: float = Field(default=15.0, gt=0, description="PDF to PNG limit (authors' code: 15 s)")
    svg_timeout_s: float = Field(default=60.0, gt=0)
    python_timeout_s: float = Field(default=30.0, gt=0, description="Python limit (paper: 30 s)")
    memory_limit_gib: float = Field(default=8.0, gt=0, description="Address-space limit of each compiler process")
    workspace_size_mib: int = Field(default=2048, ge=64, description="Size of the sandbox's /workspace and /tmp")
    inconclusive_verification_retries: int = Field(default=1, ge=0, description="Fresh-sandbox retries")
    artifact_dir: str | None = Field(
        default=None, description="If set, each rollout's code, render and compile log are saved under it"
    )

    def render_limits(self) -> RenderLimits:
        return RenderLimits(
            tikz_timeout_s=self.tikz_timeout_s,
            pdftoppm_timeout_s=self.pdftoppm_timeout_s,
            svg_timeout_s=self.svg_timeout_s,
            python_timeout_s=self.python_timeout_s,
            memory_limit_gib=self.memory_limit_gib,
            workspace_size_mib=self.workspace_size_mib,
        )


class TaskData(BaseModel):
    """The verifier's view of one task: the reference figure and the tags used for breakdowns."""

    model_config = ConfigDict(extra="forbid")

    image_id: str
    category: str
    level: int = Field(ge=1, le=5)
    common_subset: bool
    reference_png_b64: str
    reference_sha256: str
    reference_width: int = Field(gt=0)
    reference_height: int = Field(gt=0)

    def reference_png(self) -> bytes:
        data = base64.b64decode(self.reference_png_b64, validate=True)
        if hashlib.sha256(data).hexdigest() != self.reference_sha256:
            raise ValueError(f"reference image of {self.image_id} does not match its sha256")
        return data


class MathvdiagramVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: TaskData


class MathvdiagramVerifyResponse(BaseVerifyResponse, MathvdiagramVerifyRequest):
    # Copied out of verifier_metadata so compute_metrics can group rollouts.
    image_id: str
    category: str
    level: str
    common_subset: bool
    detected_format: str = "unknown"
    empty_answer: bool = False
    compiled: bool = False
    compiler: str | None = None
    render_outcome: str = "not_rendered"
    render_attempts: list[dict[str, Any]] = Field(default_factory=list)
    render_seconds: float | None = None
    sandbox_runs: int = 0
    generated_width: int | None = None
    generated_height: int | None = None
    clip_sim: float | None = None
    dists: float | None = None
    edge_iou: float | None = None
    edge_f1: float | None = None
    edge_precision: float | None = None
    edge_recall: float | None = None
    artifact_path: str | None = None


def clip_reward(clip_sim: float) -> float:
    return min(1.0, max(0.0, round(clip_sim, 6)))


def attempt_summary(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The compile attempts without their logs (the logs go to the artifact folder)."""
    return [{key: attempt.get(key) for key in ("compiler", "outcome", "seconds")} for attempt in attempts]


def image_size(png: bytes) -> tuple[int, int] | None:
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(BytesIO(png)) as image:
            image.load()
            return image.size
    except Exception:
        return None


class MathvdiagramVerifier:
    """The verify() logic, kept apart from the web server so the verifier fixture can run it in-process."""

    config: MathvdiagramResourcesServerConfig
    _scorer: Any
    _render_slots: asyncio.Semaphore
    _metric_slots: asyncio.Semaphore

    def _setup(self, scorer: Any) -> None:
        self._scorer = scorer
        self._render_slots = asyncio.Semaphore(self.config.render_concurrency)
        self._metric_slots = asyncio.Semaphore(self.config.metrics_concurrency)

    async def _render(self, code: str, detected_format: str) -> RenderOutcome:
        async with self._render_slots:
            return await render(
                code, detected_format, rootfs=Path(self.config.renderer_rootfs), limits=self.config.render_limits()
            )

    def _response(self, body: MathvdiagramVerifyRequest, **fields: Any) -> MathvdiagramVerifyResponse:
        task = body.verifier_metadata
        derived = set(MathvdiagramVerifyResponse.model_fields) - set(MathvdiagramVerifyRequest.model_fields)
        return MathvdiagramVerifyResponse(
            **body.model_dump(exclude=derived),
            image_id=task.image_id,
            category=task.category,
            level=str(task.level),
            common_subset=task.common_subset,
            **fields,
        )

    async def verify(self, body: MathvdiagramVerifyRequest) -> MathvdiagramVerifyResponse:
        reference = body.verifier_metadata.reference_png()
        code, detected_format = extract_code(body.response.output_text or "")
        if not code:
            result = observe_programmatic_grading(
                lambda: self._response(body, reward=0.0, empty_answer=True, render_outcome="empty_answer")
            )
            return await self._save_artifacts(result, code, None, [])

        outcome = await self._render(code, detected_format)
        runs = 1
        while outcome.status == "sandbox_failed" and runs <= self.config.inconclusive_verification_retries:
            LOGGER.warning(
                "mathvdiagram sandbox failed for %s, retrying: %s", body.verifier_metadata.image_id, outcome.error
            )
            outcome = await self._render(code, detected_format)
            runs += 1
        common = {
            "detected_format": detected_format,
            "render_attempts": attempt_summary(outcome.attempts),
            "render_seconds": round(outcome.seconds, 3),
            "sandbox_runs": runs,
        }
        if outcome.status == "sandbox_failed":
            result = self._response(
                body,
                reward=0.0,
                mask_sample=True,
                failure_kind=SANDBOX_FAILED,
                failure_reason=f"{runs} sandbox run(s) gave no result; last: {outcome.error}",
                render_outcome="sandbox_failed",
                **common,
            )
            return await self._save_artifacts(result, code, None, outcome.attempts)

        size = image_size(outcome.png) if outcome.status == "ok" else None
        if size is None:
            # Every compiler failed, or the output could not be decoded on the host: a measured zero.
            render_outcome = "compile_failed" if outcome.status == "compile_failed" else "invalid_output"
            result = observe_programmatic_grading(
                lambda: self._response(body, reward=0.0, render_outcome=render_outcome, **common)
            )
            return await self._save_artifacts(result, code, None, outcome.attempts)

        def grade() -> MathvdiagramVerifyResponse:
            scores = self._scorer.score(outcome.png, reference)
            return self._response(
                body,
                reward=clip_reward(scores["clip_sim"]),
                compiled=True,
                compiler=outcome.compiler,
                render_outcome="ok",
                generated_width=size[0],
                generated_height=size[1],
                **common,
                **scores,
            )

        try:
            async with self._metric_slots:
                result = await asyncio.to_thread(observe_programmatic_grading, grade)
        except Exception as exc:
            LOGGER.exception("mathvdiagram scoring failed for %s", body.verifier_metadata.image_id)
            result = self._response(
                body,
                reward=0.0,
                mask_sample=True,
                failure_kind=SCORING_FAILED,
                failure_reason=f"{type(exc).__name__}: {exc}",
                render_outcome="scoring_failed",
                compiler=outcome.compiler,
                **common,
            )
        return await self._save_artifacts(result, code, outcome.png, outcome.attempts)

    async def _save_artifacts(
        self, result: MathvdiagramVerifyResponse, code: str, png: bytes | None, attempts: list[dict[str, Any]]
    ) -> MathvdiagramVerifyResponse:
        if not self.config.artifact_dir:
            return result
        directory = Path(self.config.artifact_dir) / result.image_id / uuid.uuid4().hex[:16]

        def write() -> None:
            directory.mkdir(parents=True, exist_ok=False)
            (directory / f"code.{CODE_SUFFIX.get(result.detected_format, 'txt')}").write_text(code, encoding="utf-8")
            if png is not None:
                (directory / "output.png").write_bytes(png)
            summary = result.model_dump(
                include={"image_id", "detected_format", "render_outcome", "compiler", "reward", *METRIC_NAMES}
            )
            (directory / "render.json").write_text(json.dumps({**summary, "attempts": attempts}, indent=2))

        try:
            await asyncio.to_thread(write)
            result.artifact_path = str(directory)
        except OSError:
            LOGGER.exception("could not save mathvdiagram artifacts to %s", directory)
        return result


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _ci95(values: list[float]) -> float | None:
    """Half-width of the normal 95% confidence interval of the mean."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return 1.96 * math.sqrt(variance / len(values))


def summarize(rollouts: list[dict[str, Any]], *, detailed: bool = True) -> dict[str, float | int]:
    """Compile rate (%), paper-style means over compiled rows, and means over all rows with failures at worst value."""
    if not rollouts:
        return {}
    compiled = [rollout for rollout in rollouts if rollout.get("compiled")]
    metrics: dict[str, float | int] = {
        "rollouts": len(rollouts),
        "compiled_total": len(compiled),
        "compile_rate": 100.0 * len(compiled) / len(rollouts),
    }
    for name in METRIC_NAMES if detailed else PAPER_METRICS:
        values = [float(rollout[name]) for rollout in compiled if rollout.get(name) is not None]
        everything = [float(rollout[name]) if rollout.get("compiled") else WORST_VALUES[name] for rollout in rollouts]
        for key, value in ((name, _mean(values)), (f"{name}_all", _mean(everything))):
            if value is not None:
                metrics[key] = value
        if detailed and name in PAPER_METRICS:
            for key, value in ((f"{name}_ci95", _ci95(values)), (f"{name}_all_ci95", _ci95(everything))):
                if value is not None:
                    metrics[key] = value
    return metrics


class MathvdiagramResourcesServer(MathvdiagramVerifier, SimpleResourcesServer):
    config: MathvdiagramResourcesServerConfig
    _scorer: Any = PrivateAttr(default=None)
    _render_slots: asyncio.Semaphore = PrivateAttr()
    _metric_slots: asyncio.Semaphore = PrivateAttr()

    def model_post_init(self, context: Any) -> None:
        from resources_servers.mathvdiagram.metrics import ImageScorer

        rootfs = Path(self.config.renderer_rootfs)
        check_rootfs(rootfs)
        if self.config.run_preflight:
            LOGGER.info(preflight(rootfs, self.config.render_limits()).strip())
        self._setup(
            ImageScorer(
                clip_model=self.config.clip_model,
                clip_revision=self.config.clip_revision,
                torch_threads=self.config.torch_threads,
            )
        )
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Overall and per-slice metrics; masked rollouts (sandbox or scorer failures) are left out.

        Overall: ``compile_rate`` (%), ``<metric>`` = mean over compiled rollouts (the paper's numbers), ``<metric>_all``
        = mean over all rollouts with failures at the worst value, 95% CI half-widths, outcome counts, and the
        pass@k statistics of the reward. Slices: ``common_subset/`` (the paper's 1,068 common IDs),
        ``by_category/<c>/``, ``by_level/<1-5>/``, ``by_format/<detected format>/``.
        """
        tasks = [kept for task in tasks if (kept := [rollout for rollout in task if not rollout.get("mask_sample")])]
        rollouts = [rollout for task in tasks for rollout in task]
        if not rollouts:
            return {}
        metrics: dict[str, Any] = dict(summarize(rollouts))
        metrics.update(
            compute_pass_majority_metrics(
                tasks, score_fn=lambda r: {"reward": r["reward"], "compiled": float(bool(r.get("compiled")))}
            )[0]
        )
        for outcome in sorted({str(rollout.get("render_outcome")) for rollout in rollouts}):
            metrics[f"render_outcome/{outcome}_total"] = sum(str(r.get("render_outcome")) == outcome for r in rollouts)
        for compiler in sorted({rollout["compiler"] for rollout in rollouts if rollout.get("compiler")}):
            metrics[f"compiler/{compiler}_total"] = sum(rollout.get("compiler") == compiler for rollout in rollouts)
        common = [rollout for rollout in rollouts if rollout.get("common_subset")]
        metrics.update({f"common_subset/{key}": value for key, value in summarize(common).items()})
        for key in ("category", "level", "detected_format"):
            prefix = "by_format" if key == "detected_format" else f"by_{key}"
            for value in sorted({str(rollout.get(key)) for rollout in rollouts}):
                group = [rollout for rollout in rollouts if str(rollout.get(key)) == value]
                summary = summarize(group, detailed=False)
                metrics.update({f"{prefix}/{value}/{name}": score for name, score in summary.items()})
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        names = ["compile_rate", *PAPER_METRICS, *(f"{name}_all" for name in PAPER_METRICS)]
        keys = names + [f"common_subset/{name}" for name in names]
        return {key: agent_metrics[key] for key in keys if key in agent_metrics}


def create_fixture_server() -> MathvdiagramVerifier:
    from resources_servers.mathvdiagram.verifier_fixture import create_fixture_server as create

    return create()


async def invoke_fixture(server: Any, request: Any) -> Any:
    from resources_servers.mathvdiagram.verifier_fixture import invoke_fixture as invoke

    return await invoke(server, request)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=MathvdiagramVerifyRequest,
    cases_path=SERVER_DIR / "tests" / "verifier_cases.jsonl",
    invoke=invoke_fixture,
)


if __name__ == "__main__":
    MathvdiagramResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = MathvdiagramResourcesServer.run_webserver()  # noqa: F401
