# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.mathvdiagram import app
from resources_servers.mathvdiagram.app import (
    SANDBOX_FAILED,
    SCORING_FAILED,
    VERIFIER_FIXTURE,
    MathvdiagramResourcesServer,
    MathvdiagramResourcesServerConfig,
    MathvdiagramVerifier,
    MathvdiagramVerifyRequest,
    clip_reward,
    summarize,
)
from resources_servers.mathvdiagram.sandbox import RenderOutcome

from .conftest import TESTS_DIR, png, triangle


SERVER_DIR = TESTS_DIR.parent
CASES = [json.loads(line) for line in (TESTS_DIR / "verifier_cases.jsonl").read_text().splitlines()]
REQUEST = CASES[0]["request"]
REFERENCE = MathvdiagramVerifyRequest.model_validate(REQUEST).verifier_metadata.reference_png()
SCORES = {"clip_sim": 0.8, "dists": 0.3, "edge_iou": 0.1, "edge_f1": 0.2, "edge_precision": 0.25, "edge_recall": 0.15}


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="stochastic"
        )
    )


class FakeScorer:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[bytes, bytes]] = []

    def score(self, generated: bytes, reference: bytes) -> dict[str, float]:
        self.calls.append((generated, reference))
        if self.error:
            raise self.error
        return dict(SCORES)


def make_verifier(
    outcomes: list[RenderOutcome], *, scorer: Any = None, artifact_dir: Path | None = None, retries: int = 1
) -> tuple[MathvdiagramVerifier, list[tuple[str, str]]]:
    verifier = MathvdiagramVerifier()
    verifier.config = MathvdiagramResourcesServerConfig(
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        name="mathvdiagram_test",
        renderer_rootfs="/unused",
        artifact_dir=str(artifact_dir) if artifact_dir else None,
        inconclusive_verification_retries=retries,
    )
    verifier._setup(scorer or FakeScorer())
    calls: list[tuple[str, str]] = []

    async def fake_render(code: str, detected_format: str) -> RenderOutcome:
        calls.append((code, detected_format))
        return outcomes.pop(0)

    verifier._render = fake_render
    return verifier, calls


def request(answer: str) -> MathvdiagramVerifyRequest:
    payload = json.loads(json.dumps(REQUEST))
    payload["response"]["output"][0]["content"][0]["text"] = answer
    return MathvdiagramVerifyRequest.model_validate(payload)


def verify(verifier: MathvdiagramVerifier, answer: str) -> app.MathvdiagramVerifyResponse:
    return asyncio.run(verifier.verify(request(answer)))


GENERATED = png(triangle((300, 200)))
OK = RenderOutcome(
    status="ok",
    compiler="tikz",
    png=GENERATED,
    attempts=[{"compiler": "tikz", "outcome": "ok", "seconds": 1.0, "log": "L"}],
    seconds=1.25,
)


def test_rendered_answer_is_scored() -> None:
    scorer = FakeScorer()
    verifier, calls = make_verifier([OK], scorer=scorer)
    result = verify(verifier, "```latex\n\\draw (0,0);\n```")
    assert calls == [("\\draw (0,0);", "tikz")]
    assert scorer.calls == [(GENERATED, REFERENCE)]
    assert result.reward == 0.8 and result.compiled and result.compiler == "tikz"
    assert {name: getattr(result, name) for name in SCORES} == SCORES
    assert (result.generated_width, result.generated_height) == (300, 200)
    assert result.render_attempts == [{"compiler": "tikz", "outcome": "ok", "seconds": 1.0}]  # No log in the rollout.
    assert (result.image_id, result.category, result.level, result.common_subset) == (
        "fixture-1",
        "metric geometry - length",
        "2",
        True,
    )
    assert not result.mask_sample and result.render_outcome == "ok" and result.sandbox_runs == 1


def test_empty_answer_is_a_zero_without_rendering() -> None:
    verifier, calls = make_verifier([])
    result = verify(verifier, "<think>```python\nplot()\n```</think>")
    assert calls == [] and result.reward == 0.0 and result.empty_answer and not result.compiled
    assert result.render_outcome == "empty_answer" and not result.mask_sample


def test_compile_failure_is_an_unmasked_zero() -> None:
    failed = RenderOutcome(
        status="compile_failed",
        attempts=[{"compiler": "python", "outcome": "python_failed", "seconds": 0.5, "log": "x"}],
    )
    verifier, _ = make_verifier([failed])
    result = verify(verifier, "```python\nraise\n```")
    assert result.reward == 0.0 and not result.compiled and not result.mask_sample
    assert result.render_outcome == "compile_failed" and result.clip_sim is None


def test_undecodable_output_is_an_unmasked_zero() -> None:
    verifier, _ = make_verifier([RenderOutcome(status="ok", compiler="svg", png=b"\x89PNG broken")])
    result = verify(verifier, "<svg/>")
    assert result.reward == 0.0 and result.render_outcome == "invalid_output" and not result.mask_sample


def test_sandbox_failure_is_retried_then_masked() -> None:
    broken = RenderOutcome(status="sandbox_failed", error="unshare: permission denied")
    verifier, calls = make_verifier([broken, broken], retries=1)
    result = verify(verifier, "<svg/>")
    assert len(calls) == 2 and result.sandbox_runs == 2
    assert (
        result.mask_sample and result.failure_kind == SANDBOX_FAILED and "permission denied" in result.failure_reason
    )
    assert result.reward == 0.0 and result.render_outcome == "sandbox_failed"


def test_sandbox_failure_recovers_on_retry() -> None:
    verifier, calls = make_verifier([RenderOutcome(status="sandbox_failed", error="x"), OK])
    result = verify(verifier, "<svg/>")
    assert len(calls) == 2 and result.reward == 0.8 and not result.mask_sample and result.sandbox_runs == 2


def test_scorer_failure_is_masked() -> None:
    verifier, _ = make_verifier([OK], scorer=FakeScorer(RuntimeError("torch broke")))
    result = verify(verifier, "<svg/>")
    assert result.mask_sample and result.failure_kind == SCORING_FAILED and "torch broke" in result.failure_reason
    assert result.render_outcome == "scoring_failed"


def test_artifacts_are_saved(tmp_path: Path) -> None:
    verifier, _ = make_verifier(
        [OK, RenderOutcome(status="compile_failed", attempts=[{"compiler": "python", "log": "Traceback"}])],
        artifact_dir=tmp_path,
    )
    scored = verify(verifier, "```latex\n\\draw (0,0);\n```")
    folder = Path(scored.artifact_path)
    assert folder.parent == tmp_path / "fixture-1"
    assert (folder / "code.tex").read_text() == "\\draw (0,0);"
    assert (folder / "output.png").read_bytes() == GENERATED
    saved = json.loads((folder / "render.json").read_text())
    assert saved["reward"] == 0.8 and saved["attempts"][0]["log"] == "L"
    failed = Path(verify(verifier, "```python\nx\n```").artifact_path)
    assert (failed / "code.py").exists() and not (failed / "output.png").exists()
    assert json.loads((failed / "render.json").read_text())["attempts"][0]["log"] == "Traceback"


def test_artifact_write_failure_keeps_the_score(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    verifier, _ = make_verifier([OK], artifact_dir=blocker)
    result = verify(verifier, "<svg/>")
    assert result.reward == 0.8 and result.artifact_path is None


@pytest.mark.parametrize("clip,reward", [(0.8123456789, 0.812346), (0.99999996, 1.0), (1.0000001, 1.0), (-0.1, 0.0)])
def test_clip_reward(clip: float, reward: float) -> None:
    assert clip_reward(clip) == reward


def rollout(compiled: bool, clip: float = 0.0, **extra: Any) -> dict[str, Any]:
    row = {
        "reward": clip if compiled else 0.0,
        "compiled": compiled,
        "category": "algebra",
        "level": "3",
        "common_subset": False,
        "detected_format": "tikz",
        "render_outcome": "ok" if compiled else "compile_failed",
        "compiler": "tikz" if compiled else None,
    }
    if compiled:
        row.update(clip_sim=clip, dists=0.2, edge_iou=0.1, edge_f1=0.2, edge_precision=0.3, edge_recall=0.1)
    row.update(extra)
    return row


def test_summarize_reports_both_kinds_of_means() -> None:
    metrics = summarize([rollout(True, 0.9), rollout(True, 0.7), rollout(False)])
    assert metrics["rollouts"] == 3 and metrics["compiled_total"] == 2
    assert metrics["compile_rate"] == pytest.approx(200 / 3)
    assert metrics["clip_sim"] == pytest.approx(0.8)  # Paper: compiled rows only.
    assert metrics["clip_sim_all"] == pytest.approx(1.6 / 3)  # Failures at CLIP 0.
    assert metrics["dists_all"] == pytest.approx((0.2 + 0.2 + 1.0) / 3)  # Failures at DISTS 1.
    assert metrics["clip_sim_ci95"] == pytest.approx(1.96 * (0.02**0.5) / (2**0.5))
    assert summarize([]) == {}
    brief = summarize([rollout(True, 0.9)], detailed=False)
    assert "edge_precision" not in brief and "clip_sim_ci95" not in brief


def server_without_startup() -> MathvdiagramResourcesServer:
    """compute_metrics and get_key_metrics use no server state, so skip startup (sandbox preflight, model loading)."""
    return object.__new__(MathvdiagramResourcesServer)


def test_compute_metrics_slices_and_masking() -> None:
    tasks = [
        [rollout(True, 0.9, common_subset=True), rollout(False, common_subset=True)],
        [rollout(True, 0.5, category="logic", level="5", detected_format="svg", compiler="svg")],
        [rollout(False, mask_sample=True, render_outcome="sandbox_failed")],
    ]
    metrics = server_without_startup().compute_metrics(tasks)
    assert metrics["rollouts"] == 3  # The masked rollout is left out.
    assert metrics["compile_rate"] == pytest.approx(200 / 3)
    assert metrics["common_subset/rollouts"] == 2 and metrics["common_subset/clip_sim"] == pytest.approx(0.9)
    assert metrics["by_category/logic/clip_sim"] == pytest.approx(0.5)
    assert metrics["by_level/3/compile_rate"] == pytest.approx(50.0)
    assert metrics["by_format/svg/rollouts"] == 1
    assert metrics["render_outcome/compile_failed_total"] == 1 and "render_outcome/sandbox_failed_total" not in metrics
    assert metrics["compiler/svg_total"] == 1 and metrics["compiler/tikz_total"] == 1
    assert any(key.startswith("pass@1[avg-of-") for key in metrics)
    key = server_without_startup().get_key_metrics(metrics)
    assert key["compile_rate"] == metrics["compile_rate"] and key["common_subset/clip_sim"] == pytest.approx(0.9)
    assert server_without_startup().compute_metrics([[rollout(False, mask_sample=True)]]) == {}


def test_server_startup_checks_the_sandbox_and_loads_the_scorer(monkeypatch: pytest.MonkeyPatch) -> None:
    from resources_servers.mathvdiagram import metrics

    events: list[str] = []
    monkeypatch.setattr(app, "check_rootfs", lambda rootfs: events.append(f"check {rootfs}"))
    monkeypatch.setattr(app, "preflight", lambda rootfs, limits: events.append("preflight") or "renderer check passed")
    monkeypatch.setattr(
        metrics, "ImageScorer", lambda **kwargs: events.append(f"scorer {kwargs['clip_revision']}") or FakeScorer()
    )
    config = MathvdiagramResourcesServerConfig(
        host="127.0.0.1", port=0, entrypoint="app.py", name="mathvdiagram", renderer_rootfs="/rootfs"
    )
    server = MathvdiagramResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    assert events == ["check /rootfs", "preflight", "scorer 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"]
    assert isinstance(server._scorer, FakeScorer)


def test_render_uses_the_configured_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake(code: str, fmt: str, *, rootfs: Path, limits: Any) -> RenderOutcome:
        seen.update(code=code, fmt=fmt, rootfs=rootfs, limits=limits)
        return OK

    monkeypatch.setattr(app, "render", fake)
    verifier = MathvdiagramVerifier()
    verifier.config = MathvdiagramResourcesServerConfig(
        host="h", port=0, entrypoint="app.py", name="n", renderer_rootfs="/r", python_timeout_s=7, memory_limit_gib=2
    )
    verifier._setup(FakeScorer())
    assert asyncio.run(verifier._render("c", "python")) is OK
    assert (
        seen["rootfs"] == Path("/r") and seen["limits"].python_timeout_s == 7 and seen["limits"].memory_limit_gib == 2
    )


def test_example_rows_carry_the_authors_prompt() -> None:
    rows = [json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text().splitlines()]
    assert len(rows) == 5
    for row in rows:
        system, user = row["responses_create_params"]["input"]
        assert system["content"].startswith("You are an expert at generating precise mathematical diagrams.")
        assert system["content"].endswith(
            "Output ONLY the code inside a single code block. No explanation, no commentary."
        )
        assert user["content"].startswith("Draw")
        MathvdiagramVerifyRequest.model_validate(
            {**REQUEST, "verifier_metadata": row["verifier_metadata"]}
        ).verifier_metadata.reference_png()
