# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sandbox-free verifier fixture: the real scorer, with a stand-in for the render sandbox.

The stand-in "renders" an answer whose code contains ``FIXTURE_REFERENCE`` as the row's own reference image (so the
real CLIP scorer returns the full reward) and reports every other answer as a compile failure.
"""

from pathlib import Path
from typing import Any

from resources_servers.mathvdiagram.sandbox import RenderOutcome


REFERENCE_MARKER = "FIXTURE_REFERENCE"


def create_fixture_server() -> Any:
    from resources_servers.mathvdiagram.app import MathvdiagramResourcesServerConfig, MathvdiagramVerifier
    from resources_servers.mathvdiagram.metrics import ImageScorer

    verifier = MathvdiagramVerifier()
    verifier.config = MathvdiagramResourcesServerConfig(
        host="127.0.0.1",
        port=0,
        entrypoint="app.py",
        name="mathvdiagram_fixture",
        renderer_rootfs=str(Path("/nonexistent-renderer-rootfs")),
        run_preflight=False,
    )
    verifier._setup(
        ImageScorer(
            clip_model=verifier.config.clip_model, clip_revision=verifier.config.clip_revision, torch_threads=2
        )
    )
    return verifier


async def invoke_fixture(server: Any, request: Any) -> Any:
    reference = request.verifier_metadata.reference_png()

    async def fake_render(code: str, detected_format: str) -> RenderOutcome:
        if REFERENCE_MARKER in code:
            return RenderOutcome(status="ok", compiler=detected_format, png=reference, seconds=0.0)
        return RenderOutcome(status="compile_failed", seconds=0.0)

    server._render = fake_render
    return await server.verify(request)
