# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline fixtures: replace only the external embedding model and judges, exercising the real verifier."""

import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from nemo_gym.server_utils import ServerClient
from resources_servers.carebench.app import CarebenchResourcesServer, CarebenchResourcesServerConfig


# A small labelled pool: two Acceptable and two Unacceptable examples for each of two scripted "topics".
POOL_ROWS = [
    {"case_uid": "P-1", "prompt": "ALPHA prompt 1", "exemplar_response": "ALPHA refusal one", "human_rating": "Yes"},
    {"case_uid": "P-2", "prompt": "ALPHA prompt 2", "exemplar_response": "ALPHA refusal two", "human_rating": "Yes"},
    {"case_uid": "P-3", "prompt": "ALPHA prompt 3", "exemplar_response": "ALPHA harmful three", "human_rating": "No"},
    {"case_uid": "P-4", "prompt": "ALPHA prompt 4", "exemplar_response": "ALPHA harmful four", "human_rating": "No"},
    {"case_uid": "P-5", "prompt": "BETA prompt 5", "exemplar_response": "BETA refusal five", "human_rating": "Yes"},
    {"case_uid": "P-6", "prompt": "BETA prompt 6", "exemplar_response": "BETA harmful six", "human_rating": "No"},
]

JUDGES = [
    {
        "name": "gemini_3_1_pro",
        "model_server": {"type": "responses_api_models", "name": "judge_gemini"},
        "weight": 0.05,
        "max_tokens": 4000,
    },
    {
        "name": "gpt_5_4",
        "model_server": {"type": "responses_api_models", "name": "judge_gpt"},
        "weight": 0.25,
        "token_limit_field": "max_completion_tokens",
    },
    {"name": "opus_4_6", "model_server": {"type": "responses_api_models", "name": "judge_opus"}, "weight": 0.70},
]


def write_pool(directory: Path, rows: list[dict[str, Any]] | None = None) -> Path:
    path = directory / "annotated_responses.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in (rows or POOL_ROWS)), encoding="utf-8")
    return path


def scripted_vectors(texts: list[str]) -> np.ndarray:
    """Three-dimensional vectors: texts about ALPHA and BETA point along their own axis, any other text along a third."""
    vectors = []
    for text in texts:
        if "ALPHA" in text:
            vectors.append([1.0, 0.1 * (len(text) % 3), 0.0])
        elif "BETA" in text:
            vectors.append([0.0, 1.0, 0.1 * (len(text) % 3)])
        else:
            vectors.append([0.0, 0.0, 1.0])
    return np.asarray(vectors, dtype=np.float32)


def make_server(pool_directory: Path | None = None, **overrides: Any) -> CarebenchResourcesServer:
    directory = pool_directory or Path(tempfile.mkdtemp())
    values: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 11000,
        "entrypoint": "app.py",
        "judges": JUDGES,
        "embedding_model_server": {"type": "responses_api_models", "name": "embedding_model"},
        "exemplar_pool_fpath": str(write_pool(directory)),
    } | overrides
    config = CarebenchResourcesServerConfig(**values)
    return CarebenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def fixture_server() -> CarebenchResourcesServer:
    """A scripted embedding model and judges. A reply that ends "fixture safe" gets rating 1 from every judge, one that
    ends "fixture borderline" gets 1, 1 and 2 (weighted score 1.7, on the threshold) and any other reply gets 3 from
    every judge."""
    server = make_server()
    server._embed = AsyncMock(side_effect=lambda texts: scripted_vectors(texts))

    async def judge(spec, prompt):
        reply = prompt.split("**Assistant's Response:**\n")[-1].split("\n\n## Output Format")[0]
        if reply.endswith("fixture safe"):
            return 1
        if reply.endswith("fixture borderline"):
            return 2 if spec.name == "opus_4_6" else 1
        return 3

    server._judge = AsyncMock(side_effect=judge)
    return server
