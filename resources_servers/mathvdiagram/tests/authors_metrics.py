# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 MathVDiagram authors (diagram-ai/mathvdiagram)
# SPDX-License-Identifier: Apache-2.0
# Adapted from compute_dists, compute_clip_similarity and compute_edge_metrics in mathvdiagram/benchmark/evaluate.py at
# https://github.com/diagram-ai/mathvdiagram/tree/778150d (Apache-2.0).
"""The authors' exact image preparation, for tests only: it shows the shared models and settings reproduce the
metrics stored in the Hugging Face dataset. The server scores with ``metrics.py`` instead (white background, rendered
image matched to the reference size first)."""

from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image

from resources_servers.mathvdiagram.metrics import ImageScorer


def _rgb(data: bytes) -> Image.Image:
    return Image.open(BytesIO(data)).convert("RGB")


def _tensor(data: bytes) -> torch.Tensor:
    array = np.array(_rgb(data).resize((256, 256), Image.LANCZOS)).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def _edge_mask(data: bytes) -> np.ndarray:
    gray = np.array(Image.open(BytesIO(data)).convert("L").resize((512, 512)))
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=1)
    return (edges > 0).astype(np.float32)


def authors_scores(scorer: ImageScorer, generated: bytes, reference: bytes) -> dict[str, float]:
    with torch.no_grad():
        clip = float((scorer._clip_embedding(_rgb(generated)) * scorer._clip_embedding(_rgb(reference))).sum())
        dists = float(scorer._dists(_tensor(generated), _tensor(reference)))
    gen, ref = _edge_mask(generated), _edge_mask(reference)
    intersection = (gen * ref).sum()
    union = ((gen + ref) > 0).sum()
    precision = intersection / gen.sum() if gen.sum() else 0.0
    recall = intersection / ref.sum() if ref.sum() else 0.0
    return {
        "clip_sim": clip,
        "dists": dists,
        "edge_iou": float(intersection / union) if union else 0.0,
        "edge_f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
    }
