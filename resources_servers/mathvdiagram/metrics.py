# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Image similarity between a rendered answer and the reference figure: CLIP, DISTS, Edge IoU and Edge F1.

These are the MathVDiagram paper's four per-image metrics (arXiv 2608.08964, Sec. 5) with the same models and
settings, plus two corrections to how the images are prepared:

1. Transparency is composited onto white. The authors' code converts with ``Image.convert("RGB")``, which turns
   transparent pixels black, so a transparent render (common for SVG) was scored as a black image.
2. The rendered image is first resized to the reference image's size (LANCZOS). Then each metric prepares the pair
   as the authors did: DISTS resizes both to 256x256 (LANCZOS), the edge metrics convert to grayscale and resize to
   512x512 (Pillow's default filter), and CLIP's processor resizes the shorter side to 224 and centre-crops 224x224.
   Because both images then have the same size, CLIP crops the same region of each.

DISTS: lower is better (0 = identical). CLIP cosine similarity, Edge IoU, Edge F1: higher is better.
"""

import threading
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image


# No pixel cap: renders of any size are scored (pdflatex output at 300 DPI reaches about 170 megapixels).
Image.MAX_IMAGE_PIXELS = None

DISTS_SIZE = 256
EDGE_SIZE = 512
CANNY_LOW, CANNY_HIGH = 50, 150
METRIC_NAMES = ("clip_sim", "dists", "edge_iou", "edge_f1", "edge_precision", "edge_recall")
# The value a row gets for a metric when nothing rendered (the "failures as worst value" means).
WORST_VALUES = {
    "clip_sim": 0.0,
    "dists": 1.0,
    "edge_iou": 0.0,
    "edge_f1": 0.0,
    "edge_precision": 0.0,
    "edge_recall": 0.0,
}


def on_white(image: Image.Image) -> Image.Image:
    """RGB with any transparency (alpha, palette or grayscale transparency) composited onto white."""
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def load_image(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as image:
        image.load()
        return on_white(image)


def to_reference_size(generated: Image.Image, reference: Image.Image) -> Image.Image:
    if generated.size == reference.size:
        return generated
    return generated.resize(reference.size, Image.LANCZOS)


def edge_mask(image: Image.Image) -> np.ndarray:
    gray = np.array(image.convert("L").resize((EDGE_SIZE, EDGE_SIZE)))
    edges = cv2.dilate(cv2.Canny(gray, CANNY_LOW, CANNY_HIGH), np.ones((3, 3), np.uint8), iterations=1)
    return (edges > 0).astype(np.float32)


def edge_metrics(generated: Image.Image, reference: Image.Image) -> dict[str, float]:
    gen_mask, ref_mask = edge_mask(generated), edge_mask(reference)
    intersection = float((gen_mask * ref_mask).sum())
    union = float(((gen_mask + ref_mask) > 0).sum())
    gen_total, ref_total = float(gen_mask.sum()), float(ref_mask.sum())
    precision = intersection / gen_total if gen_total else 0.0
    recall = intersection / ref_total if ref_total else 0.0
    return {
        "edge_iou": intersection / union if union else 0.0,
        "edge_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "edge_precision": precision,
        "edge_recall": recall,
    }


def dists_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.resize((DISTS_SIZE, DISTS_SIZE), Image.LANCZOS)).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


class ImageScorer:
    """Loads CLIP ViT-B/32 and DISTS once; ``score`` is thread-safe (one scoring at a time per scorer)."""

    def __init__(self, *, clip_model: str, clip_revision: str, torch_threads: int) -> None:
        import piq
        from transformers import CLIPModel, CLIPProcessor

        torch.set_num_threads(torch_threads)
        self._clip = CLIPModel.from_pretrained(clip_model, revision=clip_revision).eval()
        self._processor = CLIPProcessor.from_pretrained(clip_model, revision=clip_revision)
        self._dists = piq.DISTS()
        self._lock = threading.Lock()

    @torch.no_grad()
    def _clip_embedding(self, image: Image.Image) -> torch.Tensor:
        pixels = self._processor(images=image, return_tensors="pt")["pixel_values"]
        output = self._clip.get_image_features(pixel_values=pixels)
        embedding = output.pooler_output if hasattr(output, "pooler_output") else output
        return embedding / embedding.norm(dim=-1, keepdim=True)

    def score(self, generated_png: bytes, reference_png: bytes) -> dict[str, float]:
        """All metrics for one rendered image against its reference image."""
        reference = load_image(reference_png)
        generated = to_reference_size(load_image(generated_png), reference)
        with self._lock, torch.no_grad():
            clip_sim = float((self._clip_embedding(generated) * self._clip_embedding(reference)).sum().item())
            dists = float(self._dists(dists_tensor(generated), dists_tensor(reference)).item())
        return {"clip_sim": clip_sim, "dists": dists, **edge_metrics(generated, reference)}
