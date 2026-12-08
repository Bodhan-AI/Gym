# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from PIL import Image

from resources_servers.mathvdiagram.metrics import (
    ImageScorer,
    edge_metrics,
    load_image,
    on_white,
    to_reference_size,
)

from .authors_metrics import authors_scores
from .conftest import png, triangle


def test_transparent_pixels_become_white_not_black() -> None:
    transparent = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    assert np.asarray(on_white(transparent)).min() == 255
    assert np.asarray(transparent.convert("RGB")).max() == 0  # The authors' conversion: black.


@pytest.mark.parametrize("mode", ["LA", "P"])
def test_other_transparent_modes_become_white(mode: str) -> None:
    image = Image.new("RGBA", (4, 4), (0, 0, 0, 0)).convert(mode)
    if mode == "P":
        image.info["transparency"] = image.getpixel((0, 0))
    assert np.asarray(load_image(png(image))).min() == 255


def test_opaque_image_is_unchanged() -> None:
    image = triangle()
    assert np.array_equal(np.asarray(on_white(image)), np.asarray(image))


def test_generated_image_is_resized_to_the_reference_size() -> None:
    reference = triangle((300, 100))
    assert to_reference_size(triangle((800, 800)), reference).size == (300, 100)
    same = triangle((300, 100))
    assert to_reference_size(same, reference) is same


def test_edge_metrics_identical_and_blank() -> None:
    image = triangle((200, 150))
    assert edge_metrics(image, image) == {"edge_iou": 1.0, "edge_f1": 1.0, "edge_precision": 1.0, "edge_recall": 1.0}
    blank = Image.new("RGB", (200, 150), "white")
    assert edge_metrics(blank, image) == {"edge_iou": 0.0, "edge_f1": 0.0, "edge_precision": 0.0, "edge_recall": 0.0}
    assert edge_metrics(blank, blank)["edge_iou"] == 0.0


def test_identical_images_score_perfectly(scorer: ImageScorer) -> None:
    image = png(triangle())
    scores = scorer.score(image, image)
    assert scores["clip_sim"] == pytest.approx(1.0, abs=1e-5)
    assert scores["dists"] == pytest.approx(0.0, abs=1e-5)
    assert scores["edge_iou"] == 1.0


def test_transparent_render_scores_like_the_same_drawing_on_white(scorer: ImageScorer) -> None:
    reference = png(triangle())
    transparent = png(triangle(mode="RGBA", background=(0, 0, 0, 0)))
    assert scorer.score(transparent, reference)["clip_sim"] == pytest.approx(1.0, abs=1e-5)


def test_authors_scorer_reproduces_the_stored_metrics(scorer: ImageScorer, parity_rows: list[dict]) -> None:
    """Shared models and settings: the authors' preparation gives the metrics stored in the HF dataset."""
    for row in parity_rows:
        scores = authors_scores(scorer, row["generated"], row["reference"])
        assert scores["clip_sim"] == pytest.approx(row["clip_sim"], abs=1e-5), row["model"]
        assert scores["dists"] == pytest.approx(row["dists"], abs=1e-3), row["model"]
        assert scores["edge_iou"] == pytest.approx(row["edge_iou"], abs=1e-4), row["model"]
        assert scores["edge_f1"] == pytest.approx(row["edge_f1"], abs=1e-4), row["model"]


def test_fixed_scorer_corrects_a_transparent_render(scorer: ImageScorer, parity_rows: list[dict]) -> None:
    for row in parity_rows:
        fixed = scorer.score(row["generated"], row["reference"])
        if row["transparent"]:
            assert fixed["clip_sim"] > row["clip_sim"] + 0.05, row
            assert fixed["dists"] < row["dists"], row
        else:
            assert set(fixed) == {"clip_sim", "dists", "edge_iou", "edge_f1", "edge_precision", "edge_recall"}
