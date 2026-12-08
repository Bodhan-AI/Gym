# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from resources_servers.mathvdiagram.metrics import ImageScorer


TESTS_DIR = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def scorer() -> ImageScorer:
    return ImageScorer(
        clip_model="openai/clip-vit-base-patch32",
        clip_revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        torch_threads=2,
    )


@pytest.fixture(scope="session")
def parity_rows() -> list[dict]:
    path = TESTS_DIR / "fixtures" / "parity_rows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["generated"] = base64.b64decode(row["generated_png_b64"])
        row["reference"] = base64.b64decode(row["reference_png_b64"])
    return rows


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def triangle(size: tuple[int, int] = (120, 80), *, mode: str = "RGB", background: object = "white") -> Image.Image:
    image = Image.new(mode, size, background)
    width, height = size
    ImageDraw.Draw(image).polygon(
        [(width * 0.1, height * 0.85), (width * 0.9, height * 0.85), (width * 0.5, height * 0.1)],
        outline="black" if mode == "RGB" else (0, 0, 0, 255),
        width=3,
    )
    return image
