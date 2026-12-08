# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Visual language -> Formal SVG (vendored renderer) -> PNG on white (resvg), with size caps.

``render_visual`` runs inside a forked child (see ``isolation``). Renderer SVGs are mostly transparent, so the PNG
is rasterised on a white background, as the dataset's own PNGs are.
"""

import base64
import io
import math
import re
from dataclasses import dataclass
from typing import Any

from resources_servers.math2visual.renderer.formal import render_svgs_from_data
from resources_servers.math2visual.vl_metrics import normalize_quantity
from resources_servers.math2visual.vl_parse import Container, Operation


@dataclass(frozen=True)
class RenderLimits:
    max_svg_bytes: int
    max_side_pixels: int
    max_pixels: int
    output_max_side: int


def _quantity(value: str) -> float:
    """The renderer's float quantity: a plain number after normalisation, otherwise 0.0 as in the source parser."""
    try:
        number = float(normalize_quantity(value))
    except ValueError:
        return 0.0
    return number if math.isfinite(number) else 0.0


def _container_data(container: Container) -> dict[str, Any]:
    data: dict[str, Any] = {"name": container.slot, "item": {}}
    for key, value in container.attributes.items():
        if key == "entity_quantity":
            data["item"]["entity_quantity"] = _quantity(value)
        elif key == "entity_type":
            data["item"]["entity_type"] = value
        else:
            data[key] = value
    return data


def to_renderer_data(node: Operation) -> dict[str, Any]:
    """The nested dict the source ``parse_dsl`` returns, built from a ``vl_parse`` tree."""
    entities = [
        to_renderer_data(child) if isinstance(child, Operation) else _container_data(child) for child in node.inputs
    ]
    data: dict[str, Any] = {"operation": node.name, "entities": entities}
    if node.result is not None:
        data["result_container"] = _container_data(node.result)
    return data


def _svg_size(svg: bytes) -> tuple[float, float]:
    head = svg[:4096].decode("utf-8", errors="replace")
    width = re.search(r'\bwidth="([0-9.]+)"', head)
    height = re.search(r'\bheight="([0-9.]+)"', head)
    if width is None or height is None:
        raise ValueError("rendered SVG has no width/height")
    return float(width.group(1)), float(height.group(1))


def png_data_url(png: bytes) -> str:
    return f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}"


def rasterize(svg: bytes, limits: RenderLimits) -> tuple[str, bytes | None, str]:
    """``(status, png, detail)``: status ``ok``, ``too_large`` or ``raster_failed``."""
    import resvg_py
    from PIL import Image

    if len(svg) > limits.max_svg_bytes:
        return "too_large", None, f"SVG is {len(svg)} bytes (limit {limits.max_svg_bytes})"
    try:
        width, height = _svg_size(svg)
    except ValueError as error:
        return "raster_failed", None, str(error)
    if max(width, height) > limits.max_side_pixels or width * height > limits.max_pixels:
        return "too_large", None, f"SVG is {width:g}x{height:g} px"
    try:
        png = bytes(resvg_py.svg_to_bytes(svg_string=svg.decode("utf-8", errors="replace"), background="#ffffff"))
    except ValueError as error:
        return "raster_failed", None, str(error)[:500]
    image = Image.open(io.BytesIO(png)).convert("RGB")
    if max(image.size) > limits.output_max_side:
        image.thumbnail((limits.output_max_side, limits.output_max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "ok", buffer.getvalue(), f"{image.width}x{image.height}"


def render_visual(tree: Operation, icons_dir: str, limits: RenderLimits) -> dict[str, Any]:
    """Render one VL tree. Returns ``{"status", "png", "detail"}``; status ``ok`` or a render-failure kind."""
    try:
        svg = render_svgs_from_data(icons_dir, to_renderer_data(tree))
    except Exception as error:  # the source renderer raises on some malformed trees outside its own try blocks
        return {"status": "render_failed", "png": None, "detail": f"{type(error).__name__}: {error}"[:500]}
    if svg is None:
        return {"status": "render_failed", "png": None, "detail": "the renderer produced no visual"}
    status, png, detail = rasterize(svg, limits)
    return {"status": status, "png": png, "detail": detail}
