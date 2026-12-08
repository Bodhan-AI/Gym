# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import io
from typing import Any

import pytest
from PIL import Image

from resources_servers.math2visual.render import RenderLimits, _svg_size, rasterize, render_visual, to_renderer_data
from resources_servers.math2visual.renderer.formal import render_svgs_from_data
from resources_servers.math2visual.setup_icons import DEFAULT_ICONS_DIR, ICONS_DIGEST, _directory_digest
from resources_servers.math2visual.vl_parse import parse_vl


ICONS_READY = _directory_digest(DEFAULT_ICONS_DIR) == ICONS_DIGEST
needs_icons = pytest.mark.skipif(not ICONS_READY, reason="the Math2Visual icon set could not be fetched")
LIMITS = RenderLimits(max_svg_bytes=256_000_000, max_side_pixels=8192, max_pixels=33_554_432, output_max_side=4096)


def visual(entity_type: str, quantities: tuple[str, str] = ("3", "2")) -> str:
    def box(slot: str, quantity: str) -> str:
        return (
            f"{slot}[entity_name: x, entity_type: {entity_type}, entity_quantity: {quantity}, container_name: Jo, "
            "container_type: girl, attr_name:, attr_type:]"
        )

    return f"addition({box('container1', quantities[0])}, {box('container2', quantities[1])}, {box('result_container', '')})"


@needs_icons
def test_every_example_gold_renders_on_white(examples: dict[str, dict[str, Any]]) -> None:
    for row in examples.values():
        result = render_visual(
            parse_vl(row["verifier_metadata"]["gold_visual_language"]), str(DEFAULT_ICONS_DIR), LIMITS
        )
        assert result["status"] == "ok", (row["verifier_metadata"]["task_id"], result["detail"])
        image = Image.open(io.BytesIO(result["png"]))
        gold = Image.open(
            io.BytesIO(__import__("base64").b64decode(row["verifier_metadata"]["gold_image"].split(",")[1]))
        )
        assert image.mode == "RGB" and image.size == gold.size
        assert image.getpixel((0, 0)) == (255, 255, 255)


@needs_icons
def test_plural_icon_name_uses_the_fixed_fallback() -> None:
    svg = render_svgs_from_data(str(DEFAULT_ICONS_DIR), to_renderer_data(parse_vl(visual("apples"))))
    assert svg is not None and b"apples</text>" not in svg


@needs_icons
def test_unknown_icon_draws_a_labelled_placeholder() -> None:
    svg = render_svgs_from_data(str(DEFAULT_ICONS_DIR), to_renderer_data(parse_vl(visual("zorblaxian-widget"))))
    assert svg is not None and b"zorblaxian-widget</text>" in svg and b"stroke-dasharray" in svg
    assert render_visual(parse_vl(visual("zorblaxian-widget")), str(DEFAULT_ICONS_DIR), LIMITS)["status"] == "ok"


@needs_icons
def test_size_caps_and_downscaling() -> None:
    tree = parse_vl(visual("apple"))
    tiny = RenderLimits(max_svg_bytes=100, max_side_pixels=8192, max_pixels=33_554_432, output_max_side=4096)
    assert render_visual(tree, str(DEFAULT_ICONS_DIR), tiny)["status"] == "too_large"
    narrow = RenderLimits(max_svg_bytes=256_000_000, max_side_pixels=50, max_pixels=33_554_432, output_max_side=4096)
    assert render_visual(tree, str(DEFAULT_ICONS_DIR), narrow)["status"] == "too_large"
    small = RenderLimits(max_svg_bytes=256_000_000, max_side_pixels=8192, max_pixels=33_554_432, output_max_side=64)
    result = render_visual(tree, str(DEFAULT_ICONS_DIR), small)
    assert result["status"] == "ok" and max(Image.open(io.BytesIO(result["png"])).size) == 64


@needs_icons
def test_renderer_failures() -> None:
    # The source renderer refuses a comparison nested below another operation.
    nested = parse_vl(f"addition(comparison({visual('apple')}, {visual('apple')}), {visual('apple')})")
    result = render_visual(nested, str(DEFAULT_ICONS_DIR), LIMITS)
    assert result["status"] == "render_failed" and result["png"] is None
    single = parse_vl("addition(container1[entity_type: apple, entity_quantity: 3])")
    assert render_visual(single, str(DEFAULT_ICONS_DIR), LIMITS)["status"] == "render_failed"


def test_rasterize_rejects_broken_svg() -> None:
    assert rasterize(b"<svg></svg>", LIMITS)[0] == "raster_failed"
    assert rasterize(b'<svg width="10" height="10"><g></svg>', LIMITS)[0] == "raster_failed"
    with pytest.raises(ValueError):
        _svg_size(b"<svg/>")


def test_renderer_data_matches_the_source_parser_format() -> None:
    tree = parse_vl(
        "unittrans(container1[entity_name: dime, entity_type: dime, entity_quantity: 1,000, colour: red], "
        "container2[entity_type: unittrans_value, entity_quantity: nine], "
        "result_container[entity_quantity: inf])"
    )
    assert to_renderer_data(tree) == {
        "operation": "unittrans",
        "entities": [
            {
                "name": "container1",
                "item": {"entity_type": "dime", "entity_quantity": 1000.0},
                "entity_name": "dime",
                "colour": "red",
            },
            {"name": "container2", "item": {"entity_type": "unittrans_value", "entity_quantity": 0.0}},
        ],
        "result_container": {"name": "result_container", "item": {"entity_quantity": 0.0}},
    }
