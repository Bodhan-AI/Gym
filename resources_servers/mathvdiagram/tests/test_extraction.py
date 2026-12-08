# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from resources_servers.mathvdiagram.extraction import detect_format, extract_code


@pytest.mark.parametrize(
    "answer,code,fmt",
    [
        ("```latex\n\\begin{tikzpicture}\\end{tikzpicture}\n```", "\\begin{tikzpicture}\\end{tikzpicture}", "tikz"),
        ("```svg\n<svg></svg>\n```", "<svg></svg>", "svg"),
        ("```python\nprint(1)\n```", "print(1)", "python"),
        ("```xml\n<?xml version='1.0'?><svg/>\n```", "<?xml version='1.0'?><svg/>", "svg"),
        # The last fenced block wins, and its tag is the hint.
        ("```python\na=1\n```\nthen\n```tex\n\\draw;\n```", "\\draw;", "tikz"),
        # No fence: the whole answer, by content.
        (
            "\\begin{tikzpicture}\n\\draw (0,0);\n\\end{tikzpicture}",
            "\\begin{tikzpicture}\n\\draw (0,0);\n\\end{tikzpicture}",
            "tikz",
        ),
        ("<svg width='1'></svg>", "<svg width='1'></svg>", "svg"),
        ("I cannot draw that.", "I cannot draw that.", "unknown"),
        # Thinking is removed before extraction.
        ("<think>```python\nx\n```</think>```svg\n<svg/>\n```", "<svg/>", "svg"),
    ],
)
def test_extract_code(answer: str, code: str, fmt: str) -> None:
    assert extract_code(answer) == (code, fmt)


@pytest.mark.parametrize("answer", ["", "   ", "<think>only thinking</think>", "```python\n\n```", None])
def test_nothing_to_compile(answer: str | None) -> None:
    assert extract_code(answer) == ("", "unknown")


@pytest.mark.parametrize(
    "code,hint,fmt",
    [
        ("anything", "tikz", "tikz"),
        ("anything", "html", "svg"),
        ("anything", "py", "python"),
        ("\\tikz \\draw;", "", "tikz"),
        ("x = '<svg viewBox=\"0 0 1 1\">'", "", "svg"),
        ("import matplotlib.pyplot as plt", "", "python"),
        ("plt.show()", "", "python"),
        ("\\documentclass{article}", "", "tikz"),
        ("import turtle\nturtle.draw()", "", "python"),
        ("import numpy", "", "unknown"),
        ("plain words", "javascript", "unknown"),
    ],
)
def test_detect_format_uses_the_authors_order(code: str, hint: str, fmt: str) -> None:
    assert detect_format(code, hint) == fmt
