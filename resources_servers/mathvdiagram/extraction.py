# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 MathVDiagram authors (diagram-ai/mathvdiagram)
# SPDX-License-Identifier: Apache-2.0
# The extraction and format-detection rules are adapted from extract_code_block and detect_format in
# mathvdiagram/benchmark/generate.py at https://github.com/diagram-ai/mathvdiagram/tree/778150d (Apache-2.0).
"""Find the code in a model answer and guess its format, with the MathVDiagram authors' rules.

- ``<think>...</think>`` blocks are removed. Unlike the authors' code, an answer that is empty once they are removed
  stays empty (it is not replaced by the thinking text): only the visible answer is graded.
- The last fenced code block (```` ```lang\\n...``` ````) is the code, and its language tag is a format hint. Without a
  fenced block, the whole answer is the code.
- The format comes from the hint (``latex``/``tex``/``tikz``, ``svg``/``xml``/``html``, ``python``/``py``/``python3``),
  otherwise from content heuristics, otherwise ``unknown``. The renderer tries every compiler anyway; the format only
  picks which one goes first.
"""

import re
from typing import Literal


Format = Literal["tikz", "svg", "python", "unknown"]

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCED_BLOCK = re.compile(r"```(\w*)\n(.*?)```", re.DOTALL)
HINTS: dict[str, Format] = {
    "latex": "tikz",
    "tex": "tikz",
    "tikz": "tikz",
    "svg": "svg",
    "xml": "svg",
    "html": "svg",
    "python": "python",
    "py": "python",
    "python3": "python",
}


def detect_format(code: str, lang_hint: str = "") -> Format:
    """The authors' format guess: the language hint first, then content heuristics in their order."""
    if lang_hint in HINTS:
        return HINTS[lang_hint]
    code_lower = code.lower()
    if "\\begin{tikzpicture}" in code or "\\tikz" in code_lower:
        return "tikz"
    if code.strip().startswith("<svg") or "<svg " in code_lower:
        return "svg"
    if "import matplotlib" in code or "plt.savefig" in code_lower or "plt.show" in code_lower:
        return "python"
    if "\\documentclass" in code or "\\begin{document}" in code:
        return "tikz"
    if "import " in code and ("draw" in code_lower or "figure" in code_lower):
        return "python"
    return "unknown"


def extract_code(answer: str) -> tuple[str, Format]:
    """``(code, format)`` from a model's visible answer; ``("", "unknown")`` when nothing is left to compile."""
    text = THINK_BLOCK.sub("", answer or "").strip()
    if not text:
        return "", "unknown"
    blocks = FENCED_BLOCK.findall(text)
    if blocks:
        lang_hint, code = blocks[-1]
        lang_hint = lang_hint.lower().strip()
    else:
        code, lang_hint = text.strip(), ""
    code = code.strip()
    if not code:
        return "", "unknown"
    return code, detect_format(code, lang_hint)
