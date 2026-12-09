# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare CoMTA with a tutor system prompt (see benchmarks/comta/prepare.py for the data, labels and judge).

The CoMTA paper does not publish its tutor prompt, so `comta` sends the conversation with no system prompt. This
variant puts a published tutor instruction in front of it: the tutor paragraph of MathTutorBench's
`configs/pedagogy_following.yaml` (github.com/eth-lre/mathtutorbench, at the commit benchmarks/mathtutorbench pins),
without that template's MathDial-specific part (the problem, the rendered dialog and "Teacher (maximum two
sentences):"). The prompt is fetched at prepare time, not copied here. Rows, labels and the judge prompt are
`comta`'s.
"""

from pathlib import Path

from benchmarks.comta.prepare import build_rows, write
from benchmarks.mathtutorbench.prepare import load_task_config


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "comta_sysprompt_benchmark.jsonl"


def tutor_system_prompt() -> str:
    template = load_task_config("pedagogy_following")["system_prompt"]
    tutor, sep, _ = template.partition("\nProblem:")
    if not sep or "{{" in tutor:
        raise ValueError("pedagogy_following.yaml: expected the tutor paragraph before 'Problem:'")
    return tutor.strip()


def prepare() -> Path:
    return write(build_rows("comta_sysprompt", system_prompt=tutor_system_prompt()), OUTPUT_FPATH)


if __name__ == "__main__":
    prepare()
