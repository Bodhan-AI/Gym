# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Tutor Moments (AI2, "When Help is Unhelpful: Evaluating AI Tutors for Productive Struggle"), 1 tutor turn,
plain tutor prompt. `tutormoments_eval_aware` is the same with the paper's evaluation-aware prompt.

Data: the 520 key moments of `allenai/tutormoments-preview` (config `moments`, `moments.jsonl` at dataset revision
3bb0c104; 260 scaffolding-appropriate, 260 rigor-appropriate; CC-BY-4.0), checked against the sha256 in the release's
`moments.manifest.json`. Each moment is a real K-12 math tutoring transcript cut at a point teachers marked as calling
for scaffolding or for a push for rigor.

Input: the first tutor turn of the authors' replay harness (github.com/allenai/tutormoments, commit 78a52ec,
Apache-2.0; `conversation.py` `_build_role_prompt` and the open-weight client path, which sends one user message):
the tutor prompt (`prompts/tutor/plain.txt` or `scaffolding_rigor.txt`, fetched at prepare time, `{student_context}`
filled with the moment's `student.context`), then "Here is the conversation so far:" and the transcript up to the
cut as `Turn N. ROLE: text` lines with the source's turn numbers, then the harness's role instruction.

The paper replays 5 speaking turns after the cut (3 tutor turns, 2 from a simulated student, Claude Opus 4.6) and
scores the replay with its LM pipeline (Claude Opus 4.6). Here the model writes only the first tutor turn
(the harness's `--max-turns 1`), kept for that scoring to run later; the 5-turn setting is not built yet.
"""

import hashlib
import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "tutormoments_plain_benchmark.jsonl"

DATASET_REVISION = "3bb0c104d65e29facffca7ba864ef10fa22d0e78"
MOMENTS_URL = f"https://huggingface.co/datasets/allenai/tutormoments-preview/resolve/{DATASET_REVISION}/moments.jsonl"
# `file_sha256` in the release's moments.manifest.json (balanced_520, 520 records).
MOMENTS_SHA256 = "c447459f80cf6b138512171a015879aaeab09cef7857e9c03655ad64a75c230f"
HARNESS_COMMIT = "78a52ec7ca8944b7443317fecf8bce4bb285d29e"
PROMPT_URL = f"https://raw.githubusercontent.com/allenai/tutormoments/{HARNESS_COMMIT}/src/tutormoments/prompts/tutor/{{mode}}.txt"
# Harness `_build_role_prompt`, TUTOR role.
ROLE_INSTRUCTION = "Respond as the TUTOR. Give only your response, no labels or prefixes."


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def load_moments() -> list[dict]:
    raw = fetch(MOMENTS_URL)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != MOMENTS_SHA256:
        raise ValueError(f"moments.jsonl sha256 {digest} does not match the release manifest {MOMENTS_SHA256}")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def tutor_prompt(template: str, moment: dict) -> str:
    """The harness's first tutor call: head (system prompt + transcript prefix) + tail (empty extra + instruction)."""
    system = template.strip().replace("{student_context}", moment["student"]["context"] or "")
    prefix = "\n".join(f"Turn {t['turn_number']}. {t['role'].upper()}: {t['text']}" for t in moment["context"])
    return f"{system}\n\nHere is the conversation so far:\n\n{prefix}\n\n{ROLE_INSTRUCTION}"


def build_rows(benchmark: str, mode: str) -> list[dict]:
    template = fetch(PROMPT_URL.format(mode=mode)).decode("utf-8")
    rows = []
    for m in load_moments():
        if m["dimension"] != m["rubric"]["gold"]:
            raise ValueError(f"{m['id']}: dimension {m['dimension']} differs from rubric.gold")
        rows.append(
            {
                "id": m["id"],
                "responses_create_params": {"input": [{"role": "user", "content": tutor_prompt(template, m)}]},
                "task": f"{benchmark}/{m['dimension']}",
                "score_mode": "none",
                # What the teachers judged the moment calls for: scaffolding or rigor.
                "dimension": m["dimension"],
                # The harness's prompt mode (the paper's "plain" / "evaluation-aware").
                "prompt_mode": mode,
                "cut_turn": m["provenance"]["cut_turn"],
                "dataset_revision": DATASET_REVISION,
            }
        )
    return rows


def write(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def prepare() -> Path:
    return write(build_rows("tutormoments_plain", "plain"), OUTPUT_FPATH)


if __name__ == "__main__":
    prepare()
