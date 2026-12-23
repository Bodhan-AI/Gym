# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare MalruleLib (Chen, Liu and Sonkar, arXiv 2601.03217) for Gym.

MalruleLib is distributed under its own non-commercial licence (no evaluation of commercial or closed-source LLMs,
attribution, share-alike), which is not compatible with Apache-2.0. So nothing of it is copied here: the data, the
prompt builders and the misconception descriptions are read at preparation time from a local clone of
https://github.com/sonkar-lab/malrulelib at revision 8ddedfb637405ae1dc7483b068e3df39b9b7b575, named with
``+prepare_script_args.source_dir=<clone>``. Preparation checks the SHA-256 of the two data files against that
revision and imports the clone's own ``prompts/*.py`` and ``malrules/*/*/malrule_algorithm.py``, so it runs code from
the clone.

One JSONL row per model call of the paper's protocol (34,704 rows; the paper's 35K less the 690 FMRA problems
without a description), with ``task``:

- ``cra``: solve the problem (gold: the correct answer), 4,991 problems;
- ``fmra``: apply the described misconception D(m) to the problem (gold: the malrule answer). D(m) is the malrule
  class's ``get_description()``; 13 of the 101 malrules in the data (690 problems) have no code in the public
  repository, so FMRA covers the other 88 malrules, 4,301 problems;
- ``mra_{same,cross}_{answer_only,with_steps}``: from one problem the student got wrong (problem and wrong answer,
  plus the student's steps in ``with_steps``), predict the same student's answer on a target problem of the same or
  another template (gold: the target's malrule answer); 5,006 same-template and 7,700 cross-template pairs.

``steps`` chooses the student work shown in ``with_steps``: ``concise`` (default; the computation only) or ``verbose``
(the annotated trace, which also names the misconception). The paper does not say which it used.
"""

import csv
import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "malrulelib_benchmark.jsonl"

SOURCE_REVISION = "8ddedfb637405ae1dc7483b068e3df39b9b7b575"
SOURCE_SHA256 = {
    "data/raw_data.csv": "a4f3faf9bf0805914011f424b121805aac1cde421ddec460ae19450cf7b0e7cc",
    "data/experiment_pairs.csv": "5694c29cb5e4c8c50240fa1bae18aceecaf93c575d7ef25c8521a991a6a6e032",
}
EXPECTED_COUNTS = {
    "cra": 4991,
    "fmra": 4301,
    "mra_same_answer_only": 5006,
    "mra_same_with_steps": 5006,
    "mra_cross_answer_only": 7700,
    "mra_cross_with_steps": 7700,
}
PAIR_TYPES = {"same_template": "same", "cross_template": "cross"}


def _check_source(source_dir: Path) -> None:
    for name, expected in SOURCE_SHA256.items():
        path = source_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: clone https://github.com/sonkar-lab/malrulelib")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{path}: SHA-256 {digest} differs from revision {SOURCE_REVISION} ({expected})")


def _description(source_dir: Path, malrule_path: str) -> str:
    """D(m): the malrule class's own ``get_description()``."""
    module = importlib.import_module(malrule_path.replace("/", ".") + ".malrule_algorithm")
    base = importlib.import_module("utils").Malrule
    classes = [c for _, c in inspect.getmembers(module, inspect.isclass) if issubclass(c, base) and c is not base]
    if len(classes) != 1:
        raise ValueError(f"{malrule_path}: expected one Malrule class, found {len(classes)}")
    return classes[0]().get_description()


def _row(task: str, conversation: list[dict[str, str]], expected: str, contrast: str, **metadata: str) -> dict:
    return {
        "responses_create_params": {"input": conversation},
        "expected_answer": expected,
        "contrast_answer": contrast,
        "task": task,
        **metadata,
    }


def prepare(source_dir: str | None = None, steps: str = "concise", output: Path = OUTPUT_FPATH) -> Path:
    if not source_dir:
        raise ValueError("set +prepare_script_args.source_dir=<local clone of sonkar-lab/malrulelib>")
    if steps not in ("concise", "verbose"):
        raise ValueError(f"steps must be concise or verbose, not {steps!r}")
    source = Path(source_dir).resolve()
    _check_source(source)
    modules_before = set(sys.modules)
    sys.path.insert(0, str(source))
    try:
        solve = importlib.import_module("prompts.solve_simple").build_conversation
        forward = importlib.import_module("prompts.forward_predict_with_description").build_conversation
        predict = importlib.import_module("prompts.malrule_predict_student_answer").build_conversation
        with (source / "data" / "raw_data.csv").open(encoding="utf-8", newline="") as f:
            problems = list(csv.DictReader(f))
        with (source / "data" / "experiment_pairs.csv").open(encoding="utf-8", newline="") as f:
            pairs = list(csv.DictReader(f))
        descriptions = {
            path: _description(source, path)
            for path in {p["malrule_path"] for p in problems}
            if (source / path / "malrule_algorithm.py").is_file()
        }
    finally:
        sys.path.remove(str(source))
        clone_roots = {path.stem for path in source.iterdir()}  # `utils`, `prompts`, `malrules`, ...
        for name in set(sys.modules) - modules_before:
            if name.split(".")[0] in clone_roots:
                del sys.modules[name]

    rows = []
    for p in problems:
        meta = {"malrule_id": p["malrule_id"], "category": p["category"], "item_id": p["problem_hash"]}
        rows.append(_row("cra", solve(problem=p["problem_text"]), p["correct_answer"], p["malrule_answer"], **meta))
    for p in problems:
        if p["malrule_path"] not in descriptions:
            continue
        meta = {"malrule_id": p["malrule_id"], "category": p["category"], "item_id": p["problem_hash"]}
        conversation = forward(problem=p["problem_text"], malrule_description=descriptions[p["malrule_path"]])
        rows.append(_row("fmra", conversation, p["malrule_answer"], p["correct_answer"], **meta))
    for with_steps in (False, True):
        for q in pairs:
            task = f"mra_{PAIR_TYPES[q['experiment_type']]}_{'with_steps' if with_steps else 'answer_only'}"
            conversation = predict(
                source_problem=q["source_problem"],
                source_student_answer=q["source_malrule_answer"],
                target_problem=q["target_problem"],
                source_steps=q[f"source_malrule_steps_{steps}"] if with_steps else None,
            )
            meta = {"malrule_id": q["malrule_id"], "category": q["malrule_id"].split(".")[0], "item_id": q["pair_id"]}
            rows.append(_row(task, conversation, q["target_malrule_answer"], q["target_correct_answer"], **meta))

    counts = {task: sum(r["task"] == task for r in rows) for task in EXPECTED_COUNTS}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"row counts {counts} differ from the paper's {EXPECTED_COUNTS}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output


if __name__ == "__main__":
    print(prepare(*sys.argv[1:2]))
