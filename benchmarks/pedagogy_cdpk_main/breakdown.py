# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-category accuracy for pedagogy_cdpk_main rollouts, computed offline without model inference.

The mcqa resources server reports only overall metrics. This joins each rollout to its materialized input on
``_ng_task_index`` and groups by the row metadata written by ``prepare.py``:

    python -m benchmarks.pedagogy_cdpk_main.breakdown --rollouts results/pedagogy_cdpk_main/rollouts.jsonl

Masked or failed rollouts (infrastructure faults) are left out of every count and reported separately. A rollout
with no extracted answer counts as wrong and as "no answer"; the paper excludes a model whose no-answer rate
exceeds 5%.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from benchmarks.pedagogy_cdpk_main.prepare import METADATA_FIELDS
from nemo_gym.rollouts import materialized_path_for


NO_ANSWER_THRESHOLD = 0.05
OVERALL = "overall"


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_breakdown(rollouts: list[dict], inputs: list[dict]) -> dict:
    """Return ``{field: {value: {"n", "accuracy", "no_answer"}}}`` plus run-level counts."""
    metadata_by_index = {row["_ng_task_index"]: row["metadata"] for row in inputs}
    groups: dict[str, dict[str, list[tuple[float, bool]]]] = defaultdict(lambda: defaultdict(list))
    excluded = 0
    seen_tasks = set()
    for rollout in rollouts:
        if rollout.get("mask_sample") or rollout.get("failure_kind") or "reward" not in rollout:
            excluded += 1
            continue
        task_index = rollout["_ng_task_index"]
        metadata = metadata_by_index[task_index]
        seen_tasks.add(task_index)
        outcome = (float(rollout["reward"]), rollout.get("extracted_answer") is None)
        groups[OVERALL][OVERALL].append(outcome)
        for field in METADATA_FIELDS:
            groups[field][str(metadata[field])].append(outcome)

    table = {
        field: {
            value: {
                "n": len(outcomes),
                "accuracy": sum(reward for reward, _ in outcomes) / len(outcomes),
                "no_answer": sum(no_answer for _, no_answer in outcomes) / len(outcomes),
            }
            for value, outcomes in sorted(values.items())
        }
        for field, values in groups.items()
    }
    return {
        "breakdown": table,
        "num_tasks": len(metadata_by_index),
        "num_tasks_scored": len(seen_tasks),
        "num_rollouts_excluded": excluded,
    }


def _print_report(result: dict) -> None:
    print(
        f"Tasks scored: {result['num_tasks_scored']}/{result['num_tasks']}; "
        f"rollouts excluded (masked/failed): {result['num_rollouts_excluded']}"
    )
    for field, values in result["breakdown"].items():
        print(f"\n| {field} | n | accuracy % | no answer % |\n|---|---|---|---|")
        for value, stats in values.items():
            print(f"| {value} | {stats['n']} | {100 * stats['accuracy']:.2f} | {100 * stats['no_answer']:.2f} |")
    overall = result["breakdown"].get(OVERALL, {}).get(OVERALL)
    if overall and overall["no_answer"] > NO_ANSWER_THRESHOLD:
        print(
            f"\nWARNING: no-answer rate {100 * overall['no_answer']:.2f}% exceeds the paper's "
            f"{100 * NO_ANSWER_THRESHOLD:.0f}% threshold for a valid result."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", type=Path, required=True, help="rollouts JSONL written by gym eval run")
    parser.add_argument("--inputs", type=Path, help="materialized inputs JSONL (default: beside --rollouts)")
    parser.add_argument("--output-json", type=Path, help="also write the breakdown as JSON")
    args = parser.parse_args()

    inputs_path = args.inputs or materialized_path_for(args.rollouts)
    result = compute_breakdown(_read_jsonl(args.rollouts), _read_jsonl(inputs_path))
    _print_report(result)
    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
