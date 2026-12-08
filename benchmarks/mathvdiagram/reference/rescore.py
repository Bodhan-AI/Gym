# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-score the paper models' stored renders with this benchmark's scorer, for corrected reference numbers.

The ``full`` config of mathdiagrams/MathVisionBenchmark@1d70fe8 holds every render the paper's 11 models produced
(28,589 rows, compiled with the authors' code) and the authors' metrics. This script scores each render again with
``resources_servers.mathvdiagram.metrics`` (white background, rendered image matched to the reference size) and
writes one CSV row per render with both the stored and the new metrics. ``summarize`` then builds the reference table.

Run with the mathvdiagram server venv (it has torch, piq and transformers):

    python benchmarks/mathvdiagram/reference/rescore.py score HF_FULL_DIR OUT_DIR --shard I --num-shards N
    python benchmarks/mathvdiagram/reference/rescore.py summarize OUT_DIR GROUND_TRUTH_PARQUET COMMON_SUBSET_DIR
"""

import argparse
import csv
import glob
import json
from pathlib import Path


EXPECTED_PROMPTS = 2920
METRICS = ("clip_sim", "dists", "edge_iou", "edge_f1")
WORST = {"clip_sim": 0.0, "dists": 1.0, "edge_iou": 0.0, "edge_f1": 0.0}
CODE_MODELS = (
    "claude-opus-4.6",
    "deepseek-r1",
    "deepseek-v3",
    "gemini-3.1-pro",
    "gpt-5.4",
    "gpt-oss",
    "kimi-k2.5",
    "llama-4-maverick",
    "qwen3.5-35b",
)


def score(full_dir: Path, out_dir: Path, shard: int, num_shards: int, threads: int) -> Path:
    import pyarrow.parquet as pq

    from resources_servers.mathvdiagram.metrics import ImageScorer

    scorer = ImageScorer(
        clip_model="openai/clip-vit-base-patch32",
        clip_revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        torch_threads=threads,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"rescored-{shard:03d}-of-{num_shards:03d}.csv"
    groups = [
        (path, group)
        for path in sorted(glob.glob(str(full_dir / "*.parquet")))
        for group in range(pq.ParquetFile(path).num_row_groups)
    ]
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "image_id",
                "code_language",
                *(f"stored_{m}" for m in METRICS),
                *METRICS,
                "edge_precision",
                "edge_recall",
            ]
        )
        for index, (path, group) in enumerate(groups):
            if index % num_shards != shard:
                continue
            for row in pq.ParquetFile(path).read_row_group(group).to_pylist():
                scores = scorer.score(row["generated_image"]["bytes"], row["ground_truth_image"]["bytes"])
                writer.writerow(
                    [row["model"], row["image_id"], row["code_language"], *(row[m] for m in METRICS)]
                    + [scores[m] for m in (*METRICS, "edge_precision", "edge_recall")]
                )
            handle.flush()
    return output


def summarize(out_dir: Path, ground_truth: Path, common_dir: Path) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq

    rows = pd.concat([pd.read_csv(path, dtype={"image_id": str}) for path in sorted(out_dir.glob("rescored-*.csv"))])
    prompts = set(pq.read_table(ground_truth, columns=["image_id"]).column("image_id").to_pylist())
    common = set()
    for path in sorted(common_dir.glob("*.parquet")):
        common.update(pq.read_table(path, columns=["image_id"]).column("image_id").to_pylist())
    assert len(prompts) == EXPECTED_PROMPTS and len(common) == 1068
    assert set(rows.image_id) <= prompts, "the full config has rows outside the 2,920 prompts"
    assert not rows.duplicated(["model", "image_id"]).any()

    table = {}
    for model, group in rows.groupby("model"):
        entry = {"compiled": len(group), "compile_rate": 100.0 * len(group) / EXPECTED_PROMPTS}
        for metric in METRICS:
            entry[f"stored_{metric}"] = group[f"stored_{metric}"].mean()
            entry[metric] = group[metric].mean()
            entry[f"{metric}_all"] = (
                group[metric].sum() + WORST[metric] * (EXPECTED_PROMPTS - len(group))
            ) / EXPECTED_PROMPTS
        subset = group[group.image_id.isin(common)]
        entry["common_subset_rows"] = len(subset)
        for metric in METRICS:
            entry[f"common_subset/stored_{metric}"] = subset[f"stored_{metric}"].mean()
            entry[f"common_subset/{metric}"] = subset[metric].mean()
        entry["code_model"] = model in CODE_MODELS
        table[model] = {key: (round(value, 4) if isinstance(value, float) else value) for key, value in entry.items()}
    (out_dir / "reference_scores.json").write_text(json.dumps(table, indent=2))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("score")
    run.add_argument("full_dir", type=Path)
    run.add_argument("out_dir", type=Path)
    run.add_argument("--shard", type=int, default=0)
    run.add_argument("--num-shards", type=int, default=1)
    run.add_argument("--threads", type=int, default=2)
    report = commands.add_parser("summarize")
    report.add_argument("out_dir", type=Path)
    report.add_argument("ground_truth", type=Path)
    report.add_argument("common_dir", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        print(score(args.full_dir, args.out_dir, args.shard, args.num_shards, args.threads))
    else:
        print(json.dumps(summarize(args.out_dir, args.ground_truth, args.common_dir), indent=2))


if __name__ == "__main__":
    main()
