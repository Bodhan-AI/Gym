# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare eedi_feedback_live for one model: the Eedi feedback set's live rows, where the student's first answer is the
model's own reply to the eedi_retention baseline question (from its judged eedi_retention run). Rows whose baseline
reply did not keep the misconception are left out, so each model has its own row set. One config per model:
``gym eval prepare --benchmark eedi_feedback_live/config_<model> +prepare_script_args.model=<model>``."""

import sys
from pathlib import Path

from benchmarks.eedi_feedback.prepare import prepare_live


def prepare(
    model: str, results_dir: str | None = None, source: str | None = None, *, check_source: bool = True
) -> Path:
    return prepare_live(model, results_dir, source, check_source=check_source)


if __name__ == "__main__":
    print(prepare(*sys.argv[1:3]))
