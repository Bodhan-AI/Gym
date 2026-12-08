# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grading fields for FERMAT rows, carried inside verifier_metadata.

One row is one handwritten solution image in one task: error detection (``ed``), error localization (``el``) or
error correction (``ec``). The image itself is not repeated here: it travels in the policy prompt as an
``input_image`` part, and the grader reads it from there.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


Task = Literal["ed", "el", "ec"]
TASKS: tuple[Task, ...] = ("ed", "el", "ec")


def _field(*, consumed_by: tuple[str, ...] = ("provenance",), **kwargs: Any) -> Any:
    extra = {"legacy_location": "verifier_metadata", "consumed_by": list(consumed_by)}
    return Field(json_schema_extra=extra, **kwargs)


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = _field(description="<task>/<source_id>; unique per file")
    task: Task = _field(consumed_by=("verify",), description="ed, el or ec: selects the parser and the grader rubric")
    source_id: str = _field(description="The dataset's new_custom_id (img_<img_id>_pert_<perturbation_id>)")
    img_id: int = _field(description="Source problem id; shared by the perturbations of one problem")
    annot_id: int = _field(description="Annotator who wrote the handwritten solution")
    has_error: bool = _field(
        consumed_by=("verify", "metrics"),
        description="Ground truth for ED; False only for superficial perturbations, which leave the answer correct",
    )
    question: str = _field(consumed_by=("verify",), description="orig_q: the question in LaTeX")
    original_answer: str = _field(consumed_by=("verify",), description="orig_a: the correct (gold) solution in LaTeX")
    erroneous_answer: str = _field(
        consumed_by=("verify",),
        description="pert_a: the perturbed solution in the image, in LaTeX, perturbed spans in \\textcolor{red}{...}",
    )
    perturbation_reasoning: str = _field(
        consumed_by=("verify",), description="pert_reasoning: what was perturbed; the EL grader's GT error location"
    )
    perturbation_id: str = _field(description="Perturbation code, e.g. 1.5 (paper Table 2)")
    perturbation: str = _field(consumed_by=("metrics",), description="Perturbation type, e.g. copy_error")
    error_axis: str = _field(consumed_by=("metrics",), description="CO, CP, NO, PR or SU (paper Section 3.2)")
    domain: str = _field(consumed_by=("metrics",), description="domain_code: alg, apt, art, clc, mgm, pst or trg")
    subdomain: str = _field(description="subdomain_code")
    grade: str = _field(consumed_by=("metrics",), description="c07-c12, or c00 for grade-agnostic")
    mcq: bool = _field(consumed_by=("metrics",), description="Multiple-choice question with a free-form explanation")
    legible: bool = _field(consumed_by=("metrics",), description="handwriting_style: True when legible")
    good_image_quality: bool = _field(
        consumed_by=("metrics",), description="image_quality: False for illumination, shadow, blur or contrast issues"
    )
    rotation: str = _field(consumed_by=("metrics",), description="default, left, right or upside_down")
    is_table: bool = _field(description="The solution contains a table")
