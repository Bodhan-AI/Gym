# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grading fields for Math2Visual rows, carried inside verifier_metadata."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


Variant = Literal["expr", "noexpr"]


def _field(*, consumed_by: tuple[str, ...] = ("provenance",), **kwargs: Any) -> Any:
    extra = {"legacy_location": "verifier_metadata", "consumed_by": list(consumed_by)}
    return Field(json_schema_extra=extra, **kwargs)


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = _field(description="<variant>/<source_id>; unique per file")
    source_id: str = _field(description="The dataset's ID, e.g. nluds-0001")
    variant: Variant = _field(description="expr: the prompt includes the solution expression; noexpr: it does not")
    question: str = _field(consumed_by=("verify",), description="full-question: the math word problem")
    formula: str = _field(description="Formula: the solution expression, e.g. 7+2=9")
    answer: str = _field(description="Answer, e.g. '9 (apples)'")
    gold_visual_language: str = _field(consumed_by=("verify",), description="visual_language: the annotated VL")
    gold_image: str | None = _field(
        default=None,
        consumed_by=("verify",),
        description="The dataset's Formal visual as a PNG data URL; the grader's reference image",
    )
    grade: str = _field(consumed_by=("metrics",), description="ASDiv grade level: 1, 2 or 3")
    solution_type: str = _field(consumed_by=("metrics",), description="ASDiv Solution-Type, e.g. Addition")
    top_operation: str = _field(consumed_by=("metrics",), description="Top-level operation of the gold VL")
    num_operations: str = _field(consumed_by=("metrics",), description="Operations in the gold VL: 1, 2 or 3+")
    gold_defects: list[str] = _field(
        default_factory=list,
        description="Known problems in the gold VL: unbalanced_brackets, no_top_result, empty_result_quantity",
    )
