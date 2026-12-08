# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grading fields for EDUMATH rows, carried inside verifier_metadata.

One row asks the policy to write one new math word problem (question and solution) for one Virginia SOL substandard
(grades 3-5), with up to 8 STEM problems as examples in the prompt. In the ``interests`` variant the problem must also
be about a given student-interest topic. There is no reference answer: a grader model judges the problem.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


Variant = Literal["standard", "interests"]


def _field(*, consumed_by: tuple[str, ...] = ("provenance",), **kwargs: Any) -> Any:
    extra = {"legacy_location": "verifier_metadata", "consumed_by": list(consumed_by)}
    return Field(json_schema_extra=extra, **kwargs)


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = _field(description="<variant>/<substandard_id>/<draw>; unique per file")
    variant: Variant = _field(
        consumed_by=("verify",), description="interests adds the topic grader and the topic requirement"
    )
    draw: int = _field(
        ge=0, description="Draw number for this substandard (0-29); the same draw has the same examples"
    )
    grade: int = _field(consumed_by=("verify",), description="Grade level (3, 4 or 5), shown to the grader")
    standard: str = _field(
        description="Virginia SOL standard code, for example 5.CE.1 (shared by several substandards)"
    )
    substandard_id: str = _field(description="Standard code plus the substandard's item letters, for example 5.CE.1bc")
    substandard: str = _field(description="The substandard's full text, as in STEM's substandard column")
    math_topic: str = _field(
        consumed_by=("verify",), description="The math topic(s) shown to the policy and the grader (STEM math_topic)"
    )
    example_questions: list[str] = _field(
        consumed_by=("verify",),
        min_length=1,
        description="The questions of the STEM examples in this row's prompt; the copy check compares against them",
    )
    example_source_rows: list[int] = _field(description="0-based row positions of those examples in STEM's stem.csv")
    topic: str | None = _field(
        default=None, consumed_by=("verify",), description="Student-interest topic (interests variant only)"
    )
