# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grading fields for TutorEval rows, carried inside verifier_metadata.

One row is one TutorEval question in one evaluation setting. The setting decides both the policy prompt and the judge
rubric: ``open_book`` shows the textbook chapter to the policy and to the judge, ``closed_book`` shows neither.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


Setting = Literal["open_book", "closed_book"]


def _field(*, consumed_by: tuple[str, ...] = ("provenance",), **kwargs: Any) -> Any:
    extra = {"legacy_location": "verifier_metadata", "consumed_by": list(consumed_by)}
    return Field(json_schema_extra=extra, **kwargs)


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = _field(description="<setting>/<source_index>; unique per file")
    source_index: int = _field(
        ge=0, description="Row position in the pinned source split; shared by a question's two settings"
    )
    setting: Setting = _field(
        consumed_by=("verify",), description="Selects the judge rubric (with or without chapter)"
    )
    question: str = _field(consumed_by=("verify",), description="The student's question, as shown to the policy")
    key_points: str = _field(consumed_by=("verify",), description="Expert-written key points the judge checks against")
    chapter: str = _field(
        default="", consumed_by=("verify",), description="Textbook chapter for the open-book rubric; empty when closed"
    )
    domain: str = _field(consumed_by=("metrics",))
    difficulty: str = _field(consumed_by=("metrics",), description="easy or hard, relative to the chapter's audience")
    closed_book: bool = _field(
        consumed_by=("metrics",), description="The question can be understood without the chapter"
    )
    answer_in_chapter: bool = _field(consumed_by=("metrics",))
    misleading_question: bool = _field(consumed_by=("metrics",), description="False assumptions or overconfident tone")
    path_to_chapter: str = _field(description="LibreTexts path of the chapter (TextbookChapters dataset)")
