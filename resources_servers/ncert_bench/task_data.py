# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grading fields for NCERT-Bench rows (text and vision), carried inside verifier_metadata.

One row is one source question in one language. Question images are not repeated here: the judge reads them from
the ``input_image`` parts of the policy's user message.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def _field(*, consumed_by: tuple[str, ...] = ("provenance",), **kwargs: Any) -> Any:
    extra = {"legacy_location": "verifier_metadata", "consumed_by": list(consumed_by)}
    return Field(json_schema_extra=extra, **kwargs)


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = _field(
        description="<language>/<source_id>, with a ~N suffix for the Nth repeat of a source id; unique per file"
    )
    source_id: str = _field(description="Source dataset id; shared by every language of a question")
    language: str = _field(
        consumed_by=("metrics",),
        description="English for the source columns (which are Hindi for Hindi-medium rows), else the translation",
    )
    question: str = _field(
        consumed_by=("verify",), description="The question text shown to the policy, in this row's language"
    )
    reference: str = _field(
        consumed_by=("verify",),
        description="Source-language solution the judge grades against (may be empty, as in the source data)",
    )
    grade: str = _field(consumed_by=("metrics",), description="NCERT class, 6-12")
    subject: str = _field(consumed_by=("metrics",))
    question_type: str = _field(
        consumed_by=("metrics",),
        description="subjective, mcq, fill_in_the_blank or true_or_false (empty on a few source rows)",
    )
    num_images: int = _field(default=0, ge=0, description="Question images attached to the policy prompt")
