# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grading fields for NEET-UG / JEE-Main / JEE-Advanced rows, carried inside verifier_metadata."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


OPTION_LETTERS = ("A", "B", "C", "D")
QuestionType = Literal["mcq", "msq", "nat"]
ImageSubset = Literal["text_only", "with_image"]
DifficultyTier = Literal["hard", "standard"]


def _field(**kwargs):
    return Field(json_schema_extra={"legacy_location": "verifier_metadata"}, **kwargs)


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = _field(description="<language>/<question_id>; unique within one prepared file")
    question_id: str = _field(description="Source question id, e.g. JEEA-0001; shared by all languages")
    exam: str = _field()
    language: str = _field(description="Source column prefix, e.g. english, hindi")
    subject: str | None = _field(default=None, description="NEET / JEE subject, e.g. Physics")
    domain: str | None = _field(default=None, description="Indic Compete Bench domain, e.g. Civil engg.")
    difficulty_tier: DifficultyTier | None = _field(
        default=None, description="Indic Compete Bench: hard when the question is also in ICB-Hard, else standard"
    )
    year: str | None = _field(default=None)
    question_type: QuestionType = _field(
        description="mcq: exactly one correct option; msq: one or more; nat: numerical answer"
    )
    image_subset: ImageSubset = _field(description="with_image when the question or an option carries an image")
    expected_options: list[str] | None = _field(
        default=None, description="Sorted correct option letters (mcq / msq only)"
    )
    answer_min: float | None = _field(default=None, allow_inf_nan=False, description="NAT accepted range, inclusive")
    answer_max: float | None = _field(default=None, allow_inf_nan=False, description="NAT accepted range, inclusive")

    @model_validator(mode="after")
    def validate_answer(self) -> Self:
        if self.question_type == "nat":
            if self.answer_min is None or self.answer_max is None:
                raise ValueError("nat rows need answer_min and answer_max")
            if self.answer_min > self.answer_max:
                raise ValueError("nat answer_min must be <= answer_max")
            if self.expected_options is not None:
                raise ValueError("nat rows must not carry expected_options")
            return self
        options = self.expected_options or []
        if not options or any(letter not in OPTION_LETTERS for letter in options):
            raise ValueError("mcq/msq rows need expected_options drawn from A-D")
        if options != sorted(set(options)):
            raise ValueError("expected_options must be sorted and unique")
        if self.question_type == "mcq" and len(options) != 1:
            raise ValueError("mcq rows have exactly one correct option")
        if self.answer_min is not None or self.answer_max is not None:
            raise ValueError("mcq/msq rows must not carry a numeric answer range")
        return self
