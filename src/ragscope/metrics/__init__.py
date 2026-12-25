"""Metrics score one answer: `async score(sample: Sample, judge: Judge) -> Score`.

A metric that needs no model simply ignores `judge`.
"""

import math

from pydantic import BaseModel, field_validator


class Sample(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    reference: str


class Check(BaseModel):
    """One verdict behind a score, for example for a single statement or context."""

    passed: bool
    subject: str
    reason: str = ""


class Score(BaseModel):
    """`value` is None when there is nothing to score. `error` is set when scoring failed."""

    value: float | None = None
    reason: str = ""
    checks: list[Check] = []
    error: str | None = None

    @field_validator("value")
    @classmethod
    def _number_or_none(cls, value: float | None) -> float | None:
        return None if value is None or not math.isfinite(value) else round(value, 4)


NO_ANSWER = Score(value=0, reason="The answer is empty.")
