"""Decide whether a run is good enough: fixed thresholds, and the distance to a saved baseline."""

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from ragscope.config import GateConfig
from ragscope.runner import DatasetInfo, RunRecord
from ragscope.types import RagscopeError

TOLERANCE = 1e-9  # 0.80 - 0.75 is slightly more than 0.05 in floating point


class Baseline(BaseModel):
    """The scores to defend. Small on purpose, because it is committed to Git."""

    run_id: str
    created_at: datetime
    dataset: DatasetInfo
    judge: str | None
    rubrics: dict[str, Any] = {}
    scores: dict[str, float]

    @classmethod
    def from_run(cls, run: RunRecord) -> "Baseline":
        incomplete = [name for name, s in run.scores.items() if s.failed or s.mean is None]
        if run.totals.failed or incomplete or not run.scores:
            raise RagscopeError(
                f"Run {run.id} cannot be the baseline: "
                "every question must be answered and every metric scored"
            )
        return cls(
            run_id=run.id,
            created_at=run.created_at,
            dataset=run.dataset,
            judge=run.judge,
            rubrics=run.config.get("rubrics", {}),
            scores={name: s.mean for name, s in run.scores.items()},
        )


class Finding(BaseModel):
    passed: bool
    text: str


def load_baseline(path: Path) -> Baseline:
    try:
        return Baseline.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RagscopeError(f"Baseline not found: {path}. Create it with `ragscope baseline`") from None
    except ValidationError:
        raise RagscopeError(f"{path} is not a ragscope baseline") from None


def check(run: RunRecord, gate: GateConfig, baseline: Baseline | None = None) -> list[Finding]:
    """Failures come first, because a good mean must not hide questions that were left out of it."""
    findings = _check_complete(run)
    for name, threshold in gate.thresholds.items():
        summary = run.scores.get(name)
        if summary is None or summary.mean is None:
            findings.append(Finding(passed=False, text=f"{name} has no score, but needs {threshold:.3f}"))
            continue
        passed = summary.mean >= threshold - TOLERANCE
        sign = ">=" if passed else "<"
        text = f"{name} {summary.mean:.3f} {sign} threshold {threshold:.3f}"
        findings.append(Finding(passed=passed, text=text))
    if baseline is not None:
        findings += _check_baseline(run, baseline, gate.max_drop)
    return findings


def _check_complete(run: RunRecord) -> list[Finding]:
    findings = []
    if run.totals.failed:
        text = f"{run.totals.failed} of {run.totals.questions} questions got no answer"
        findings.append(Finding(passed=False, text=text))
    for name, summary in run.scores.items():
        if summary.failed:
            text = f"{name}: {summary.failed} answers could not be scored"
            findings.append(Finding(passed=False, text=text))
    return findings


def _check_baseline(run: RunRecord, baseline: Baseline, max_drop: float) -> list[Finding]:
    for what, now, then in [
        ("questions", run.dataset.sha256, baseline.dataset.sha256),
        ("judge", run.judge, baseline.judge),
    ]:
        if now != then:
            text = f"The {what} changed since the baseline. Save a new one with `ragscope baseline`"
            return [Finding(passed=False, text=text)]
    findings = []
    for name, before in baseline.scores.items():
        summary = run.scores.get(name)
        if summary is None or summary.mean is None:
            text = f"{name} is in the baseline ({before:.3f}) but has no score now"
            findings.append(Finding(passed=False, text=text))
            continue
        if run.config.get("rubrics", {}).get(name) != baseline.rubrics.get(name):
            text = f"The rubric {name} changed since the baseline. Save a new one with `ragscope baseline`"
            findings.append(Finding(passed=False, text=text))
            continue
        drop = before - summary.mean
        change = f"{0 - drop:+.3f}, allowed drop {max_drop:.3f}"
        text = f"{name} {summary.mean:.3f}, baseline {before:.3f} ({change})"
        findings.append(Finding(passed=drop <= max_drop + TOLERANCE, text=text))
    return findings
