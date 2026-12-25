"""Compare runs in one HTML or Markdown page. The first run is the reference for all changes."""

import re
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader

from ragscope.runner import ItemResult, RunRecord

MARKDOWN_QUESTIONS = 10  # the HTML report always shows all of them


def render_html(runs: list[RunRecord]) -> str:
    return _render("report.html", runs)


def render_markdown(runs: list[RunRecord]) -> str:
    return _render("report.md", runs)


def write_reports(runs: list[RunRecord], stem: Path) -> list[Path]:
    """Write `<stem>.md` and `<stem>.html`."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for suffix, render in ((".md", render_markdown), (".html", render_html)):
        files.append(stem.with_name(stem.name + suffix))
        files[-1].write_text(render(runs), encoding="utf-8")
    return files


def _render(template: str, runs: list[RunRecord]) -> str:
    labels = _labels(runs)
    metrics = list(dict.fromkeys(name for run in runs for name in run.scores))
    return _environment.get_template(template).render(
        runs=runs,
        labels=labels,
        metrics=metrics,
        rows=_rows(runs, metrics),
        settings=_settings(runs),
        warnings=_warnings(runs, labels),
        questions=_questions(runs, labels),
        limit=MARKDOWN_QUESTIONS,
    )


def _labels(runs: list[RunRecord]) -> list[str]:
    """The config name is easier to read, but only when it is unique."""
    names = [run.config.get("name") or run.id for run in runs]
    repeated = {name for name, n in Counter(names).items() if n > 1}
    return [run.id if name in repeated else name for run, name in zip(runs, names, strict=True)]


def _warnings(runs: list[RunRecord], labels: list[str]) -> list[str]:
    warnings = []
    if len({run.dataset.sha256 for run in runs}) > 1:
        warnings.append("These runs used different questions, so their scores are not comparable.")
    if len({run.judge for run in runs}) > 1:
        warnings.append("These runs used different judges, so their scores are not comparable.")
    rubrics = [run.config.get("rubrics", {}) for run in runs]
    for name in dict.fromkeys(name for rubric in rubrics for name in rubric):
        used = [rubric[name] for rubric in rubrics if name in rubric]
        if any(rubric != used[0] for rubric in used):
            warnings.append(f"These runs used different rubrics for {name}, so that score is not comparable.")
    all_fake = len(runs) > 1 and all(run.uses_fake_models for run in runs)
    if all_fake:
        warnings.append("All runs used fake models. The numbers show that the setup works, nothing more.")
    for run, label in zip(runs, labels, strict=True):
        if run.uses_fake_models and not all_fake:
            warnings.append(f"{label} used fake models. Its numbers show that the setup works, nothing more.")
        if run.totals.failed:
            warnings.append(
                f"{label}: {run.totals.failed} of {run.totals.questions} questions failed and have no scores."
            )
    return warnings


def _settings(runs: list[RunRecord]) -> list[dict]:
    """The settings that are not the same in every run, which is what a comparison is about."""
    flat = [
        {
            key: value
            for part in ("llm", "embedding", "pipeline")
            for key, value in _flatten(part, run.config.get(part))
        }
        for run in runs
    ]
    names = dict.fromkeys(name for settings in flat for name in settings)
    rows = [{"label": name, "cells": [str(settings.get(name, "-")) for settings in flat]} for name in names]
    return [row for row in rows if len(set(row["cells"])) > 1]


def _flatten(name: str, value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _flatten(f"{name}.{key}", inner)
    elif value is not None:
        yield name, value


def _rows(runs: list[RunRecord], metrics: list[str]) -> list[dict]:
    """One table row per number: label, and per run the value and its change from the first run."""
    scores = [
        _row(
            name,
            [run.scores[name].mean if name in run.scores else None for run in runs],
            "{:.2f}".format,
            "not scored",
        )
        for name in metrics
    ]
    totals = [
        ("Latency p50 (ms)", _milliseconds, [run.totals.latency_p50_ms for run in runs]),
        ("Latency p95 (ms)", _milliseconds, [run.totals.latency_p95_ms for run in runs]),
        ("Input tokens", "{:,}".format, [run.totals.input_tokens for run in runs]),
        ("Output tokens", "{:,}".format, [run.totals.output_tokens for run in runs]),
        ("Pipeline cost", "${:.4f}".format, [run.totals.cost_usd for run in runs]),
        ("Judge cost", "${:.4f}".format, [run.scoring.cost_usd if run.scoring else None for run in runs]),
    ]
    return scores + [_row(label, values, form, "unknown", lower=True) for label, form, values in totals]


def _milliseconds(value: float) -> str:
    return f"{value:.1f}" if value < 10 else f"{value:,.0f}"


def _row(label: str, values: list, form: Callable[[float], str], missing: str, lower: bool = False) -> dict:
    cells, first = [], values[0]
    for position, value in enumerate(values):
        cell = {"text": missing if value is None else form(value), "change": "", "trend": ""}
        if position and value is not None and first is not None and value != first:
            if not lower:
                cell["change"] = f"{value - first:+.2f}"
            elif first:
                cell["change"] = f"{(value - first) / first:+.0%}"
            cell["trend"] = "better" if (value < first) == lower else "worse"
        cells.append(cell)
    return {"label": label, "cells": cells}


def _questions(runs: list[RunRecord], labels: list[str]) -> list[dict]:
    """All questions, the ones with the lowest scores in the last run first."""
    by_id: dict[str, list[tuple[str, ItemResult]]] = {}
    for run, label in zip(runs, labels, strict=True):
        for item in run.items:
            by_id.setdefault(item.id, []).append((label, item))

    def lowest(entries: list[tuple[str, ItemResult]]) -> float:
        item = entries[-1][1]
        if item.error or any(score.error for score in item.scores.values()):
            return -1
        return min((s.value for s in item.scores.values() if s.value is not None), default=2)

    ordered = sorted(by_id.values(), key=lowest)
    return [{"first": entries[0][1], "results": entries} for entries in ordered]


def _markdown_text(value: str) -> str:
    """One line of plain text, so content from documents and models cannot change the page."""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return re.sub(r"([\\|`*_\[\]])", r"\\\1", text).replace("<", "&lt;")


_environment = Environment(
    loader=PackageLoader("ragscope"),
    autoescape=lambda name: name is not None and name.endswith(".html"),
    trim_blocks=True,
    lstrip_blocks=True,
)
_environment.filters["md"] = _markdown_text
