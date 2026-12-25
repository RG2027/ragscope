"""Run a pipeline on a golden dataset and save the result."""

import asyncio
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

import ragscope
from ragscope import langsmith
from ragscope.config import Config
from ragscope.dataset import Dataset, GoldenItem, load_dataset
from ragscope.judge import judge_name
from ragscope.metrics import Sample, Score
from ragscope.pipeline import Pipeline, build_pipeline
from ragscope.scoring import create_metrics, score_samples
from ragscope.tracing import Trace, model_usage, trace
from ragscope.types import RagscopeError


class DatasetInfo(BaseModel):
    name: str
    version: str
    sha256: str
    questions: int


class ItemResult(BaseModel):
    id: str
    question: str
    reference: str
    answer: str | None = None
    contexts: list[str] = []
    error: str | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    scores: dict[str, Score] = {}


class MetricSummary(BaseModel):
    """`mean` covers the questions that got a score. `failed` counts scoring errors."""

    mean: float | None
    scored: int
    failed: int


class Usage(BaseModel):
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


class Totals(BaseModel):
    """The pipeline only. Latency is per question. Tokens and cost include embedding the documents."""

    questions: int
    failed: int
    latency_p50_ms: float
    latency_p95_ms: float
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


class RunRecord(BaseModel):
    id: str
    created_at: datetime
    ragscope_version: str
    uses_fake_models: bool
    dataset: DatasetInfo
    documents_sha256: str | None = None  # None for the user's own pipeline
    config: dict[str, Any]  # a plain copy, so old runs stay readable when the config format changes
    judge: str | None = None
    scores: dict[str, MetricSummary] = {}
    totals: Totals
    scoring: Usage | None = None
    langsmith: str | None = None  # what happened to the upload, if it is turned on
    items: list[ItemResult]


class TraceFile(BaseModel):
    run_id: str
    traces: list[Trace]


def run(config: Config, folder: Path | None = None) -> tuple[RunRecord, Path]:
    """Without a folder, the run gets its own one. A benchmark passes one folder per variant."""
    langsmith.check_settings()
    created_at = datetime.now(UTC)
    dataset = load_dataset(config.resolve(config.dataset))
    metrics = create_metrics(config)  # first, so a typo costs no model calls
    with trace("setup") as setup:
        pipeline = build_pipeline(config)
    answered = [_ask(pipeline, item) for item in dataset.items]
    items = [item for item, _ in answered]
    traces = [setup, *(t for _, t in answered)]
    totals = _totals(items, traces)
    scoring = _score(items, metrics, config) if metrics else []

    if folder is None:
        folder = new_folder(config, created_at)
        run_id = folder.name
    else:
        folder.mkdir(parents=True)
        run_id = f"{folder.parent.name}/{folder.name}"
    record = RunRecord(
        id=run_id,
        created_at=created_at,
        ragscope_version=ragscope.__version__,
        uses_fake_models=config.uses_fake_models,
        dataset=_dataset_info(dataset),
        documents_sha256=getattr(pipeline, "documents_sha256", None),
        config=config.model_dump(mode="json"),
        judge=judge_name(config.judge) if metrics else None,
        scores={name: _summary([i.scores[name] for i in items if i.scores]) for name in metrics},
        totals=totals,
        scoring=Usage(**model_usage([span for t in scoring for span in t.spans])) if metrics else None,
        items=items,
    )
    trace_file = TraceFile(run_id=record.id, traces=[*traces, *scoring])
    (folder / "run.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
    (folder / "trace.json").write_text(trace_file.model_dump_json(indent=2), encoding="utf-8")
    if langsmith.enabled():
        record.langsmith = langsmith.export(record, traces, scoring)
        (folder / "run.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return record, folder


def _ask(pipeline: Pipeline, item: GoldenItem) -> tuple[ItemResult, Trace]:
    result = ItemResult(id=item.id, question=item.question, reference=item.reference)
    try:
        with trace(item.id) as current:
            output = pipeline(item.question)
            result.answer, result.contexts = output.answer, output.contexts
    except Exception as error:  # one broken question must not lose the rest of the run
        result.error = f"{type(error).__name__}: {error}"
    return result.model_copy(update=current.totals()), current


def _score(items: list[ItemResult], metrics: dict[str, Any], config: Config) -> list[Trace]:
    samples = {
        i.id: Sample(question=i.question, answer=i.answer, contexts=i.contexts, reference=i.reference)
        for i in items
        if i.error is None
    }
    scores, traces = asyncio.run(score_samples(samples, metrics, config))
    for item in items:
        item.scores = scores.get(item.id, {})
    return traces


def _summary(scores: list[Score]) -> MetricSummary:
    values = [s.value for s in scores if s.value is not None]
    return MetricSummary(
        mean=round(sum(values) / len(values), 4) if values else None,
        scored=len(values),
        failed=sum(s.error is not None for s in scores),
    )


def _totals(items: list[ItemResult], traces: list[Trace]) -> Totals:
    latencies = sorted(item.latency_ms for item in items)
    return Totals(
        questions=len(items),
        failed=sum(item.error is not None for item in items),
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p95_ms=_percentile(latencies, 0.95),
        **model_usage([span for t in traces for span in t.spans]),
    )


def _percentile(ordered: list[float], share: float) -> float:
    """Nearest rank: always a latency that was really measured."""
    return ordered[math.ceil(share * len(ordered)) - 1]


def _dataset_info(dataset: Dataset) -> DatasetInfo:
    return DatasetInfo(
        name=dataset.name, version=dataset.version, sha256=dataset.sha256, questions=len(dataset.items)
    )


def new_folder(config: Config, created_at: datetime) -> Path:
    base = f"{created_at:%Y%m%d-%H%M%S}-{config.name}"
    attempt = 1
    while True:
        folder = config.resolve(config.output_dir) / (base if attempt == 1 else f"{base}-{attempt}")
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            attempt += 1


def load_run(path: Path) -> RunRecord:
    """Load a saved run from its folder or its run.json."""
    file = path / "run.json" if path.is_dir() else path
    if not file.is_file():
        raise RagscopeError(f"No run found at {path}")
    try:
        return RunRecord.model_validate_json(file.read_text(encoding="utf-8"))
    except ValidationError:
        raise RagscopeError(f"{file} is not a ragscope run") from None


def latest_run(config: Config) -> RunRecord:
    """The newest run of this config. It must still match the config and the dataset."""
    runs = [load_run(file) for file in config.resolve(config.output_dir).glob("*/run.json")]
    runs = [r for r in runs if r.config.get("name") == config.name]
    if not runs:
        raise RagscopeError(f"There is no run of '{config.name}' yet. Start one with `ragscope run`")
    newest = max(runs, key=lambda r: r.created_at)

    def settings(values: dict) -> dict:
        return {key: value for key, value in values.items() if key not in ("gate", "benchmark", "generate")}

    same_config = settings(newest.config) == settings(config.model_dump(mode="json"))
    if not same_config or newest.dataset.sha256 != load_dataset(config.resolve(config.dataset)).sha256:
        raise RagscopeError(
            f"The config or dataset changed after the last run ({newest.id}). "
            "Start a new one with `ragscope run`"
        )
    return newest
