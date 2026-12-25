"""Run one config in several variants and compare them."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from ragscope import langsmith
from ragscope.config import Config, validate_config
from ragscope.dataset import load_dataset
from ragscope.pipeline import check_plugins
from ragscope.report import write_reports
from ragscope.runner import RunRecord, new_folder, run
from ragscope.scoring import create_metrics
from ragscope.types import RagscopeError

BASE = "base"
CHANGEABLE = ("llm", "embedding", "pipeline")


class BenchmarkResult(BaseModel):
    folder: Path
    runs: list[RunRecord]
    errors: dict[str, str]  # variant name -> why it has no run


def variant_configs(config: Config) -> dict[str, Config]:
    """The base config first, then one complete config per variant."""
    if config.benchmark is None:
        raise RagscopeError("This config has no `benchmark:` section with variants")
    # Only what the user set. The judge is part of it, so all variants are scored by the same models.
    base = config.model_dump(mode="json", exclude_unset=True, exclude={"benchmark", "gate"})
    configs = {}
    for name, changes in {BASE: {}, **config.benchmark.variants}.items():
        where = f"Benchmark variant '{name}'"
        if name == BASE and name in config.benchmark.variants:
            raise RagscopeError(f"{where}: this name is reserved for the config without changes")
        if name != BASE and not changes:
            raise RagscopeError(f"{where} changes nothing")
        if other := sorted(set(changes) - set(CHANGEABLE)):
            raise RagscopeError(f"{where} can only change {', '.join(CHANGEABLE)}, not {', '.join(other)}")
        merged = {**base, **changes, "name": name}
        if isinstance(changes.get("pipeline"), dict):
            merged["pipeline"] = {**base["pipeline"], **changes["pipeline"]}
        configs[name] = validate_config(merged, config.resolve("."), where)
    return configs


def run_benchmark(config: Config, progress: Callable[[str], None] = lambda _: None) -> BenchmarkResult:
    configs = variant_configs(config)
    # Everything that can be checked for free comes before the first model call.
    langsmith.check_settings()
    questions = len(load_dataset(config.resolve(config.dataset)).items)
    create_metrics(config)
    for name, variant in configs.items():
        try:
            check_plugins(variant)
        except RagscopeError as error:
            raise RagscopeError(f"Benchmark variant '{name}': {error}") from None

    folder = new_folder(config, datetime.now(UTC))
    runs, errors = [], {}
    for number, (name, variant) in enumerate(configs.items(), start=1):
        progress(f"Running {name} ({number} of {len(configs)}), {questions} questions")
        try:
            record, saved_to = run(variant, folder / name)
        except Exception as error:  # results that were already paid for must not be lost
            errors[name] = (
                str(error) if isinstance(error, RagscopeError) else f"{type(error).__name__}: {error}"
            )
            continue
        write_reports([record], saved_to / "report")
        runs.append(record)
    if runs:
        write_reports(runs, folder / "comparison")
    return BenchmarkResult(folder=folder, runs=runs, errors=errors)
