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
    not_run: dict[str, str] = {}  # variant name -> why it was not started


class Budget:
    """Stops a benchmark before a run that would probably cost more than what is left."""

    def __init__(self, max_cost: float, expected: dict[str, float | None]):
        self._max_cost, self._expected = max_cost, expected
        self._spent = self._planned = 0.0

    def allows(self, name: str) -> bool:
        # If the runs so far were more expensive than expected, the next one will be, too.
        factor = max(1.0, self._spent / self._planned) if self._planned else 1.0
        return self._spent + (self._expected[name] or 0) * factor <= self._max_cost + 1e-9

    def add(self, name: str, cost: float | None) -> None:
        """An unknown cost counts as the expected one."""
        expected = self._expected[name] or 0
        self._planned += expected
        self._spent += expected if cost is None else cost


def run_cost(record: RunRecord) -> float | None:
    """Pipeline and judge together."""
    costs = [record.totals.cost_usd, *([record.scoring.cost_usd] if record.scoring else [])]
    return None if None in costs else sum(costs)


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


def run_benchmark(
    config: Config,
    progress: Callable[[str], None] = lambda _: None,
    base: RunRecord | None = None,
    budget: Budget | None = None,
) -> BenchmarkResult:
    """Run the base and all variants. A saved run can be given as `base`, then it is not run again."""
    configs = variant_configs(config)
    if base:
        del configs[BASE]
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
    runs, errors, not_run = [], {}, {}
    for number, (name, variant) in enumerate(configs.items(), start=1):
        if budget and BASE in errors:
            not_run[name] = "the base run failed, so there is nothing to compare with"
            continue
        if budget and not budget.allows(name):
            not_run[name] = "it would go over the cost limit"
            continue
        progress(f"Running {name} ({number} of {len(configs)}), {questions} questions")
        try:
            record, saved_to = run(variant, folder / name)
        except Exception as error:  # results that were already paid for must not be lost
            errors[name] = (
                str(error) if isinstance(error, RagscopeError) else f"{type(error).__name__}: {error}"
            )
            if budget:
                budget.add(name, None)
            continue
        write_reports([record], saved_to / "report")
        runs.append(record)
        if budget:
            budget.add(name, run_cost(record))
    if runs:
        write_reports([base, *runs] if base else runs, folder / "comparison")
    return BenchmarkResult(folder=folder, runs=runs, errors=errors, not_run=not_run)
