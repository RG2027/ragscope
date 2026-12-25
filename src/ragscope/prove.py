"""Find out if a suggestion helps: run it as a benchmark variant and compare every question with the base run.

`make_plan` is free and says what the runs will probably cost. Only `prove` calls the models.
"""

import importlib
from collections.abc import Callable
from math import comb

from pydantic import BaseModel

from ragscope.benchmark import BASE, Budget, run_benchmark, run_cost, variant_configs
from ragscope.config import BenchmarkConfig, Config, ModelConfig
from ragscope.diagnose import Comparison, DiagnosisResult, Suggestion, Trial, weak_scores
from ragscope.judge import judge_name
from ragscope.runner import ItemResult, RunRecord
from ragscope.suggest import MOST, chunker_setting
from ragscope.types import RagscopeError, install_hint

MAX_COST = 2.0  # USD
MAX_VARIANTS = 5
FEW_QUESTIONS = 30
LUCK = 0.05  # a result that chance alone gives more often than this gets a warning
# Calls of the judge per question. `context_precision` looks at every context on its own.
JUDGE_CALLS = {"faithfulness": 2, "answer_relevancy": 3, "context_recall": 1}


class PlannedRun(BaseModel):
    name: str
    change: str
    answers: int
    judge_calls: int  # at most
    cost_usd: float | None  # None: unknown


class Plan(BaseModel):
    runs: list[PlannedRun]
    base_again: str | None = None  # why the saved run cannot be the reference
    max_cost: float
    left_out: dict[str, str] = {}  # change -> reason
    notes: list[str] = []

    @property
    def cost_usd(self) -> float | None:
        costs = [run.cost_usd for run in self.runs]
        return None if None in costs else sum(costs)


def make_plan(result: DiagnosisResult, max_cost: float = MAX_COST, most: int = MAX_VARIANTS) -> Plan:
    source, plan = result._source, Plan(runs=[], max_cost=max_cost)
    suggestions = _best_first(result)
    if not suggestions:
        return plan
    config, record = source.config, source.record
    if not (config.metrics or config.rubrics):
        raise RagscopeError("Without `metrics:` or `rubrics:` in the config, new answers cannot be compared")
    if record.judge != judge_name(config.judge):
        plan.base_again = "its scores come from another judge"
    elif record.documents_sha256 not in (None, source.documents_sha256):
        plan.base_again = "the documents changed after it"
    elif record.documents_sha256 is None:
        plan.notes.append(
            "The saved run does not say which documents it used. If they changed since then, start a new run."
        )
    configs = variant_configs(_with(config, suggestions))
    if plan.base_again:
        plan.runs.append(_planned(BASE, "no change", config, source.record, config))
    has_local = _has_local_models()
    for suggestion in suggestions:
        run = _planned(suggestion.name, suggestion.change, configs[suggestion.name], source.record, config)
        if _needs_local_models(configs[suggestion.name]) and not has_local:
            plan.left_out[suggestion.name] = f"this needs {install_hint('local')}"
        elif len(plan.runs) - bool(plan.base_again) >= most:
            plan.left_out[suggestion.name] = f"--max-variants is {most}"
        elif (plan.cost_usd or 0) + (run.cost_usd or 0) > max_cost + 1e-9:
            plan.left_out[suggestion.name] = f"it would go over the cost limit of ${max_cost:.2f}"
        else:
            plan.runs.append(run)
    if len(plan.runs) == bool(plan.base_again):
        plan.runs = []  # the base alone proves nothing
    local = [run.name for run in plan.runs if _needs_local_models(configs[run.name])]
    if local and not _needs_local_models(config):
        plan.notes.append(
            f"A small free model runs on this computer for {', '.join(local)}. If it is not here yet, "
            "it is downloaded once."
        )
    return plan


def prove(result: DiagnosisResult, plan: Plan, progress: Callable[[str], None] = lambda _: None) -> Trial:
    """Run the plan with the benchmark code. This can cost money."""
    source = result._source
    names = {run.name: run.change for run in plan.runs}
    chosen = [suggestion for suggestion in _best_first(result) if suggestion.name in names]
    if not chosen:
        raise RagscopeError("There is nothing to try")
    budget = Budget(plan.max_cost, {run.name: run.cost_usd for run in plan.runs})
    saved = None if plan.base_again else source.record
    done = run_benchmark(_with(source.config, chosen), progress, base=saved, budget=budget)
    records = {run.config["name"]: run for run in done.runs}
    base = saved or records.pop(BASE, None)
    costs = [run_cost(run) for run in done.runs]
    trial = Trial(
        base=base.id if base else source.record.id,
        base_again=plan.base_again,
        runs=done.folder.name,
        weak_below=result.weak_below,
        folder=done.folder,
        questions=source.record.totals.questions,
        errors=done.errors,
        not_run=done.not_run,
        cost_usd=None if None in costs else sum(costs),
    )
    if base is None:  # nothing to compare with
        return trial
    trial.base_weak = _count_weak(base, result.weak_below)
    trial.variants = [
        compare(base, record, name, names[name], result.weak_below) for name, record in records.items()
    ]
    best = best_change(trial.variants)
    trial.winner = best and best.name
    trial.warnings = _warnings(trial, best, any(run.uses_fake_models for run in records.values()))
    return trial


def compare(base: RunRecord, record: RunRecord, name: str, change: str, weak_below: float) -> Comparison:
    """What the change did to every question.

    A question without a score counts for nothing. Neither does one that failed in the base run, because a
    timeout goes away on its own. If it only fails now, it counts as worse.
    """
    before = {item.id: _state(item, weak_below) for item in base.items}
    after = {item.id: _state(item, weak_below) for item in record.items}

    def moved(old: str, *new: str) -> list[str]:
        return [id for id in before if before[id] == old and after[id] in new]

    return Comparison(
        name=name,
        change=change,
        fixed=moved("weak", "good"),
        worse=moved("good", "weak", "failed"),
        unknown=[id for id in before if before[id] in ("unknown", "failed") or after[id] == "unknown"],
        weak=_count_weak(record, weak_below),
        scores={
            metric: (base.scores[metric].mean, summary.mean)
            for metric, summary in record.scores.items()
            if metric in base.scores
        },
        cost_per_question=(_per_question(base), _per_question(record)),
        latency_p50_ms=(base.totals.latency_p50_ms, record.totals.latency_p50_ms),
    )


def chance(fixed: int, worse: int, tries: int) -> float:
    """How often a result this good would come up if the changes did nothing.

    Then a question that changes is as likely to get better as to get worse, like a coin. `tries` counts how
    many changes were compared, because the best of many tries is lucky more often.
    """
    changed = fixed + worse
    one = sum(comb(changed, better) for better in range(fixed, changed + 1)) / 2**changed
    return 1 - (1 - one) ** tries


def best_change(variants: list[Comparison]) -> Comparison | None:
    """None if no change fixes more questions than it makes worse."""
    better = [variant for variant in variants if len(variant.fixed) > len(variant.worse)]
    return max(better, key=_rank, default=None)


def judge_calls(config: Config, questions: int) -> int:
    names = [metric.name for metric in config.metrics]
    top_k = config.pipeline.top_k
    calls = [top_k if name == "context_precision" else JUDGE_CALLS.get(name, 1) for name in names]
    return questions * (sum(calls) + len(config.rubrics))


def _best_first(result: DiagnosisResult) -> list[Suggestion]:
    """The first suggestion of every cause, then the second ones. Two causes can share a suggestion."""
    found = {}
    for place in range(MOST):
        for group in result.groups:
            for suggestion in group.suggestions[place : place + 1]:
                found.setdefault(suggestion.name, suggestion)
    return list(found.values())


def _with(config: Config, suggestions: list[Suggestion]) -> Config:
    variants = {suggestion.name: suggestion.variant for suggestion in suggestions}
    return config.model_copy(update={"benchmark": BenchmarkConfig(variants=variants)})


def _planned(name: str, change: str, config: Config, record: RunRecord, base: Config) -> PlannedRun:
    questions = record.totals.questions
    return PlannedRun(
        name=name,
        change=change,
        answers=questions,
        judge_calls=judge_calls(config, questions),
        cost_usd=_expected_cost(config, record, base),
    )


def _expected_cost(config: Config, record: RunRecord, base: Config) -> float | None:
    """The cost of the saved run, and more if the model and the judge get more text to read."""
    judge_is_free = _is_free(config.judge.llm, config.judge.embedding)
    if judge_is_free and _is_free(config.llm, config.embedding):
        return 0.0
    if not judge_is_free and record.judge != judge_name(config.judge):
        return None  # the saved run did not pay for this judge
    cost, answered = run_cost(record), record.totals.questions - record.totals.failed
    if cost is None or not answered:
        return None
    text = [
        settings.top_k * (chunker_setting(settings, "chunk_size") or 1)
        for settings in (base.pipeline, config.pipeline)
    ]
    # Never less than before: a small estimate that turns out to be wrong is worse than a high one.
    return cost * record.totals.questions / answered * max(1.0, text[1] / text[0])


def _is_free(*models: ModelConfig) -> bool:
    return all(model.provider in ("fake", "local") for model in models)


def _needs_local_models(config: Config) -> bool:
    reranker = config.pipeline.reranker
    return config.embedding.provider == "local" or bool(reranker and reranker.name == "cross_encoder")


def _has_local_models() -> bool:
    try:
        importlib.import_module("fastembed")
    except ImportError:
        return False
    return True


def _count_weak(record: RunRecord, weak_below: float) -> int:
    return sum(_state(item, weak_below) in ("weak", "failed") for item in record.items)


def _state(item: ItemResult, weak_below: float) -> str:
    if item.error:
        return "failed"
    if weak_scores(item, weak_below):
        return "weak"
    return "unknown" if not item.scores or any(score.error for score in item.scores.values()) else "good"


def _per_question(record: RunRecord) -> float | None:
    cost = record.totals.cost_usd
    return None if cost is None else cost / record.totals.questions


def _rank(variant: Comparison) -> tuple[int, float, float]:
    """More questions first, then better scores, then a lower cost."""
    cost = variant.cost_per_question[1] or 0
    return len(variant.fixed) - len(variant.worse), sum(variant.gains), -cost


def _warnings(trial: Trial, best: Comparison | None, fake: bool) -> list[str]:
    warnings = []
    if fake:
        warnings.append("These runs used fake models. They show that the setup works, nothing more.")
    if trial.questions < FEW_QUESTIONS:
        warnings.append(f"Only {trial.questions} questions. With so few, the next result can be different.")
    if best and (luck := chance(len(best.fixed), len(best.worse), len(trial.variants))) > LUCK:
        warnings.append(
            f"The difference is small. If the changes did nothing, chance alone would still give a result "
            f"like this in about {luck:.0%} of all cases."
        )
    for variant in trial.variants:
        if variant.unknown:
            warnings.append(f"{variant.name}: {len(variant.unknown)} questions could not be compared.")
    return warnings
