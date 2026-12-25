"""Score all answers, several at a time."""

import asyncio
from typing import Any

from ragscope import registry
from ragscope.config import Config
from ragscope.judge import Judge
from ragscope.metrics import Sample, Score
from ragscope.rubric import Rubric
from ragscope.tracing import Trace, span, trace

Scores = dict[str, dict[str, Score]]  # item id -> metric name -> score


def create_metrics(config: Config) -> dict[str, Any]:
    metrics = {m.name: registry.create("metric", m.name, **m.params) for m in config.metrics}
    return metrics | {name: Rubric(rubric) for name, rubric in config.rubrics.items()}


async def score_samples(
    samples: dict[str, Sample], metrics: dict[str, Any], config: Config
) -> tuple[Scores, list[Trace]]:
    judge = Judge(config.judge)
    limit = asyncio.Semaphore(config.judge.max_parallel)

    async def score_one(name: str, sample: Sample) -> Score:
        async with limit:
            try:
                with span(name, kind="metric"):
                    return await metrics[name].score(sample, judge)
            except Exception as error:  # one broken score must not lose the others
                return Score(error=f"{type(error).__name__}: {error}")

    async def score_item(item_id: str, sample: Sample) -> tuple[dict[str, Score], Trace]:
        with trace(f"score:{item_id}") as current:
            scores = await asyncio.gather(*(score_one(name, sample) for name in metrics))
        return dict(zip(metrics, scores, strict=True)), current

    try:
        results = await asyncio.gather(*(score_item(*pair) for pair in samples.items()))
    finally:
        await judge.close()
    return dict(zip(samples, [s for s, _ in results], strict=True)), [t for _, t in results]
