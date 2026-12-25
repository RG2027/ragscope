"""Build run records by hand, without running a pipeline."""

from datetime import UTC, datetime

from ragscope.metrics import Check, Score
from ragscope.runner import DatasetInfo, ItemResult, MetricSummary, RunRecord, Totals, Usage


def make_run(
    name="demo",
    scores=None,
    *,
    sha="a" * 64,
    judge="judge/model",
    fake=False,
    failed=0,
    score_errors=0,
    **item,
):
    scores = {"faithfulness": 0.8} if scores is None else scores
    fields = {
        "question": "Is tea hot?",
        "reference": "Yes.",
        "answer": "Tea is hot.",
        "contexts": ["Tea is hot."],
    }
    result = ItemResult(
        id="q1",
        latency_ms=100,
        scores={
            key: Score(
                value=value, reason="Because.", checks=[Check(passed=False, subject="Claim", reason="Why")]
            )
            for key, value in scores.items()
        },
        **(fields | item),
    )
    return RunRecord(
        id=f"20260101-000000-{name}",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        ragscope_version="0.1.0",
        uses_fake_models=fake,
        dataset=DatasetInfo(name="demo-set", version="1.0.0", sha256=sha, questions=1),
        config={"name": name},
        judge=judge,
        scores={
            k: MetricSummary(mean=v, scored=int(v is not None), failed=score_errors)
            for k, v in scores.items()
        },
        totals=Totals(
            questions=1,
            failed=failed,
            latency_p50_ms=100,
            latency_p95_ms=100,
            input_tokens=10,
            output_tokens=2,
            cost_usd=None,
        ),
        scoring=Usage(input_tokens=50, output_tokens=5, cost_usd=0.01),
        items=[result],
    )
