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


# --- For `diagnose`: one run with a real search, and an answer and scores written by hand

CONFIG = """
name: demo
dataset: golden.jsonl
llm: {provider: fake}
embedding: {provider: fake}
pipeline:
  documents: docs
  retriever: bm25
  chunker: {name: markdown, chunk_size: 4000, chunk_overlap: 0}
  top_k: 2
"""
DOCS = {
    "tea.md": "# Tea\n\n## Black tea\n\nBlack tea steeps for four minutes in boiling water.\n\n"
    "## Green tea\n\nGreen tea steeps for two minutes at 80 degrees. Use fresh water.",
    "shop.md": "# Shop\n\n## Opening hours\n\nThe shop opens at nine and closes at six.\n\n"
    "## Payment\n\nWe accept cash and cards. Vouchers are sold at the desk.",
}
FILLER = {f"note{i}.md": f"# Note {i}\n\nHow long does this note number {i} take to read?" for i in range(30)}


def score(value, *failed, passed=()):
    checks = [Check(passed=True, subject=s) for s in passed]
    checks += [Check(passed=False, subject=s, reason=f"Not true: {s}") for s in failed]
    return Score(value=value, reason=f"Reason for {value}", checks=checks)


GOOD = {
    "faithfulness": score(1, passed=["All of it."]),
    "answer_relevancy": score(0.9, passed=["A question?"]),
    "context_precision": score(1, passed=["Context 1"]),
    "context_recall": score(1, passed=["All of it."]),
    "correctness": score(1, passed=["correctness"]),
}
NOT_FOUND = {
    "context_precision": score(0, "Context 1"),
    "answer_relevancy": score(0, "What is not known?"),
    "correctness": score(0, "correctness"),
}


def missing(*statements):
    return NOT_FOUND | {"context_recall": score(0, *statements)}


def precision(*useful):
    checks = [Check(passed=u, subject=f"Context {n}") for n, u in enumerate(useful, start=1)]
    return {"context_precision": Score(value=0.3, checks=checks)}


BLACK = "Black tea steeps for four minutes in boiling water."


OWN = (
    "from ragscope import RAGResult\ndef answer(q): return RAGResult(answer=q, contexts=['We accept cash.'])"
)
OWN_CONFIG = {
    CONFIG[CONFIG.index("llm:") :]: 'pipeline: {target: "mine.py:answer"}\n',
}
