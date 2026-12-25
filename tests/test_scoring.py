import json
import re

import pytest

from ragscope import registry
from ragscope.config import load_config
from ragscope.metrics import Score
from ragscope.runner import run
from ragscope.types import RagscopeError

GOLDEN = "\n".join(
    [
        '{"id": "q1", "question": "Is tea hot?", "reference": "Tea is hot."}',
        '{"id": "q2", "question": "Crash?", "reference": "Yes."}',
    ]
)
PIPELINE = """
from ragscope import RAGResult

def answer(question):
    if question == "Crash?":
        raise ValueError("pipeline broke")
    return RAGResult(answer="Tea is hot.", contexts=["Tea is hot."])
"""
JUDGE = "judge: {llm: {provider: fake}, embedding: {provider: fake}}\n"


@pytest.fixture
def plugins(monkeypatch):
    registry.available("metric")
    monkeypatch.setattr(
        registry, "_plugins", {kind: dict(names) for kind, names in registry._plugins.items()}
    )

    @registry.register("metric", "broken")
    class Broken:
        async def score(self, sample, judge):
            raise RuntimeError("metric broke")

    @registry.register("metric", "answer_length")
    class AnswerLength:
        def __init__(self, limit=100):
            self.limit = limit

        async def score(self, sample, judge):
            return Score(value=float(len(sample.answer) <= self.limit), reason=f"Limit {self.limit}.")

    @registry.register("metric", "not_applicable")
    class NotApplicable:
        async def score(self, sample, judge):
            return Score(value=float("nan"), reason="Nothing to check.")


def config(tmp_path, metrics, judge=JUDGE):
    (tmp_path / "golden.jsonl").write_text(GOLDEN, encoding="utf-8")
    (tmp_path / "mine.py").write_text(PIPELINE, encoding="utf-8")
    text = 'name: demo\ndataset: golden.jsonl\npipeline: {target: "mine.py:answer"}\n'
    text += f"metrics: {metrics}\n{judge}"
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def test_scores_and_reasons_are_saved(tmp_path):
    record, folder = run(config(tmp_path, "[faithfulness, context_recall]"))
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))["items"][0]["scores"]
    assert saved["faithfulness"]["value"] == 1.0
    assert saved["faithfulness"]["checks"][0]["reason"]
    assert record.scores["faithfulness"].mean == 1.0
    assert record.judge == "fake"


def test_unanswered_question_is_not_scored(tmp_path):
    record, _ = run(config(tmp_path, "[faithfulness]"))
    assert record.items[1].scores == {}
    assert (record.scores["faithfulness"].scored, record.scores["faithfulness"].failed) == (1, 0)


def test_metric_settings_come_from_the_config(tmp_path, plugins):
    record, _ = run(config(tmp_path, "[{name: answer_length, limit: 3}]"))
    assert record.scores["answer_length"].mean == 0.0
    assert record.items[0].scores["answer_length"].reason == "Limit 3."


def test_broken_metric_is_recorded_and_does_not_stop_the_others(tmp_path, plugins):
    record, _ = run(config(tmp_path, "[broken, faithfulness]"))
    assert record.items[0].scores["broken"].error == "RuntimeError: metric broke"
    assert (record.scores["broken"].mean, record.scores["broken"].failed) == (None, 1)
    assert record.scores["faithfulness"].mean == 1.0


def test_score_that_is_not_a_number_is_left_out_of_the_mean(tmp_path, plugins):
    record, folder = run(config(tmp_path, "[not_applicable]"))
    assert record.items[0].scores["not_applicable"].value is None
    summary = record.scores["not_applicable"]
    assert (summary.mean, summary.scored, summary.failed) == (None, 0, 0)
    assert "NaN" not in (folder / "run.json").read_text(encoding="utf-8")


def test_judge_cost_is_kept_apart_from_the_pipeline_cost(tmp_path):
    record, folder = run(config(tmp_path, "[faithfulness]"))
    assert record.totals.input_tokens is None  # this pipeline does not report tokens
    assert record.scoring.input_tokens > 0
    traces = json.loads((folder / "trace.json").read_text(encoding="utf-8"))["traces"]
    assert [t["name"] for t in traces] == ["setup", "q1", "q2", "score:q1"]
    ids = [s["id"] for s in traces[-1]["spans"]]
    assert len(ids) == len(set(ids))


def test_without_metrics_nothing_is_scored(tmp_path):
    record, _ = run(config(tmp_path, "[]", judge=""))
    assert (record.scores, record.scoring, record.judge) == ({}, None, None)


def test_metrics_for_an_own_pipeline_need_a_judge(tmp_path):
    with pytest.raises(RagscopeError, match="judge"):
        config(tmp_path, "[faithfulness]", judge="")


def test_unknown_metric_fails_before_any_question_is_asked(tmp_path):
    settings = config(tmp_path, "[faithfulnes]")
    with pytest.raises(RagscopeError, match=re.compile("faithfulnes.*faithfulness", re.S)):
        run(settings)
    assert not (tmp_path / "runs").exists()


def test_the_same_metric_twice_is_rejected(tmp_path):
    with pytest.raises(RagscopeError, match="faithfulness.*twice"):
        config(tmp_path, "[faithfulness, faithfulness]")


def test_built_in_pipeline_models_are_the_default_judge(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "name: demo\ndataset: g.jsonl\nllm: {provider: fake}\nembedding: {provider: fake}\n"
        "pipeline: {documents: docs}\nmetrics: [faithfulness]\n",
        encoding="utf-8",
    )
    assert load_config(tmp_path / "config.yaml").judge.llm.provider == "fake"
