import asyncio
import json

import pytest

from ragscope.config import JudgeConfig, ModelConfig, RubricConfig, load_config
from ragscope.judge import Judge
from ragscope.metrics import Sample
from ragscope.rubric import Rubric
from ragscope.runner import run
from ragscope.types import RagscopeError

SAMPLE = Sample(
    question="Is tea hot?", answer="Tea is warm.", contexts=["Tea is hot."], reference="Tea is hot."
)
LEVELS = {1: "Wrong.", 2: "Partly right.", 5: "Right."}


def score(stub, sample=SAMPLE, **settings):
    model = ModelConfig(provider="openai", model="judge/model", base_url=stub.url)
    rubric = Rubric(RubricConfig(**({"question": "Is it correct?", "levels": LEVELS} | settings)))

    async def go():
        judge = Judge(JudgeConfig(llm=model, embedding=model))
        try:
            return await rubric.score(sample, judge)
        finally:
            await judge.close()

    return asyncio.run(go())


def verdict(level, reason="It says warm, not hot."):
    return json.dumps({"reason": reason, "level": level})


@pytest.mark.parametrize(("level", "value"), [(1, 0.0), (2, 0.25), (5, 1.0)])
def test_level_becomes_a_score_between_0_and_1(openai_stub, level, value):
    openai_stub.content = verdict(level)
    assert score(openai_stub).value == value


def test_reason_names_the_level_and_keeps_the_words_of_the_judge(openai_stub):
    openai_stub.content = verdict(2)
    assert score(openai_stub).reason == "Level 2: Partly right. It says warm, not hot."


def test_level_that_is_not_in_the_rubric_is_asked_again(openai_stub):
    openai_stub.contents = [verdict(3), verdict(5)]
    assert score(openai_stub).value == 1.0
    assert len(openai_stub.requests) == 2


def test_judge_sees_the_rubric_and_only_the_chosen_inputs(openai_stub):
    openai_stub.content = verdict(5)
    score(openai_stub)
    score(openai_stub, inputs=["answer", "contexts"])
    default, chosen = (json.dumps(r["body"]["messages"]) for r in openai_stub.requests)
    for text in ("Is it correct?", "Partly right.", "Is tea hot?", "Tea is warm.", "Tea is hot."):
        assert text in default
    assert "contexts" not in default and "contexts" in chosen
    assert "Is tea hot?" not in chosen


def test_empty_answer_is_the_worst_level_without_asking_the_judge(openai_stub):
    result = score(openai_stub, SAMPLE.model_copy(update={"answer": " "}))
    assert (result.value, result.reason) == (0, "The answer is empty.")
    assert openai_stub.requests == []


CONFIG = """
name: demo
dataset: golden.jsonl
llm: {provider: fake}
embedding: {provider: fake}
pipeline: {documents: docs}
rubrics:
  correctness:
    question: Is it correct?
    levels: {0: Wrong., 1: Partly right., 2: Right.}
"""


def write(tmp_path, text=CONFIG):
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "a.md").write_text("Tea is hot.", encoding="utf-8")
    (tmp_path / "golden.jsonl").write_text(
        '{"id": "q1", "question": "Is tea hot?", "reference": "Tea is hot."}', encoding="utf-8"
    )
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    return tmp_path / "config.yaml"


def test_rubrics_are_scored_next_to_the_metrics(tmp_path):
    record, _ = run(load_config(write(tmp_path, CONFIG + "metrics: [faithfulness]\n")))
    assert list(record.scores) == ["faithfulness", "correctness"]
    assert record.scores["correctness"].mean == 1.0
    assert "Level 2" in record.items[0].scores["correctness"].reason


def test_rubrics_work_without_any_metric_and_count_as_fake(tmp_path):
    record, _ = run(load_config(write(tmp_path)))
    assert list(record.scores) == ["correctness"]
    assert record.judge == "fake" and record.uses_fake_models


def test_fake_judge_is_noticed_when_only_a_rubric_uses_it(tmp_path):
    models = "llm: {provider: fake}\nembedding: {provider: fake}\npipeline: {documents: docs}\n"
    own = (
        "pipeline: {target: 'mine.py:answer'}\njudge: {llm: {provider: fake}, embedding: {provider: fake}}\n"
    )
    assert models in CONFIG
    assert load_config(write(tmp_path, CONFIG.replace(models, own))).uses_fake_models


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("{0: Wrong., 1: Partly right., 2: Right.}", "{0: Wrong.}", "levels"),
        ("{0: Wrong., 1: Partly right., 2: Right.}", "{bad: Wrong., good: Right.}", "levels"),
        ("  correctness:", "  faithfulness:", "faithfulness.*twice"),
        ("  correctness:", "  'a | b':", "rubrics"),
        ("question: Is it correct?", "question: Is it correct?\n    inputs: []", "inputs"),
    ],
    ids=["one level", "level names", "name of a metric", "unsafe name", "no inputs"],
)
def test_unclear_rubric_is_rejected(tmp_path, old, new, message):
    path = write(tmp_path, (CONFIG + "metrics: [faithfulness]\n").replace(old, new))
    with pytest.raises(RagscopeError, match=message):
        load_config(path)


def test_gate_accepts_a_threshold_for_a_rubric(tmp_path):
    path = write(tmp_path, CONFIG + "gate: {thresholds: {correctness: 0.5}}\n")
    assert load_config(path).gate.thresholds == {"correctness": 0.5}
