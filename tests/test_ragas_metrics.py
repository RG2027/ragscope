"""The real RAGAS metrics run here. Only the model's replies are fake."""

import asyncio
import json

import pytest

from ragscope import registry
from ragscope.config import JudgeConfig, ModelConfig
from ragscope.judge import Judge
from ragscope.metrics import Sample

SAMPLE = Sample(
    question="How long does express delivery take?",
    answer="Express takes one day. It is free.",
    contexts=["Express delivery takes one day and costs 9.90 EUR.", "Tea is hot."],
    reference="Express delivery takes one day.",
)
RAGAS_METRICS = ["answer_relevancy", "context_precision", "context_recall", "faithfulness"]


def score(name, judge, sample=SAMPLE):
    async def go():
        try:
            return await registry.create("metric", name).score(sample, judge)
        finally:
            await judge.close()

    return asyncio.run(go())


@pytest.fixture
def judge(openai_stub):
    model = ModelConfig(provider="openai", model="judge/model", base_url=openai_stub.url)
    return Judge(JudgeConfig(llm=model, embedding=model))


@pytest.fixture
def fake_judge():
    fake = ModelConfig(provider="fake")
    return Judge(JudgeConfig(llm=fake, embedding=fake))


def test_all_four_metrics_are_registered():
    assert set(RAGAS_METRICS) <= set(registry.available("metric"))


def test_faithfulness_keeps_the_verdict_for_every_statement(openai_stub, judge):
    openai_stub.contents = [
        json.dumps({"statements": ["Express takes one day.", "Express is free."]}),
        json.dumps(
            {
                "statements": [
                    {"statement": "Express takes one day.", "reason": "Stated.", "verdict": 1},
                    {"statement": "Express is free.", "reason": "It costs 9.90 EUR.", "verdict": 0},
                ]
            }
        ),
    ]
    result = score("faithfulness", judge)
    assert result.value == 0.5
    assert result.reason == "1 of 2 statements in the answer are supported by the contexts."
    assert [(c.passed, c.subject, c.reason) for c in result.checks] == [
        (True, "Express takes one day.", "Stated."),
        (False, "Express is free.", "It costs 9.90 EUR."),
    ]


def test_faithfulness_without_statements_has_no_score_but_says_why(openai_stub, judge):
    openai_stub.content = json.dumps({"statements": []})
    result = score("faithfulness", judge)
    assert result.value is None
    assert "no statements" in result.reason


def test_context_precision_keeps_the_verdict_for_every_context(openai_stub, judge):
    openai_stub.contents = [
        json.dumps({"reason": "Off topic.", "verdict": 0}),
        json.dumps({"reason": "Has the answer.", "verdict": 1}),
    ]
    result = score("context_precision", judge)
    assert result.value == 0.5  # useful context is only second
    assert "1 of 2 contexts" in result.reason
    assert [(c.passed, c.subject) for c in result.checks] == [(False, "Context 1"), (True, "Context 2")]


def test_context_recall_keeps_the_verdict_for_every_reference_statement(openai_stub, judge):
    openai_stub.content = json.dumps(
        {"classifications": [{"statement": "Takes one day.", "reason": "In context 1.", "attributed": 1}]}
    )
    result = score("context_recall", judge)
    assert result.value == 1.0
    assert "1 of 1 statements in the reference" in result.reason
    assert result.checks[0].reason == "In context 1."


def test_answer_relevancy_keeps_the_generated_questions(openai_stub, judge):
    openai_stub.content = json.dumps({"question": "How fast is express?", "noncommittal": 0})
    result = score("answer_relevancy", judge)
    assert 0 < result.value <= 1
    assert [c.subject for c in result.checks] == ["How fast is express?"] * 3


def test_evasive_answer_gets_zero_relevancy_with_a_reason(openai_stub, judge):
    openai_stub.content = json.dumps({"question": "What?", "noncommittal": 1})
    result = score("answer_relevancy", judge)
    assert result.value == 0
    assert "evasive" in result.reason


@pytest.mark.parametrize("name", ["context_precision", "context_recall", "faithfulness"])
def test_no_contexts_means_zero_without_asking_the_judge(openai_stub, judge, name):
    result = score(name, judge, SAMPLE.model_copy(update={"contexts": []}))
    assert (result.value, result.reason) == (0.0, "The pipeline returned no contexts.")
    assert openai_stub.requests == []


@pytest.mark.parametrize("name", ["answer_relevancy", "faithfulness"])
def test_empty_answer_means_zero_without_asking_the_judge(openai_stub, judge, name):
    result = score(name, judge, SAMPLE.model_copy(update={"answer": "  "}))
    assert (result.value, result.reason) == (0.0, "The answer is empty.")
    assert openai_stub.requests == []


@pytest.mark.parametrize("name", RAGAS_METRICS)
def test_fake_judge_scores_a_good_sample_higher_than_a_bad_one(fake_judge, name):
    good = SAMPLE.model_copy(update={"answer": "Express delivery takes one day."})
    bad = Sample(
        question=good.question,
        answer="Penguins live near water.",
        contexts=["Tea is hot.", "Beans are dark."],
        reference=good.reference,
    )
    high, low = score(name, fake_judge, good), score(name, fake_judge, bad)
    assert high.value > low.value
    assert high.reason and high.checks
