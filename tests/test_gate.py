import pytest
from factories import make_run

from ragscope.config import GateConfig
from ragscope.gate import Baseline, check


def problems(run, saved=None, **settings):
    return [f.text for f in check(run, GateConfig(**settings), saved) if not f.passed]


@pytest.mark.parametrize(("score", "count"), [(0.79, 1), (0.8, 0), (0.95, 0)])
def test_score_must_reach_the_threshold(score, count):
    found = problems(make_run(scores={"faithfulness": score}), thresholds={"faithfulness": 0.8})
    assert len(found) == count


def test_problem_names_metric_score_and_threshold():
    [text] = problems(make_run(scores={"faithfulness": 0.5}), thresholds={"faithfulness": 0.8})
    assert "faithfulness" in text and "0.500" in text and "0.800" in text


@pytest.mark.parametrize(("score", "count"), [(0.74, 1), (0.75, 0), (0.9, 0)])
def test_score_may_drop_only_a_little_below_the_baseline(score, count):
    baseline = Baseline.from_run(make_run(scores={"faithfulness": 0.8}))
    found = problems(make_run(scores={"faithfulness": score}), baseline, baseline="b.json", max_drop=0.05)
    assert len(found) == count


@pytest.mark.parametrize(
    ("changed", "message"), [({"sha": "b" * 64}, "questions"), ({"judge": "other"}, "judge")]
)
def test_baseline_that_cannot_be_compared_fails(changed, message):
    [text] = problems(make_run(**changed), Baseline.from_run(make_run()), baseline="b.json")
    assert message in text and "ragscope baseline" in text


def test_metric_that_disappeared_fails():
    baseline = Baseline.from_run(make_run(scores={"faithfulness": 0.8, "context_recall": 0.9}))
    [text] = problems(make_run(), baseline, baseline="b.json")
    assert "context_recall" in text


def test_new_metric_without_a_baseline_passes():
    baseline = Baseline.from_run(make_run())
    run = make_run(scores={"faithfulness": 0.8, "context_recall": 0.1})
    assert problems(run, baseline, baseline="b.json") == []


def test_metric_without_any_score_fails_its_threshold():
    [text] = problems(make_run(scores={"faithfulness": None}), thresholds={"faithfulness": 0.1})
    assert "no score" in text


def test_good_mean_does_not_hide_failed_questions_or_failed_scores():
    settings = {"thresholds": {"faithfulness": 0.1}}
    assert "1 of 1 questions" in problems(make_run(failed=1), **settings)[0]
    assert "could not be scored" in problems(make_run(score_errors=2), **settings)[0]


def with_rubric(text, value=0.8):
    run = make_run(scores={"tone": value})
    run.config["rubrics"] = {"tone": {"question": text}}
    return run


def test_changed_rubric_cannot_be_compared_with_the_baseline():
    baseline = Baseline.from_run(with_rubric("Is it polite?"))
    assert problems(with_rubric("Is it polite?"), baseline, baseline="b.json") == []
    [text] = problems(with_rubric("Is it short?", 1.0), baseline, baseline="b.json")
    assert "rubric" in text and "tone" in text and "ragscope baseline" in text
