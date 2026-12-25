"""`ragscope diagnose --try`: plan, cost, limit and the comparison with the base run."""

import json

import pytest
from factories import BLACK, DOCS, make_run
from typer.testing import CliRunner

from ragscope import benchmark
from ragscope.benchmark import Budget
from ragscope.cli import app
from ragscope.config import load_config
from ragscope.diagnose import Comparison, diagnose
from ragscope.metrics import Score
from ragscope.prove import best_change, chance, compare, judge_calls, make_plan, prove
from ragscope.runner import ItemResult, TraceFile, load_run, run
from ragscope.suggest import suggest
from ragscope.types import RagscopeError

CONFIG = """
name: demo
dataset: golden.jsonl
llm: {provider: fake}
embedding: {provider: fake}
pipeline:
  documents: docs
  retriever: bm25
  chunker: {name: markdown, chunk_size: 1000, chunk_overlap: 0}
  top_k: 2
metrics: [context_recall]
"""
LONG = {f"n{i}.md": f"# Long steep {i}\n\nHow long does long tea steep, long tea {i}?" for i in range(4)}
QUESTIONS = [
    ("How long does long tea steep?", BLACK),  # its chunk is at rank 5
    ("Do you accept cash and cards?", "We accept cash and cards."),
]


@pytest.fixture
def project(tmp_path, no_local_models, monkeypatch):
    """A real run with fake models: q1 is weak, because its text is ranked too low."""
    monkeypatch.chdir(tmp_path)  # so that --try never finds a real .env file

    def make(**changes):
        config = CONFIG
        for old, new in changes.items():
            assert old in config
            config = config.replace(old, new)
        (tmp_path / "docs").mkdir()
        for name, text in (DOCS | LONG).items():
            (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
        lines = [
            json.dumps({"id": f"q{n}", "question": q, "reference": r, "evidence": r})
            for n, (q, r) in enumerate(QUESTIONS, start=1)
        ]
        (tmp_path / "golden.jsonl").write_text("\n".join(lines), encoding="utf-8")
        (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
        return run(load_config(tmp_path / "config.yaml"))[1]

    return make


def diagnosed(folder):
    result = diagnose(folder)
    result.groups = suggest(result)
    return result


def edit(folder, **fields):
    record = json.loads((folder / "run.json").read_text(encoding="utf-8")) | fields
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")


def paid(url, price="{input_per_1m: 1000, output_per_1m: 1000}"):
    """A model that costs money: every call has 100 + 20 tokens, so 0.12 USD."""
    new = f"llm: {{provider: openai, model: m, base_url: '{url}', price: {price}}}"
    return {
        "llm: {provider: fake}": new,
        "metrics: [context_recall]": "judge: {llm: {provider: fake}, embedding: {provider: fake}}\n"
        "metrics: [context_recall, faithfulness]",
    }


# --- The plan


def test_plan_takes_the_best_change_of_every_cause_first(project):
    plan = make_plan(diagnosed(project()))
    assert plan.runs[0].name == "top-k-5"
    assert plan.base_again is None
    assert (plan.runs[0].answers, plan.runs[0].judge_calls) == (2, 2)
    assert plan.cost_usd == 0


@pytest.mark.parametrize(
    "metric", ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
)
def test_expected_judge_calls_are_the_real_ones(project, metric):
    folder = project(**{"[context_recall]": f"[{metric}]"})
    result = diagnosed(folder)
    text = (folder / "trace.json").read_text(encoding="utf-8")
    spans = [span for trace in TraceFile.model_validate_json(text).traces for span in trace.spans]
    assert judge_calls(result._source.config, 2) == sum(span.name == "judge" for span in spans)


def test_plan_counts_the_expected_cost(project, openai_stub):
    plan = make_plan(diagnosed(project(**paid(openai_stub.url))))
    [change] = [run for run in plan.runs if run.name == "top-k-5"]
    # Two answers cost 0.24 USD. With 5 instead of 2 chunks, up to 2.5 times as much text is read.
    assert change.cost_usd == pytest.approx(0.24 * 2.5)


def test_plan_stays_below_the_cost_limit(project, openai_stub):
    result = diagnosed(project(**paid(openai_stub.url)))
    everything = make_plan(result, max_cost=100)
    assert len(everything.runs) > 1
    plan = make_plan(result, max_cost=0.7)
    assert [run.name for run in plan.runs] == ["top-k-5"]
    assert any("cost limit" in reason for reason in plan.left_out.values())
    assert make_plan(result, max_cost=0.1).runs == []


def test_base_alone_is_not_worth_a_run(project, openai_stub):
    folder = project(**paid(openai_stub.url))
    edit(folder, judge="verdicts written by hand")
    result = diagnosed(folder)
    assert [run.name for run in make_plan(result, max_cost=100, most=1).runs] == ["base", "top-k-5"]
    assert make_plan(result, max_cost=0.3).runs == []


def test_questions_that_failed_before_will_cost_something_now(project, openai_stub):
    folder = project(**paid(openai_stub.url))
    totals = json.loads((folder / "run.json").read_text(encoding="utf-8"))["totals"]
    edit(folder, totals=totals | {"failed": 1})
    assert make_plan(diagnosed(folder), max_cost=100).runs[0].cost_usd == pytest.approx(0.24 * 2.5 * 2)


def test_budget_expects_the_next_run_to_be_as_expensive_as_the_last_ones():
    budget = Budget(10, {"a": 2, "b": 2, "c": 0.5})
    budget.add("a", 6)
    assert not budget.allows("b")  # 6 + 3 * 2
    assert budget.allows("c")  # 6 + 3 * 0.5


def test_unknown_cost_is_not_shown_as_free(project, openai_stub):
    changes = paid(openai_stub.url)
    changes["llm: {provider: fake}"] = f"llm: {{provider: openai, model: m, base_url: '{openai_stub.url}'}}"
    assert make_plan(diagnosed(project(**changes))).cost_usd is None


def test_cost_of_another_judge_says_nothing_about_this_one(project):
    folder = project()
    config = json.loads((folder / "run.json").read_text(encoding="utf-8"))["config"]
    config["judge"] = {"llm": {"provider": "openai", "model": "j"}, "embedding": {"provider": "fake"}}
    edit(folder, config=config, judge="verdicts written by hand", scoring=None)
    plan = make_plan(diagnosed(folder))
    assert plan.base_again and plan.cost_usd is None


def test_plan_says_that_a_local_model_may_be_downloaded(project, monkeypatch):
    monkeypatch.setattr("ragscope.prove._has_local_models", lambda: True)
    plan = make_plan(diagnosed(project()), most=20)
    [note] = plan.notes
    assert "cross-encoder" in note and "download" in note and "top-k-5" not in note


def test_only_a_few_changes_are_tried(project):
    result = diagnosed(project())
    plan = make_plan(result, most=1)
    assert len(plan.runs) == 1


def test_changes_that_need_a_missing_package_are_left_out(project):
    plan = make_plan(diagnosed(project()))
    assert 'pip install -e ".[local]"' in plan.left_out["cross-encoder"]


def test_base_runs_again_if_the_judge_is_another_one(project):
    folder = project()
    edit(folder, judge="verdicts written by hand")
    plan = make_plan(diagnosed(folder))
    assert "judge" in plan.base_again
    assert plan.runs[0].name == "base"


def test_base_runs_again_if_the_documents_changed(project, tmp_path):
    folder = project()
    (tmp_path / "docs" / "new.md").write_text("Something new.", encoding="utf-8")
    assert "documents" in make_plan(diagnosed(folder)).base_again


def test_old_run_that_does_not_know_its_documents_gets_a_warning(project):
    folder = project()
    edit(folder, documents_sha256=None)
    plan = make_plan(diagnosed(folder))
    assert plan.base_again is None and "documents" in plan.notes[0]


def test_run_without_metrics_cannot_be_compared(project):
    folder = project()
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    record["config"]["metrics"] = []
    edit(folder, config=record["config"])
    with pytest.raises(RagscopeError, match="metrics"):
        make_plan(diagnosed(folder))


# --- The comparison


def record(*values, error=None, **totals):
    """A run with one question per value. None is a score that failed."""
    made = make_run(scores={"correctness": 1})
    made.items = [
        ItemResult(
            id=f"q{n}",
            question="?",
            reference="x",
            answer="x",
            latency_ms=1,
            scores={"correctness": Score(value=v, error="Timeout" if v is None else None)},
        )
        for n, v in enumerate(values, start=1)
    ]
    if error:
        made.items[error - 1].error, made.items[error - 1].scores = "TimeoutError", {}
    made.totals = made.totals.model_copy(update={"questions": len(values), **totals})
    return made


def test_compare_names_fixed_and_worse_questions():
    found = compare(record(0, 0, 1, 1), record(1, 0, 1, 0), "x", "a -> b", 0.7)
    assert (found.fixed, found.worse, found.weak) == (["q1"], ["q4"], 2)


def test_question_without_a_score_is_neither_fixed_nor_worse():
    found = compare(record(0, 1, 1), record(None, None, 1), "x", "a -> b", 0.7)
    assert (found.fixed, found.worse, found.unknown) == ([], [], ["q1", "q2"])


def test_question_that_now_crashes_is_worse():
    found = compare(record(1, 1), record(1, 1, error=2), "x", "a -> b", 0.7)
    assert found.worse == ["q2"]


def test_question_that_crashed_before_is_not_fixed_by_the_change():
    """A timeout goes away on its own, so the change gets no credit for it."""
    found = compare(record(1, 1, error=1), record(1, 1), "x", "a -> b", 0.7)
    assert (found.fixed, found.worse, found.unknown) == ([], [], ["q1"])


def test_compare_shows_cost_and_latency_per_question():
    base = record(0, 1, cost_usd=0.02, latency_p50_ms=100)
    found = compare(base, record(1, 1, cost_usd=0.03, latency_p50_ms=150), "x", "a -> b", 0.7)
    assert found.cost_per_question == (0.01, 0.015)
    assert found.latency_p50_ms == (100, 150)


def variant(name, fixed=1, worse=0, score=0.8, cost=0.01):
    return Comparison(
        name=name,
        change="a -> b",
        fixed=["q"] * fixed,
        worse=["q"] * worse,
        unknown=[],
        weak=0,
        scores={"correctness": (0.5, score)},
        cost_per_question=(0.01, cost),
        latency_p50_ms=(1, 1),
    )


@pytest.mark.parametrize(
    "variants, expected",
    [
        ([variant("a", fixed=1), variant("b", fixed=2), variant("c", fixed=5, worse=4)], "b"),
        ([variant("a", score=0.7), variant("b", score=0.9), variant("c", score=0.8)], "b"),
        ([variant("a", cost=0.02), variant("b", cost=0.01), variant("c", cost=0.03)], "b"),
        ([variant("a", fixed=1, worse=1), variant("b", fixed=0)], None),
        ([], None),
    ],
)
def test_best_change(variants, expected):
    best = best_change(variants)
    assert (best and best.name) == expected


@pytest.mark.parametrize(
    "fixed, worse, tries, expected",
    [(5, 0, 1, 1 / 32), (1, 0, 1, 0.5), (3, 1, 1, 5 / 16), (1, 0, 2, 0.75)],
)
def test_chance_of_a_lucky_result(fixed, worse, tries, expected):
    assert chance(fixed, worse, tries) == pytest.approx(expected)


# --- The whole way


def test_winner_fixes_the_weak_question(project):
    result = diagnosed(project())
    trial = prove(result, make_plan(result))
    assert trial.winner == "top-k-5"
    [won] = [variant for variant in trial.variants if variant.name == "top-k-5"]
    assert (won.fixed, won.worse) == (["q1"], [])
    assert won.scores["context_recall"] == (0.5, 1.0)
    assert any("Only 2 questions" in warning for warning in trial.warnings)
    assert any("chance" in warning for warning in trial.warnings)
    assert any("fake" in warning for warning in trial.warnings)
    assert (trial.folder / "comparison.html").is_file()


def test_saved_base_is_not_run_again(project):
    result = diagnosed(project())
    trial = prove(result, make_plan(result, most=1))
    assert sorted(folder.name for folder in trial.folder.iterdir() if folder.is_dir()) == ["top-k-5"]
    assert "| demo |" in (trial.folder / "comparison.md").read_text(encoding="utf-8")  # still the reference


def test_new_base_is_the_reference_if_the_old_one_does_not_fit(project):
    folder = project()
    edit(folder, judge="verdicts written by hand")
    result = diagnosed(folder)
    trial = prove(result, make_plan(result, most=1))
    assert (trial.folder / "base").is_dir()
    assert trial.base.endswith("/base")
    assert "judge" in trial.base_again
    assert [variant.name for variant in trial.variants] == ["top-k-5"]


def test_nothing_helps(project, monkeypatch):
    """Every variant answers as badly as before."""
    folder = project()
    base, result = load_run(folder), diagnosed(folder)

    def same(config, target):
        target.mkdir(parents=True)
        return base.model_copy(update={"config": base.config | {"name": config.name}}), target

    monkeypatch.setattr(benchmark, "run", same)
    trial = prove(result, make_plan(result))
    assert trial.winner is None
    assert not any("chance" in warning for warning in trial.warnings)


def test_real_cost_stops_the_next_run(project, openai_stub):
    """The calls turn out to be ten times as expensive as before."""
    result = diagnosed(project(**paid(openai_stub.url)))
    plan = make_plan(result, max_cost=1.3)
    assert len(plan.runs) == 2
    openai_stub.usage = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}
    trial = prove(result, plan)
    assert [variant.name for variant in trial.variants] == [plan.runs[0].name]
    assert list(trial.not_run) == [plan.runs[1].name]
    assert "cost limit" in trial.not_run[plan.runs[1].name]
    assert trial.cost_usd == pytest.approx(2.4)


def test_variant_that_cannot_run_is_reported(project, monkeypatch):
    result = diagnosed(project())
    plan = make_plan(result, most=1)
    monkeypatch.setattr(benchmark, "run", lambda config, folder: 1 / 0)
    trial = prove(result, plan)
    assert "ZeroDivisionError" in trial.errors["top-k-5"]
    assert trial.winner is None and trial.variants == []


def test_failed_run_counts_for_the_cost_limit(project, openai_stub, monkeypatch):
    """Nobody knows what it did cost, so the expected cost is used."""
    result = diagnosed(project(**paid(openai_stub.url)))
    plan = make_plan(result, max_cost=100, most=2)
    plan.max_cost = plan.runs[0].cost_usd
    monkeypatch.setattr(benchmark, "run", lambda config, folder: 1 / 0)
    trial = prove(result, plan)
    assert list(trial.errors) == [plan.runs[0].name]
    assert list(trial.not_run) == [plan.runs[1].name]


def test_nothing_else_is_paid_if_the_new_base_fails(project, monkeypatch):
    folder = project()
    edit(folder, judge="verdicts written by hand")
    result, started = diagnosed(folder), []

    def broken(config, target):
        started.append(config.name)
        raise RagscopeError("no connection")

    monkeypatch.setattr(benchmark, "run", broken)
    trial = prove(result, make_plan(result))
    assert started == ["base"]
    assert trial.errors == {"base": "no connection"}
    assert "base" in trial.not_run["top-k-5"]


# --- The command


def command(folder, *options, answer=None):
    return CliRunner().invoke(app, ["diagnose", str(folder), "--try", *options], input=answer)


def runs(folder):
    return [path for path in folder.parent.iterdir() if path != folder]


@pytest.mark.parametrize("answer", ["n\n", "\n", ""])
def test_command_starts_nothing_without_a_yes(project, answer):
    folder = project()
    result = command(folder, answer=answer)
    assert "2 answers, up to 2 judge calls, free" in result.output
    assert "Nothing was started" in result.output
    assert runs(folder) == []


def test_command_shows_the_winner_and_saves_it(project):
    folder = project()
    result = command(folder, answer="y\n")
    assert result.exit_code == 0, result.output
    assert "Best change: top_k 2 -> 5" in result.output
    assert "fixed 1 (q1)" in result.output and "got worse 0" in result.output
    trial = json.loads((folder / "diagnosis.json").read_text(encoding="utf-8"))["trial"]
    assert trial["winner"] == "top-k-5"
    assert "Best change: top_k 2 -&gt; 5" in (folder / "report.html").read_text(encoding="utf-8")


def test_command_shows_only_the_scores_that_changed(project):
    folder = project(**{"[context_recall]": "[context_recall, faithfulness]"})
    result = command(folder, "--yes")
    assert "context_recall 0.50 -> 1.00" in result.output.split("Result")[1]
    assert "faithfulness" not in result.output.split("Result")[1]


def test_better_averages_are_mentioned_if_no_question_is_fixed(project):
    """q1 stays below 0.7, but its score goes up from 0 to 0.5."""
    result = diagnosed(project())
    trial = prove(result, make_plan(result, most=1))
    assert trial.verdict() == ["Best change: top_k 2 -> 5"]
    trial.variants[0].fixed, trial.winner = [], None
    assert "No change helps" in trial.verdict()[0] and "with top-k-5" in trial.verdict()[1]
    trial.variants[0].scores = {"context_recall": (0.5, 0.52)}
    assert len(trial.verdict()) == 1
    trial.variants = []
    assert trial.verdict() == []


def test_command_shows_the_cost_before_it_asks(project, openai_stub):
    folder = project(**paid(openai_stub.url))
    calls = len(openai_stub.requests)
    result = command(folder, "--max-cost", "0.7", answer="n\n")
    assert "about $0.60" in result.output and "$0.70" in result.output
    assert result.output.index("$0.60") < result.output.index("Start")
    assert len(openai_stub.requests) == calls


def test_yes_is_not_enough_if_the_cost_is_unknown(project, openai_stub):
    changes = paid(openai_stub.url)
    changes["llm: {provider: fake}"] = f"llm: {{provider: openai, model: m, base_url: '{openai_stub.url}'}}"
    folder = project(**changes)
    calls = len(openai_stub.requests)
    result = command(folder, "--yes")
    assert result.exit_code == 2 and "unknown" in result.output
    assert len(openai_stub.requests) == calls


def test_command_stops_at_the_cost_limit(project, openai_stub):
    folder = project(**paid(openai_stub.url))
    openai_stub.usage = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}
    result = command(folder, "--yes", "--max-cost", "1.3")
    assert result.exit_code == 1
    assert "was not started: it would go over the cost limit" in result.output


def test_command_reads_the_key_from_the_env_file(project, openai_stub, monkeypatch, tmp_path):
    folder = project(**paid(openai_stub.url))
    monkeypatch.delenv("OPENAI_API_KEY")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-env-file\n", encoding="utf-8")
    assert command(folder, "--yes", "--max-variants", "1").exit_code == 0
    assert openai_stub.requests[-1]["auth"] == "Bearer from-env-file"


def test_yes_starts_without_a_question(project):
    folder = project()
    result = command(folder, "--yes", "--max-variants", "1")
    assert result.exit_code == 0 and len(runs(folder)) == 1
    assert "Together: 1 run, 2 answers" in result.output


def test_command_without_anything_to_try(project, tmp_path):
    folder = project(**{"top_k: 2": "top_k: 6"})
    result = command(folder, "--yes")
    assert result.exit_code == 0 and "nothing to try" in result.output
    assert runs(folder) == []


def test_later_diagnosis_keeps_the_result_of_a_trial(project):
    """It can have cost money."""
    folder = project()
    command(folder, "--yes", "--max-variants", "1")
    before = json.loads((folder / "diagnosis.json").read_text(encoding="utf-8"))["trial"]
    result = CliRunner().invoke(app, ["diagnose", str(folder), "--weak-below", "0.6"])
    assert result.exit_code == 0 and before["runs"] in result.output
    after = json.loads((folder / "diagnosis.json").read_text(encoding="utf-8"))
    assert after["trial"] == before
    assert (after["weak_below"], after["trial"]["weak_below"]) == (0.6, 0.7)


def test_damaged_diagnosis_file_is_replaced(project):
    folder = project()
    for text in ("{", "[]", '{"trial": {"base": 1}}'):
        (folder / "diagnosis.json").write_text(text, encoding="utf-8")
        assert CliRunner().invoke(app, ["diagnose", str(folder)]).exit_code == 0
        assert json.loads((folder / "diagnosis.json").read_text(encoding="utf-8"))["trial"] is None


def test_command_names_failed_runs_and_does_not_hide_their_cost(project, monkeypatch):
    folder = project()
    monkeypatch.setattr(benchmark, "run", lambda config, target: 1 / 0)
    result = command(folder, "--yes", "--max-variants", "1")
    assert result.exit_code == 1
    assert "top-k-5 failed: ZeroDivisionError" in result.output
    assert "without the failed runs" in result.output
