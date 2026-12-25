"""The "Diagnosis" section of the reports. The reader may never have used RAGAS."""

import re
from pathlib import Path

import pytest
from factories import make_run
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.diagnose import (
    MEANINGS,
    STAGES,
    TITLES,
    Cause,
    Comparison,
    Diagnosis,
    DiagnosisResult,
    Fact,
    Group,
    SearchCheck,
    Stage,
    Suggestion,
    Trial,
    WeakScore,
    load_diagnosis,
)
from ragscope.report import METRICS, render_html, render_markdown
from ragscope.runner import load_run

RENDERERS = [render_markdown, render_html]


def weak(id="q1", cause=Cause.NOT_RETRIEVED, **changes):
    fields = {
        "question": f"How is {id} brewed?",
        "reference": "With hot water.",
        "answer": "I do not know.",
        "certain": True,
        "reason": "The search missed it.",
        "facts": [
            Fact(text="Use hot water.", exact=True, stage=Stage.TOO_LOW, source="brew.md", rank=6),
        ],
        "scores": {"context_recall": WeakScore(value=0.25, reasons=["No context says this."])},
    }
    return Diagnosis(id=id, cause=cause, **(fields | changes))


def change(name, fixes=None, **fields):
    check = fixes and SearchCheck(questions=9, before=3, after=5, fixes=fixes, breaks=[])
    unchecked = None if fixes else "Only new answers can show if this helps."
    return Suggestion(name=name, change=name, why="Because.", variant={}, check=check, unchecked=unchecked)


def make_diagnosis(*found, groups=(), **fields):
    values = {"run_id": make_run().id, "weak_below": 0.7, "questions": 12, "notes": []}
    return DiagnosisResult(weak=list(found), groups=list(groups), **(values | fields))


def make_trial(**fields):
    tried = Comparison(
        name="more",
        change="top_k 2 -> 5",
        fixed=["q1"],
        worse=["q7"],
        unknown=[],
        weak=1,
        scores={"context_recall": (0.5, 0.75)},
        cost_per_question=(0.001, 0.002),
        latency_p50_ms=(100, 150),
    )
    values = {"base": "b", "runs": "r", "weak_below": 0.7, "questions": 12, "base_weak": 2, "cost_usd": 0.5}
    return Trial(**(values | {"variants": [tried]} | fields))


def plain(text):
    """Without Markdown escapes and HTML tags, so one test fits both reports."""
    text = re.sub(r"<style>.*?</style>|<[a-z/][^>]*>", " ", text, flags=re.DOTALL)
    text = text.replace("\\", "").replace("*", "").replace("`", "").replace("&#39;", "'")
    return re.sub(r"\s+", " ", text.replace("-&gt;", "->").replace("&#34;", '"'))


def section(render, result, run=None):
    """Only the Diagnosis section."""
    text = plain(render([run or make_run()], result))
    return text.split(" Diagnosis ", 1)[1].split("Questions, lowest scores first")[0]


# --- The words


def test_everything_that_can_be_shown_is_explained():
    assert set(MEANINGS) == set(TITLES) == set(Cause)
    assert set(STAGES) == set(Stage)
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert all(f"| {title} |" in readme for title in TITLES.values())
    assert set(METRICS) == {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}


@pytest.mark.parametrize("render", RENDERERS)
def test_summary_counts_the_causes_and_says_what_they_mean(render):
    result = make_diagnosis(weak("q1"), weak("q2"), weak("q3", Cause.MADE_UP))
    text = section(render, result)
    assert "3 of 12 questions are weak" in text and "0.7" in text
    for cause, ids in ((Cause.NOT_RETRIEVED, "q1, q2"), (Cause.MADE_UP, "q3")):
        assert text.index(TITLES[cause]) < text.index(MEANINGS[cause])
        assert ids in text
    assert text.index(TITLES[Cause.NOT_RETRIEVED]) < text.index(TITLES[Cause.MADE_UP])  # most frequent first
    assert MEANINGS[Cause.UNCLEAR] not in text


@pytest.mark.parametrize("render", RENDERERS)
def test_a_metric_name_never_stands_without_its_meaning(render):
    text = section(render, make_diagnosis(weak()))
    assert METRICS["context_recall"] in text
    assert "1 of 12 questions is weak" in text


@pytest.mark.parametrize("render", RENDERERS)
def test_a_rubric_is_explained_with_its_own_question(render):
    run = make_run()
    run.config["rubrics"] = {"tone": {"question": "Is it polite?"}}
    scores = {"tone": WeakScore(value=0, reasons=["Rude."])}
    assert "Is it polite?" in section(render, make_diagnosis(weak(scores=scores)), run)


# --- One question


@pytest.mark.parametrize("render", RENDERERS)
def test_question_shows_its_cause_and_all_the_evidence(render):
    text = section(render, make_diagnosis(weak()))
    for expected in (
        "How is q1 brewed?",
        "The search missed it.",
        "sure",
        "With hot water.",
        "I do not know.",
        "Use hot water.",
        "brew.md",
        STAGES[Stage.TOO_LOW],
        "rank 6",
        "0.25",
        "No context says this.",
    ):
        assert expected in text
    assert "likely" in section(render, make_diagnosis(weak(certain=False)))


@pytest.mark.parametrize("render", RENDERERS)
def test_same_needed_text_is_shown_once(render):
    """Two statements of the judge can stand in the same sentence."""
    fact = weak().facts[0]
    other = fact.model_copy(update={"exact": False})
    assert section(render, make_diagnosis(weak(facts=[fact, other]))).count("Use hot water.") == 1
    other.rank = 7
    assert section(render, make_diagnosis(weak(facts=[fact, other]))).count("Use hot water.") == 2


@pytest.mark.parametrize("render", RENDERERS)
def test_question_without_an_answer(render):
    result = make_diagnosis(weak(cause=Cause.UNCLEAR, answer=None, certain=False, facts=[], scores={}))
    text = section(render, result)
    assert "No answer" in text and "None" not in text
    assert "likely)" not in text  # an unclear cause is not a likely one


@pytest.mark.parametrize("render", RENDERERS)
def test_question_gets_the_change_that_helps_this_question(render):
    group = Group(
        cause=Cause.NOT_RETRIEVED,
        questions=["q1", "q2", "q3"],
        suggestions=[change("vector", ["q1"]), change("hybrid", ["q1", "q2"])],
    )
    text = section(render, make_diagnosis(weak("q1"), weak("q2"), weak("q3"), groups=[group]))
    first, second, third = text.split("Weak questions")[1].split("brewed?")[1:4]
    assert "vector" in first
    assert "hybrid" in second and "vector" not in second
    assert "None of the checked changes" in third


@pytest.mark.parametrize("render", RENDERERS)
def test_question_gets_an_unchecked_change_or_the_advice(render):
    groups = [
        Group(cause=Cause.MADE_UP, questions=["q1"], suggestions=[change("strict prompt")]),
        Group(cause=Cause.NOT_IN_DOCUMENTS, questions=["q2"], advice="Add the missing text."),
    ]
    result = make_diagnosis(weak("q1", Cause.MADE_UP), weak("q2", Cause.NOT_IN_DOCUMENTS), groups=groups)
    first, second = section(render, result).split("Weak questions")[1].split("brewed?")[1:3]
    assert "strict prompt" in first
    assert "Add the missing text." in second


# --- What to try, and what the test showed


@pytest.mark.parametrize("render", RENDERERS)
def test_suggestions_are_not_sold_as_facts(render):
    group = Group(
        cause=Cause.NOT_RETRIEVED,
        questions=["q1"],
        suggestions=[change("vector", ["q1"])],
        left_out=["chunk_size 500 -> 300"],
    )
    text = section(render, make_diagnosis(weak(), groups=[group]))
    assert "suggestions to test, not facts" in text
    assert "vector" in text and "Because." in text and "5 of 9 questions instead of 3" in text
    assert "chunk_size 500 -> 300" in text
    assert "--try" in text


@pytest.mark.parametrize("render", RENDERERS)
def test_result_of_a_trial(render):
    trial = make_trial(winner="more", warnings=["Only 12 questions."], errors={"x": "no connection"})
    group = Group(cause=Cause.NOT_RETRIEVED, questions=["q1"], suggestions=[change("vector", ["q1"])])
    result = make_diagnosis(weak(), trial=trial, groups=[group])
    text = section(render, result)
    assert "Best change: top_k 2 -> 5" in text
    for expected in (
        "more: top_k 2 -> 5",
        "fixed 1 (q1)",
        "got worse 1 (q7)",
        "context_recall 0.50 -> 0.75",
        "100 -> 150 ms",
    ):
        assert expected in text
    assert "$0.00100 -> $0.00200" in text and "$0.5000" in text
    assert "Only 12 questions." in text and "no connection" in text
    assert "without the failed runs" in text
    assert "--try" not in text  # it was already done
    assert "top_k 2 -> 5" in text.split("Weak questions")[1]  # the change that fixed it stands next to q1


@pytest.mark.parametrize("render", RENDERERS)
def test_trial_says_why_the_run_was_repeated(render):
    """Its number of weak questions can differ from the number above, which looks wrong without a reason."""
    again = make_trial(base_again="the documents changed after it")
    assert "the documents changed after it" in section(render, make_diagnosis(weak(), trial=again))
    assert "run again" not in section(render, make_diagnosis(weak(), trial=make_trial()))


@pytest.mark.parametrize("render", RENDERERS)
def test_a_real_run_decides_what_stands_next_to_a_question(render):
    """The winner comes first if it fixed the question. If no change fixed it, the suggestion stays."""
    other = (
        make_trial().variants[0].model_copy(update={"name": "other", "change": "overlap", "fixed": ["q2"]})
    )
    winner = other.model_copy(update={"name": "won", "change": "hybrid", "fixed": ["q1"], "worse": []})
    first = other.model_copy(update={"name": "first", "change": "bigger", "fixed": ["q1"]})
    group = Group(cause=Cause.NOT_RETRIEVED, questions=["q1", "q3"], suggestions=[change("vector", ["q3"])])
    trial = make_trial(variants=[first, other, winner], winner="won")
    text = section(render, make_diagnosis(weak("q1"), weak("q3"), trial=trial, groups=[group]))
    one, three = text.split("Weak questions")[1].split("brewed?")[1:3]
    assert "hybrid. In the test, this fixed the question." in one and "bigger" not in one
    assert "vector" in three and "In the test" not in three


@pytest.mark.parametrize("render", RENDERERS)
def test_trial_with_free_models_shows_no_cost(render):
    trial = make_trial(cost_usd=0)
    trial.variants[0].cost_per_question = (0, 0)
    text = section(render, make_diagnosis(weak(), trial=trial))
    assert "free" in text and "$0.00000" not in text
    assert "without the failed runs" not in text


@pytest.mark.parametrize("render", RENDERERS)
def test_trial_that_did_not_help(render):
    trial = make_trial(not_run={"other": "it would go over the cost limit"})
    text = section(render, make_diagnosis(weak(), trial=trial))
    assert "No change helps" in text and "Best change" not in text
    assert "other" in text and "it would go over the cost limit" in text


# --- The page as a whole


@pytest.mark.parametrize("render", RENDERERS)
def test_diagnosis_stands_before_the_long_list_of_questions(render):
    text = render([make_run()], make_diagnosis(weak()))
    assert text.index("Latency p50") < text.index("Diagnosis") < text.index("Questions, lowest scores first")


@pytest.mark.parametrize("render", RENDERERS)
def test_report_without_a_diagnosis_does_not_mention_it(render):
    assert "Diagnosis" not in render([make_run()])


@pytest.mark.parametrize("render", RENDERERS)
def test_run_without_weak_questions(render):
    text = section(render, make_diagnosis(notes=["The documents changed after this run."]))
    assert "No weak questions" in text and "The documents changed after this run." in text
    assert "What to try" not in text


def test_html_escapes_the_diagnosis():
    attack = "<script>alert(1)</script>"
    fact = Fact(text=attack, exact=True, stage=Stage.SENT, source=attack)
    scores = {attack: WeakScore(value=0, reasons=[attack])}
    found = weak(id=attack, question=attack, reference=attack, answer=attack, reason=attack, facts=[fact])
    found.scores = scores
    group = Group(cause=found.cause, questions=[attack], advice=attack, suggestions=[change(attack)])
    group.left_out = [attack]
    trial = make_trial(warnings=[attack], errors={attack: attack}, not_run={attack: attack}, base=attack)
    trial.variants[0].change = attack
    html = render_html([make_run()], make_diagnosis(found, groups=[group], trial=trial, notes=[attack]))
    assert "<script" not in html


def test_markdown_keeps_its_tables_and_lists():
    found = weak(question="a | b\n# c", answer="x\n\n# y <img src=x>")
    text = render_markdown([make_run()], make_diagnosis(found, trial=make_trial()))
    assert "a \\| b # c" in text and "x # y &lt;img" in text
    tables = [line for line in text.splitlines() if line.startswith("|")]
    assert all(line.endswith("|") for line in tables)
    assert "\n\n\n" not in text.split("## Diagnosis")[1].split("## Questions")[0]


def test_markdown_shows_only_the_first_questions_and_says_so():
    result = make_diagnosis(*(weak(f"q{n}") for n in range(1, 13)))
    text = section(render_markdown, result)
    assert "How is q10 brewed?" in text and "How is q11 brewed?" not in text
    assert "2 more" in text
    assert "How is q12 brewed?" in section(render_html, result)


# --- Saved next to the run


def test_diagnosis_is_read_back_as_it_was_saved(tmp_path):
    group = Group(cause=Cause.NOT_RETRIEVED, questions=["q1"], suggestions=[change("vector", ["q1"])])
    result = make_diagnosis(weak(), groups=[group], trial=make_trial())
    (tmp_path / "diagnosis.json").write_text(result.model_dump_json(), encoding="utf-8")
    assert load_diagnosis(tmp_path) == result


def test_missing_or_damaged_diagnosis_is_no_diagnosis(tmp_path):
    assert load_diagnosis(tmp_path) is None
    for text in ("{", "[]", '{"run_id": 1}'):
        (tmp_path / "diagnosis.json").write_text(text, encoding="utf-8")
        assert load_diagnosis(tmp_path) is None


def invoke(*arguments):
    return CliRunner().invoke(app, [str(argument) for argument in arguments])


def test_diagnose_adds_the_section_to_the_reports_of_the_run(saved, no_local_models):
    folder = saved("How long does green tea steep?", "Green tea steeps for 2 minutes.")
    result = invoke("diagnose", folder)
    assert result.exit_code == 0, result.output
    assert "report.html" in result.output
    for name, render in (("report.html", render_html), ("report.md", render_markdown)):
        text = (folder / name).read_text(encoding="utf-8")
        assert "What went wrong" in text
        assert text == render([load_run(folder)], load_diagnosis(folder))


def test_report_command_keeps_the_section_of_a_single_run(saved, no_local_models, tmp_path):
    folder = saved("How long does green tea steep?", "Green tea steeps for 2 minutes.")
    invoke("diagnose", folder)
    assert invoke("report", folder, "--output", tmp_path / "one").exit_code == 0
    assert "What went wrong" in (tmp_path / "one.md").read_text(encoding="utf-8")
    assert invoke("report", folder, folder, "--output", tmp_path / "two").exit_code == 0
    assert "What went wrong" not in (tmp_path / "two.md").read_text(encoding="utf-8")
