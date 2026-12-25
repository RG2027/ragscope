import json

import pytest
from factories import BLACK, DOCS, FILLER, NOT_FOUND, OWN, OWN_CONFIG, missing, precision, score
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.diagnose import TITLES, Cause, Stage, diagnose
from ragscope.metrics import Check, Score
from ragscope.types import RagscopeError


def only(folder, **options):
    [diagnosis] = diagnose(folder, **options).weak
    return diagnosis


def test_a_good_answer_gets_no_diagnosis(saved):
    result = diagnose(saved("How long does black tea steep?", "Four minutes.", BLACK, scores={}))
    assert (result.questions, result.weak) == (1, [])


@pytest.mark.parametrize("evidence", ["White tea steeps for 6 minutes at 75 degrees.", None])
def test_fact_that_is_in_no_document(saved, evidence):
    reference = "White tea steeps for 6 minutes at 75 degrees."
    found = only(saved("How long does white tea steep?", reference, evidence, scores=missing(reference)))
    assert found.cause == Cause.NOT_IN_DOCUMENTS
    assert found.certain == (evidence is not None)


@pytest.mark.parametrize("evidence", [BLACK, None])
def test_fact_that_the_search_did_not_return(saved, evidence):
    question = "How long does this take?"  # shares no word with the tea document
    found = only(saved(question, BLACK, evidence, scores=missing(BLACK), docs=DOCS | FILLER))
    assert found.cause == Cause.NOT_RETRIEVED
    [fact] = found.facts
    assert (fact.source, fact.rank, fact.sent) == ("tea.md", None, False)
    assert found.certain == (evidence is not None)


@pytest.mark.parametrize("evidence", [BLACK, None])
def test_fact_below_top_k_shows_its_rank(saved, evidence):
    notes = {f"n{i}.md": f"# Long steep {i}\n\nHow long does long tea steep, long tea {i}?" for i in range(4)}
    found = only(
        saved("How long does long tea steep?", BLACK, evidence, scores=missing(BLACK), docs=DOCS | notes)
    )
    assert found.cause == Cause.RANKED_TOO_LOW
    assert 2 < found.facts[0].rank <= 20
    assert str(found.facts[0].rank) in found.reason


def test_right_chunk_after_useless_ones(saved):
    checks = [Check(passed=False, subject="Context 1"), Check(passed=True, subject="Context 2")]
    scores = {"context_precision": Score(value=0.5, checks=checks)}
    notes = {"n.md": "# Black tea\n\nBlack tea, black tea, how long?"}
    folder = saved("How long black tea?", "Four minutes.", BLACK, "Four minutes.", scores, docs=DOCS | notes)
    found = only(folder)
    assert found.cause == Cause.RANKED_TOO_LOW and "position 2" in found.reason


@pytest.mark.parametrize("position, cause", [(2, Cause.INCOMPLETE_OR_OFF_TOPIC), (3, Cause.RANKED_TOO_LOW)])
def test_unused_chunk_far_behind_useless_ones(saved, position, cause):
    notes = {
        f"n{i}.md": f"# Long {i}\n\nHow long does long tea steep, long tea {i}?" for i in range(position - 1)
    }
    scores = NOT_FOUND | precision(*[False] * (position - 1), True)
    folder = saved(
        "How long does long tea steep?",
        "Four minutes.",
        BLACK,
        scores=scores,
        docs={"tea.md": DOCS["tea.md"]} | notes,
        config={"top_k: 2": f"top_k: {position}"},
    )
    assert only(folder).cause == cause


def test_quote_that_another_chunk_repeats(saved):
    """The judge found the whole reference in the contexts, so the search is not to blame."""
    scores = {"faithfulness": score(0.5, "Milk is added first.")}
    docs = DOCS | FILLER | {"faq.md": "# How long does this take?\n\nFour minutes for black tea."}
    folder = saved("How long does this take?", "Four minutes.", BLACK, "Four minutes.", scores, docs=docs)
    found = only(folder)
    assert (found.cause, found.certain) == (Cause.MADE_UP, False)


def test_words_that_the_judge_does_not_accept_are_unclear(saved):
    folder = saved("How long does black tea steep?", BLACK, scores=missing(BLACK))
    assert only(folder).cause == Cause.UNCLEAR


def test_part_of_the_reference_that_the_quote_does_not_cover(saved):
    other = "Vouchers are sold at the desk."
    scores = {
        "context_recall": score(0.5, other, passed=[BLACK]),
        "correctness": score(0.5, "correctness"),
    }
    question = "How long does black tea steep in boiling water?"
    folder = saved(
        question,
        f"{BLACK} {other}",
        BLACK,
        BLACK,
        scores,
        docs=DOCS | FILLER,
        config={"top_k: 2": "top_k: 1"},
    )
    found = only(folder)
    assert found.cause in (Cause.NOT_RETRIEVED, Cause.RANKED_TOO_LOW)
    assert found.facts[-1].source == "shop.md"


def test_quote_that_is_not_copied_word_for_word(saved):
    quote = "Black teas steep four minutes in boiling water."
    found = only(saved("How long does this take?", BLACK, quote, scores=missing(BLACK), docs=DOCS | FILLER))
    assert (found.cause, found.certain) == (Cause.NOT_RETRIEVED, False)


def test_reranker_that_puts_the_right_chunk_last_is_named(saved, monkeypatch):
    from ragscope.rerankers.embedding import EmbeddingReranker

    monkeypatch.setattr(EmbeddingReranker, "rerank", lambda self, q, chunks, k: chunks[::-1][:k])
    change = {"top_k: 2": "top_k: 1\n  reranker: embedding\n  candidates: 4"}
    found = only(saved("How long does black tea steep?", BLACK, BLACK, scores=missing(BLACK), config=change))
    assert found.cause == Cause.RANKED_TOO_LOW
    assert "re-ranker" in found.reason and "rank 1," in found.reason


def test_fact_that_no_single_chunk_contains(saved):
    change = {"name: markdown, chunk_size: 4000": "name: fixed, chunk_size: 40"}
    found = only(saved("How long does black tea steep?", BLACK, BLACK, scores=missing(BLACK), config=change))
    assert (found.cause, found.certain) == (Cause.BAD_CHUNKING, True)


STEPS = {
    "steps.md": "# Brew\n\nFill the kettle with fresh water.\n\n## Then\n\nPour it over the leaves slowly."
}


@pytest.mark.parametrize(
    "evidence", [["Fill the kettle with fresh water.", "Pour it over the leaves slowly."], None]
)
def test_two_facts_that_belong_together_but_are_in_two_chunks(saved, evidence):
    first, second = "Fill the kettle with fresh water.", "Pour it over the leaves slowly."
    scores = {"context_recall": score(0.5, second, passed=[first]), "correctness": score(0.5, "correctness")}
    change = {"top_k: 2": "top_k: 1"}
    folder = saved(
        "How do I brew with a kettle and fresh water?",
        f"{first} {second}",
        evidence,
        first,
        scores,
        docs=STEPS | DOCS,
        config=change,
    )
    assert only(folder).cause == Cause.BAD_CHUNKING


def test_fact_buried_in_a_very_big_chunk(saved):
    rules = " ".join(f"Rule {i} says that visitor number {i} has to be polite." for i in range(60))
    docs = {"rules.md": f"# Rules\n\n{rules} Umbrellas stay in the hall. {rules}"}
    recall = {"context_recall": score(1, passed=["Umbrellas stay in the hall."])}
    folder = saved(
        "What do the rules say about umbrellas?",
        "They stay in the hall.",
        "Umbrellas stay in the hall.",
        scores=NOT_FOUND | recall | {"context_precision": score(1, passed=["Context 1"])},
        docs=docs,
        config={"chunk_size: 4000": "chunk_size: 9000"},
    )
    found = only(folder)
    assert (found.cause, found.certain) == (Cause.BAD_CHUNKING, False)


@pytest.mark.parametrize("evidence", [BLACK, None])
def test_invented_claims_are_quoted(saved, evidence):
    scores = {"faithfulness": score(0.5, "Milk is added first.", passed=[BLACK])}
    answer = "Black tea steeps for four minutes. Milk is added first."
    found = only(saved("How long does black tea steep?", "Four minutes.", evidence, answer, scores))
    assert found.cause == Cause.MADE_UP
    assert "Milk is added first." in found.reason


@pytest.mark.parametrize(
    "answer, scores",
    [
        ("Four minutes.", {"correctness": score(0.5, "correctness")}),  # misses the temperature
        ("I do not know.", {"answer_relevancy": score(0, "?"), "correctness": score(0, "correctness")}),
        ("Four minutes at 100 degrees. The shop opens at nine.", {"answer_relevancy": score(0.5)}),
    ],
)
def test_answer_that_misses_a_part_or_adds_too_much(saved, answer, scores):
    folder = saved("How do I brew black tea?", "Four minutes at 100 degrees.", BLACK, answer, scores)
    assert only(folder).cause == Cause.INCOMPLETE_OR_OFF_TOPIC


def test_refusal_although_the_text_was_there(saved):
    scores = {"answer_relevancy": score(0, "?"), "correctness": score(0, "correctness")}
    found = only(saved("How do I brew black tea?", "Four minutes.", BLACK, scores=scores))
    assert "says that it does not know" in found.reason


def test_refusal_is_not_an_invented_claim(saved):
    """Judges count "the context does not say this" as a claim without support when the context says it."""
    scores = NOT_FOUND | {
        "faithfulness": score(0, "The context does not say how long."),
        "context_precision": score(1, passed=["Context 1"]),
    }
    answer = "I do not know. The context does not say how long."
    found = only(saved("How do I brew black tea?", "Four minutes.", BLACK, answer, scores))
    assert found.cause == Cause.INCOMPLETE_OR_OFF_TOPIC


def test_verdict_that_contradicts_the_answer_is_unclear(saved):
    scores = {"correctness": score(0, "correctness")}
    folder = saved("How long does black tea steep?", "Four minutes.", BLACK, "Four minutes.", scores)
    assert only(folder).cause == Cause.UNCLEAR


def test_failed_question_is_unclear_and_shows_the_error(saved):
    found = only(saved("How long?", "Four minutes.", BLACK, error="TimeoutError: too slow"))
    assert found.cause == Cause.UNCLEAR and "TimeoutError: too slow" in found.reason


def test_reference_that_matches_only_a_little_is_unclear(saved):
    reference = "The shop closes at six in summer."
    found = only(saved("When does it close?", reference, scores=missing(reference)))
    assert found.cause == Cause.UNCLEAR


def test_right_refusal_is_not_weak(saved):
    scores = {"answer_relevancy": score(0, "?"), "context_precision": score(0, "Context 1")}
    folder = saved("Can I rent a boat?", "The documents do not say this.", scores=scores)
    assert diagnose(folder).weak == []


def test_own_pipeline_says_what_cannot_be_known(saved):
    folder = saved("Black tea?", BLACK, BLACK, scores=missing(BLACK), own=OWN, config=OWN_CONFIG)
    found = only(folder)
    assert found.cause == Cause.UNCLEAR
    assert "own pipeline" in found.reason and "not in the contexts" in found.reason


def test_own_pipeline_can_still_show_invented_claims(saved):
    scores = {"faithfulness": score(0, "We accept gold.")}
    quote = "We accept cash."
    folder = saved("How to pay?", "Cash.", quote, "Cash or gold.", scores, own=OWN, config=OWN_CONFIG)
    assert only(folder).cause == Cause.MADE_UP


def test_run_without_saved_ranks_does_not_guess(saved):
    folder = saved("How long does this take?", BLACK, BLACK, scores=missing(BLACK), docs=DOCS | FILLER)
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
    for item in trace["traces"]:
        for span in item["spans"]:
            span.pop("found")
    (folder / "trace.json").write_text(json.dumps(trace), encoding="utf-8")
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    del record["documents_sha256"]  # as in a run of an older version
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    result = diagnose(folder)
    assert result.weak[0].cause == Cause.UNCLEAR and "rank" in result.weak[0].reason
    assert ["ranks" in note for note in result.notes] == [True]


def test_changed_documents_are_pointed_out(saved, tmp_path):
    folder = saved("How long does black tea steep?", BLACK, BLACK, scores=missing(BLACK))
    assert diagnose(folder).notes == []
    (tmp_path / "docs" / "tea.md").write_text("Nothing about it any more.", encoding="utf-8")
    result = diagnose(folder)
    assert "changed" in result.notes[0]
    assert not any(diagnosis.certain for diagnosis in result.weak)


def test_the_limit_for_weak_scores_can_be_changed(saved):
    scores = {"answer_relevancy": score(0.75, passed=["?"])}
    folder = saved("How long does black tea steep?", "Four minutes.", BLACK, "Four minutes.", scores)
    assert diagnose(folder).weak == []
    assert diagnose(folder, weak_below=0.75).weak == []  # not below it
    assert list(only(folder, weak_below=0.8).scores) == ["answer_relevancy"]


def test_moved_run_needs_the_config(saved, tmp_path_factory, tmp_path):
    folder = saved("How long does black tea steep?", BLACK, BLACK, scores=missing(BLACK))
    moved = folder.rename(tmp_path_factory.mktemp("elsewhere") / "run")
    with pytest.raises(RagscopeError, match="--config"):
        diagnose(moved)
    assert diagnose(moved, config=tmp_path / "config.yaml").questions == 1


def test_changed_dataset_is_refused(saved, tmp_path):
    folder = saved("How long does black tea steep?", BLACK, BLACK)
    (tmp_path / "golden.jsonl").write_text('{"id": "q1", "question": "Other?", "reference": "x"}')
    with pytest.raises(RagscopeError, match="changed after this run"):
        diagnose(folder)


def test_run_without_scores_cannot_be_diagnosed(saved):
    folder = saved("How long does black tea steep?", BLACK, BLACK)
    text = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    text["items"][0]["scores"] = {}
    (folder / "run.json").write_text(json.dumps(text), encoding="utf-8")
    with pytest.raises(RagscopeError, match="no scores"):
        diagnose(folder)


def test_a_bare_yes_is_not_a_missing_fact(saved):
    """Judges sometimes list the "Yes." of the reference as a statement of its own."""
    scores = {
        "context_recall": score(0.5, "Yes.", passed=[BLACK]),
        "answer_relevancy": score(0.4, passed=["?"]),
    }
    folder = saved("Does black tea steep long?", f"Yes. {BLACK}", answer=f"{BLACK} Bye.", scores=scores)
    assert only(folder).cause == Cause.INCOMPLETE_OR_OFF_TOPIC


def test_a_located_fact_counts_more_than_words_that_match_nothing(saved):
    other = "Everybody loves relaxing afterwards."
    folder = saved(
        "How long does this take?", f"{BLACK} {other}", scores=missing(BLACK, other), docs=DOCS | FILLER
    )
    assert only(folder).cause == Cause.NOT_RETRIEVED


def command(*arguments):
    return CliRunner().invoke(app, ["diagnose", *map(str, arguments)])


def test_command_shows_cause_evidence_and_scores_and_saves_them(saved):
    result = command(folder := saved("How long does this take?", BLACK, BLACK, scores=missing(BLACK)))
    assert result.exit_code == 0
    for text in ("1 of 1 questions", "How long does this take?", BLACK, "tea.md", "context_recall 0.00"):
        assert text in result.output
    [weak] = json.loads((folder / "diagnosis.json").read_text(encoding="utf-8"))["weak"]
    assert TITLES[weak["cause"]] in result.output
    assert weak["facts"][0]["stage"] in Stage.__members__.values()


def test_command_says_when_nothing_is_weak(saved):
    result = command(saved("How long does black tea steep?", "Four minutes.", BLACK, scores={}))
    assert result.exit_code == 0
    assert "No weak questions" in result.output


def test_command_reports_a_problem_without_a_traceback(tmp_path):
    result = command(tmp_path)
    assert result.exit_code == 2
    assert "No run found" in result.output


def test_command_takes_the_limit_and_the_config(saved, tmp_path):
    scores = {"answer_relevancy": score(0.75, passed=["?"])}
    folder = saved("How long does black tea steep?", "Four minutes.", BLACK, "Four minutes.", scores)
    result = command(folder, "--weak-below", "0.8", "--config", tmp_path / "config.yaml")
    assert "1 of 1 questions" in result.output
    assert command(folder, "--weak-below", "1.5").exit_code == 2
