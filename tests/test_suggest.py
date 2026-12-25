import json
import os
import sys

import pytest
import yaml
from factories import (
    BLACK,
    DOCS,
    FILLER,
    NOT_FOUND,
    OWN,
    OWN_CONFIG,
    missing,
    precision,
    score,
)
from typer.testing import CliRunner

from ragscope import registry
from ragscope.benchmark import run_benchmark, variant_configs
from ragscope.cli import app
from ragscope.config import BenchmarkConfig, load_config
from ragscope.dataset import load_dataset
from ragscope.diagnose import Cause, diagnose
from ragscope.suggest import COMPLETE, GROUNDED, reaches_model, suggest

LONG = {f"n{i}.md": f"# Long steep {i}\n\nHow long does long tea steep, long tea {i}?" for i in range(4)}
GREEN = "Green tea steeps for two minutes at 80 degrees."


def groups(folder, **options):
    return {group.cause: group for group in suggest(diagnose(folder), **options)}


def only(folder, **options):
    [group] = groups(folder, **options).values()
    return group


def names(group):
    return [suggestion.name for suggestion in group.suggestions]


def named(group, name):
    return next(suggestion for suggestion in group.suggestions if suggestion.name == name)


def low(saved, **changes):
    """The right chunk is found, but below top_k."""
    docs = changes.pop("docs", DOCS | LONG)
    return saved("How long does long tea steep?", BLACK, BLACK, scores=missing(BLACK), docs=docs, **changes)


def test_top_k_goes_up_to_the_rank_of_the_right_chunk(saved, no_local_models):
    folder = low(saved)
    rank = diagnose(folder).weak[0].facts[0].rank
    found = named(only(folder), f"top-k-{rank}")
    assert found.change == f"top_k 2 -> {rank}"
    assert found.variant == {"pipeline": {"top_k": rank}}
    assert (found.check.before, found.check.after, found.check.questions) == (0, 1, 1)
    assert (found.check.fixes, found.check.breaks) == (["q1"], [])


MANY = {f"n{i:02}.md": f"# Long steep {i}\n\nHow long does long tea steep, tea {i}?" for i in range(13)}


def test_top_k_does_not_go_up_without_limit(saved, no_local_models):
    folder = low(saved, docs=DOCS | MANY)
    assert diagnose(folder).weak[0].facts[0].rank > 10
    assert not any(name.startswith("top-k") for name in names(only(folder)))


GREEN_QUESTION = ("How does green tea steep at 80 degrees? Use fresh water?", GREEN, GREEN)


def test_check_shows_what_a_change_breaks(saved, fake_fastembed):
    """The fake re-ranker turns the order around: good for q1 and q2, bad for q3."""
    again = [("How long does the long tea steep?", BLACK, BLACK)]
    found = named(only(low(saved, weak=again, healthy=[GREEN_QUESTION])), "cross-encoder")
    assert found.variant["pipeline"] == {"reranker": {"name": "cross_encoder"}, "candidates": 20}
    assert (found.check.fixes, found.check.breaks) == (["q1", "q2"], ["q3"])
    assert (found.check.before, found.check.after, found.check.questions) == (1, 2, 3)


def test_change_that_breaks_as_much_as_it_fixes_is_left_out(saved, fake_fastembed):
    group = only(low(saved, healthy=[GREEN_QUESTION]))
    assert "cross-encoder" not in names(group)
    assert "reranker none -> cross_encoder, candidates 20" in group.left_out


def test_reranker_that_does_harm_can_be_removed(saved, monkeypatch, no_local_models):
    from ragscope.rerankers.embedding import EmbeddingReranker

    monkeypatch.setattr(EmbeddingReranker, "rerank", lambda self, q, chunks, k: chunks[::-1][:k])
    change = {"top_k: 2": "top_k: 1\n  reranker: embedding\n  candidates: 4"}
    folder = saved("How long does black tea steep?", BLACK, BLACK, scores=missing(BLACK), config=change)
    found = named(only(folder), "no-reranker")
    assert found.variant == {"pipeline": {"reranker": None}}
    assert found.check.fixes == ["q1"]


def test_changes_that_do_not_help_the_search_are_left_out(saved, no_local_models):
    """The question shares no word with the document, so smaller chunks change nothing for BM25."""
    folder = saved("How long does this take?", BLACK, BLACK, scores=missing(BLACK), docs=DOCS | FILLER)
    group = only(folder)
    assert group.cause == Cause.NOT_RETRIEVED
    assert group.left_out == ["chunk_size 4000 -> 1000", "chunk_size 4000 -> 500"]
    assert names(group) == ["hybrid", "vector", "hybrid-cross-encoder"]


def test_search_that_misses_a_text_can_be_replaced(saved, fake_fastembed):
    """The fake local model compares only the length of the texts. BM25 finds the words at once."""
    change = {
        "embedding: {provider: fake}": "embedding: {provider: local, model: m}",
        "retriever: bm25": "retriever: vector",
    }
    question = "How long does black tea steep?"
    folder = saved(question, BLACK, BLACK, scores=missing(BLACK), docs=DOCS | FILLER, config=change)
    found = named(only(folder), "bm25")
    assert found.variant == {"pipeline": {"retriever": {"name": "bm25"}}}
    assert found.check.fixes == ["q1"]


@pytest.fixture
def third_place(monkeypatch):
    """A re-ranker that puts the right chunk at position 3."""
    from ragscope.rerankers.embedding import EmbeddingReranker

    def rerank(self, question, chunks, top_k):
        others = [chunk for chunk in chunks if BLACK not in chunk.text]
        return [*others[:2], *(chunk for chunk in chunks if BLACK in chunk.text), *others[2:]]

    monkeypatch.setattr(EmbeddingReranker, "rerank", rerank)


def test_change_that_finds_the_text_below_top_k_gets_a_larger_top_k(saved, third_place, fake_fastembed):
    found = named(only(low(saved, docs=DOCS | MANY)), "embedding-reranker-top-k-3")
    assert found.variant["pipeline"] == {"reranker": {"name": "embedding"}, "candidates": 20, "top_k": 3}
    assert "top_k 2 -> 3" in found.change
    assert found.check.fixes == ["q1"]


def test_no_second_change_if_a_larger_top_k_is_enough(saved, third_place, fake_fastembed):
    group = only(low(saved))
    assert "top-k-5" in names(group)
    assert not any("reranker" in name for name in names(group))


def test_nothing_helps(saved, fake_fastembed, monkeypatch):
    """Then no time is spent on the other questions, and the user hears what else is possible."""
    asked = []
    cross = sys.modules["fastembed.rerank.cross_encoder"].TextCrossEncoder
    monkeypatch.setattr(cross, "rerank", lambda self, q, texts: asked.append(q) or [0.0 for _ in texts])
    question = "How long does this take?"
    folder = saved(
        question, BLACK, BLACK, scores=missing(BLACK), docs=DOCS | FILLER, healthy=[GREEN_QUESTION]
    )
    group = only(folder)
    assert asked == [question]
    assert group.suggestions == [] and len(group.left_out) == 5
    assert "another embedding model" in group.advice


def test_a_local_model_is_never_downloaded_for_the_check(saved, no_local_models):
    folder = saved("How long does this take?", BLACK, BLACK, scores=missing(BLACK), docs=DOCS | FILLER)
    hybrid = named(only(folder), "hybrid")
    assert hybrid.check is None and 'pip install -e ".[local]"' in hybrid.unchecked
    # The fake embeddings only match words, so a suggestion with them would be worth nothing.
    assert hybrid.variant["embedding"] == {"provider": "local", "model": "BAAI/bge-small-en-v1.5"}
    assert "fake" in hybrid.change


def test_models_are_loaded_offline(saved, fake_fastembed, monkeypatch):
    seen = []
    cross = sys.modules["fastembed.rerank.cross_encoder"].TextCrossEncoder
    monkeypatch.setattr(cross, "__init__", lambda self, name: seen.append(os.environ.get("HF_HUB_OFFLINE")))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    only(low(saved))
    assert seen == ["1"]
    assert "HF_HUB_OFFLINE" not in os.environ


def test_paid_embeddings_are_not_called(saved, openai_stub, no_local_models):
    """The ranks of the run are enough to check top_k. Everything else would cost money."""
    paid = f"embedding: {{provider: openai, model: m, base_url: '{openai_stub.url}'}}"
    change = {"embedding: {provider: fake}": paid, "retriever: bm25": "retriever: vector"}
    folder = low(saved, config=change)
    calls = len(openai_stub.requests)
    assert calls > 0
    group = only(folder)
    assert len(openai_stub.requests) == calls
    hybrid = named(group, "hybrid")
    assert hybrid.check is None and "cost" in hybrid.unchecked
    assert "embedding" not in hybrid.variant
    assert any(s.name.startswith("top-k") and s.check.fixes == ["q1"] for s in group.suggestions)


def test_buried_fact_gets_smaller_chunks(saved, no_local_models):
    rules = " ".join(f"Rule {i} says that visitor number {i} has to be polite." for i in range(60))
    docs = {"rules.md": f"# Rules\n\n{rules} Umbrellas stay in the hall. {rules}"}
    recall = {"context_recall": score(1, passed=["Umbrellas stay in the hall."])}
    folder = saved(
        "What do the rules say about umbrellas?",
        "They stay in the hall.",
        "Umbrellas stay in the hall.",
        scores=NOT_FOUND | recall | {"context_precision": score(1, passed=["Context 1"])},
        docs=docs,
        config={"chunk_size: 4000, chunk_overlap: 0": "chunk_size: 9000, chunk_overlap: 1200"},
    )
    group = only(folder)
    assert group.cause == Cause.BAD_CHUNKING
    found = named(group, "chunks-1000")
    assert found.change == "chunk_size 9000 -> 1000"
    assert found.variant == {
        "pipeline": {"chunker": {"name": "markdown", "chunk_size": 1000, "chunk_overlap": 100}}
    }
    assert found.check.fixes == ["q1"]


def cut(saved, **changes):
    """The needed sentence is cut into two chunks."""
    text = f"# Tea\n\n{'About tea. ' * 16}{BLACK} {'About tea. ' * 30}"
    old, new = "markdown, chunk_size: 4000, chunk_overlap: 0", "fixed, chunk_size: 200, chunk_overlap: 0"
    return saved(
        "How long does black tea steep?",
        BLACK,
        BLACK,
        scores=missing(BLACK),
        docs={"tea.md": text, "shop.md": DOCS["shop.md"]},
        config={old: new},
        **changes,
    )


def test_cut_fact_gets_bigger_chunks_or_more_overlap(saved, no_local_models):
    group = only(cut(saved))
    assert group.cause == Cause.BAD_CHUNKING
    overlap = named(group, "overlap-100")  # the text has 51 characters
    assert overlap.change == "chunk_overlap 0 -> 100"
    assert overlap.check.fixes == ["q1"]
    assert "chunks-500" in names(group)


def test_settings_that_the_config_leaves_out_are_known(saved, no_local_models):
    """`{name: recursive}` means a chunk_size of 500."""
    change = {"{name: markdown, chunk_size: 4000, chunk_overlap: 0}": "recursive"}
    folder = saved(
        "How long does this take?", BLACK, BLACK, scores=missing(BLACK), docs=DOCS | FILLER, config=change
    )
    assert "chunk_size 500 -> 300" in only(folder).left_out


def made_up(saved, **changes):
    scores = {"faithfulness": score(0.5, "Milk is added first.", passed=[BLACK])}
    return saved("How long does black tea steep?", "Four minutes.", BLACK, BLACK, scores, **changes)


def test_invented_claims_get_a_stricter_prompt(saved, no_local_models):
    [found] = only(made_up(saved)).suggestions
    assert found.name == "grounded-prompt" and GROUNDED in found.change
    prompt = found.variant["pipeline"]["prompt"]
    assert prompt.startswith(GROUNDED) and "{context}" in prompt and "{question}" in prompt
    assert found.check is None and "benchmark" in found.unchecked


def test_a_change_that_is_already_there_is_not_suggested_again(saved, no_local_models):
    prompt = f"\n  prompt: '{GROUNDED} {{context}} {{question}}'"
    group = only(made_up(saved, config={"  top_k: 2": f"  top_k: 2{prompt}"}))
    assert group.suggestions == []


@pytest.mark.parametrize("temperature, wanted", [("0.7", ["grounded-prompt", "temperature-0"]), ("0", None)])
def test_temperature_goes_down_only_if_it_was_up(saved, no_local_models, temperature, wanted):
    change = {"llm: {provider: fake}": f"llm: {{provider: fake, temperature: {temperature}}}"}
    group = only(made_up(saved, config=change))
    assert names(group) == (wanted or ["grounded-prompt"])
    if wanted:
        assert group.suggestions[1].variant["llm"]["temperature"] == 0
        assert group.suggestions[1].variant["llm"]["model"] == "fake"  # the rest stays


def test_incomplete_answer_gets_a_prompt_that_asks_for_all_of_it(saved, no_local_models):
    scores = {"correctness": score(0.5, "correctness")}
    folder = saved("How do I brew black tea?", "Four minutes at 100 degrees.", BLACK, "Four minutes.", scores)
    [found] = only(folder).suggestions
    assert COMPLETE in found.variant["pipeline"]["prompt"]


def test_missing_text_cannot_be_fixed_by_a_setting(saved):
    reference = "White tea steeps for 6 minutes at 75 degrees."
    group = only(saved("How long does white tea steep?", reference, reference, scores=missing(reference)))
    assert group.cause == Cause.NOT_IN_DOCUMENTS
    assert group.suggestions == [] and "Add the missing text" in group.advice


def test_unclear_questions_get_advice_instead_of_a_guess(saved):
    reference = "The shop closes at six in summer."
    group = only(saved("When does it close?", reference, scores=missing(reference)))
    assert group.suggestions == [] and "`evidence`" in group.advice


def test_own_pipeline_gets_advice_but_no_settings(saved):
    scores = {"faithfulness": score(0, "We accept gold.")}
    quote = "We accept cash."
    folder = saved("How to pay?", "Cash.", quote, "Cash or gold.", scores, own=OWN, config=OWN_CONFIG)
    group = only(folder)
    assert group.suggestions == [] and GROUNDED in group.advice


CASH, NINE = "We accept cash and cards.", "The shop opens at nine"
SHOP = [("Do you accept cash and cards?", CASH, CASH), ("When does the shop open? At nine?", NINE, NINE)]


def test_own_pipeline_with_the_right_chunk_too_late(saved):
    own = OWN.replace("['We accept cash.']", "['x', 'y', 'We accept cash.']")
    quote = "We accept cash."
    scores = precision(False, False, True)
    folder = saved("How to pay?", "Cash.", quote, "Cash.", scores, own=own, config=OWN_CONFIG)
    group = only(folder)
    assert group.cause == Cause.RANKED_TOO_LOW
    assert group.suggestions == [] and "re-ranker" in group.advice


def test_late_chunk_whose_words_are_not_in_the_contexts(saved, no_local_models):
    """The judge calls a context useful, but the passage with the same words stands somewhere else."""
    scores = precision(False, True) | {"context_recall": score(1, passed=[BLACK])}
    folder = saved("Cash or cards at the desk?", BLACK, None, "Yes.", scores)
    group = only(folder)
    assert group.cause == Cause.RANKED_TOO_LOW
    assert all(s.check is None or s.check.before == 0 for s in group.suggestions)


def test_at_most_three_changes_and_the_best_check_first(saved, no_local_models):
    group = only(cut(saved, healthy=SHOP))
    assert len(group.suggestions) == 3
    gains = [s.check.after - s.check.before for s in group.suggestions]
    assert gains == sorted(gains, reverse=True)


def test_the_check_can_be_turned_off(saved, fake_fastembed):
    group = only(low(saved), check=False)
    assert fake_fastembed == []
    assert group.suggestions and all(s.check is None and s.unchecked for s in group.suggestions)


def reversed_order(saved, monkeypatch):
    """The re-ranker of the base turns the order around, also for the healthy question."""
    from ragscope.rerankers.embedding import EmbeddingReranker

    monkeypatch.setattr(EmbeddingReranker, "rerank", lambda self, q, chunks, k: chunks[::-1][:k])
    config = {"top_k: 2": "top_k: 1\n  reranker: embedding\n  candidates: 20"}
    healthy = [("How long does green tea steep at 80 degrees?", GREEN, GREEN)]
    return saved(
        "Boiling water?",
        BLACK,
        BLACK,
        scores=missing(BLACK),
        docs=DOCS | MANY,
        config=config,
        healthy=healthy,
    )


def few_candidates(saved, monkeypatch):
    """The base saved only 4 ranks, but the suggested re-ranker reads 20."""
    from ragscope.rerankers.embedding import EmbeddingReranker

    monkeypatch.setattr(EmbeddingReranker, "rerank", lambda self, q, c, k: [*c[:2], *c[3:], c[2]][:k])
    docs = DOCS | {name: LONG[name] for name in ("n0.md", "n1.md", "n2.md")}
    return low(saved, docs=docs, config={"top_k: 2": "top_k: 1\n  reranker: embedding\n  candidates: 4"})


@pytest.mark.parametrize(
    "base, count",
    [
        (lambda saved, _: cut(saved, healthy=SHOP), 3),
        (lambda saved, _: low(saved, healthy=SHOP), 1),
        (reversed_order, 2),
        (few_candidates, 1),
    ],
)
def test_the_check_finds_the_same_as_a_real_run(saved, monkeypatch, fake_fastembed, base, count):
    folder = base(saved, monkeypatch)
    checked = [s for s in only(folder).suggestions if s.check]
    config = load_config(folder.parent.parent / "config.yaml")
    config.benchmark = BenchmarkConfig(variants={s.name: s.variant for s in checked})
    needed = {item.id: item.quotes for item in load_dataset(folder.parent.parent / "golden.jsonl").items}
    found = {
        run.config["name"]: sum(reaches_model(needed[item.id], item.contexts) for item in run.items)
        for run in run_benchmark(config).runs
    }
    assert len(checked) == count
    assert found == {"base": checked[0].check.before} | {s.name: s.check.after for s in checked}


def test_plugins_that_could_cost_money_are_not_called(saved, monkeypatch, fake_fastembed):
    calls = []

    class Service:
        def __init__(self, embedder):
            pass

        def rerank(self, question, chunks, top_k):
            calls.append(question)
            return chunks

    monkeypatch.setitem(registry._plugins["reranker"], "service", Service)
    change = {"top_k: 2": "top_k: 2\n  reranker: service"}
    folder = low(saved, config=change)
    calls.clear()
    group = only(folder)
    assert calls == []
    assert "`service` could cost money" in named(group, "hybrid").unchecked


@pytest.mark.parametrize(
    "contexts, before, good",
    [
        ([BLACK], None, True),
        (["x", "y", BLACK], None, True),
        (["x", "y", BLACK], 3, False),  # no earlier than now
        (["x", BLACK, "y"], 3, True),
        (["x"], None, False),
        ([BLACK + " word" * 500], None, False),  # lost in a very big chunk
    ],
)
def test_when_a_text_reaches_the_model(contexts, before, good):
    assert reaches_model([BLACK], contexts, before) == good


def test_late_chunk_is_fixed_by_an_earlier_place(saved, monkeypatch, no_local_models):
    """The text was sent, but at position 3. More chunks would not help, a better order does."""
    from ragscope.rerankers.embedding import EmbeddingReranker

    monkeypatch.setattr(EmbeddingReranker, "__init__", lambda self, embedder: None)
    monkeypatch.setattr(EmbeddingReranker, "rerank", lambda self, q, chunks, k: chunks[::-1][:k])
    notes = {f"n{i}.md": f"# Long {i}\n\nHow long does long tea steep, long tea {i}?" for i in range(2)}
    folder = saved(
        "How long does long tea steep?",
        "Four minutes.",
        BLACK,
        scores=NOT_FOUND | precision(False, False, True),
        docs={"tea.md": "# Tea\n\n" + BLACK} | notes,
        config={"top_k: 2": "top_k: 3"},
    )
    group = only(folder)
    assert group.cause == Cause.RANKED_TOO_LOW
    assert named(group, "embedding-reranker").check.fixes == ["q1"]
    assert not any(name.startswith("top-k") for name in names(group))


def test_every_needed_text_has_to_be_there():
    assert reaches_model([BLACK, GREEN], [BLACK, "x", GREEN])
    assert not reaches_model([BLACK, GREEN], [BLACK, "x"])


def command(*arguments):
    return CliRunner().invoke(app, ["diagnose", *map(str, arguments)])


def test_command_saves_variants_that_the_benchmark_accepts(saved, no_local_models, tmp_path):
    folder = low(saved)
    result = command(folder)
    assert result.exit_code == 0
    assert "suggestions to test, not facts" in result.output
    assert "top_k 2 -> " in result.output
    text = (folder / "suggestions.yaml").read_text(encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "\n" + text, encoding="utf-8")
    assert set(variant_configs(load_config(config))) == {
        "base",
        *yaml.safe_load(text)["benchmark"]["variants"],
    }
    [group] = json.loads((folder / "diagnosis.json").read_text(encoding="utf-8"))["groups"]
    assert group["cause"] == "ranked_too_low" and group["questions"] == ["q1"]


def test_command_without_suggestions_leaves_no_old_file(saved, no_local_models):
    reference = "White tea steeps for 6 minutes at 75 degrees."
    folder = saved("How long does white tea steep?", reference, reference, scores=missing(reference))
    (folder / "suggestions.yaml").write_text("old", encoding="utf-8")
    result = command(folder)
    assert result.exit_code == 0 and "Add the missing text" in result.output
    assert not (folder / "suggestions.yaml").exists()


def test_command_can_skip_the_check(saved, fake_fastembed):
    result = command(low(saved), "--no-check")
    assert result.exit_code == 0 and fake_fastembed == []
