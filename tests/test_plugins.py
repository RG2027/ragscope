import sys

import pytest

from ragscope import registry
from ragscope.config import ModelConfig
from ragscope.fakes import FakeEmbedder
from ragscope.llm import build_embedder
from ragscope.types import Chunk, Document, RagscopeError


def test_recursive_chunker_respects_the_size_and_keeps_the_source():
    text = "\n\n".join(f"Paragraph {i} has a few words in it." for i in range(20))
    chunker = registry.create("chunker", "recursive", chunk_size=100, chunk_overlap=0)
    chunks = chunker.split([Document("a.md", text), Document("b.md", "Short.")])
    assert max(len(c.text) for c in chunks) <= 100
    assert {c.source for c in chunks} == {"a.md", "b.md"}
    assert all(any(f"Paragraph {i} " in c.text for c in chunks) for i in range(20))


def test_recursive_chunker_explains_an_overlap_larger_than_the_chunk():
    with pytest.raises(RagscopeError, match="recursive.*overlap"):
        registry.create("chunker", "recursive", chunk_size=10, chunk_overlap=50)


@pytest.fixture
def retriever():
    retriever = registry.create("retriever", "vector", embedder=FakeEmbedder())
    retriever.index(
        [
            Chunk("ship.md", "Express delivery takes one working day."),
            Chunk("brew.md", "Steep the French press for four minutes."),
            Chunk("pay.md", "We accept credit cards and PayPal."),
        ]
    )
    return retriever


def test_vector_retriever_returns_the_closest_chunk_first(retriever):
    [best] = retriever.search("how long does express delivery take", top_k=1)
    assert best == Chunk("ship.md", "Express delivery takes one working day.")


def test_vector_retriever_with_a_large_top_k_returns_every_chunk_once(retriever):
    assert {c.source for c in retriever.search("delivery", top_k=10)} == {"ship.md", "brew.md", "pay.md"}


MARKDOWN = """# Shipping

Standard takes days.

## Express

Express takes one day.

# Returns

Send it back.
"""


def test_markdown_chunker_keeps_sections_apart_and_names_their_headings():
    chunks = registry.create("chunker", "markdown").split([Document("a.md", MARKDOWN)])
    assert [c.text for c in chunks] == [
        "Shipping\nStandard takes days.",
        "Shipping > Express\nExpress takes one day.",
        "Returns\nSend it back.",
    ]


def test_markdown_chunker_splits_long_sections_and_repeats_the_heading():
    text = "# Title\n\n" + "\n\n".join(f"Paragraph number {i} is here." for i in range(20))
    chunks = registry.create("chunker", "markdown", chunk_size=120, chunk_overlap=0).split(
        [Document("a.md", text)]
    )
    assert len(chunks) > 1
    assert all(c.text.startswith("Title\n") and len(c.text) <= 120 + len("Title\n") for c in chunks)


def test_markdown_chunker_ignores_comment_lines_inside_code():
    text = "# Setup\n\n```bash\n# not a heading\npip install x\n```\n"
    [chunk] = registry.create("chunker", "markdown").split([Document("a.md", text)])
    assert "# not a heading" in chunk.text


def test_fixed_chunker_cuts_every_n_characters_with_overlap():
    chunker = registry.create("chunker", "fixed", chunk_size=4, chunk_overlap=1)
    assert [c.text for c in chunker.split([Document("a.md", "abcdefghij")])] == ["abcd", "defg", "ghij"]


def test_fixed_chunker_explains_an_overlap_that_never_ends():
    with pytest.raises(RagscopeError, match="fixed.*chunk_overlap"):
        registry.create("chunker", "fixed", chunk_size=10, chunk_overlap=10)


WORDS = [
    Chunk("ship.md", "Express delivery takes one working day."),
    Chunk("brew.md", "Steep the French press for four minutes."),
    Chunk("code.md", "Error code E-4711 means the water tank is empty."),
]


def test_bm25_finds_rare_words_and_ignores_chunks_without_a_match():
    retriever = registry.create("retriever", "bm25", embedder=FakeEmbedder())
    retriever.index(WORDS)
    assert [c.source for c in retriever.search("What does E-4711 mean?", top_k=3)] == ["code.md"]
    assert retriever.search("penguins", top_k=3) == []


def test_bm25_prefers_one_rare_word_over_a_common_word_repeated():
    chunks = [Chunk(f"{i}.md", "coffee coffee coffee") for i in range(5)] + [Chunk("x.md", "decaf green tea")]
    retriever = registry.create("retriever", "bm25", embedder=FakeEmbedder())
    retriever.index(chunks)
    assert retriever.search("decaf coffee", top_k=1)[0].source == "x.md"


def test_bm25_also_works_when_every_chunk_contains_the_word():
    retriever = registry.create("retriever", "bm25", embedder=FakeEmbedder())
    retriever.index([Chunk("a.md", "tea"), Chunk("b.md", "tea tea and more tea")])
    assert len(retriever.search("tea", top_k=5)) == 2


class NoSharedMeaning:
    """An embedder for which brew.md is always the closest chunk."""

    def embed(self, texts):
        return [[1.0, 0.0] if "French" in t or t.endswith("?") else [0.0, 1.0] for t in texts]


def test_hybrid_combines_word_and_vector_matches():
    retriever = registry.create("retriever", "hybrid", embedder=NoSharedMeaning())
    retriever.index(WORDS)
    found = [c.source for c in retriever.search("What is E-4711?", top_k=2)]
    assert set(found) == {"code.md", "brew.md"}  # one from each search


class FixedVectors:
    """For the question, closest first: water, then green tea, then black tea."""

    VECTORS = {
        "Pure water.": [1.0, 0.1],
        "Green tea with milk and sugar.": [1.0, 0.5],
        "Black tea leaf.": [0.0, 1.0],
    }

    def embed(self, texts):
        return [self.VECTORS.get(text, [1.0, 0.0]) for text in texts]


def test_hybrid_prefers_second_place_in_both_searches_over_first_place_in_one():
    chunks = [Chunk(text, text) for text in FixedVectors.VECTORS]
    retriever = registry.create("retriever", "hybrid", embedder=FixedVectors(), depth=2)
    retriever.index(chunks)
    found = [c.text for c in retriever.search("tea leaf", top_k=2)]
    assert found[0] == "Green tea with milk and sugar."


def test_embedding_reranker_reorders_chunks_by_similarity():
    reranker = registry.create("reranker", "embedding", embedder=FakeEmbedder())
    assert [c.source for c in reranker.rerank("French press minutes", WORDS, top_k=2)][0] == "brew.md"
    assert len(reranker.rerank("French press minutes", WORDS, top_k=2)) == 2


def test_cross_encoder_reranker_uses_the_scores_of_the_model(fake_fastembed):
    reranker = registry.create("reranker", "cross_encoder", embedder=FakeEmbedder(), model="some/reranker")
    assert [c.source for c in reranker.rerank("q", WORDS, top_k=2)] == ["code.md", "brew.md"]
    assert fake_fastembed == [("reranker", "some/reranker")]


def test_missing_local_package_explains_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", None)
    with pytest.raises(RagscopeError, match=r'pip install -e "\.\[local\]"'):
        registry.create("reranker", "cross_encoder", embedder=FakeEmbedder())
    with pytest.raises(RagscopeError, match=r'pip install -e "\.\[local\]"'):
        build_embedder(ModelConfig(provider="local", model="some/model"))


@pytest.mark.parametrize("kind", ["retriever", "reranker"])
def test_every_search_plugin_handles_an_empty_result(kind):
    for name in registry.available(kind):
        if name == "cross_encoder":
            continue
        plugin = registry.create(kind, name, embedder=FakeEmbedder())
        if kind == "reranker":
            assert plugin.rerank("question", [], top_k=3) == []
        else:
            plugin.index(WORDS[:1])
            assert len(plugin.search("express", top_k=3)) == 1


def test_bm25_accepts_chunks_without_any_word():
    retriever = registry.create("retriever", "bm25", embedder=FakeEmbedder())
    retriever.index([Chunk("a.md", "***")])
    assert retriever.search("tea", top_k=1) == []


def test_failed_model_download_is_not_blamed_on_the_settings(fake_fastembed, monkeypatch):
    def fail(self, model_name):
        raise ValueError(f"Could not load model {model_name} from any source.")

    monkeypatch.setattr(sys.modules["fastembed"].TextEmbedding, "__init__", fail)
    monkeypatch.setattr(sys.modules["fastembed.rerank.cross_encoder"].TextCrossEncoder, "__init__", fail)
    for load in (
        lambda: build_embedder(ModelConfig(provider="local", model="some/model")),
        lambda: registry.create("reranker", "cross_encoder", embedder=None, model="some/model"),
    ):
        with pytest.raises(RagscopeError, match="some/model.*HF_HUB_DISABLE_IMPLICIT_TOKEN") as caught:
            load()
        assert "Wrong settings" not in str(caught.value)


@pytest.mark.parametrize(
    "name, settings", [("vector", {}), ("bm25", {}), ("hybrid", {}), ("hybrid", {"depth": 2})]
)
def test_asking_for_more_chunks_does_not_change_the_first_ones(name, settings):
    """The pipeline looks further than top_k to save the ranks. That must never change an answer."""
    chunks = [Chunk(f"{i}.md", f"{'tea ' * (i % 4)}{'milk ' * (i % 3)}cup {i}") for i in range(12)]
    retriever = registry.create("retriever", name, embedder=FakeEmbedder(), **settings)
    retriever.index(chunks)
    for question in ("tea with milk in a cup", "cup 7", "milk", "tea tea cup 3"):
        everything = retriever.search(question, top_k=12)
        assert len(everything) == len(set(everything))
        for top_k in (1, 2, 3, 5):
            assert retriever.search(question, top_k=top_k) == everything[:top_k]


def test_equal_scores_always_give_the_same_order():
    """Rounding inside the search differs from call to call, so equal chunks used to swap places."""
    retriever = registry.create("retriever", "vector", embedder=FakeEmbedder())
    retriever.index([Chunk(f"{i}.md", f"cup {i}") for i in range(12)])
    orders = {tuple(c.source for c in retriever.search("cup", top_k=5)) for _ in range(20)}
    assert orders == {("0.md", "1.md", "2.md", "3.md", "4.md")}


def test_hybrid_looks_equally_deep_for_every_top_k():
    retriever = registry.create("retriever", "hybrid", embedder=FixedVectors(), depth=2)
    retriever.index([Chunk(text, text) for text in FixedVectors.VECTORS])
    [best] = retriever.search("tea leaf", top_k=1)
    assert [best] == retriever.search("tea leaf", top_k=3)[:1]
