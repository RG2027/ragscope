import pytest

from ragscope.config import load_config
from ragscope.pipeline import build_pipeline, fill_prompt
from ragscope.rerankers.embedding import EmbeddingReranker
from ragscope.tracing import trace
from ragscope.types import RAGResult, RagscopeError

BUILT_IN = """
name: demo
dataset: golden.jsonl
llm: {provider: fake}
embedding: {provider: fake}
pipeline: {documents: docs, top_k: 1}
"""


def built_in(tmp_path, documents):
    (tmp_path / "docs").mkdir()
    for name, text in documents.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    (tmp_path / "config.yaml").write_text(BUILT_IN, encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def own(tmp_path, code, target="mine.py:answer"):
    (tmp_path / "mine.py").write_text(code, encoding="utf-8")
    text = f'name: demo\ndataset: golden.jsonl\npipeline: {{target: "{target}"}}\n'
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def test_built_in_pipeline_answers_from_the_right_document(tmp_path):
    config = built_in(
        tmp_path, {"ship.md": "Express delivery takes one day.", "pay.txt": "We accept PayPal."}
    )
    with trace("setup") as setup:
        pipeline = build_pipeline(config)
    with trace("q1") as question:
        result = pipeline("How long does express delivery take?")
    assert result == RAGResult(
        answer="Express delivery takes one day.", contexts=["Express delivery takes one day."]
    )
    assert "embedding" in [s.kind for s in setup.spans]
    assert [s.kind for s in question.spans] == ["chain", "retriever", "embedding", "llm"]


def test_documents_in_subfolders_are_used_and_other_files_are_not(tmp_path):
    config = built_in(tmp_path, {"image.png": "not text"})
    (tmp_path / "docs" / "sub").mkdir()
    (tmp_path / "docs" / "sub" / "a.md").write_text("Tea is hot.", encoding="utf-8")
    assert build_pipeline(config)("Is tea hot?").contexts == ["Tea is hot."]


def test_folder_without_documents_is_a_clear_error(tmp_path):
    with pytest.raises(RagscopeError, match="No .md or .txt"):
        build_pipeline(built_in(tmp_path, {}))


def test_placeholder_text_inside_a_document_is_left_alone():
    prompt = fill_prompt("C: {context} Q: {question}", context="use {question} here", question="Why?")
    assert prompt == "C: use {question} here Q: Why?"


def test_own_pipeline_can_import_files_next_to_it(tmp_path):
    (tmp_path / "helper_for_test.py").write_text("ANSWER = 'from helper'", encoding="utf-8")
    code = (
        "from helper_for_test import ANSWER\nfrom ragscope import RAGResult\n"
        "def answer(question): return RAGResult(answer=ANSWER, contexts=[question])\n"
    )
    result = build_pipeline(own(tmp_path, code))("Why?")
    assert result == RAGResult(answer="from helper", contexts=["Why?"])


def test_own_pipeline_with_a_wrong_return_type_is_explained(tmp_path):
    pipeline = build_pipeline(own(tmp_path, "def answer(question): return 'just text'\n"))
    with pytest.raises(RagscopeError, match="RAGResult.*str"):
        pipeline("Why?")


@pytest.mark.parametrize(
    ("target", "message"),
    [("mine.py:nope", "nope"), ("mine.py", "file.py:function"), ("gone.py:answer", "gone.py")],
    ids=["no such function", "no function given", "no such file"],
)
def test_bad_target_is_explained(tmp_path, target, message):
    with pytest.raises(RagscopeError, match=message):
        build_pipeline(own(tmp_path, "x = 1\n", target))


def test_reranker_chooses_from_more_chunks_than_the_llm_gets(tmp_path, monkeypatch):
    seen = []

    def last_first(self, question, chunks, top_k):
        seen.extend(chunks)
        return chunks[::-1][:top_k]

    monkeypatch.setattr(EmbeddingReranker, "rerank", last_first)
    built_in(tmp_path, {f"{i}.md": f"Coffee number {i}." for i in range(8)})
    text = BUILT_IN.replace("top_k: 1", "top_k: 2, candidates: 6, reranker: embedding, retriever: vector")
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    with trace("q") as t:
        result = build_pipeline(load_config(tmp_path / "config.yaml"))("Is tea hot?")
    assert len(seen) == 6
    assert result.contexts == [seen[5].text, seen[4].text]
    assert [s.name for s in t.spans if s.kind == "reranker"] == ["rerank"]


def test_question_without_any_match_still_gets_an_answer(tmp_path):
    built_in(tmp_path, {"a.md": "Tea is hot."})
    text = BUILT_IN.replace("top_k: 1", "retriever: bm25")
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    result = build_pipeline(load_config(tmp_path / "config.yaml"))("penguins")
    assert result.contexts == []


def test_trace_remembers_more_chunks_than_the_llm_gets(tmp_path):
    """`ragscope diagnose` needs the rank of a chunk that was not good enough for the answer."""
    built_in(tmp_path, {f"{i:02}.md": f"Coffee number {i}." for i in range(25)})
    text = BUILT_IN.replace("top_k: 1", "top_k: 2")
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    with trace("q") as t:
        result = build_pipeline(load_config(tmp_path / "config.yaml"))("Which coffee?")
    [search] = [s for s in t.spans if s.name == "retrieve"]
    assert len(search.found) == 20
    assert result.contexts == [chunk.text for chunk in search.found[:2]]
    assert search.found[0].source.endswith(".md")


def test_trace_remembers_the_order_after_the_reranker(tmp_path):
    built_in(tmp_path, {f"{i}.md": f"Coffee number {i}." for i in range(8)})
    text = BUILT_IN.replace("top_k: 1", "top_k: 2, candidates: 6, reranker: embedding, retriever: bm25")
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    with trace("q") as t:
        result = build_pipeline(load_config(tmp_path / "config.yaml"))("Coffee number 5?")
    found = {s.name: s.found for s in t.spans if s.name in ("retrieve", "rerank")}
    assert len(found["rerank"]) == 6 and set(found["rerank"]) == set(found["retrieve"])
    assert result.contexts == [chunk.text for chunk in found["rerank"][:2]]
