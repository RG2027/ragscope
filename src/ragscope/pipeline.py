"""The built-in RAG pipeline, and loading of the user's own."""

import hashlib
import importlib
import importlib.util
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

from ragscope import registry
from ragscope.config import Config, PipelineConfig
from ragscope.llm import Embedder, build_embedder, build_llm
from ragscope.tracing import span
from ragscope.types import Chunk, Document, RAGResult, RagscopeError

Pipeline = Callable[[str], RAGResult]
LOOK_AHEAD = 20  # chunks whose rank is saved, even if the model gets only the first few


def build_pipeline(config: Config) -> Pipeline:
    return BuiltInPipeline(config) if config.pipeline.target is None else _own_pipeline(config)


class Search:
    """The built-in pipeline without the LLM: index the documents once, then find chunks for a question."""

    def __init__(self, config: Config, embedder: Embedder | None = None):
        settings = config.pipeline
        self._depth = search_depth(settings)
        chunker = registry.create("chunker", settings.chunker.name, **settings.chunker.params)
        embedder = embedder or build_embedder(config.embedding)
        self._retriever = registry.create(
            "retriever", settings.retriever.name, embedder=embedder, **settings.retriever.params
        )
        self._reranker = settings.reranker and registry.create(
            "reranker", settings.reranker.name, embedder=embedder, **settings.reranker.params
        )
        documents = load_documents(config.resolve(settings.documents))
        self.documents_sha256 = documents_hash(documents)
        with span("index"):
            self._retriever.index(chunker.split(documents))

    def __call__(self, question: str) -> list[Chunk]:
        """All candidates, best first. The model gets the first `top_k` of them."""
        with span("retrieve", kind="retriever") as search:
            search.found = chunks = self._retriever.search(question, self._depth)
        if self._reranker:
            with span("rerank", kind="reranker") as order:
                order.found = chunks = self._reranker.rerank(question, chunks, len(chunks))
        return chunks


def search_depth(settings: PipelineConfig) -> int:
    return settings.candidates if settings.reranker else max(settings.top_k, LOOK_AHEAD)


class BuiltInPipeline:
    """Find the chunks for a question and let the LLM answer from the best ones."""

    def __init__(self, config: Config):
        self._prompt, self._top_k = config.pipeline.prompt, config.pipeline.top_k
        self._llm = build_llm(config.llm)  # first, so a missing key is noticed before the index is built
        self._search = Search(config)
        self.documents_sha256 = self._search.documents_sha256

    def __call__(self, question: str) -> RAGResult:
        contexts = [chunk.text for chunk in self._search(question)[: self._top_k]]
        prompt = fill_prompt(self._prompt, context="\n\n".join(contexts), question=question)
        return RAGResult(answer=self._llm.complete(prompt), contexts=contexts)


def check_plugins(config: Config) -> None:
    """Find typos in plugin names and settings without loading a model or reading a document."""
    settings = config.pipeline
    if settings.target is not None:
        return
    registry.create("chunker", settings.chunker.name, **settings.chunker.params)
    registry.find("retriever", settings.retriever.name, embedder=None, **settings.retriever.params)
    if settings.reranker:
        registry.find("reranker", settings.reranker.name, embedder=None, **settings.reranker.params)


def load_documents(folder: Path) -> list[Document]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".md", ".txt"} and p.is_file())
    documents = [Document(p.relative_to(folder).as_posix(), p.read_text(encoding="utf-8-sig")) for p in files]
    documents = [d for d in documents if d.text.strip()]
    if not documents:
        raise RagscopeError(f"No .md or .txt files with text in {folder}")
    return documents


def documents_hash(documents: list[Document]) -> str:
    content = json.dumps([(document.source, document.text) for document in documents])
    return hashlib.sha256(content.encode()).hexdigest()


def fill_prompt(template: str, **values: str) -> str:
    """Fill all placeholders in one pass, so a placeholder inside a document is not replaced."""
    return re.sub(r"\{(context|question)\}", lambda match: values[match[1]], template)


def _own_pipeline(config: Config) -> Pipeline:
    target = config.pipeline.target
    location, _, name = target.rpartition(":")
    if not location or not name.isidentifier():
        raise RagscopeError(
            f"pipeline.target must look like file.py:function or package.module:function: {target}"
        )
    function = getattr(_load_module(config, location), name, None)
    if not callable(function):
        raise RagscopeError(f"{location} has no function '{name}'")

    def pipeline(question: str) -> RAGResult:
        result = function(question)
        if not isinstance(result, RAGResult):
            raise RagscopeError(f"{target} must return a RAGResult, but returned {type(result).__name__}")
        return result

    return pipeline


def _load_module(config: Config, location: str):
    path = config.resolve(location)
    folder = str(path.parent if location.endswith(".py") else config.resolve("."))
    if folder not in sys.path:
        sys.path.insert(0, folder)  # so the user's file can import the files next to it
    if not location.endswith(".py"):
        return importlib.import_module(location)
    if not path.is_file():
        raise RagscopeError(f"Pipeline file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"ragscope_target_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
