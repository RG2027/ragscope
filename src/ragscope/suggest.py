"""Turn the causes into config changes that are worth a test. Local and free, like the diagnosis.

Every change is a ready benchmark variant. If the search can be repeated without cost, it is repeated with the
change, and a change that does not bring the needed text to the model is left out. Whether the answers get
better can only be seen in a benchmark.
"""

import inspect
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache

from ragscope import registry
from ragscope.benchmark import variant_configs
from ragscope.config import BenchmarkConfig, Config, PipelineConfig
from ragscope.diagnose import (
    Cause,
    Diagnosis,
    DiagnosisResult,
    Group,
    SearchCheck,
    Stage,
    Suggestion,
    is_buried,
    position,
)
from ragscope.llm import Embedder, build_embedder
from ragscope.pipeline import Search, search_depth
from ragscope.types import Chunk, RagscopeError

MOST = 3  # suggestions per cause
MAX_TOP_K = 10
CANDIDATES, MORE_CANDIDATES = 20, 50  # for a re-ranker
CHUNK_SIZES = (300, 500, 1000, 2000)
LOCAL_EMBEDDING = {"provider": "local", "model": "BAAI/bge-small-en-v1.5"}
FREE_PLUGINS = {"bm25", "vector", "hybrid", "embedding", "cross_encoder"}  # others could call a paid service
GROUNDED = "State only what the context says. Leave out everything else, even if it is probably true."
COMPLETE = (
    "Answer every part of the question, and nothing else. "
    "Read the whole context before you say that you do not know."
)
NOTHING_HELPS = (
    "No change that ragscope can check brings the needed text to the model. Compare the words of these "
    "questions with the words of the documents, or try another embedding model."
)
ONLY_BENCHMARK = "Only new answers can show if this helps, so it needs a benchmark."


def suggest(
    result: DiagnosisResult, check: bool = True, progress: Callable[[str], None] = lambda _: None
) -> list[Group]:
    """One group per cause, the most frequent cause first."""
    source = result._source
    checker = _Checker(result, progress) if check and source.config else None
    groups = []
    for cause in result.causes:
        cases = [diagnosis for diagnosis in result.weak if diagnosis.cause == cause]
        ids = [case.id for case in cases]
        group = Group(cause=cause, questions=ids, advice=_advice(cause, cases, own=source.config is None))
        changes = _Changes(source.config, cases).for_cause(cause) if source.config else []
        for change in changes:
            if change.unchecked is None:
                if checker:
                    checker(change, ids)
                else:
                    change.unchecked = "The check was turned off."
            if change.check and change.check.after <= change.check.before:
                group.left_out.append(change.change)
            else:
                group.suggestions.append(change)
        if group.left_out and not group.suggestions:
            group.advice = NOTHING_HELPS
        # The sort is stable, so changes without a check keep their order, after those that surely help.
        group.suggestions.sort(key=lambda s: s.check.before - s.check.after if s.check else 0)
        del group.suggestions[MOST:]
        groups.append(group)
    return groups


def variants(groups: list[Group]) -> dict[str, dict]:
    """All suggestions as `benchmark.variants`. Two causes can lead to the same change."""
    return {suggestion.name: suggestion.variant for group in groups for suggestion in group.suggestions}


def chunker_setting(pipeline: PipelineConfig, name: str) -> int | None:
    """The value of the config, or else the default of the chunker."""
    parameter = inspect.signature(registry.find("chunker", pipeline.chunker.name)).parameters.get(name)
    return pipeline.chunker.params.get(name, parameter and parameter.default)


def reaches_model(texts: list[str], contexts: list[str], before: int | None = None) -> bool:
    """Whether all needed texts were sent and none is lost in a very big chunk. With `before`, the first of
    them also has to come before this position."""
    places = [position(text, contexts) for text in texts]
    if None in places or (before and min(places) >= before):
        return False
    return not any(is_buried(text, contexts[place - 1]) for text, place in zip(texts, places, strict=True))


def _advice(cause: Cause, cases: list[Diagnosis], own: bool) -> str:
    if cause == Cause.NOT_IN_DOCUMENTS:
        return "No setting can fix this. Add the missing text to the documents, or remove the question."
    if cause == Cause.UNCLEAR:
        advice = []
        if any(case.answer is None for case in cases):
            advice.append("Fix the error of the failed questions first.")
        if any(fact.stage == Stage.RANK_UNKNOWN for case in cases for fact in case.facts):
            advice.append("Run the config again, because this run has no saved ranks.")
        if own:
            advice.append("Look into the search of your own pipeline: was the needed text found, and where?")
        elif any(case.answer is not None for case in cases):
            advice.append(
                "Read these questions yourself. Add the exact sentence of the documents as `evidence` to the "
                "golden dataset, then diagnose again."
            )
        return " ".join(advice)
    if own:
        tips = {
            Cause.MADE_UP: f'Try this sentence in your prompt: "{GROUNDED}"',
            Cause.INCOMPLETE_OR_OFF_TOPIC: f'Try this sentence in your prompt: "{COMPLETE}"',
            Cause.RANKED_TOO_LOW: "Try a re-ranker, so that the right chunk comes first.",
        }
        return f"ragscope cannot change your own pipeline. {tips[cause]}"
    return ""


class _Changes:
    """The changes that fit to a cause, with exact values."""

    def __init__(self, config: Config, cases: list[Diagnosis]):
        self.config, self.pipeline, self.cases = config, config.pipeline, cases
        self.facts = [fact for case in cases for fact in case.facts]

    def for_cause(self, cause: Cause) -> list[Suggestion]:
        split = any(fact.stage == Stage.SPLIT for fact in self.facts)
        changes = {
            Cause.NOT_RETRIEVED: [self._hybrid, self._other_search, self._best_search, self._smaller_chunks],
            Cause.RANKED_TOO_LOW: [self._no_reranker, self._top_k, self._rerank, self._hybrid],
            Cause.BAD_CHUNKING: [
                *([self._bigger_chunks, self._overlap, self._top_k] if split else []),
                *([self._smaller_chunks] if any(fact.stage != Stage.SPLIT for fact in self.facts) else []),
                self._other_chunker,
            ],
            Cause.MADE_UP: [lambda: self._prompt("grounded-prompt", GROUNDED), self._temperature],
            Cause.INCOMPLETE_OR_OFF_TOPIC: [lambda: self._prompt("complete-prompt", COMPLETE)],
        }
        return [change for make in changes.get(cause, []) for change in make()]

    # --- Search

    def _hybrid(self) -> Iterator[Suggestion]:
        name = self.pipeline.retriever.name
        if name != "hybrid":
            why = "It searches by keywords and by meaning, so each finds what the other one misses."
            yield self._with_embeddings("hybrid", f"retriever {name} -> hybrid", why, retriever="hybrid")

    def _top_k(self) -> Iterator[Suggestion]:
        ranks = [fact.rank for fact in self.facts if fact.rank and fact.rank <= MAX_TOP_K]
        if ranks and (new := max(ranks)) > self.pipeline.top_k:
            why = f"The right chunk is at rank {new} or better. More text for the model also costs more."
            yield _change(f"top-k-{new}", f"top_k {self.pipeline.top_k} -> {new}", why, top_k=new)

    def _no_reranker(self) -> Iterator[Suggestion]:
        if self.pipeline.reranker and any("re-ranker" in case.reason for case in self.cases):
            why = "It moved the right chunk down."
            yield _change(
                "no-reranker", f"reranker {self.pipeline.reranker.name} -> none", why, reranker=None
            )

    def _rerank(self) -> Iterator[Suggestion]:
        current = self.pipeline.reranker.name if self.pipeline.reranker else "none"
        candidates = max(CANDIDATES, self.pipeline.top_k)
        if current != "cross_encoder":
            why = f"A small local model reads the best {candidates} chunks again and sorts them better."
            change = f"reranker {current} -> cross_encoder, candidates {candidates}"
            settings = {"reranker": {"name": "cross_encoder"}, "candidates": candidates}
            yield _change("cross-encoder", change, why, **settings)
        if current == "none" and self.pipeline.retriever.name == "bm25":
            why = f"It sorts the best {candidates} chunks again, this time by meaning."
            change = f"reranker none -> embedding, candidates {candidates}"
            settings = {"reranker": {"name": "embedding"}, "candidates": candidates}
            yield self._with_embeddings("embedding-reranker", change, why, **settings)

    def _other_search(self) -> Iterator[Suggestion]:
        name = self.pipeline.retriever.name
        if name == "bm25":
            why = "It searches by meaning, so the question can use other words than the documents."
            yield self._with_embeddings("vector", "retriever bm25 -> vector", why, retriever="vector")
        elif name == "vector":
            why = "It searches for the exact words, which helps with names, numbers and codes."
            yield _change("bm25", "retriever vector -> bm25", why, retriever="bm25")

    def _best_search(self) -> Iterator[Suggestion]:
        """A re-ranker alone cannot help here: it can only sort what the search has found."""
        search, reranker = self.pipeline.retriever.name, self.pipeline.reranker
        # The first 20 results of the hybrid search are already known not to have it.
        candidates = max(CANDIDATES if search != "hybrid" else MORE_CANDIDATES, self.pipeline.top_k)
        if search == "hybrid" and reranker and self.pipeline.candidates >= candidates:
            return
        why = f"Both searches together find {candidates} chunks, and a small local model sorts them."
        change = f"retriever {search} -> hybrid, " if search != "hybrid" else ""
        change += (
            f"reranker {reranker.name if reranker else 'none'} -> cross_encoder, candidates {candidates}"
        )
        settings = {"reranker": {"name": "cross_encoder"}, "candidates": candidates}
        if search != "hybrid":
            settings["retriever"] = "hybrid"
        yield self._with_embeddings("hybrid-cross-encoder", change, why, **settings)

    def _with_embeddings(self, name: str, change: str, why: str, **pipeline: object) -> Suggestion:
        """The fake embedding model only counts words, so it cannot show what a search by meaning does."""
        suggestion = _change(name, change, why, **pipeline)
        if self.config.embedding.provider == "fake":
            suggestion.variant["embedding"] = dict(LOCAL_EMBEDDING)
            suggestion.change += f", embedding fake -> {LOCAL_EMBEDDING['model']} (local)"
        return suggestion

    # --- Chunks

    def _smaller_chunks(self) -> Iterator[Suggestion]:
        size = chunker_setting(self.pipeline, "chunk_size") or 0
        why = "A smaller chunk is about one thing, so the search and the model notice it more easily."
        for new in sorted((s for s in CHUNK_SIZES if s < min(size, 2000)), reverse=True)[:2]:
            yield self._chunk_size(size, new, why)

    def _bigger_chunks(self) -> Iterator[Suggestion]:
        size = chunker_setting(self.pipeline, "chunk_size")
        why = "Sentences that belong together stay in one chunk."
        for new in [s for s in CHUNK_SIZES if size and s > size][:2]:
            yield self._chunk_size(size, new, why)

    def _chunk_size(self, old: int, new: int, why: str) -> Suggestion:
        settings = {"chunk_size": new}
        if (overlap := chunker_setting(self.pipeline, "chunk_overlap")) is not None:
            settings["chunk_overlap"] = min(overlap, new // 10)
        chunker = self.pipeline.chunker
        return _change(
            f"chunks-{new}",
            f"chunk_size {old} -> {new}",
            why,
            chunker={"name": chunker.name, **chunker.params, **settings},
        )

    def _overlap(self) -> Iterator[Suggestion]:
        size, old = (
            chunker_setting(self.pipeline, "chunk_size"),
            chunker_setting(self.pipeline, "chunk_overlap"),
        )
        longest = max((len(fact.text) for fact in self.facts if fact.stage == Stage.SPLIT), default=0)
        new = -(-longest // 50) * 50  # rounded up
        if size and old is not None and old < new <= size // 2:
            chunker = self.pipeline.chunker
            settings = {"name": chunker.name, **chunker.params, "chunk_overlap": new}
            why = f"The text that was cut apart has {longest} characters, so now one chunk has all of it."
            yield _change(f"overlap-{new}", f"chunk_overlap {old} -> {new}", why, chunker=settings)

    def _other_chunker(self) -> Iterator[Suggestion]:
        old = self.pipeline.chunker.name
        new, why = (
            ("recursive", "It does not cut at every heading, so short sections stay together.")
            if old == "markdown"
            else ("markdown", "It cuts at the headings, so a chunk is one section and starts with its title.")
        )
        chunker = {"name": new, "chunk_size": 1000, "chunk_overlap": 100}
        yield _change(f"{new}-chunks", f"chunker {old} -> {new}, chunk_size 1000", why, chunker=chunker)

    # --- Answers

    def _prompt(self, name: str, sentence: str) -> Iterator[Suggestion]:
        if sentence not in self.pipeline.prompt:
            change = f'prompt starts with: "{sentence}"'
            why = "The model had the needed text, so the instructions are the next thing to change."
            prompt = f"{sentence}\n\n{self.pipeline.prompt}"
            yield _change(name, change, why, prompt=prompt, unchecked=ONLY_BENCHMARK)

    def _temperature(self) -> Iterator[Suggestion]:
        if self.config.llm.temperature:
            suggestion = _change(
                "temperature-0",
                f"temperature {self.config.llm.temperature:g} -> 0",
                "The model takes the most likely words and varies less.",
                unchecked=ONLY_BENCHMARK,
            )
            settings = self.config.llm.model_dump(mode="json", exclude_none=True)
            suggestion.variant = {"llm": {**settings, "temperature": 0}}
            yield suggestion


def _change(name: str, change: str, why: str, unchecked: str | None = None, **pipeline: object) -> Suggestion:
    if isinstance(retriever := pipeline.get("retriever"), str):
        pipeline["retriever"] = {"name": retriever}
    return Suggestion(name=name, change=change, why=why, variant={"pipeline": pipeline}, unchecked=unchecked)


class _Paid(RagscopeError):
    pass


class _Checker:
    """Repeat the search with a change, for all questions whose needed text is known."""

    def __init__(self, result: DiagnosisResult, progress: Callable[[str], None]):
        self._source, self._progress = result._source, progress
        self._embedders: dict[str, Embedder] = {}
        self._searches: dict[str, Callable[[str], list[str]]] = {}  # per variant
        self._questions = {case.item.id: case.item.question for case in self._source.cases}
        self._needed, self._limits, self._before = {}, {}, {}
        late = {
            case.id
            for case in result.weak
            if case.cause == Cause.RANKED_TOO_LOW and all(fact.sent for fact in case.facts)
        }
        for item, texts in ((case.item, case.needed()) for case in result._source.cases):
            if texts:
                self._needed[item.id] = texts
                if item.id in late:  # it was sent, but too late, so only an earlier place is better
                    places = [place for text in texts if (place := position(text, item.contexts))]
                    self._limits[item.id] = min(places, default=None)
                self._before[item.id] = self._reached(item.id, item.contexts)

    def _reached(self, id: str, contexts: list[str]) -> bool:
        return reaches_model(self._needed[id], contexts, self._limits.get(id))

    def __call__(self, change: Suggestion, ids: list[str]) -> None:
        """Add the result, or the reason why there is none. A change that finds the needed text just below
        `top_k` gets a larger `top_k` as well."""
        try:
            with _offline():
                find = self._search(change)
                known = [id for id in ids if id in self._needed]
                top_k = self._config(change).pipeline.top_k
                fixable = [id for id in known if not self._before[id]]
                fixes = [id for id in fixable if self._reached(id, find(id)[:top_k])]
                ranks = [self._rank(id, find(id)) for id in fixable if not self._was_close(id)]
                close = [rank for rank in ranks if rank and top_k < rank <= MAX_TOP_K]
                if not fixes and close and "top_k" not in change.variant["pipeline"]:
                    change.name += f"-top-k-{max(close)}"
                    change.change += f", top_k {top_k} -> {max(close)}"
                    change.variant["pipeline"]["top_k"] = top_k = max(close)
                    fixes = [id for id in fixable if self._reached(id, find(id)[:top_k])]
                if not fixes:  # the other questions do not matter then
                    change.check = SearchCheck(questions=len(known), before=0, after=0, fixes=[], breaks=[])
                    return
                after = {id: self._reached(id, find(id)[:top_k]) for id in self._needed}
        except _Paid as error:
            change.unchecked = str(error)
        except RagscopeError:
            change.unchecked = (
                "Not checked, because this needs a local model that is not on this computer yet. Install it "
                'with `pip install "ragscope[local]"`. The model is loaded in the first benchmark.'
            )
        else:
            change.check = SearchCheck(
                questions=len(after),
                before=sum(self._before.values()),
                after=sum(after.values()),
                fixes=fixes,
                breaks=[id for id, good in after.items() if self._before[id] and not good],
            )

    def _was_close(self, id: str) -> bool:
        """Then a larger `top_k` is enough, and no other change is needed with it."""
        ranks = self._source.ranks.get(id)
        rank = self._rank(id, [chunk.text for chunk in ranks.final]) if ranks else None
        return rank is not None and rank <= MAX_TOP_K

    def _rank(self, id: str, chunks: list[str]) -> int | None:
        """How many chunks the model needs to get everything."""
        places = [position(text, chunks) for text in self._needed[id]]
        return None if None in places else max(places)

    def _config(self, change: Suggestion) -> Config:
        only = BenchmarkConfig(variants={change.name: change.variant})
        return variant_configs(self._source.config.model_copy(update={"benchmark": only}))[change.name]

    def _search(self, change: Suggestion) -> Callable[[str], list[str]]:
        """Finds the texts of the chunks for the id of a question. Every search is made only once."""
        if change.name not in self._searches:
            self._progress(f"Checking {change.change}")
            config = self._config(change)
            search = self._saved_search(config)
            if search is None:
                for plugin in (config.pipeline.retriever, config.pipeline.reranker):
                    if plugin and plugin.name not in FREE_PLUGINS:
                        raise _Paid(f"Not checked, because `{plugin.name}` could cost money.")
                fresh = Search(config, self._embedder(config))
                search = lambda id: fresh(self._questions[id])  # noqa: E731
            self._searches[change.name] = cache(lambda id: [chunk.text for chunk in search(id)])
        return self._searches[change.name]

    def _saved_search(self, config: Config) -> Callable[[str], list[Chunk]] | None:
        """The ranks of the run are enough when only top_k or the re-ranker changes."""
        base, ranks = self._source.config, self._source.ranks
        old, new = base.pipeline, config.pipeline
        if (old.chunker, old.retriever) != (new.chunker, new.retriever) or base.embedding != config.embedding:
            return None
        if search_depth(new) > search_depth(old) or self._needed.keys() - ranks.keys():
            return None
        if new.reranker is None:
            return lambda id: ranks[id].search
        if new.reranker == old.reranker:
            return lambda id: ranks[id].final
        if new.reranker.name not in FREE_PLUGINS:
            return None
        embedder, settings = self._embedder(config), new.reranker
        reranker = registry.create("reranker", settings.name, embedder=embedder, **settings.params)
        return lambda id: reranker.rerank(
            self._questions[id], ranks[id].search[: new.candidates], new.candidates
        )

    def _embedder(self, config: Config) -> Embedder:
        """The same texts are embedded only once, because this takes the most time."""
        key = config.embedding.model_dump_json()
        if key not in self._embedders:
            self._embedders[key] = _Memory(config)
        return self._embedders[key]


class _Memory:
    def __init__(self, config: Config):
        self._config, self._embedder = config.embedding, None
        self._vectors: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._config.provider == "openai":
            raise _Paid(f"Not checked, because new embeddings with {self._config.model} could cost money.")
        self._embedder = self._embedder or build_embedder(self._config)
        if new := [text for text in dict.fromkeys(texts) if text not in self._vectors]:
            self._vectors.update(zip(new, self._embedder.embed(new), strict=True))
        return [self._vectors[text] for text in texts]


@contextmanager
def _offline() -> Iterator[None]:
    """A free check must not download a model without asking. Models that are already here still load."""
    before = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if before is None:
            del os.environ["HF_HUB_OFFLINE"]
        else:
            os.environ["HF_HUB_OFFLINE"] = before
