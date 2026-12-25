"""Say why an answer is weak: follow the needed fact from the documents to the answer.

Everything here is local and free. It reads the saved run, the documents and the chunks, and calls no model.
The first stage that loses the fact is the cause. When the evidence is not enough, the cause is `unclear`.
"""

import re
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, computed_field

from ragscope import registry
from ragscope.config import Config, PluginConfig, validate_config
from ragscope.dataset import Dataset, GoldenItem, load_dataset
from ragscope.evidence import DocumentIndex, Passage, plain
from ragscope.metrics import Score
from ragscope.pipeline import documents_hash, load_documents
from ragscope.runner import ItemResult, RunRecord, TraceFile, load_run
from ragscope.types import Chunk, Document, RagscopeError

WEAK_BELOW = 0.7
NEAR = 100  # words between two facts that belong together
BIG_CHUNK = 2000  # characters
SMALL_SHARE = 0.1  # of a big chunk
CLEAR_GAIN = 0.05  # in the average of a score
LATE = 3  # position from which a right chunk after useless ones is blamed on the ranking
RAGAS = {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}


class Cause(StrEnum):
    NOT_IN_DOCUMENTS = "not_in_documents"
    BAD_CHUNKING = "bad_chunking"
    NOT_RETRIEVED = "not_retrieved"
    RANKED_TOO_LOW = "ranked_too_low"
    MADE_UP = "made_up"
    INCOMPLETE_OR_OFF_TOPIC = "incomplete_or_off_topic"
    UNCLEAR = "unclear"


TITLES = {
    Cause.NOT_IN_DOCUMENTS: "Not in the documents",
    Cause.BAD_CHUNKING: "Bad chunking",
    Cause.NOT_RETRIEVED: "Not found by the search",
    Cause.RANKED_TOO_LOW: "Ranked too low",
    Cause.MADE_UP: "Made up",
    Cause.INCOMPLETE_OR_OFF_TOPIC: "Incomplete or off-topic",
    Cause.UNCLEAR: "Unclear",
}


# For readers who do not know RAG well, so the word "chunk" is explained every time.
MEANINGS = {
    Cause.NOT_IN_DOCUMENTS: "The documents do not contain the needed fact. No setting can change that.",
    Cause.BAD_CHUNKING: "The documents were cut into pieces (chunks) at a bad place: the needed fact is "
    "split, or it is a small part of a piece that is too big.",
    Cause.NOT_RETRIEVED: "The needed fact is in the documents, but the search did not find the piece (chunk) "
    "that contains it.",
    Cause.RANKED_TOO_LOW: "The search found the right piece (chunk), but put useless ones before it. So the "
    "model did not get it, or got it too late.",
    Cause.MADE_UP: "The model got the right text, but the answer says things that the text does not say.",
    Cause.INCOMPLETE_OR_OFF_TOPIC: "The model got the right text, but the answer misses a part of the "
    "question or adds too much.",
    Cause.UNCLEAR: "The saved data does not show the cause, and ragscope does not guess.",
}


class Stage(StrEnum):
    """Where a fact got lost, the earliest stage first."""

    NOT_IN_DOCUMENTS = "not_in_documents"
    SPLIT = "split"
    NOT_RETRIEVED = "not_retrieved"
    TOO_LOW = "too_low"
    RANK_UNKNOWN = "rank_unknown"
    NOT_SENT = "not_sent"  # all that can be said about the user's own pipeline
    NOT_LOCATED = "not_located"
    SENT = "sent"


STAGES = {
    Stage.NOT_IN_DOCUMENTS: "in none of the documents",
    Stage.SPLIT: "cut apart by the chunker",
    Stage.NOT_RETRIEVED: "not among the saved search results",
    Stage.TOO_LOW: "found too low",
    Stage.RANK_UNKNOWN: "not sent to the model, rank unknown",
    Stage.NOT_SENT: "not in the contexts",
    Stage.NOT_LOCATED: "not located for sure",
    Stage.SENT: "sent to the model",
}


class Fact(BaseModel):
    """One needed fact and what happened to it. `rank` counts from 1."""

    text: str
    exact: bool  # a quote of the documents, not a match by words
    stage: Stage
    source: str | None = None
    rank: int | None = None
    sent: bool = False
    _place: Passage | None = None
    _chunk: Chunk | None = None


class WeakScore(BaseModel):
    value: float
    reasons: list[str]


class Diagnosis(BaseModel):
    id: str
    question: str
    reference: str
    answer: str | None
    cause: Cause
    certain: bool  # False: the cause is likely, but a match by words or a rule of thumb was needed
    reason: str
    facts: list[Fact] = []
    scores: dict[str, WeakScore] = {}

    def needed_text(self) -> list[tuple[str, str, str]]:
        """Text, source and what happened to it. Two facts can stand in the same text."""
        rows = [
            (fact.text, fact.source or "", STAGES[fact.stage] + (f", rank {fact.rank}" if fact.rank else ""))
            for fact in self.facts
        ]
        return list(dict.fromkeys(rows))


class SearchCheck(BaseModel):
    """How many questions have their needed text well placed, before and after a change of the search."""

    questions: int  # those whose needed text is known
    before: int
    after: int
    fixes: list[str]  # of the group
    breaks: list[str]  # of the whole run


class Suggestion(BaseModel):
    """One change to test. `variant` can be used as it is under `benchmark.variants`."""

    name: str
    change: str
    why: str
    variant: dict[str, Any]
    check: SearchCheck | None = None
    unchecked: str | None = None  # why there is no check

    def check_text(self, weak: int) -> str:
        """`weak` is the number of questions in the group."""
        check = self.check
        if check is None:
            return self.unchecked or ""
        better = f"{len(check.fixes)} of {weak} ({', '.join(check.fixes)})"
        worse = f"{len(check.breaks)} ({', '.join(check.breaks)})" if check.breaks else "none"
        return (
            f"The search gets better for {better} and worse for {worse}. The needed text reaches the model "
            f"in {check.after} of {check.questions} questions instead of {check.before}."
        )


class Group(BaseModel):
    """What to do about one cause."""

    cause: Cause
    questions: list[str]
    advice: str = ""
    suggestions: list[Suggestion] = []
    left_out: list[str] = []  # changes that fix nothing, as the check showed


class Comparison(BaseModel):
    """A run with one change next to the base run. Pairs are (base, with the change)."""

    name: str
    change: str
    fixed: list[str]
    worse: list[str]
    unknown: list[str]  # without a score in one of the two runs
    weak: int
    scores: dict[str, tuple[float | None, float | None]]
    cost_per_question: tuple[float | None, float | None]  # of the pipeline, without the judge
    latency_p50_ms: tuple[float, float]

    @property
    def gains(self) -> list[float]:
        return [after - before for before, after in self.scores.values() if None not in (before, after)]


class Trial(BaseModel):
    """What `--try` found out."""

    base: str
    base_again: str | None = None  # why the diagnosed run could not be the base
    runs: str  # name of the folder with the new runs
    weak_below: float
    questions: int
    base_weak: int = 0
    variants: list[Comparison] = []
    winner: str | None = None
    warnings: list[str] = []
    errors: dict[str, str] = {}
    not_run: dict[str, str] = {}  # name -> why it was not started
    cost_usd: float | None  # without the failed runs
    folder: Path | None = Field(default=None, exclude=True)  # not saved, it is a path on this computer

    def verdict(self) -> list[str]:
        if best := next((variant for variant in self.variants if variant.name == self.winner), None):
            return [f"Best change: {best.change}"]
        if not self.variants:
            return []
        lines = ["No change helps: none of them fixes more questions than it makes worse."]
        gain, name = max((max(variant.gains, default=0), variant.name) for variant in self.variants)
        if gain >= CLEAR_GAIN:
            lines.append(f"Some averages went up, most clearly with {name}, but that was not enough.")
        return lines


class DiagnosisResult(BaseModel):
    run_id: str
    weak_below: float
    questions: int
    notes: list[str] = []
    weak: list[Diagnosis]
    groups: list[Group] = []  # filled by `suggest`
    trial: Trial | None = None  # filled by `prove`
    _source: "Source | None" = None

    @computed_field
    @property
    def causes(self) -> dict[Cause, int]:
        """How often each cause was found, the most frequent one first."""
        return dict(Counter(diagnosis.cause for diagnosis in self.weak).most_common())


class _Ranks(BaseModel):
    """The search results of one question, best first. `final` is the order after the re-ranker."""

    search: list[Chunk]
    final: list[Chunk]
    reranked: bool


@dataclass
class Source:
    """What `suggest` needs to know about the run."""

    record: RunRecord
    config: Config | None  # None for the user's own pipeline
    documents_sha256: str | None  # of today
    cases: list["_Case"]
    ranks: dict[str, _Ranks]


def diagnose(run: Path, config: Path | None = None, weak_below: float = WEAK_BELOW) -> DiagnosisResult:
    record = load_run(run)
    if not any(item.scores or item.error for item in record.items):
        raise RagscopeError(f"Run {record.id} has no scores, so there is nothing to diagnose. Add `metrics:`")
    folder = run if run.is_dir() else run.parent
    base, dataset = _dataset(record, folder, config)
    ranks = _saved_ranks(folder / "trace.json")
    pipeline, notes = record.config["pipeline"], []
    documents, chunks, sha256, same_documents = None, [], None, True
    if pipeline.get("target") is None:
        documents = load_documents(base / pipeline["documents"])
        chunker = PluginConfig.model_validate(pipeline["chunker"])
        chunks = registry.create("chunker", chunker.name, **chunker.params).split(documents)
        if not ranks:
            notes.append("This run was saved without the ranks of the search. Run it again to see them.")
        sha256 = documents_hash(documents)
        same_documents = record.documents_sha256 == sha256
        if record.documents_sha256 and not same_documents:
            notes.append("The documents changed after this run, so every cause is only likely.")
    golden = {item.id: item for item in dataset.items}
    cases = [
        _Case(golden[item.id], item, documents, chunks, ranks.get(item.id), pipeline, weak_below)
        for item in record.items
    ]
    found = []
    for case in cases:
        if diagnosis := case.diagnose():
            diagnosis.certain = diagnosis.certain and same_documents
            found.append(diagnosis)
    result = DiagnosisResult(
        run_id=record.id, weak_below=weak_below, questions=len(record.items), notes=notes, weak=found
    )
    settings = None if documents is None else validate_config(record.config, base, f"Run {record.id}")
    result._source = Source(record, settings, sha256, cases, ranks)
    return result


def load_diagnosis(run: Path) -> DiagnosisResult | None:
    """The saved diagnosis of a run. None if there is none, or if another version of ragscope wrote it."""
    file = (run if run.is_dir() else run.parent) / "diagnosis.json"
    try:
        return DiagnosisResult.model_validate_json(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _dataset(record: RunRecord, folder: Path, config: Path | None) -> tuple[Path, Dataset]:
    """A run does not save the folder of its config, so the dataset is looked for above the run."""
    places = [config.resolve().parent] if config else list(folder.resolve().parents)
    changed = None
    for place in places:
        file = place / record.config["dataset"]
        if file.is_file():
            dataset = load_dataset(file)
            if dataset.sha256 == record.dataset.sha256:
                return place, dataset
            changed = changed or file
    if changed:
        raise RagscopeError(f"{changed} changed after this run. Start a new run with `ragscope run`")
    raise RagscopeError(
        f"The dataset of this run was not found near {folder}. Name the config of the run with --config"
    )


def _saved_ranks(file: Path) -> dict[str, _Ranks]:
    if not file.is_file():
        return {}
    ranks = {}
    for trace in TraceFile.model_validate_json(file.read_text(encoding="utf-8")).traces:
        found = {span.kind: span.found for span in trace.spans if span.found is not None}
        if "retriever" in found:
            final = found.get("reranker", found["retriever"])
            ranks[trace.name] = _Ranks(search=found["retriever"], final=final, reranked="reranker" in found)
    return ranks


class _Case:
    """One question of the run."""

    def __init__(
        self,
        golden: GoldenItem,
        item: ItemResult,
        documents: list[Document] | None,
        chunks: list[Chunk],
        ranks: _Ranks | None,
        pipeline: dict,
        weak_below: float,
    ):
        self.golden, self.item, self.chunks, self.ranks = golden, item, chunks, ranks
        self.own = documents is None
        self.top_k = pipeline["top_k"]
        # For the user's own pipeline, the contexts are the only text there is to search.
        self.index = DocumentIndex(
            [Document("contexts", text) for text in item.contexts] if documents is None else documents
        )
        self.weak = weak_scores(item, weak_below)

    def diagnose(self) -> Diagnosis | None:
        if self.item.error:
            return self._result(Cause.UNCLEAR, f"There is no answer to look at: {self.item.error}", [])
        if not self.weak:
            return None
        facts = self._facts()
        lost = [fact for fact in facts if fact.stage not in (Stage.SENT, Stage.NOT_LOCATED)]
        # A passage that was found says more than words that match nothing.
        located = [fact for fact in lost if fact.exact or fact.stage != Stage.NOT_IN_DOCUMENTS]
        if lost:
            return self._lost(facts, min(located or lost, key=lambda fact: list(Stage).index(fact.stage)))
        if not facts or any(fact.stage == Stage.NOT_LOCATED for fact in facts):
            return self._result(
                Cause.UNCLEAR,
                "The words of the reference match the documents only partly, so the needed text could not be "
                "located. Add its exact quote as `evidence` to the golden dataset.",
                facts,
            )
        return self._answer(facts)

    def needed(self) -> list[str]:
        """The needed texts that are known to be in the documents."""
        return [] if self.item.error else [fact.text for fact in self._facts() if fact._place]

    # --- What happened to the needed facts

    def _facts(self) -> list[Fact]:
        """The quotes of the golden dataset. Without them, the statements that the judge took apart."""
        checks = [check for check in self._checks("context_recall") if _says_something(check.subject)]
        if quotes := self.golden.quotes:
            facts = [self._follow(quote, exact=True) for quote in quotes]
            covered = checks and all(check.passed for check in checks)
            for fact in facts:
                if covered and fact.stage not in (Stage.SENT, Stage.NOT_IN_DOCUMENTS):
                    fact.stage, fact.exact = Stage.SENT, False  # another chunk says the same
            if any(fact.stage != Stage.SENT for fact in facts):
                return self._near(facts)
            more = [self._follow(check.subject, exact=False) for check in checks if not check.passed]
            lost = (Stage.SPLIT, Stage.NOT_RETRIEVED, Stage.TOO_LOW)
            return self._near([*facts, *(fact for fact in more if fact.stage in lost)])
        if checks:
            return self._near(
                [
                    self._covered(check.subject)
                    if check.passed
                    else self._follow(check.subject, exact=False, judged_missing=True)
                    for check in checks
                ]
            )
        reference = re.sub(r"^(yes|no)\b\W*", "", self.golden.reference, flags=re.IGNORECASE)
        return self._near(
            [
                self._follow(sentence, exact=False)
                for sentence in re.split(r"(?<=[.!?])\s+", reference)
                if _says_something(sentence) or sentence == reference
            ]
        )

    def _covered(self, statement: str) -> Fact:
        """The judge says that the contexts contain it."""
        place = self.index.search(statement)
        fact = Fact(text=place.text if place else statement, exact=False, stage=Stage.SENT, sent=True)
        if place:
            fact.source, fact._place, fact._chunk = place.source, place, self._chunk_with(place.text)
        return fact

    def _follow(self, text: str, exact: bool, judged_missing: bool = False) -> Fact:
        place = self.index.quote(text) if exact else self.index.search(text)
        if place is None and exact and not self.own:
            place, exact = self.index.search(text), False  # not copied word for word
            if place is None:
                return Fact(text=text, exact=True, stage=Stage.NOT_IN_DOCUMENTS)
        if place is None:
            if self.own:
                return Fact(text=text, exact=exact, stage=Stage.NOT_SENT)
            stage = Stage.NOT_IN_DOCUMENTS if self.index.lacks(text) else Stage.NOT_LOCATED
            return Fact(text=text, exact=False, stage=stage)
        fact = Fact(text=place.text, exact=exact, stage=Stage.SENT, sent=True, source=place.source)
        fact._place, fact._chunk = place, self._chunk_with(place.text)
        if any(plain(place.text) in plain(context) for context in self.item.contexts):
            if judged_missing:  # the words are there, but the judge says that the fact is not
                fact.stage = Stage.NOT_LOCATED
            return fact
        fact.sent = False
        if fact._chunk is None:
            fact.stage = Stage.SPLIT
        elif self.ranks is None:
            fact.stage = Stage.RANK_UNKNOWN
        else:
            fact.rank = _rank(place.text, self.ranks.final)
            fact.stage = Stage.TOO_LOW if fact.rank else Stage.NOT_RETRIEVED
        return fact

    def _near(self, facts: list[Fact]) -> list[Fact]:
        """A fact is split when a part of it was sent, and the rest stands right next to it in a chunk of
        its own."""
        for fact in facts:
            if fact.stage in (Stage.NOT_RETRIEVED, Stage.TOO_LOW):
                if any(_neighbours(fact, other) for other in facts if other.stage == Stage.SENT):
                    fact.stage = Stage.SPLIT
        return facts

    def _chunk_with(self, text: str) -> Chunk | None:
        return next((chunk for chunk in self.chunks if plain(text) in plain(chunk.text)), None)

    # --- The fact got lost before the model

    def _lost(self, facts: list[Fact], fact: Fact) -> Diagnosis:
        certain = fact.exact
        if fact.stage == Stage.NOT_IN_DOCUMENTS:
            unknown = self.index.unknown(fact.text)
            words = f" No document contains: {', '.join(unknown[:8])}." if unknown else ""
            return self._result(
                Cause.NOT_IN_DOCUMENTS, f"The needed fact is in none of the documents.{words}", facts, certain
            )
        if fact.stage == Stage.SPLIT:
            reason = (
                f"The needed text in {fact.source} is cut apart: no single chunk contains it."
                if fact._chunk is None
                else f"The facts stand next to each other in {fact.source}, but the chunker put them into "
                "different chunks, and only one of these was sent to the model."
            )
            return self._result(Cause.BAD_CHUNKING, reason, facts, certain)
        if fact.stage in (Stage.RANK_UNKNOWN, Stage.NOT_SENT):
            reason = (
                "The needed text was not in the contexts. For your own pipeline, ragscope sees only the "
                "answer and the contexts. It cannot know if the text is missing in the documents, was cut "
                "apart, was not found or was ranked too low."
                if self.own
                else f"The needed text is in {fact.source} but was not sent to the model. This run has no "
                "saved ranks, so it is not known if the search missed it or ranked it too low."
            )
            return self._result(Cause.UNCLEAR, reason, facts)
        where = (
            f"is at rank {fact.rank}, but the model gets only the first {self.top_k}"
            if fact.rank
            else f"is not among the first {len(self.ranks.search)} search results"
        )
        if self._buried(fact):
            size = len(fact._chunk.text)
            reason = f"The needed text is a small part of a chunk of {size:,} characters. That chunk {where}."
            return self._result(Cause.BAD_CHUNKING, reason, facts, certain=False)
        if fact.stage == Stage.TOO_LOW:
            reason = f"The right chunk {where}."
            before = _rank(fact.text, self.ranks.search)
            if self.ranks.reranked and before < fact.rank:
                reason = (
                    f"The search had the right chunk at rank {before}, but the re-ranker moved it down to "
                    f"rank {fact.rank}. The model gets only the first {self.top_k}."
                )
            return self._result(Cause.RANKED_TOO_LOW, reason, facts, certain)
        reason = f"The needed text is in {fact.source}, but its chunk {where}."
        return self._result(Cause.NOT_RETRIEVED, reason, facts, certain)

    # --- The model had the fact

    def _answer(self, facts: list[Fact]) -> Diagnosis:
        certain = all(fact.exact for fact in facts)
        place = self._position(facts)
        if set(self.weak) == {"context_precision"}:
            if place and place > 1:
                reason = f"The right chunk was sent only at position {place}, after useless ones."
                return self._result(Cause.RANKED_TOO_LOW, reason, facts, certain)
            return self._result(
                Cause.UNCLEAR, "The right chunk was sent first, but the judge does not call it useful.", facts
            )
        misses = is_evasive(self.item) or not self.index.repeats(self.item.answer, self.golden.reference)
        if misses and (big := next((fact for fact in facts if self._buried(fact)), None)):
            reason = (
                f"The needed text was sent, but it is a small part of a chunk of {len(big._chunk.text):,} "
                "characters, and the answer does not use it."
            )
            return self._result(Cause.BAD_CHUNKING, reason, facts)
        if misses and place and place >= LATE:
            reason = (
                f"The right chunk was sent only at position {place}, after useless ones, and the answer "
                "does not use it."
            )
            return self._result(Cause.RANKED_TOO_LOW, reason, facts)
        if is_evasive(self.item):
            reason = "The needed text was sent, but the model says that it does not know."
            return self._result(Cause.INCOMPLETE_OR_OFF_TOPIC, reason, facts, certain)
        claims = [check.subject for check in self._checks("faithfulness") if not check.passed]
        if claims:
            quoted = " ".join(f'"{claim}"' for claim in claims[:3])
            reason = f"The needed text was sent, but the answer adds claims without support: {quoted}"
            return self._result(Cause.MADE_UP, reason, facts, certain)
        if set(self.weak) <= {"context_precision", "context_recall"}:
            return self._result(
                Cause.UNCLEAR, "The needed text was sent, but the judge says that a part is missing.", facts
            )
        if "answer_relevancy" in self.weak:
            reason = "The needed text was sent, but the answer talks about something else or adds too much."
            return self._result(Cause.INCOMPLETE_OR_OFF_TOPIC, reason, facts, certain)
        if not misses:
            reason = "The answer says the same as the reference, but the judge gives a low score."
            return self._result(Cause.UNCLEAR, reason, facts)
        reason = "The needed text was sent, but the answer misses a part of it or gets it wrong."
        return self._result(Cause.INCOMPLETE_OR_OFF_TOPIC, reason, facts, certain)

    def _position(self, facts: list[Fact]) -> int | None:
        """The place of the right chunk among the contexts, when everything before it is useless."""
        checks = self._checks("context_precision")
        useful = next((number for number, check in enumerate(checks, start=1) if check.passed), None)
        exact = [position(fact.text, self.item.contexts) for fact in facts if fact.exact]
        places = [place for place in (useful, *exact) if place]
        return min(places, default=None)

    def _buried(self, fact: Fact) -> bool:
        return fact._chunk is not None and is_buried(fact.text, fact._chunk.text)

    def _checks(self, name: str) -> list:
        return self.item.scores.get(name, Score()).checks

    def _result(self, cause: Cause, reason: str, facts: list[Fact], certain: bool = False) -> Diagnosis:
        scores = {
            name: WeakScore(
                value=score.value,
                reasons=[check.reason or check.subject for check in score.checks if not check.passed]
                or [score.reason],
            )
            for name, score in self.weak.items()
        }
        return Diagnosis(
            id=self.item.id,
            question=self.item.question,
            reference=self.item.reference,
            answer=self.item.answer,
            cause=cause,
            certain=certain,
            reason=reason,
            facts=facts,
            scores=scores,
        )


def weak_scores(item: ItemResult, weak_below: float) -> dict[str, Score]:
    """The scores that are too low. There are none if "I do not know" is the right answer."""
    weak = {
        name: score
        for name, score in item.scores.items()
        if score.value is not None and score.value < weak_below
    }
    rubrics = [name for name in item.scores if name not in RAGAS]
    right_refusal = rubrics and not any(name in weak for name in rubrics) and is_evasive(item)
    return {} if right_refusal else weak


def is_evasive(item: ItemResult) -> bool:
    checks = item.scores.get("answer_relevancy", Score()).checks
    return not (item.answer or "").strip() or bool(checks and not any(check.passed for check in checks))


def is_buried(text: str, chunk: str) -> bool:
    return len(chunk) > BIG_CHUNK and len(text) < SMALL_SHARE * len(chunk)


def _says_something(statement: str) -> bool:
    """A judge sometimes lists a bare "Yes." as a statement."""
    return len(statement.split()) > 2


def _rank(text: str, chunks: list[Chunk]) -> int | None:
    return position(text, [chunk.text for chunk in chunks])


def position(text: str, texts: list[str]) -> int | None:
    """The first of the texts that contains it, counted from 1."""
    wanted = plain(text)
    return next((number for number, other in enumerate(texts, start=1) if wanted in plain(other)), None)


def _neighbours(fact: Fact, other: Fact) -> bool:
    a, b = fact._place, other._place
    if a is None or b is None or a.source != b.source or fact._chunk == other._chunk:
        return False
    return max(a.start, b.start) - min(a.end, b.end) <= NEAR
