"""Find a fact in the documents: by its exact quote, or by the words that it shares with a sentence."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from ragscope.types import Document

# Share of the words of a statement, rare words count more, that one passage has to contain. Measured on the
# two example datasets: real facts reach at least 0.69 nearly always, invented ones mostly stay below 0.55.
FOUND = 0.65
ABSENT = 0.5
PASSAGE_SENTENCES = 3


def plain(text: str) -> str:
    """Only the words count, not markup or line breaks. The outer spaces prevent matches inside a word."""
    return " ".join(["", *re.findall(r"\w+", text.lower()), ""])


@dataclass(frozen=True)
class Passage:
    """A piece of a document. `start` and `end` count words."""

    source: str
    text: str
    start: int
    end: int


class DocumentIndex:
    def __init__(self, documents: list[Document]):
        self._documents = [(document.source, plain(document.text)) for document in documents]
        self._passages = [passage for document in documents for passage in _passages(document)]
        self._keys = [_keys(passage.text) for passage in self._passages]
        self._counts = Counter(key for keys in self._keys for key in keys)

    def quote(self, text: str) -> Passage | None:
        """The place of an exact quote."""
        wanted = plain(text)
        for source, content in self._documents:
            position = content.find(wanted)
            if position >= 0 and wanted.strip():
                start = content[:position].count(" ")
                return Passage(source, text, start, start + wanted.count(" ") - 1)
        return None

    def search(self, statement: str) -> Passage | None:
        """The shortest passage that says most of the statement, if there is one."""
        wanted = _keys(statement)
        shares = [self._share(wanted, keys) for keys in self._keys]
        best = max(shares, default=0)
        if best < FOUND:
            return None
        good = [i for i, share in enumerate(shares) if share >= 0.95 * best]
        length = [passage.end - passage.start for passage in self._passages]
        return self._passages[min(good, key=lambda i: (length[i], -shares[i]))]

    def lacks(self, statement: str) -> bool:
        """Whether the documents clearly do not say this. Not finding it is not enough for that."""
        if any(word[0].isdigit() for word in self.unknown(statement)):
            return True
        words = {key for key in _keys(statement) if not key[0].isdigit()}
        return max((self._share(words, keys) for keys in self._keys), default=0) < ABSENT

    def unknown(self, statement: str) -> list[str]:
        """The words and numbers of the statement that are in no document."""
        words = dict.fromkeys(re.findall(NUMBER_OR_WORD, statement))
        return [word for word in words if _key(word.lower()) not in self._counts]

    def repeats(self, text: str, statement: str) -> bool:
        """Whether the text says most of the statement."""
        return self._share(_keys(statement), _keys(text)) >= FOUND

    def _share(self, wanted: set[str], keys: set[str]) -> float:
        """How much of what is wanted is there. Rare words count more, and every number has to match."""
        if any(key[0].isdigit() and key not in keys for key in wanted):
            return 0
        weights = {key: math.log(1 + len(self._keys) / (1 + self._counts[key])) for key in wanted}
        return sum(weights[key] for key in wanted & keys) / (sum(weights.values()) or 1)


NUMBER_OR_WORD = r"\d+(?:[.,:]\d+)*|\w+"


def _key(word: str) -> str:
    """The start of a word, so that `print`, `prints` and `printer` count as the same."""
    if word[0].isdigit():
        return word
    return (word[:-1] if len(word) > 3 and word.endswith("s") else word)[:5]


def _keys(text: str) -> set[str]:
    return {_key(word) for word in re.findall(NUMBER_OR_WORD, text.lower())}


def _passages(document: Document) -> list[Passage]:
    """Every run of one to three sentences. A heading can only be the first, so no run has two sections."""
    sentences, position = [], 0
    for text in re.split(r"(?<=[.!?])\s+|\n+", document.text):
        length = len(plain(text).split())
        if length:
            sentences.append((text, position, position + length))
        position += length
    return [
        Passage(
            document.source,
            " ".join(text for text, _, _ in sentences[first : first + count]),
            sentences[first][1],
            sentences[first + count - 1][2],
        )
        for first in range(len(sentences))
        for count in range(1, PASSAGE_SENTENCES + 1)
        if first + count <= len(sentences)
        and not any(text.startswith("#") for text, _, _ in sentences[first + 1 : first + count])
    ]
