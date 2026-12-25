"""BM25 keyword search: rare words count more, repeated words count less each time.

Written out here because the formula is short. The word weight is the one Lucene uses. Unlike the
original, it never becomes zero or negative for words that appear in many chunks.
"""

import math
import re
from collections import Counter

from ragscope.registry import register
from ragscope.types import Chunk


@register("retriever", "bm25")
class Bm25Retriever:
    def __init__(self, embedder: object, k1: float = 1.5, b: float = 0.75):
        self._k1, self._b = k1, b  # needs no embedder

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._counts = [Counter(_words(chunk.text)) for chunk in chunks]
        self._lengths = [counts.total() for counts in self._counts]
        self._average = sum(self._lengths) / len(chunks) or 1
        found_in = Counter(word for counts in self._counts for word in counts)
        self._weights = {
            word: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5)) for word, n in found_in.items()
        }

    def search(self, question: str, top_k: int) -> list[Chunk]:
        words = set(_words(question)) & self._weights.keys()
        scores = [self._score(words, position) for position in range(len(self._chunks))]
        ranked = sorted(range(len(scores)), key=lambda position: scores[position], reverse=True)
        return [self._chunks[position] for position in ranked[:top_k] if scores[position] > 0]

    def _score(self, words: set[str], position: int) -> float:
        counts = self._counts[position]
        length = self._k1 * (1 - self._b + self._b * self._lengths[position] / self._average)
        return sum(
            self._weights[word] * counts[word] * (self._k1 + 1) / (counts[word] + length) for word in words
        )


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())
