"""Fake models for tests, CI and a first run without a key.

They are deterministic and free. They only match words, so their results say nothing about quality.
"""

import json
import math
import re
import zlib
from typing import get_args

from ragscope.tracing import span
from ragscope.types import RagscopeError

DIMENSIONS = 256


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class FakeChat:
    """Returns the sentence of the prompt that shares the most words with its last line."""

    def complete(self, prompt: str) -> str:
        with span("chat", kind="llm") as call:
            *context, question = prompt.strip().splitlines()
            wanted = set(_words(question)) - {"question"}
            sentences = [s for line in context for s in re.split(r"(?<=[.!?])\s+", line.strip()) if s]
            answer = max(sentences, key=lambda s: len(wanted & set(_words(s))), default=question)
            call.model = "fake"
            call.input_tokens, call.output_tokens = len(_words(prompt)), len(_words(answer))
            call.cost_usd = 0.0
            return answer


class FakeEmbedder:
    """Counts words in hashed buckets, so texts that share words get similar vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        with span("embed", kind="embedding") as call:
            call.model = "fake"
            call.input_tokens, call.output_tokens = sum(len(_words(t)) for t in texts), 0
            call.cost_usd = 0.0
            return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in _words(text) or [""]:
            # crc32 instead of hash(): hash() of a string changes with every Python process.
            vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
        length = math.sqrt(sum(x * x for x in vector))
        return [x / length for x in vector]


class FakeJudge:
    """Answers the judge prompts by counting shared words instead of understanding the text."""

    async def ask(self, prompt: str, response_model: type, calls: list):
        answer = getattr(self, f"_{response_model.__name__}", None)
        if answer is None:
            raise RagscopeError(f"The fake judge has no answer for {response_model.__name__}")
        # All prompts, from RAGAS and from ragscope, end with the data as JSON between these two markers.
        data = json.loads(prompt.rpartition("\ninput: ")[2].rpartition("\nOutput:")[0])
        reply = response_model.model_validate(answer(data, response_model))
        calls.append(
            {
                "input_tokens": len(_words(prompt)),
                "output_tokens": len(_words(reply.model_dump_json())),
                "cost": 0.0,
            }
        )
        return reply

    async def close(self) -> None:
        pass

    def _StatementGeneratorOutput(self, data, _):
        return {"statements": _sentences(data["answer"])}

    def _NLIStatementOutput(self, data, _):
        verdicts = [(s, *_covered(s, data["context"])) for s in data["statements"]]
        return {"statements": [{"statement": s, "reason": r, "verdict": v} for s, v, r in verdicts]}

    def _AnswerRelevanceOutput(self, data, _):
        return {"question": data["response"], "noncommittal": int("do not know" in data["response"].lower())}

    def _ContextPrecisionOutput(self, data, _):
        verdict, reason = _covered(data["answer"], data["context"])
        return {"reason": reason, "verdict": verdict}

    def _ContextRecallOutput(self, data, _):
        verdicts = [(s, *_covered(s, data["context"])) for s in _sentences(data["answer"])]
        return {"classifications": [{"statement": s, "reason": r, "attributed": v} for s, v, r in verdicts]}

    def _RubricVerdict(self, data, response_model):
        levels = get_args(response_model.model_fields["level"].annotation)
        wanted = set(_words(data.get("reference") or data.get("question") or ""))
        found = wanted & set(_words(data.get("answer", "")))
        level = levels[round((len(levels) - 1) * len(found) / max(len(wanted), 1))]
        return {"reason": f"Fake judge: {len(found)} of {len(wanted)} words match.", "level": level}

    def _DraftQuestions(self, data, _):
        lines = [line for line in data["text"].splitlines() if not line.startswith("#")]
        sentences = [s for line in lines for s in _sentences(line)]
        drafts = [
            {"question": f"What is known about: {' '.join(_words(s)[:6])}?", "reference": s, "quote": s}
            for s in sentences
        ]
        return {"questions": drafts[: data["count"]]}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _covered(statement: str, context: str) -> tuple[int, str]:
    wanted = set(_words(statement))
    found = wanted & set(_words(context))
    verdict = int(len(found) >= 0.6 * len(wanted))
    return verdict, f"Fake judge: {len(found)} of {len(wanted)} words appear in the context."
