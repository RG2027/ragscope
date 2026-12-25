"""The four RAGAS metrics.

RAGAS returns only a number. Its judge also explains every verdict, but RAGAS drops the explanations.
`_Recorder` sits between RAGAS and the judge and keeps them.
"""

from typing import Any

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from ragscope.judge import Judge
from ragscope.metrics import NO_ANSWER, Check, Sample, Score
from ragscope.registry import register


class _Recorder(InstructorBaseRagasLLM):
    def __init__(self, judge: Judge):
        self._judge = judge
        self.replies: list[Any] = []

    async def agenerate(self, prompt, response_model):
        self.replies.append(await self._judge.ask(prompt, response_model))
        return self.replies[-1]

    def generate(self, prompt, response_model):
        raise NotImplementedError("ragscope only uses the async RAGAS calls")


class _Embeddings(BaseRagasEmbedding):
    def __init__(self, judge: Judge):
        super().__init__()
        self._judge = judge

    async def aembed_text(self, text, **kwargs):
        return (await self._judge.embed([text]))[0]

    async def aembed_texts(self, texts, **kwargs):
        return await self._judge.embed(texts)

    def embed_text(self, text, **kwargs):
        raise NotImplementedError("ragscope only uses the async RAGAS calls")


# RAGAS raises an error without contexts or an answer. For a benchmark that is simply the worst result.
NO_CONTEXTS = Score(value=0, reason="The pipeline returned no contexts.")


@register("metric", "faithfulness")
class FaithfulnessMetric:
    """Share of the statements in the answer that the contexts support."""

    async def score(self, sample: Sample, judge: Judge) -> Score:
        if not sample.answer.strip():
            return NO_ANSWER
        if not sample.contexts:
            return NO_CONTEXTS
        recorder = _Recorder(judge)
        result = await Faithfulness(llm=recorder).ascore(
            user_input=sample.question, response=sample.answer, retrieved_contexts=sample.contexts
        )
        verdicts = recorder.replies[1].statements if len(recorder.replies) > 1 else []
        if not verdicts:
            return Score(reason="The judge found no statements to check in the answer.")
        checks = [Check(passed=bool(v.verdict), subject=v.statement, reason=v.reason) for v in verdicts]
        return Score(
            value=result.value,
            reason=f"{_passed(checks)} statements in the answer are supported by the contexts.",
            checks=checks,
        )


@register("metric", "answer_relevancy")
class AnswerRelevancyMetric:
    """How close the question is to questions that the judge derives from the answer alone."""

    async def score(self, sample: Sample, judge: Judge) -> Score:
        if not sample.answer.strip():
            return NO_ANSWER
        recorder = _Recorder(judge)
        result = await AnswerRelevancy(llm=recorder, embeddings=_Embeddings(judge)).ascore(
            user_input=sample.question, response=sample.answer
        )
        checks = [Check(passed=not r.noncommittal, subject=r.question) for r in recorder.replies]
        if not any(check.passed for check in checks):
            reason = "The answer is evasive, so the score is 0."
        else:
            reason = f"Similarity of the question to {len(checks)} questions generated from the answer."
        return Score(value=result.value, reason=reason, checks=checks)


@register("metric", "context_precision")
class ContextPrecisionMetric:
    """Whether the useful contexts come first."""

    async def score(self, sample: Sample, judge: Judge) -> Score:
        if not sample.contexts:
            return NO_CONTEXTS
        recorder = _Recorder(judge)
        result = await ContextPrecision(llm=recorder).ascore(
            user_input=sample.question, reference=sample.reference, retrieved_contexts=sample.contexts
        )
        checks = [
            Check(passed=bool(r.verdict), subject=f"Context {number}", reason=r.reason)
            for number, r in enumerate(recorder.replies, start=1)
        ]
        return Score(
            value=result.value,
            reason=f"{_passed(checks)} contexts are useful. The score is higher when they come first.",
            checks=checks,
        )


@register("metric", "context_recall")
class ContextRecallMetric:
    """Share of the statements in the reference answer that the contexts cover."""

    async def score(self, sample: Sample, judge: Judge) -> Score:
        if not sample.contexts:
            return NO_CONTEXTS
        recorder = _Recorder(judge)
        result = await ContextRecall(llm=recorder).ascore(
            user_input=sample.question, retrieved_contexts=sample.contexts, reference=sample.reference
        )
        checks = [
            Check(passed=bool(c.attributed), subject=c.statement, reason=c.reason)
            for c in recorder.replies[0].classifications
        ]
        if not checks:
            return Score(reason="The judge found no statements to check in the reference.")
        return Score(
            value=result.value,
            reason=f"{_passed(checks)} statements in the reference are covered by the contexts.",
            checks=checks,
        )


def _passed(checks: list[Check]) -> str:
    return f"{sum(check.passed for check in checks)} of {len(checks)}"
