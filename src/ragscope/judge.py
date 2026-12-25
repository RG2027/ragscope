"""The judge: a chat model that returns structured verdicts, plus an embedding model."""

import asyncio
import logging
import os
from contextvars import ContextVar
from typing import Any, TypeVar

from pydantic import BaseModel

from ragscope.config import JudgeConfig, ModelConfig
from ragscope.fakes import FakeJudge
from ragscope.llm import build_embedder, connection, record_usage
from ragscope.tracing import span
from ragscope.types import RagscopeError

Reply = TypeVar("Reply", bound=BaseModel)

# RAGAS defaults to 1024. That can cut off long verdicts, and reasoning models also think within this limit.
MAX_TOKENS = 8192


class Judge:
    def __init__(self, config: JudgeConfig):
        # RAGAS reports usage to its makers by default. Here the user has to turn that on.
        os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
        self._config = config.llm
        self._model = FakeJudge() if config.llm.provider == "fake" else _OpenAIJudge(config.llm)
        self._embedder = config.embedding and build_embedder(config.embedding)

    async def ask(self, prompt: str, response_model: type[Reply]) -> Reply:
        """Ask one question and get an instance of `response_model` back."""
        with span("judge", kind="llm") as call:
            call.model = self._config.model
            calls: list[dict[str, Any]] = []
            try:
                return await self._model.ask(prompt, response_model, calls)
            finally:
                # A broken reply is asked again, so one question can take several paid calls.
                if calls:
                    totals = {key: _add(c[key] for c in calls) for key in calls[0]}
                    record_usage(call, self._config, totals, totals.pop("cost"))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embedder.embed, texts)

    async def close(self) -> None:
        await self._model.close()


def judge_name(config: JudgeConfig) -> str:
    """Scores are only comparable when they come from the same models."""
    names = dict.fromkeys([config.llm.model, config.embedding.model])
    return " + ".join(names)


def _add(values) -> float | None:
    values = list(values)
    return None if None in values else sum(values)


_calls: ContextVar[list | None] = ContextVar("ragscope_judge_calls", default=None)


class _OpenAIJudge:
    def __init__(self, config: ModelConfig):
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory

        self._name = config.model
        self._client = AsyncOpenAI(**connection(config))
        self._llm = llm_factory(config.model, client=self._client, max_tokens=MAX_TOKENS)
        # RAGAS always sends its own temperature and top_p, but many current models refuse them.
        for name in ("temperature", "top_p"):
            self._llm.model_args.pop(name, None)
        if config.temperature is not None:
            self._llm.model_args["temperature"] = config.temperature
        self._llm.client.on("completion:response", _remember_usage)
        logging.getLogger("instructor").setLevel(logging.CRITICAL)  # errors are saved with the score

    async def ask(self, prompt: str, response_model: type[Reply], calls: list) -> Reply:
        from instructor.core import InstructorRetryException
        from openai import OpenAIError

        token = _calls.set(calls)
        try:
            return await self._llm.agenerate(prompt, response_model)
        except (InstructorRetryException, OpenAIError) as error:
            cause = error.__cause__ if isinstance(error.__cause__, OpenAIError) else error
            if isinstance(cause, OpenAIError):
                raise RagscopeError(f"Call to {self._name} failed: {str(cause)[:200]}") from error
            raise RagscopeError(
                f"{self._name} did not return valid JSON for {response_model.__name__} "
                f"after {len(calls)} attempts"
            ) from error
        finally:
            _calls.reset(token)

    async def close(self) -> None:
        await self._client.close()


def _remember_usage(response: Any) -> None:
    calls, usage = _calls.get(), getattr(response, "usage", None)
    if calls is not None:
        calls.append(
            {
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
                "cost": getattr(usage, "cost", None),
            }
        )
