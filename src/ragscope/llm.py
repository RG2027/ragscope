"""Chat and embedding clients. Every call adds a span with tokens and cost to the active trace."""

import importlib
import os
from typing import Any, Protocol

from ragscope.config import ModelConfig
from ragscope.fakes import FakeChat, FakeEmbedder
from ragscope.tracing import Span, span
from ragscope.types import RagscopeError, install_hint

OPENAI_URL = "https://api.openai.com/v1"
TIMEOUT_SECONDS = 120
MAX_RETRIES = 4  # with growing waits, mostly for rate limits
EMBEDDING_BATCH = 64


class ChatModel(Protocol):
    def complete(self, prompt: str) -> str: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def build_llm(config: ModelConfig) -> ChatModel:
    if config.provider == "local":
        raise RagscopeError("The `local` provider is only for embedding models")
    return FakeChat() if config.provider == "fake" else OpenAIChat(config)


def build_embedder(config: ModelConfig) -> Embedder:
    builders = {"fake": lambda _: FakeEmbedder(), "local": LocalEmbedder, "openai": OpenAIEmbedder}
    return builders[config.provider](config)


def load_local(module: str, kind: str, model: str) -> Any:
    """Load a fastembed model, which is downloaded from Hugging Face on first use."""
    try:
        load = getattr(importlib.import_module(module), kind)
    except ImportError:
        raise RagscopeError(f"Local models need an extra package. Run {install_hint('local')}") from None
    try:
        return load(model)
    except Exception as error:
        raise RagscopeError(
            f"Could not load the local model {model}: {str(error)[:200]} If this computer has an expired "
            "Hugging Face token, log in again or set HF_HUB_DISABLE_IMPLICIT_TOKEN=1"
        ) from error


def connection(config: ModelConfig) -> dict:
    key = os.environ.get(config.api_key_env)
    if not key:
        raise RagscopeError(
            f"{config.api_key_env} is not set. Put it in .env, see .env.example. "
            "Local servers such as Ollama accept any value."
        )
    # Always explicit: an empty OPENAI_BASE_URL in .env would otherwise reach the client as "".
    base_url = config.base_url or os.environ.get("OPENAI_BASE_URL") or OPENAI_URL
    return {"api_key": key, "base_url": base_url, "timeout": TIMEOUT_SECONDS, "max_retries": MAX_RETRIES}


def record_usage(call: Span, config: ModelConfig, usage: dict, reported_cost: float | None) -> None:
    """Prices in the config win over the cost reported by the provider."""
    call.input_tokens = usage.get("input_tokens")
    call.output_tokens = usage.get("output_tokens")
    if config.price is None:
        call.cost_usd = reported_cost
    elif call.input_tokens is not None and call.output_tokens is not None:
        total = (
            call.input_tokens * config.price.input_per_1m + call.output_tokens * config.price.output_per_1m
        )
        call.cost_usd = total / 1_000_000


class OpenAIChat:
    """Any OpenAI-compatible chat model, through LangChain."""

    def __init__(self, config: ModelConfig):
        from langchain_openai import ChatOpenAI  # imported here because it is slow to load

        self._config = config
        settings = connection(config)
        self.base_url = settings["base_url"]
        self._client = ChatOpenAI(
            model=config.model, temperature=config.temperature, use_responses_api=False, **settings
        )

    def complete(self, prompt: str) -> str:
        from langsmith import tracing_context
        from openai import OpenAIError

        with span("chat", kind="llm") as call:
            call.model = self._config.model
            try:
                # LangChain would send this call to LangSmith on its own. ragscope sends the whole trace.
                with tracing_context(enabled=False):
                    message = self._client.invoke(prompt)
            except OpenAIError as error:
                raise RagscopeError(f"Call to {self._config.model} failed: {error}") from error
            reported = (message.response_metadata.get("token_usage") or {}).get("cost")
            record_usage(call, self._config, dict(message.usage_metadata or {}), reported)
            if not message.text.strip():
                reason = message.response_metadata.get("finish_reason")
                raise RagscopeError(
                    f"{self._config.model} returned an empty answer (finish reason: {reason})"
                )
            return message.text


class OpenAIEmbedder:
    """Any OpenAI-compatible embedding model.

    Uses the OpenAI client directly, because LangChain's embeddings class does not return token usage.
    """

    def __init__(self, config: ModelConfig):
        from openai import OpenAI

        self._config = config
        self._client = OpenAI(**connection(config))

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), EMBEDDING_BATCH):
            vectors += self._embed_batch(texts[start : start + EMBEDDING_BATCH])
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        from openai import OpenAIError

        with span("embed", kind="embedding") as call:
            call.model = self._config.model
            try:
                # "float" because some compatible servers do not support the client's base64 default.
                response = self._client.embeddings.create(
                    model=self._config.model, input=texts, encoding_format="float"
                )
            except OpenAIError as error:
                raise RagscopeError(f"Call to {self._config.model} failed: {error}") from error
            usage = response.usage
            tokens = {"input_tokens": usage.prompt_tokens, "output_tokens": 0} if usage else {}
            record_usage(call, self._config, tokens, getattr(usage, "cost", None))
            return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class LocalEmbedder:
    """An embedding model on this machine, through fastembed. Downloaded on first use, then free."""

    def __init__(self, config: ModelConfig):
        self._name = config.model
        self._model = load_local("fastembed", "TextEmbedding", config.model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        with span("embed", kind="embedding") as call:
            call.model = self._name
            vectors = [vector.tolist() for vector in self._model.embed(texts)]
            call.input_tokens, call.output_tokens = self._model.token_count(texts), 0
            call.cost_usd = 0.0
            return vectors
