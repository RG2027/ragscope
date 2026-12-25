"""Load and validate the YAML config."""

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    model_validator,
)

from ragscope.types import RagscopeError

DEFAULT_PROMPT = """Answer the question using only the context below. \
If the context does not contain the answer, say that you do not know.

Context:
{context}

Question: {question}"""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Price(_Strict):
    """Price in USD per one million tokens."""

    input_per_1m: float = Field(ge=0)
    output_per_1m: float = Field(default=0, ge=0)


class ModelConfig(_Strict):
    """A chat or embedding model. The key itself never goes here, only the name of its variable."""

    provider: Literal["fake", "openai", "local"]  # `local` is only for embeddings
    model: str | None = None
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = None
    price: Price | None = None

    @model_validator(mode="after")
    def _check_model(self) -> "ModelConfig":
        if self.model is None:
            if self.provider != "fake":
                raise ValueError(f"model is required for provider '{self.provider}'")
            self.model = "fake"
        return self


class PluginConfig(BaseModel):
    """A plugin name. Every other field is passed to the plugin."""

    model_config = ConfigDict(extra="allow")

    name: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


# `faithfulness` is short for `{name: faithfulness}`.
Plugin = Annotated[PluginConfig, BeforeValidator(lambda v: {"name": v} if isinstance(v, str) else v)]


class JudgeConfig(_Strict):
    """The models that score the answers. Without them, the models of the built-in pipeline are used."""

    llm: ModelConfig | None = None
    embedding: ModelConfig | None = None
    max_parallel: int = Field(default=4, ge=1)


# Names of scores and folders: safe in tables and on every system.
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]


class RubricConfig(_Strict):
    """One thing the judge grades, with a description of every level."""

    question: str = Field(min_length=1)
    levels: dict[int, str] = Field(min_length=2)
    inputs: list[Literal["question", "answer", "contexts", "reference"]] = Field(
        default=["question", "answer", "reference"], min_length=1
    )


class GenerateConfig(_Strict):
    """Synthetic test questions. `documents` and `llm` default to those of the pipeline and the judge."""

    questions: int = Field(default=10, ge=1)
    output: str = "synthetic.jsonl"
    documents: str | None = None
    llm: ModelConfig | None = None
    chunk_size: int = Field(default=2000, ge=200)


class GateConfig(_Strict):
    """When `ragscope gate` fails: below a fixed threshold, or too far below the saved baseline."""

    thresholds: dict[str, float] = {}
    baseline: str | None = None
    max_drop: float = Field(default=0.05, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "GateConfig":
        if not self.thresholds and self.baseline is None:
            raise ValueError("set `thresholds`, `baseline` or both, or the gate checks nothing")
        return self


class PipelineConfig(_Strict):
    """Either `target` (the user's own pipeline) or the settings of the built-in one."""

    target: str | None = None
    documents: str | None = None
    chunker: Plugin = PluginConfig(name="recursive")
    retriever: Plugin = PluginConfig(name="vector")
    top_k: int = Field(default=4, ge=1)
    reranker: Plugin | None = None
    candidates: int = Field(default=20, ge=1)  # how many chunks the re-ranker gets to choose from
    prompt: str = DEFAULT_PROMPT

    @model_validator(mode="after")
    def _check(self) -> "PipelineConfig":
        if self.target is None and self.documents is None:
            raise ValueError("set `documents` for the built-in pipeline, or `target` for your own")
        ignored = self.model_fields_set - {"target"}
        if self.target is not None and ignored:
            raise ValueError(f"these settings have no effect with `target`: {', '.join(sorted(ignored))}")
        if self.reranker is not None and self.candidates < self.top_k:
            raise ValueError("candidates must be at least top_k")
        missing = [p for p in ("{context}", "{question}") if p not in self.prompt]
        if missing:
            raise ValueError(f"prompt must contain {' and '.join(missing)}")
        return self


class BenchmarkConfig(_Strict):
    """Named variants. Each one replaces parts of `llm`, `embedding` or `pipeline` of the base config."""

    variants: dict[str, dict[str, Any]] = Field(min_length=1)


class Config(_Strict):
    name: Name
    dataset: str
    output_dir: str = "runs"
    llm: ModelConfig | None = None
    embedding: ModelConfig | None = None
    pipeline: PipelineConfig
    metrics: list[Plugin] = []
    rubrics: dict[Name, RubricConfig] = {}
    judge: JudgeConfig | None = None
    gate: GateConfig | None = None
    benchmark: BenchmarkConfig | None = None
    generate: GenerateConfig | None = None

    # Private, so a saved run never contains the user's local folder.
    _base_dir: Path = PrivateAttr(default=Path("."))

    @model_validator(mode="after")
    def _check_models(self) -> "Config":
        models = {"llm": self.llm, "embedding": self.embedding}
        if self.pipeline.target is None:
            missing = [name for name, model in models.items() if model is None]
            if missing:
                raise ValueError(f"the built-in pipeline needs: {', '.join(missing)}")
        elif any(models.values()):
            raise ValueError("`llm` and `embedding` have no effect with `pipeline.target`")
        chat_models = (self.llm, self.judge and self.judge.llm, self.generate and self.generate.llm)
        if any(model is not None and model.provider == "local" for model in chat_models):
            raise ValueError("the `local` provider is only for embedding models")
        return self

    @model_validator(mode="after")
    def _check_metrics(self) -> "Config":
        names = [*(metric.name for metric in self.metrics), *self.rubrics]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"metrics and rubrics: {', '.join(repeated)} is listed twice")
        if names:
            judge = self.judge or JudgeConfig()
            self.judge = judge.model_copy(
                update={"llm": judge.llm or self.llm, "embedding": judge.embedding or self.embedding}
            )
            if self.judge.llm is None or self.judge.embedding is None:
                raise ValueError("metrics and rubrics need a judge: set `judge.llm` and `judge.embedding`")
        unused = sorted(set(self.gate.thresholds if self.gate else {}) - set(names))
        if unused:
            raise ValueError(f"gate.thresholds: not a metric or rubric of this config: {', '.join(unused)}")
        return self

    @model_validator(mode="after")
    def _complete_generate(self) -> "Config":
        if self.generate is None:
            return self
        self.generate = self.generate.model_copy(
            update={
                "documents": self.generate.documents or self.pipeline.documents,
                "llm": self.generate.llm or (self.judge and self.judge.llm) or self.llm,
            }
        )
        missing = [name for name in ("documents", "llm") if getattr(self.generate, name) is None]
        if missing:
            raise ValueError(f"generate needs: {', '.join(missing)}")
        return self

    @property
    def uses_fake_models(self) -> bool:
        models = [self.llm, self.embedding]
        if self.metrics or self.rubrics:
            models += [self.judge.llm, self.judge.embedding]
        return any(model is not None and model.provider == "fake" for model in models)

    def resolve(self, path: str) -> Path:
        """Paths in the config are relative to the config file."""
        return self._base_dir / path


def load_config(path: str | Path) -> Config:
    path = Path(path)
    try:
        # utf-8-sig also accepts files saved with a byte order mark, as some Windows editors do.
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise RagscopeError(f"Config file not found: {path}") from None
    except yaml.YAMLError as error:
        # The full YAML message can quote the file, so only the position is shown.
        mark = getattr(error, "problem_mark", None)
        where = f" near line {mark.line + 1}" if mark else ""
        raise RagscopeError(f"{path} is not valid YAML{where}") from None
    if not isinstance(data, dict):
        raise RagscopeError(f"{path} must contain settings such as `name:` and `dataset:`")
    return validate_config(data, path.resolve().parent, str(path))


def validate_config(data: dict[str, Any], base_dir: Path, where: str) -> Config:
    try:
        config = Config.model_validate(data)
    except ValidationError as error:
        # Rejected values are left out: one of them could be an API key.
        problems = [
            f"  {'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}"
            for e in error.errors(include_input=False, include_url=False, include_context=False)
        ]
        raise RagscopeError("\n".join([f"{where} has problems:", *problems])) from None
    config._base_dir = base_dir
    return config
