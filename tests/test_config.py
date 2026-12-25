import pytest

from ragscope.config import load_config
from ragscope.types import RagscopeError

MINIMAL = """
name: demo
dataset: golden.jsonl
llm: {provider: fake}
embedding: {provider: fake}
pipeline:
  documents: docs
"""


def write(tmp_path, text, encoding="utf-8"):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding=encoding)
    return path


def test_minimal_config_gets_defaults(tmp_path):
    config = load_config(write(tmp_path, MINIMAL))
    assert config.name == "demo"
    assert config.pipeline.chunker.name == "recursive"
    assert config.pipeline.retriever.name == "vector"
    assert config.pipeline.top_k == 4


def test_paths_are_relative_to_the_config_file(tmp_path):
    config = load_config(write(tmp_path, MINIMAL))
    assert config.resolve(config.dataset) == tmp_path / "golden.jsonl"


def test_saved_config_does_not_contain_the_local_folder(tmp_path):
    config = load_config(write(tmp_path, MINIMAL))
    assert tmp_path.name not in config.model_dump_json()


def test_plugin_params_are_kept(tmp_path):
    text = MINIMAL + "  chunker: {name: recursive, chunk_size: 200}\n"
    assert load_config(write(tmp_path, text)).pipeline.chunker.params == {"chunk_size": 200}


def test_file_saved_with_a_byte_order_mark_loads(tmp_path):
    assert load_config(write(tmp_path, MINIMAL.strip(), "utf-8-sig")).name == "demo"


def test_api_key_in_config_is_rejected_without_printing_it(tmp_path):
    text = MINIMAL.replace("llm: {provider: fake}", "llm: {provider: fake, api_key: sk-secret-value}")
    with pytest.raises(RagscopeError) as error:
        load_config(write(tmp_path, text))
    assert "llm.api_key" in str(error.value)
    assert "sk-secret-value" not in str(error.value)


def test_openai_provider_needs_a_model(tmp_path):
    text = MINIMAL.replace("llm: {provider: fake}", "llm: {provider: openai}")
    with pytest.raises(RagscopeError, match="model"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize(
    "prompt", ["Question: {question}", "Context: {context}"], ids=["no context", "no question"]
)
def test_prompt_must_contain_both_placeholders(tmp_path, prompt):
    with pytest.raises(RagscopeError, match="prompt"):
        load_config(write(tmp_path, MINIMAL + f'  prompt: "{prompt}"\n'))


def test_pipeline_needs_documents_or_target(tmp_path):
    with pytest.raises(RagscopeError, match="documents.*target"):
        load_config(write(tmp_path, MINIMAL.replace("  documents: docs", "  top_k: 2")))


def test_target_cannot_be_mixed_with_built_in_settings(tmp_path):
    with pytest.raises(RagscopeError, match="top_k"):
        load_config(write(tmp_path, MINIMAL.replace("documents: docs", 'target: "a.py:answer"\n  top_k: 2')))


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(RagscopeError, match="not found"):
        load_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize("text", ["name: [unclosed", "", "- a list"], ids=["bad yaml", "empty", "list"])
def test_unreadable_yaml_is_a_clear_error(tmp_path, text):
    with pytest.raises(RagscopeError, match="config.yaml"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("name", ["../outside", "a b", ""])
def test_name_must_be_safe_as_a_folder_name(tmp_path, name):
    with pytest.raises(RagscopeError, match="name"):
        load_config(write(tmp_path, MINIMAL.replace("name: demo", f'name: "{name}"')))


def test_built_in_pipeline_needs_both_models(tmp_path):
    with pytest.raises(RagscopeError, match="embedding"):
        load_config(write(tmp_path, MINIMAL.replace("embedding: {provider: fake}\n", "")))


def test_own_pipeline_needs_no_models(tmp_path):
    config = load_config(write(tmp_path, 'name: x\ndataset: g.jsonl\npipeline: {target: "a.py:answer"}'))
    assert (config.llm, config.uses_fake_models) == (None, False)


GATED = MINIMAL + "metrics: [faithfulness]\n"


def test_gate_settings_are_read(tmp_path):
    gate = load_config(write(tmp_path, GATED + "gate: {thresholds: {faithfulness: 0.8}}\n")).gate
    assert (gate.thresholds, gate.max_drop) == ({"faithfulness": 0.8}, 0.05)


def test_threshold_for_a_metric_that_is_not_used_is_rejected(tmp_path):
    with pytest.raises(RagscopeError, match="context_recall"):
        load_config(write(tmp_path, GATED + "gate: {thresholds: {context_recall: 0.8}}\n"))


def test_gate_that_checks_nothing_is_rejected(tmp_path):
    with pytest.raises(RagscopeError, match="thresholds.*baseline"):
        load_config(write(tmp_path, GATED + "gate: {max_drop: 0.1}\n"))
