import json

import pytest

from ragscope.benchmark import run_benchmark, variant_configs
from ragscope.config import load_config
from ragscope.types import RagscopeError

BASE = """
name: demo
dataset: golden.jsonl
llm: {provider: fake}
embedding: {provider: fake}
pipeline:
  documents: docs
  chunker: {name: recursive, chunk_size: 200, chunk_overlap: 20}
  top_k: 2
metrics: [context_recall]
benchmark:
  variants:
"""


def config(tmp_path, variants, base=BASE):
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "a.md").write_text(
        "# Tea\n\nTea is hot.\n\n# Coffee\n\nCoffee is dark.", encoding="utf-8"
    )
    (tmp_path / "golden.jsonl").write_text(
        '{"id": "q1", "question": "Is tea hot?", "reference": "Tea is hot."}', encoding="utf-8"
    )
    lines = "\n".join(f"    {line}" for line in variants)
    (tmp_path / "config.yaml").write_text(base + lines, encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def test_base_comes_first_and_variants_change_only_what_they_name(tmp_path):
    configs = variant_configs(config(tmp_path, ["bm25: {pipeline: {retriever: bm25}}"]))
    assert list(configs) == ["base", "bm25"]
    assert configs["bm25"].pipeline.retriever.name == "bm25"
    assert configs["bm25"].pipeline.top_k == 2
    assert configs["bm25"].pipeline.chunker == configs["base"].pipeline.chunker


def test_variant_replaces_a_plugin_with_all_its_settings(tmp_path):
    """Settings of the old chunker must not leak into the new one."""
    configs = variant_configs(config(tmp_path, ["md: {pipeline: {chunker: {name: markdown}}}"]))
    assert configs["md"].pipeline.chunker.params == {}


def test_every_variant_keeps_the_judge_of_the_base(tmp_path):
    """Without this, a variant with another LLM would also be scored by another judge."""
    variants = ["other: {llm: {provider: openai, model: x}, embedding: {provider: openai, model: y}}"]
    configs = variant_configs(config(tmp_path, variants))
    assert configs["other"].llm.model == "x"
    assert configs["other"].judge == configs["base"].judge
    assert configs["other"].judge.llm.provider == "fake"


@pytest.mark.parametrize(
    ("variant", "message"),
    [
        ("base: {pipeline: {top_k: 3}}", "base"),
        ("'../x': {pipeline: {top_k: 3}}", "name"),
        ("typo: {pipeline: {retreiver: bm25}}", "typo.*retreiver"),
        ("typo: {pipeline: {retriever: bm52}}", "typo.*bm52"),
        ("typo: {pipeline: {chunker: {name: fixed, chunk_sise: 5}}}", "typo.*chunk_sise"),
        ("judge: {judge: {max_parallel: 1}}", "judge"),
        ("nothing: {}", "nothing"),
    ],
    ids=["reserved", "unsafe name", "setting", "plugin", "plugin setting", "other section", "no change"],
)
def test_bad_variant_is_reported_before_anything_runs(tmp_path, variant, message):
    with pytest.raises(RagscopeError, match=f"(?s){message}"):
        run_benchmark(config(tmp_path, [variant]))
    assert not (tmp_path / "runs").exists()


def test_config_without_variants_is_explained(tmp_path):
    settings = config(tmp_path, [], base=BASE.partition("benchmark:")[0])
    with pytest.raises(RagscopeError, match="benchmark"):
        run_benchmark(settings)


def test_benchmark_saves_every_run_and_one_comparison(tmp_path):
    result = run_benchmark(
        config(tmp_path, ["bm25: {pipeline: {retriever: bm25}}", "k1: {pipeline: {top_k: 1}}"])
    )
    assert [r.config["name"] for r in result.runs] == ["base", "bm25", "k1"]
    assert result.folder.parent == tmp_path / "runs"
    for name in ("base", "bm25", "k1"):
        assert json.loads((result.folder / name / "run.json").read_text(encoding="utf-8"))["scores"]
        assert (result.folder / name / "report.html").is_file()
    comparison = (result.folder / "comparison.md").read_text(encoding="utf-8")
    assert "| base | bm25 | k1 |" in comparison


def test_run_ids_are_unique_and_contain_the_benchmark(tmp_path):
    result = run_benchmark(config(tmp_path, ["k1: {pipeline: {top_k: 1}}"]))
    assert [r.id for r in result.runs] == [f"{result.folder.name}/base", f"{result.folder.name}/k1"]


def test_variant_that_cannot_start_does_not_lose_the_others(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    variants = ["paid: {llm: {provider: openai, model: x}}", "k1: {pipeline: {top_k: 1}}"]
    result = run_benchmark(config(tmp_path, variants))
    assert [r.config["name"] for r in result.runs] == ["base", "k1"]
    assert "OPENAI_API_KEY" in result.errors["paid"]
    assert (result.folder / "comparison.html").is_file()


def test_benchmark_runs_do_not_count_as_the_newest_run_for_the_gate(tmp_path):
    from ragscope.runner import latest_run

    settings = config(tmp_path, ["k1: {pipeline: {top_k: 1}}"])
    run_benchmark(settings)
    with pytest.raises(RagscopeError, match="no run"):
        latest_run(settings)
