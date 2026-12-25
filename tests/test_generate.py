import json

import pytest

from ragscope.config import load_config
from ragscope.dataset import load_dataset
from ragscope.generate import generate
from ragscope.types import RagscopeError

DOCS = {
    "tea.md": "# Tea\n\nGreen tea needs water of 80 degrees. Black tea needs *boiling* water.",
    "coffee.md": "A flat white has two shots of espresso. It costs 4 EUR.",
}
CONFIG = """
name: demo
dataset: golden.jsonl
llm: {{provider: {provider}}}
embedding: {{provider: fake}}
pipeline: {{documents: docs}}
generate: {{questions: {questions}, output: synthetic.jsonl}}
"""


def config(tmp_path, questions=2, provider="fake", text=CONFIG):
    (tmp_path / "docs").mkdir(exist_ok=True)
    for name, content in DOCS.items():
        (tmp_path / "docs" / name).write_text(content, encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        text.format(questions=questions, provider=provider), encoding="utf-8"
    )
    return load_config(tmp_path / "config.yaml")


def drafts(*rows):
    keys = ("question", "reference", "quote")
    return json.dumps({"questions": [dict(zip(keys, row, strict=True)) for row in rows]})


GOOD = ("How hot is the water for green tea?", "80 degrees.", "Green tea needs water of 80 degrees.")


def with_stub(tmp_path, stub, questions=1):
    model = f"openai, model: writer/model, base_url: '{stub.url}'"
    settings = config(tmp_path, questions, model)
    (tmp_path / "docs" / "coffee.md").unlink()
    return settings


def test_offline_questions_form_a_dataset_that_can_be_loaded(tmp_path):
    result = generate(config(tmp_path))
    dataset = load_dataset(tmp_path / "synthetic.jsonl")
    assert (dataset.name, dataset.version) == ("demo-synthetic", "draft")
    assert dataset.items == result.items
    assert sorted(item.sources[0] for item in dataset.items) == ["coffee.md", "tea.md"]


def test_every_question_keeps_the_quote_that_proves_it(tmp_path, openai_stub):
    openai_stub.content = drafts(GOOD)
    [item] = generate(with_stub(tmp_path, openai_stub)).items
    assert (item.question, item.reference, item.evidence) == GOOD
    assert item.sources == ["tea.md"]


def test_question_with_an_invented_quote_is_left_out(tmp_path, openai_stub):
    openai_stub.content = drafts(GOOD, ("Is tea from Mars?", "Yes.", "Tea comes from Mars."))
    result = generate(with_stub(tmp_path, openai_stub, questions=2))
    assert [item.question for item in result.items] == [GOOD[0]]
    assert "Is tea from Mars?" in result.rejected[0]


def test_quote_may_differ_in_markup_and_line_breaks(tmp_path, openai_stub):
    openai_stub.content = drafts(("What about black tea?", "It boils.", "black tea needs\nboiling water"))
    assert len(generate(with_stub(tmp_path, openai_stub)).items) == 1


def test_repeated_question_is_kept_only_once(tmp_path, openai_stub):
    openai_stub.content = drafts(GOOD, (GOOD[0].upper(), *GOOD[1:]))
    result = generate(with_stub(tmp_path, openai_stub, questions=2))
    assert len(result.items) == 1 and len(result.rejected) == 1


def test_more_questions_than_asked_for_are_cut(tmp_path, openai_stub):
    other = ("What about black tea?", "It needs boiling water.", "Black tea needs boiling water.")
    openai_stub.content = drafts(GOOD, other)
    assert len(generate(with_stub(tmp_path, openai_stub, questions=1)).items) == 1


def test_questions_are_spread_over_all_documents_with_one_call_each(tmp_path, openai_stub):
    openai_stub.content = drafts(GOOD)
    settings = config(tmp_path, 5, f"openai, model: m, base_url: '{openai_stub.url}'")
    generate(settings)
    prompts = [json.dumps(r["body"]["messages"]) for r in openai_stub.requests]
    assert len(prompts) == 2
    assert sorted(n for p in prompts for n in (2, 3) if f"Write {n} " in p) == [2, 3]


def test_usage_is_reported(tmp_path, openai_stub):
    openai_stub.content = drafts(GOOD)
    openai_stub.usage["cost"] = 0.002
    result = generate(with_stub(tmp_path, openai_stub))
    assert (result.usage.input_tokens, result.usage.cost_usd) == (100, pytest.approx(0.002))


def test_reviewed_file_is_not_overwritten_by_accident(tmp_path, openai_stub):
    openai_stub.content = drafts(GOOD)
    settings = with_stub(tmp_path, openai_stub)
    (tmp_path / "synthetic.jsonl").write_text("my reviewed questions", encoding="utf-8")
    with pytest.raises(RagscopeError, match="already exists.*--force"):
        generate(settings)
    assert openai_stub.requests == []
    assert (tmp_path / "synthetic.jsonl").read_text(encoding="utf-8") == "my reviewed questions"
    assert len(generate(settings, force=True).items) == 1


def test_nothing_is_written_when_no_question_is_usable(tmp_path, openai_stub):
    openai_stub.status = 401
    with pytest.raises(RagscopeError, match="401"):
        generate(with_stub(tmp_path, openai_stub))
    assert not (tmp_path / "synthetic.jsonl").exists()


def test_config_without_the_section_is_explained(tmp_path):
    text = CONFIG.partition("generate:")[0]
    with pytest.raises(RagscopeError, match="generate"):
        generate(config(tmp_path, text=text))


def test_own_pipeline_must_name_the_documents_and_the_model(tmp_path):
    text = "name: demo\ndataset: g.jsonl\npipeline: {{target: 'a.py:b'}}\ngenerate: {{questions: 1}}\n"
    with pytest.raises(RagscopeError, match="generate.*documents.*llm"):
        config(tmp_path, text=text)
