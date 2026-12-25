import pytest
from factories import make_run

from ragscope.report import render_html, render_markdown
from ragscope.runner import load_run
from ragscope.types import RagscopeError

RENDERERS = [render_markdown, render_html]


@pytest.mark.parametrize("render", RENDERERS)
def test_report_shows_scores_reasons_and_failed_checks(render):
    text = render([make_run()])
    for expected in ("faithfulness", "0.80", "Because.", "Claim", "Why", "demo-set 1.0.0", "judge/model"):
        assert expected in text


@pytest.mark.parametrize("render", RENDERERS)
def test_comparison_shows_the_change_from_the_first_run(render):
    text = render([make_run("before"), make_run("after", {"faithfulness": 0.65})])
    assert "before" in text and "after" in text
    assert "0.65" in text and "-0.15" in text


@pytest.mark.parametrize("render", RENDERERS)
def test_unknown_cost_is_not_shown_as_free(render):
    assert "unknown" in render([make_run()])


@pytest.mark.parametrize("render", RENDERERS)
def test_metric_without_a_score_is_shown_as_not_scored(render):
    assert "not scored" in render([make_run(scores={"faithfulness": None})])


@pytest.mark.parametrize(
    ("other", "warning"),
    [
        ({"sha": "b" * 64}, "different questions"),
        ({"judge": "other/model"}, "different judges"),
        ({"fake": True}, "fake models"),
        ({"failed": 1}, "failed"),
    ],
    ids=["dataset", "judge", "fake", "failed question"],
)
@pytest.mark.parametrize("render", RENDERERS)
def test_report_warns_when_numbers_can_mislead(render, other, warning):
    assert warning not in render([make_run(), make_run("other")])
    assert warning in render([make_run(), make_run("other", **other)])


def test_html_escapes_text_from_documents_and_models():
    attack = "<script>alert(1)</script>"
    html = render_html([make_run(answer=attack, question=attack, contexts=[attack])])
    assert "<script" not in html
    assert "&lt;script&gt;" in html


def test_markdown_keeps_tables_intact():
    text = render_markdown([make_run(question="a | b\nc <img src=x>")])
    assert "a \\| b c &lt;img src=x>" in text


def test_runs_with_the_same_name_can_be_told_apart():
    first, second = make_run(), make_run()
    second.id = "20260102-000000-demo"
    text = render_markdown([first, second])
    assert first.id in text and second.id in text


def test_run_can_be_loaded_from_its_folder_or_file(tmp_path):
    (tmp_path / "run.json").write_text(make_run().model_dump_json(), encoding="utf-8")
    assert load_run(tmp_path) == load_run(tmp_path / "run.json") == make_run()


def test_loading_something_else_is_a_clear_error(tmp_path):
    with pytest.raises(RagscopeError, match="No run found"):
        load_run(tmp_path)
    (tmp_path / "run.json").write_text('{"id": 1}', encoding="utf-8")
    with pytest.raises(RagscopeError, match="not a ragscope run"):
        load_run(tmp_path)


@pytest.mark.parametrize("render", RENDERERS)
def test_comparison_lists_the_settings_that_differ(render):
    first, second = make_run("a"), make_run("b")
    first.config |= {
        "pipeline": {"top_k": 4, "documents": "docs", "chunker": {"name": "fixed", "chunk_size": 9}}
    }
    second.config |= {"pipeline": {"top_k": 7, "documents": "docs", "chunker": {"name": "markdown"}}}
    text = render([first, second]).replace("\\", "")
    for expected in ("pipeline.top_k", "pipeline.chunker.name", "markdown", "pipeline.chunker.chunk_size"):
        assert expected in text
    assert "pipeline.documents" not in text
    assert "pipeline.top_k" not in render([first]).replace("\\", "")


@pytest.mark.parametrize("render", RENDERERS)
def test_fake_models_are_mentioned_once_when_every_run_used_them(render):
    text = render([make_run(name, fake=True) for name in ("a", "b", "c")])
    assert text.count("fake models") == 1
    assert "All runs used fake models" in text


@pytest.mark.parametrize("render", RENDERERS)
def test_short_latencies_keep_a_decimal(render):
    run = make_run()
    run.totals.latency_p50_ms, run.totals.latency_p95_ms = 0.42, 1234.5
    text = render([run])
    assert "0.4" in text and "1,234" in text and "1,234.5" not in text


@pytest.mark.parametrize("render", RENDERERS)
def test_report_warns_when_a_rubric_is_not_the_same_in_all_runs(render):
    runs = [make_run(name, {"tone": 0.8}) for name in ("a", "b")]
    for run in runs:
        run.config["rubrics"] = {"tone": {"question": "Is it polite?"}}
    assert "rubric" not in render(runs)
    runs[1].config["rubrics"]["tone"]["question"] = "Is it short?"
    assert "different rubrics for tone" in render(runs)
