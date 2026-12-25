"""The guides are part of the product: their example must run and their links must work."""

import re
import sys
from pathlib import Path

import pytest
import yaml

from ragscope import metrics, registry

ROOT = Path(__file__).parent.parent
FORMS = sorted((ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
PAGES = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(ROOT / ".github").glob("*.md")]


def test_metric_from_the_contributing_guide_works(tmp_path, monkeypatch):
    """Do what the guide says: put the first code block in the plugin folder, then run the second one."""
    guide = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    section = guide.partition("## How to add a metric")[2].partition("\n## ")[0]
    plugin, tests = re.findall(r"```python\n(.*?)```", section, re.DOTALL)[:2]
    [name] = re.findall(r"src/ragscope/metrics/(\w+)\.py", section)[:1]

    registry.available("metric")
    copy = {kind: dict(names) for kind, names in registry._plugins.items()}
    monkeypatch.setattr(registry, "_plugins", copy)
    monkeypatch.setattr(metrics, "__path__", [*metrics.__path__, str(tmp_path)])
    (tmp_path / f"{name}.py").write_text(plugin, encoding="utf-8")
    try:
        assert name in registry.available("metric")
        code = {}
        exec(tests, code)
        examples = [value for key, value in code.items() if key.startswith("test_")]
        assert len(examples) >= 2
        for example in examples:
            example()
    finally:
        sys.modules.pop(f"ragscope.metrics.{name}", None)


@pytest.mark.parametrize("form", FORMS, ids=lambda form: form.name)
def test_issue_forms_are_valid(form):
    """GitHub shows an error instead of a broken form, and only after a push."""
    content = yaml.safe_load(form.read_text(encoding="utf-8"))
    assert content["name"] and content["description"]
    fields = [field for field in content["body"] if field["type"] != "markdown"]
    for names in ([f["id"] for f in fields], [f["attributes"]["label"] for f in fields]):
        assert len(names) == len(set(names)) > 0


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_links_to_files_and_headings_exist(page):
    for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://")):
            continue
        path, _, anchor = target.partition("#")
        file = page.parent / path if path else page
        assert file.exists(), f"{page.name} links to {target}"
        if anchor:
            assert anchor in _anchors(file), f"{page.name} links to {target}"


def _anchors(page):
    """The ids GitHub gives to headings: lower case, no punctuation, hyphens for spaces."""
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL)
    headings = re.findall(r"^#+ (.+)$", text, re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
