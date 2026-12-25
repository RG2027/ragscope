"""Example of your own pipeline: question in, RAGResult out.

Run it with: ragscope run examples/quickstart/custom_pipeline.yaml
It uses plain word matching and no model, to keep the example short.
"""

import re
from pathlib import Path

from ragscope import RAGResult, span

PARAGRAPHS = [
    paragraph.strip()
    for path in sorted((Path(__file__).parent / "docs").glob("*.md"))
    for paragraph in path.read_text(encoding="utf-8").split("\n\n")
    if not paragraph.startswith("#")
]


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def answer(question: str) -> RAGResult:
    # `span` is optional. It shows this step in trace.json.
    with span("word match", kind="retriever"):
        ranked = sorted(PARAGRAPHS, key=lambda p: len(words(p) & words(question)), reverse=True)
    return RAGResult(answer=ranked[0], contexts=ranked[:2])
