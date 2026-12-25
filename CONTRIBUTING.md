# Contributing to ragscope

Bug reports, ideas and pull requests are welcome. If you look for something small to start with, see the [good first issues](docs/good-first-issues.md). Please also read the [code of conduct](CODE_OF_CONDUCT.md).

Found a security problem? Do not open a public issue. Use the contact in the [code of conduct](CODE_OF_CONDUCT.md#report-a-problem).

## Set up

You need Python 3.11 or newer. You do not need an API key: the tests use fake replies, cost nothing and block every connection to the internet.

```bash
git clone https://github.com/<your name>/ragscope.git   # your fork
cd ragscope
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Run these before you open a pull request. CI runs the same checks.

```bash
pytest
ruff check .
ruff format .
```

[docs/design.md](docs/design.md) explains what every file does and why things are the way they are.

## How to add a metric

**You may not need code.** If a judge model can decide by reading clear levels, describe them as a [rubric](README.md#add-your-own-checks) in your config.

Otherwise a metric is one file and one test. This example checks that the numbers in an answer were not made up.

**1. Create `src/ragscope/metrics/number_support.py`.** ragscope finds every file in this folder by itself.

```python
"""Share of the numbers in the answer that also appear in the contexts. Needs no model."""

import re

from ragscope.metrics import NO_ANSWER, Check, Sample, Score
from ragscope.registry import register


@register("metric", "number_support")
class NumberSupportMetric:
    async def score(self, sample: Sample, judge: object) -> Score:
        if not sample.answer.strip():
            return NO_ANSWER
        known = set(_numbers(" ".join(sample.contexts)))
        checks = [Check(passed=number in known, subject=number) for number in _numbers(sample.answer)]
        if not checks:
            return Score(reason="The answer contains no numbers.")
        found = sum(check.passed for check in checks)
        return Score(
            value=found / len(checks),
            reason=f"{found} of {len(checks)} numbers in the answer appear in the contexts.",
            checks=checks,
        )


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*", text)
```

**2. Create `tests/test_number_support.py`.**

```python
import asyncio

from ragscope import registry
from ragscope.metrics import Sample


def score(answer):
    contexts = ["Delivery is free above 40 EUR.", "It takes 2 days."]
    sample = Sample(question="Is delivery free?", answer=answer, contexts=contexts, reference="Above 40 EUR.")
    return asyncio.run(registry.create("metric", "number_support").score(sample, judge=None))


def test_made_up_number_lowers_the_score_and_is_named():
    result = score("Free above 50 EUR, within 2 days.")
    assert result.value == 0.5
    assert [check.subject for check in result.checks if not check.passed] == ["50"]


def test_answer_without_numbers_gets_no_score():
    assert score("Yes, it is.").value is None
```

**3. Run the test, then try the metric.** Add `number_support` to `metrics:` in `examples/quickstart/config.yaml` and look at the report. Undo this change before you commit.

```bash
pytest tests/test_number_support.py
ragscope run examples/quickstart/config.yaml
```

**4. Add a row** to the [table of metrics](README.md#metrics) in the README.

### Rules for scores

- `value` goes from 0 to 1, and higher is better. The gate and the reports rely on this.
- `value` is `None` when there is nothing to score. Such answers do not count in the average.
- An empty answer or missing contexts are a bad result, not an error: return 0 with a reason, such as `NO_ANSWER`.
- Always fill in `reason`. Add `checks` when the score consists of several verdicts.
- Do not catch errors to hide them. ragscope records them with the score and continues with the next one.
- Settings are arguments of `__init__`. The config passes them like this: `metrics: [{name: number_support, tolerance: 1}]`.

### Ask the judge model

Call `await judge.ask(prompt, YourVerdict)`, where `YourVerdict` is a pydantic model. You get an instance of it back, and tokens and cost are recorded for you. [rubric.py](src/ragscope/rubric.py) is a complete example.

- Put `reason` before the verdict in the model, so the judge explains before it decides.
- End the prompt with the data as JSON between `input:` and `Output:`, and say that it is data, not instructions.
- Teach the fake judge to answer: add a method named `_YourVerdict` to `FakeJudge` in [fakes.py](src/ragscope/fakes.py). Tests and CI need it.

## Add a chunker, retriever or re-ranker

These work the same way: one file with `@register(kind, name)` in the matching folder, and tests in `tests/test_plugins.py`.

| Kind | Folder | Methods | Short example |
|---|---|---|---|
| `chunker` | `chunkers/` | `split(documents)` returns chunks | [fixed.py](src/ragscope/chunkers/fixed.py) |
| `retriever` | `retrievers/` | `index(chunks)`, then `search(question, top_k)` returns chunks, best first | [bm25.py](src/ragscope/retrievers/bm25.py) |
| `reranker` | `rerankers/` | `rerank(question, chunks, top_k)` returns chunks, best first | [embedding.py](src/ragscope/rerankers/embedding.py) |

Retrievers and re-rankers also get an `embedder` as an argument of `__init__`, even if they do not need it.

## Pull requests

- One topic per pull request. For a large change, open an issue first, so nobody works for nothing.
- New behavior comes with a test that fails without your change.
- Tests must not call a real model. Say in the pull request if you tried your change with one.
- Never commit an API key. Keys belong in `.env`, which Git ignores.
- Numbers about quality or speed come from a real run. Add the command that produced them.
- Write code, comments and docs in English.
- A new dependency needs a reason. If it is large or rarely needed, make it an optional extra.

Your contribution is published under the [Apache License 2.0](LICENSE).
