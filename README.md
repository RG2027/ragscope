# ragscope

Open-source framework to evaluate, benchmark and trace RAG pipelines, so every prompt or retriever change is measured, not guessed.

ragscope asks your RAG pipeline a fixed set of questions, scores the answers with RAGAS, saves the reason for every score, and fails your CI when quality drops.

> **Status: early development (v0.1).** What works today: the four RAGAS metrics with reasons, your own LLM-as-judge rubrics, a diagnosis that says why a score is low and tests what to change, synthetic test sets, HTML and Markdown reports, the CI gate, benchmarks for chunking, embeddings, search and re-ranking, local traces, optional LangSmith tracing, a small HTTP service, and any OpenAI-compatible provider. Still missing: results from a real run.

## Quick start

You need Python 3.11 or newer. The first run uses fake models, so it needs no API key and costs nothing.

```bash
git clone https://github.com/RG2027/ragscope.git
cd ragscope
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
ragscope run examples/quickstart/config.yaml
```

This asks 12 questions about five sample documents and writes a folder in `examples/quickstart/runs/`:

| File | Content |
|---|---|
| `report.html`, `report.md` | Scores, and the reason for each one. `ragscope diagnose` adds the causes of low scores |
| `run.json` | Answers, contexts, scores and settings |
| `trace.json` | Latency, tokens and cost of every step |

Fake models only match words. Their scores show that the setup works, not how good a pipeline is.

## How it works

```mermaid
flowchart TD
    docs["Your documents"] -. "ragscope generate" .-> golden["Golden dataset<br>questions and references"]
    config["YAML config"] --> run
    golden --> run
    run["ragscope run, benchmark or serve"] -- "question" --> rag

    subgraph rag["RAG pipeline: one of the two"]
        own["Your own function"]
        built["Built-in, reads your documents:<br>chunker, retriever, re-ranker, LLM"]
    end

    rag -- "answer and contexts" --> scoring["Scoring by a judge model<br>RAGAS metrics and your rubrics"]
    scoring --> saved["Saved run<br>scores, reasons, latency, tokens, cost"]
    saved --> report["HTML and Markdown report<br>compares runs"]
    saved --> gate["ragscope gate<br>fails CI when quality drops"]
    saved --> diagnose["ragscope diagnose<br>says why a score is low,<br>--try tests what to change"]
    diagnose -- "adds a section" --> report
    saved -. "optional" .-> langsmith["LangSmith"]
```

Chunkers, retrievers, re-rankers and metrics are plugins: one file each. [docs/design.md](docs/design.md) describes every part and the reasons behind it.

## Use real models

1. Copy `.env.example` to `.env` and add your key. Git ignores `.env`.
2. Choose your models in [examples/quickstart/real.yaml](examples/quickstart/real.yaml). It is set up for OpenRouter; other OpenAI-compatible providers need a different `base_url` and model names.
3. Run it. One run makes about 12 answer calls and 132 judge calls, which your provider charges for.

```bash
ragscope run examples/quickstart/real.yaml
```

There are no benchmark results here yet. Numbers will be added only from a real run, together with the command that produced them.

## Evaluate your own pipeline

Write one function: question in, answer and retrieved contexts out.

```python
from ragscope import RAGResult


def answer(question: str) -> RAGResult:
    contexts = my_search(question)
    return RAGResult(answer=my_llm(question, contexts), contexts=contexts)
```

Point a config to it. Paths are relative to the config file.

```yaml
name: my-pipeline
dataset: golden.jsonl
pipeline:
  target: my_pipeline.py:answer
metrics: [faithfulness, answer_relevancy, context_precision, context_recall]
judge:
  llm: {provider: openai, model: your-judge-model}
  embedding: {provider: openai, model: your-embedding-model}
```

The dataset has one question per line. The first line is optional and holds the version.

```json
{"dataset": "my-questions", "version": "1.0.0"}
{"id": "q1", "question": "When is delivery free?", "reference": "For orders above 40 EUR."}
```

## Metrics

| Metric | Question it answers |
|---|---|
| `faithfulness` | Do the contexts support what the answer says? |
| `answer_relevancy` | Does the answer address the question? |
| `context_precision` | Do the useful contexts come first? |
| `context_recall` | Do the contexts contain everything the reference answer needs? |

All scores go from 0 to 1, and higher is better. ragscope turns off the usage reporting of RAGAS. Set `RAGAS_DO_NOT_TRACK=false` to turn it on.

## Add your own checks

Describe what you want to grade, and every level of it. The judge picks one level per answer and says why.

```yaml
rubrics:
  correctness:
    question: Does the answer say the same as the reference?
    levels:
      0: Wrong, or it misses the point.
      1: Partly right, or an important detail is missing.
      2: Everything important is right, and nothing contradicts the reference.
```

The lowest level counts as 0 and the highest as 1, so rubrics appear next to the metrics in reports, benchmarks and the gate. The judge sees the question, the answer and the reference. Change that with `inputs: [question, answer, contexts, reference]`.

## Find out why a score is low

```bash
ragscope diagnose runs/<run>
ragscope diagnose examples/faults/library/run   # an example with planted faults, needs no key
```

This reads a saved run and gives every weak question one main cause. It is free, because it follows the needed text through your documents, the chunks and the search results on your computer, and calls no paid model.

| Cause | What happened |
|---|---|
| Not in the documents | The needed fact is missing, so no setting can help |
| Bad chunking | The fact was split, or it is a small part of a chunk that is too big |
| Not found by the search | No search result contains the fact |
| Ranked too low | The right chunk is below `top_k`, or behind useless ones |
| Made up | The model had the right text, but the answer adds claims without support |
| Incomplete or off-topic | The model had the right text, but the answer misses a part or adds too much |
| Unclear | The saved data does not show it, and ragscope does not guess |

Every cause comes with its evidence: the needed text, its rank and the reasons of the low scores. Then you get up to three changes per cause with exact values, such as `top_k 3 -> 6`. If a change is about the search, ragscope repeats the search with it and says how many questions get their needed text. These are suggestions to test, not facts.

To test them, add `--try`:

```bash
ragscope diagnose runs/<run> --try --max-cost 2
```

This shows the number of calls and the expected cost, and asks before it starts. Then it runs up to five changes (`--max-variants`), each one as a benchmark variant, and says which questions got fixed, which got worse, and what it does to cost and latency. It warns when the difference is small enough to be luck. `--max-cost` is a limit in USD, checked before every run.

Everything is also in a new "Diagnosis" section of the `report.html` and `report.md` of the run.

**How often is it right?** On 25 faults planted by an AI agent that did not know the rules, the first run found the right cause for 20. It also explained a problem in 3 of 7 healthy questions. The answers in that test were written by hand, so a real run can behave differently. [examples/faults](examples/faults/README.md) has the data, the mistakes and the command to measure it again.

Two things make it more exact:

- **Name the evidence.** Add the exact sentence of your document to a question: `"evidence": "Delivery is free above 40 EUR."`
- **Use the built-in pipeline.** For your own function, ragscope sees only the answer and the contexts. It cannot know if a missing text was not found, cut apart or ranked too low, and says so.

## Write test questions from your documents

```yaml
generate:
  documents: docs
  questions: 20
  output: synthetic.jsonl
```

```bash
ragscope generate config.yaml
```

The model is asked at most once per piece of text (2,000 characters by default), and the command prints the number of calls before it starts. Every question comes with a quote from your document. Questions whose quote is not really there are left out.

A quote does not prove that a question is useful, so **read every question before you rely on it**. The file has the version `draft` until you change it.

## Fail CI when quality drops

Add limits to your config:

```yaml
gate:
  thresholds:
    faithfulness: 0.8      # never below this
  baseline: baseline.json  # and never much below the saved scores
  max_drop: 0.05
```

```bash
ragscope run config.yaml
ragscope baseline config.yaml   # save the scores once, then commit baseline.json
ragscope gate config.yaml       # exit code 0: passed, 1: failed, 2: could not be checked
```

The gate also fails when questions were not answered or not scored, or when the questions, the judge or a rubric changed since the baseline. For GitHub Actions, copy [examples/github-actions/rag-gate.yml](examples/github-actions/rag-gate.yml).

## Benchmark chunking, search and re-ranking

List the variants in one config. Each variant replaces only the settings it names:

```yaml
benchmark:
  variants:
    small-chunks:
      pipeline: {chunker: {name: recursive, chunk_size: 150, chunk_overlap: 20}}
    hybrid:
      pipeline: {retriever: {name: hybrid}}
    other-embeddings:
      embedding: {provider: openai, model: your-other-embedding-model}
```

```bash
ragscope benchmark examples/quickstart/benchmark.yaml   # works offline, with fake models
```

This runs the config without changes (`base`) and then every variant, and writes one `comparison.html` with all scores, latency, tokens and cost side by side. All variants are scored by the same judge. With real models, a benchmark costs about as much as one `ragscope run` per variant, plus one for `base`.

| Part | Built in |
|---|---|
| `chunker` | `recursive`, `markdown` (one chunk per section), `fixed` |
| `retriever` | `vector`, `bm25`, `hybrid` (both, merged by rank) |
| `reranker` | `cross_encoder` (a local model), `embedding` |
| `embedding` | any OpenAI-compatible model, or `provider: local` |

`cross_encoder` and local embeddings run on your machine without an API. They need `pip install -e ".[local]"` and download a model on first use.

## Compare runs

```bash
ragscope report runs/<first run> runs/<second run> --output comparison
```

## Trace latency, tokens and cost

Every run writes a `trace.json` with the latency, tokens and cost of each step. It needs no account.

To see your runs in [LangSmith](https://docs.langchain.com/langsmith/home) as well, set these in `.env`:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-key
LANGSMITH_PROJECT=ragscope
```

Each question becomes one trace, with its scores and their reasons as feedback. This uploads your questions, answers and contexts. To send only the numbers, add `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`; the reasons of the scores are still sent and can quote an answer.

Results are saved on your computer first, so a failed upload never loses a run.

To add your own steps to the traces, use `span` in your pipeline:

```python
from ragscope import span

with span("search", kind="retriever"):
    contexts = my_search(question)
```

## Start runs over HTTP

```bash
pip install -e ".[api]"
ragscope serve examples/quickstart
```

Open http://127.0.0.1:8000/docs to try it in the browser.

| Request | Result |
|---|---|
| `GET /configs` | The configs in the folder |
| `POST /runs` with `{"config": "config.yaml"}` | Starts a run and returns a job |
| `GET /jobs/{id}` | `queued`, `running`, `done` or `failed`, and the run id |
| `GET /runs`, `GET /runs/{id}` | Saved runs, also those from the command line |
| `GET /runs/{id}/report` | The report as HTML, or `?format=md` |
| `GET /compare?run={id}&run={id}` | One report that compares runs |

**There is no login.** The service listens only on your own computer, runs one job at a time and starts only the configs in the folder you gave it. Do not open it to a network you do not trust, because every run can cost money. The list of jobs is lost when the service stops; finished runs are not.

## Contributing

Contributions are welcome, and you need no API key for them. [CONTRIBUTING.md](CONTRIBUTING.md) explains the setup and [how to add a metric](CONTRIBUTING.md#how-to-add-a-metric). For a small start, see the [good first issues](docs/good-first-issues.md). Everyone follows the [code of conduct](CODE_OF_CONDUCT.md).

## License

[Apache License 2.0](LICENSE)
