# ragscope

Open-source framework to evaluate, benchmark and trace RAG pipelines, so every prompt or retriever change is measured, not guessed.

ragscope asks your RAG pipeline a fixed set of questions, scores the answers with RAGAS, saves the reason for every score, and fails your CI when quality drops.

![Video: "ragscope run" answers and scores 12 questions, then the HTML report shows why one answer got a low score](docs/media/quickstart.gif)

| I want to | Go to |
|---|---|
| Try it now, without an API key | [Quick start](#quick-start) |
| Understand how a score is made | [How it works](#how-it-works) |
| Test my own RAG | [Evaluate your own pipeline](#evaluate-your-own-pipeline) |
| Know why an answer is bad, and what to change | [Find out why a score is low](#find-out-why-a-score-is-low) |
| Compare chunk sizes, search methods or models | [Benchmark](#benchmark-chunking-search-and-re-ranking) |
| Stop bad changes in a pull request | [Fail CI](#fail-ci-when-quality-drops) |

> **Status: early development (v0.1).** What works today: the four RAGAS metrics with reasons, your own LLM-as-judge rubrics, a diagnosis that says why a score is low and tests what to change, synthetic test sets, HTML and Markdown reports, the CI gate, benchmarks for chunking, embeddings, search and re-ranking, local traces, optional LangSmith tracing, a small HTTP service, and any OpenAI-compatible provider. Still missing: published results from real models.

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

This asks 12 questions about five sample documents, scores every answer and prints:

```text
Run                20261225-193333-quickstart
Dataset            larkspur-coffee 1.0.0
Questions          12 ok, 0 failed
Latency            p50 0.6 ms, p95 1.3 ms
Tokens             4,472 in, 163 out
Cost               $0.0000
Judge cost         $0.0000
faithfulness       1.000  (12 scored, 0 failed)
answer_relevancy   0.427  (12 scored, 0 failed)
context_precision  0.944  (12 scored, 0 failed)
context_recall     0.875  (12 scored, 0 failed)
correctness        0.542  (12 scored, 0 failed)
```

**Fake models only match words. Their scores show that the setup works, not how good a pipeline is.** This is true for every video and every output on this page.

The last lines name a new folder in `examples/quickstart/runs/`. Open its `report.html` in your browser:

| File | Content |
|---|---|
| `report.html`, `report.md` | Scores, and the reason for each one. `ragscope diagnose` adds the causes of low scores |
| `run.json` | Answers, contexts, scores and settings |
| `trace.json` | Latency, tokens and cost of every step |

> Install ragscope from this repository, as shown above. The package with the name `ragscope` on PyPI is a different project.

## How it works

Here is one question of the quick start on its way through ragscope.

**1. You write a question and the right answer.** This is one line in [golden.jsonl](examples/quickstart/golden.jsonl):

```json
{"id": "brew-storage", "question": "Should I store coffee beans in the fridge?", "reference": "No. Keep beans in their original closed bag in a dark and dry place, not in the fridge.", "sources": ["brewing.md"]}
```

**2. ragscope asks your RAG pipeline.** It gets back the answer and the contexts, which are the pieces of text that the search found:

```text
answer    Leave it in the fridge for 16 hours, then filter it.
contexts  4 pieces. The first one is about cold brew and about storing beans.
```

**3. A judge model checks the answer and says why.** The checks become scores from 0 to 1, saved in `run.json`:

```text
faithfulness    1.00  1 of 1 statements in the answer are supported by the contexts.
context_recall  0.50  1 of 2 statements in the reference are covered by the contexts.
correctness     0.00  Level 0: Wrong, or it misses the point.
```

**4. You see what is wrong.** The sentence is really in the documents, so `faithfulness` is perfect. But it is about cold brew, not about beans, so `correctness` is 0. One score alone would have missed this.

**5. You change something and run it again.** Then you compare both runs and know if the change helped.

The whole picture:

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

Your RAG can use any framework. ragscope needs one function: question in, answer and contexts out. Try it with this small example, which runs as it is. It needs no key.

![Video: run your own pipeline, save a baseline, change one line, and the gate fails because context_recall dropped](docs/media/own-pipeline.gif)

**1. Put these three files into an empty folder.** Keep using the terminal from the quick start, so your computer finds the `ragscope` command.

`my_pipeline.py` is your RAG. Later, replace the inside of `answer` with a call to your own search and model:

```python
from ragscope import RAGResult

NOTES = [
    "Standard delivery costs 4.50 EUR and takes 3 to 5 working days.",
    "Standard delivery is free for orders above 40 EUR.",
    "You can return a machine within 14 days.",
    "A returned machine must be clean and in its box.",
]
TOP_K = 2


def search(question: str) -> list[str]:
    words = set(question.lower().strip("?").split())
    return sorted(NOTES, key=lambda note: -len(words & set(note.lower().split())))[:TOP_K]


def answer(question: str) -> RAGResult:
    contexts = search(question)
    return RAGResult(answer=" ".join(contexts), contexts=contexts)
```

`golden.jsonl` has your questions and the right answers, one per line:

```json
{"id": "q1", "question": "What does standard delivery cost?", "reference": "Standard delivery costs 4.50 EUR. It is free for orders above 40 EUR."}
{"id": "q2", "question": "How can I return a machine?", "reference": "You can return a machine within 14 days. It must be clean and in its box."}
```

`config.yaml` connects them. Paths are relative to this file:

```yaml
name: my-rag
dataset: golden.jsonl
pipeline:
  target: my_pipeline.py:answer
metrics: [faithfulness, context_recall]
judge:
  llm: {provider: fake}
  embedding: {provider: fake}
gate:
  baseline: baseline.json
  max_drop: 0.05
```

**2. Run it and save the scores** as the baseline for later runs:

```bash
ragscope run config.yaml
ragscope baseline config.yaml
```

**3. Change something.** Set `TOP_K = 1` in `my_pipeline.py`, so the model gets less text. Then run it again and ask the gate:

```bash
ragscope run config.yaml
ragscope gate config.yaml
```

```text
PASS  faithfulness 1.000, baseline 1.000 (+0.000, allowed drop 0.050)
FAIL  context_recall 0.500, baseline 1.000 (-0.500, allowed drop 0.050)
Note: this run used fake models, so the result says nothing about quality.
Gate failed, problems: 1
```

With only one piece of text, half of the needed facts are missing. ragscope noticed it before your users did.

**4. Use a real judge** when you test your real pipeline. Your provider charges for its calls. Write your key into a file named `.env`, as `OPENAI_API_KEY=your-key`, and change the `judge` section:

```yaml
judge:
  llm: {provider: openai, base_url: https://openrouter.ai/api/v1, model: anthropic/claude-sonnet-5.6}
  embedding: {provider: openai, base_url: https://openrouter.ai/api/v1, model: openai/text-embedding-3-small}
```

To give your questions a name and a version, add this as the first line of `golden.jsonl`: `{"dataset": "my-questions", "version": "1.0.0"}`

## Metrics

| Metric | Question it answers | A low score often means |
|---|---|---|
| `faithfulness` | Do the contexts support what the answer says? | The model makes things up |
| `answer_relevancy` | Does the answer address the question? | The answer is off-topic or evasive |
| `context_precision` | Do the useful contexts come first? | The search ranks useless text too high |
| `context_recall` | Do the contexts contain everything the reference answer needs? | The search misses needed text |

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

![Video: "ragscope diagnose" names the cause of every weak question, then lists changes to try, then the report shows the same](docs/media/diagnose.gif)

```bash
ragscope diagnose examples/faults/library/run   # an example with planted faults, needs no key
ragscope diagnose runs/<run>                    # your own run
```

For every weak question you see the cause and the proof. This is one of the 24 in the example:

```text
q09  Is there a place in the library where I can work with my laptop when it has to be really quiet?
  Cause  Ranked too low (sure)
  Why    The right chunk is at rank 7, but the model gets only the first 3.
```

Then you see what to try:

```text
Ranked too low (q07, q08, q09, q10)
  1. top_k 3 -> 9
     Why    The right chunk is at rank 9 or better. More text for the model also costs more.
     Check  The search gets better for 2 of 4 (q07, q09) and worse for none. The needed text reaches the model in 19 of 26 questions instead of 14.
```

The command reads a saved run and gives every weak question one main cause. It is free, because it follows the needed text through your documents, the chunks and the search results on your computer, and calls no paid model.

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

![Video: "ragscope benchmark" runs six variants, then the comparison report shows all scores side by side](docs/media/benchmark.gif)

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
