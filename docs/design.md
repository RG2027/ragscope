# ragscope design

Status: approved on 2026-12-25. Phases 1 to 7 are built, except for the README results. One run with real models was
made on 2026-12-25. `ragscope diagnose --try` has only been tested with fake models, and no upload to the real
LangSmith has been made yet.

## Goal

Evaluate, benchmark and trace RAG pipelines, so every prompt or retriever change is measured, not guessed.

## Not in the first version

No dashboard frontend, no auth, no database server.

## The one interface users implement

```python
from ragscope import RAGResult


def answer(question: str) -> RAGResult:
    return RAGResult(answer="...", contexts=["...", "..."])
```

A config points to it with `pipeline.target: my_pipeline.py:answer`. Without a target, ragscope runs its built-in
pipeline: chunker, retriever, optional re-ranker, LLM.

## Flow of one run

1. Load `config.yaml` and the golden dataset (JSONL). Paths are relative to the config file.
2. Build the pipeline. Work done here, such as embedding the documents, goes into a `setup` trace.
3. Ask every question. A failed question is recorded and the run continues.
4. Score the answers with the judge, several at a time.
5. Write `runs/<run id>/`: `run.json` (answers, contexts, scores, reasons, totals, config), `trace.json` (latency,
   tokens, cost), `report.md` and `report.html`.
6. If LangSmith is turned on, copy the traces and scores there.
7. `ragscope gate` compares the newest run with the thresholds and the saved baseline.

`ragscope benchmark` does steps 1 to 6 for the config and for each of its variants, then writes one comparison.

## Flow of a diagnosis

`ragscope diagnose <run folder>` works on a saved run:

1. **Diagnose.** Split the documents again with the same chunker. For every weak question, follow the needed text: is it
   in the documents, in one chunk, in the search results, among the first `top_k`, in the contexts? The first step that
   loses it is the cause. If nothing was lost, the answer is to blame, and the saved verdicts of the judge say how.
2. **Suggest.** Group the causes and list changes that fit. Repeat the search with every change that is free to check, and
   leave out the changes that help nobody.
3. **Prove**, only with `--try`: show calls and cost, ask, run the changes with the benchmark code and compare every
   question with the base run.
4. **Report.** Write `diagnosis.json` and `suggestions.yaml` next to the run, and write its reports again with a
   "Diagnosis" section.

## Modules

| File | Job |
|---|---|
| `types.py` | `RAGResult`, `Document`, `Chunk`, `RagscopeError` |
| `config.py` | Validate the YAML config |
| `dataset.py` | Load golden JSONL, with version and content hash |
| `registry.py` | Register and create plugins |
| `llm.py`, `fakes.py` | OpenAI-compatible clients, and fakes that need no key |
| `pipeline.py` | Built-in pipeline, and loading of the user's own |
| `tracing.py` | Spans with latency, tokens and cost |
| `langsmith.py` | Copy finished runs to LangSmith |
| `judge.py` | Ask the judge model for structured verdicts |
| `rubric.py` | Grade answers with the user's own levels |
| `generate.py` | Write test questions from documents |
| `scoring.py` | Score all answers in parallel |
| `runner.py` | Run a config, save the result, load saved runs |
| `benchmark.py` | Run a config in several variants, within a budget |
| `evidence.py` | Find a quote or a statement in the documents |
| `diagnose.py` | Name the cause of every weak question, with its evidence |
| `suggest.py` | List changes for each cause, and check them with a repeated search |
| `prove.py` | Plan, run and compare the suggested changes |
| `report.py`, `templates/` | Compare runs in HTML and Markdown |
| `gate.py` | Thresholds and baseline |
| `cli.py` | `ragscope` command |
| `api.py` | HTTP service, `ragscope serve` |
| `chunkers/`, `retrievers/`, `rerankers/`, `metrics/` | One plugin per file, found automatically |

## Decisions

- **Plugins are classes with a decorator.** `@register("chunker", "recursive")` in a new file is enough. Files in the
  plugin folders are imported automatically.
- **Qdrant runs in-process through `qdrant-client`.** `langchain-qdrant` 1.2.0 requires `qdrant-client<1.16`, so it is
  not used.
- **Keys never go in the config.** The config holds the name of an environment variable. Unknown fields are rejected,
  and error messages do not print the rejected value.
- **Unknown cost is `null`, not 0.** Cost comes from prices in the config, or from the provider's own response.
- **Fake providers are deterministic.** They prove the code works. They say nothing about answer quality, and every
  fake run is marked as such.
- **RAGAS usage reporting is off** unless the user sets `RAGAS_DO_NOT_TRACK=false`.
- **Reasons are recorded between RAGAS and the judge.** RAGAS returns only a number, but its judge explains every
  verdict. ragscope keeps those verdicts with the score.
- **The gate fails when it cannot be sure.** Failed questions, failed scores, changed questions, a different judge or a
  missing baseline never count as a pass.
- **Rubrics are part of the config, not plugins**, because they are text, not code. The judge writes the reason before it
  picks a level, and a level that is not in the rubric counts as a broken reply and is asked again.
- **The baseline contains the rubrics.** A changed rubric measures something else, so the gate asks for a new baseline.
- **Test questions are not generated with RAGAS.** Its generator first builds a knowledge graph with several kinds of
  model calls, so the cost is hard to know in advance. ragscope makes one call per piece of text and checks that the
  quote behind every answer is really in the document. The price: it does not write questions that need several
  documents.
- **Generated questions are a draft.** They are marked as such, keep their quote as `evidence`, and an existing file is
  never replaced without `--force`.
- **Judge cost is separate from pipeline cost**, because only the second one is a property of the pipeline.
- **All benchmark variants share one judge.** A variant can change `llm`, `embedding` and `pipeline`, but not the
  questions, the metrics or the judge. Otherwise the scores would not be comparable.
- **A benchmark checks every variant before the first model call**, so a typo in the last one costs nothing. A variant
  that fails later does not lose the results of the others.
- **Benchmark runs do not count for the gate.** It looks only at runs made with `ragscope run`.
- **A diagnosis calls no model that costs money.** It uses the saved run, the documents and the local search. The price:
  meaning is compared by words, so a fact that is written very differently ends as "unclear". An `evidence` quote in the
  golden dataset solves that.
- **"Unclear" is a cause.** A wrong cause sends the user in the wrong direction, so weak evidence is never sold as a
  finding, and every other cause is marked as `sure` or `likely`.
- **The run saves the first 20 search results**, not only `top_k`. Without them, "not found" and "ranked too low" look the
  same.
- **For the user's own pipeline, only the answer and the contexts are known.** Everything before that stays "unclear".
- **`--try` tests one change at a time.** A mix of changes could win without showing which one helped.
- **`--try` uses the saved run as the base**, so nobody pays for it twice. It runs again only if the judge or the documents
  are not the same any more.
- **The cost limit is checked before every run, with the expected cost.** If the finished runs were more expensive than
  expected, the next one is expected to be, too. A run that has started is not stopped, so the last one can go over
  the limit.
- **A result can be luck.** The warning about small differences comes from a sign test on the fixed and the worse
  questions, corrected for the number of changes that were tried.
- **The accuracy was measured on planted faults**, half of them written by an agent that did not know the rules. The mistakes
  are listed in [examples/faults](../examples/faults/README.md).
- **BM25 is written out here.** The formula is short, and in `rank-bm25` a word that appears in exactly half of the
  chunks gets weight 0, so those chunks look like no match. That happens easily with small document sets.
- **Hybrid search merges ranks, not scores** (Reciprocal Rank Fusion), because the two scores have different scales.
- **Local models are an optional extra** (`ragscope[local]`), because most users will not need them.
- **LangSmith gets a copy, after the run.** The local files are written first and stay the original. An upload problem
  is shown and saved with the run, but it is not an error. The upload stops waiting after 60 seconds, because the
  client can otherwise wait forever.
- **LangChain's own tracing is off for ragscope's calls.** It would send every chat call to LangSmith a second time.
  Calls that the user's pipeline makes through LangChain are still traced by LangChain, as separate traces.
- **The HTTP service has no login**, so it listens on this computer only, refuses other host names, starts only configs
  from one folder and runs one job at a time. Run ids are looked up in the list of saved runs, never used as a path.
- **Jobs live in memory, results on disk.** That needs no database, and runs from the command line appear as well.
- **Temperature is sent only when configured.** RAGAS always sends its own value, which many current models refuse.
- **The sample documents describe an invented company**, so a model cannot answer from memory.

## Versions checked together

Resolved for Windows (Python 3.12) and Linux (Python 3.11 and 3.13) on 2026-12-25.

ragas 0.4.4, langchain 1.7.1, langchain-core 1.9.6, langchain-openai 1.8.11, langchain-text-splitters 1.2.0,
langsmith 0.18.3, qdrant-client 1.21.0, fastapi 0.168.4, uvicorn 0.58.0, typer 0.29.5,
fastembed 0.10.0.

## Phases

1. **Core:** config, dataset, plugins, built-in pipeline, fake and OpenAI-compatible providers, local trace, `ragscope run`.
2. **Scores and gate (v0.1):** four RAGAS metrics with saved reasons, report, `ragscope gate`, GitHub Actions, short README.
3. **Benchmarks:** chunking, embeddings, BM25 / vector / hybrid search and re-ranking from one YAML file.
4. **Judge and synthetic data:** rubric checks with reasons, test sets from the user's own documents.
5. **LangSmith and API:** LangSmith tracing, FastAPI service.
6. **Open source:** full docs, templates, code of conduct, good first issues, README results from a real run.
7. **Diagnose:** cause of every weak question, suggested changes, `--try`, and a section in the reports.
