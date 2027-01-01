# Digikala LLM Shopping Assistant

![CI](https://github.com/mbsoroush/Digikala-LLM-Shopping-Assistant/actions/workflows/ci.yml/badge.svg)

A Persian-language shopping assistant built on public Digikala product and review data. It answers questions from customer reviews with citations, compares two products on a named aspect, searches products from a free-text request, and reports category statistics for managers. It runs on local open models through Ollama.

> Unofficial project. Not affiliated with or endorsed by Digikala.

**Status:** the assistant, the demo, and the evaluation gate are built. The frozen test splits were run once under the [evaluation protocol](#evaluation-protocol); see [test results](#test-results).

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Run it](#run-it)
- [Data](#data)
- [Evaluation method](#evaluation-method)
- [Development results](#development-results)
- [Evaluation protocol](#evaluation-protocol)
- [Limitations](#limitations)
- [Decision records](#decision-records)
- [Repository layout](#repository-layout)
- [Future work](#future-work)

## What it does

| Intent | What happens | Needs |
|---|---|---|
| Review QA | Retrieves reviews of one product and answers with cited claims, or abstains | one selected product |
| Comparison | Rewrites "which is better?" into a question on the named aspect, asks each product's reviews, shows both answers without a verdict | two selected products |
| Search | Extracts category, price and satisfaction constraints, filters products, ranks with BM25 | a request |
| Analytics | Top brands, products with low recommend rates, share of not-recommended reviews | a category |
| Unsupported | Says that the request is out of scope | |

Numbers in analytics replies come from tools that share code with the golden answers. The model never writes a figure, and statistics the tools cannot compute are refused.

## Architecture

```mermaid
flowchart TD
    Q[Question and selected products] --> R[LLM intent router]
    R -->|review QA| H[Hybrid retrieval: BM25 + BGE-M3]
    H --> G[Grounded generation]
    G --> C[Citation check]
    R -->|compare| A[Aspect rewrite]
    A --> H
    R -->|search| E[Constraint extraction]
    E --> F[Filter, relax if empty, BM25 rank]
    R -->|analytics| T[Category and statistic extraction]
    T --> S[Deterministic tools and Persian templates]
    R -->|unsupported| U[Refusal]
```

- **Orchestration:** a LangGraph graph. It checks the product selection and asks for it when it is missing. A failed or unknown route falls back to `unsupported`.
- **Grounding:** JSON-schema constrained output. Every claim cites numbered reviews, and citation numbers are verified in code.
- **LLM layer:** the model is configuration. Ollama is the default. A Gemini client with an on-disk response cache, pacing and quota handling is used for hosted comparison runs. Calls are recorded in a ledger with tokens and latency.

## Run it

Requirements: [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). `gemma4:12b` was developed on a 16 GB Apple Silicon Mac; close memory-heavy applications.

Build the data:

```bash
uv sync
uv run python -m digikala_assistant.data.download
uv run python -m digikala_assistant.data.to_parquet
uv run python -m digikala_assistant.data.clean
uv run python -m digikala_assistant.data.reviews
uv run python -m digikala_assistant.data.sampling
```

Start Ollama in a separate terminal and pull the model:

```bash
ollama serve
ollama pull gemma4:12b
```

Then run the demo or the command-line chat:

```bash
uv run streamlit run app/demo.py
uv run python -m digikala_assistant.cli
```

### Docker

The container runs the demo and reaches Ollama on the host, so build the data and start Ollama first. It was tested with 6 GB of Docker memory; 4 GB was not enough.

```bash
docker compose up
```

Open `http://localhost:8501`. To use a smaller model:

```bash
ASSISTANT_MODEL=gemma3:4b docker compose up
```

### Tests

```bash
uv run pytest
```

CI checks formatting and linting, runs the tests, and runs an evaluation gate that needs no model downloads. The gate fails if a golden set or test split changes, if a prompt, few-shot example, schema or evaluation setting changes, or if BM25 nDCG@5 on a small fixture drops below its recorded floor.

## Data

Source: the public dataset `RadeAI/Digikala_comments_products`, pinned to revision `89c3133b169c8d3793db8834f56f32fee33d9db0`. Its dataset card declares an MIT license; this is the uploader's declaration and the underlying rights are unverified. The data is not stored in this repository.

| Stage | Products | Reviews |
|---|---|---|
| Raw | 1,283,496 rows | 6,156,289 rows |
| After cleaning | 948,352 products (960,367 offers) | 6,153,060 reviews |
| Classifier training rows (kept) | | 3,284,138 |
| Classifier validation / test rows | | 530,152 / 530,905 |
| Retrieval index sample | 16,644 products | 276,983 reviews |

Every cleaning rule comes from an audit finding and reports its effect size. See [`docs/data-audit.md`](docs/data-audit.md).

## Evaluation method

- **Splits.** Each golden set has a development half and a frozen test half. CI checks the test ids by hash.
- **Exact gold where possible.** Search and analytics answers are computed from the cleaned tables by explicit rules.
- **Blind annotation where judgment is needed.** Two independent LLM annotators label without seeing system output, using a written definition. The lower grade wins. Strong disagreements are adjudicated and recorded as not blind. See [`docs/annotation-protocol.md`](docs/annotation-protocol.md).
- **Honest uncertainty.** Sample sizes are small, so intervals are reported, and choices made after reading development errors are marked.

| Set | Total | Development | Test |
|---|---|---|---|
| Review QA | 36 | 18 | 18 |
| Product search | 72 | 41 | 31 |
| Analytics | 34 | 17 | 17 |
| Hard filter extraction | 43 | 24 | 19 |
| Intent routing | 222 | 112 | 110 |

## Development results

These are development numbers. Raw outputs are in [`evals/results/`](evals/results/). Brackets are 95% intervals.

### Review retrieval (12 answerable questions)

| Retriever | nDCG@5 | Recall@10 |
|---|---|---|
| BM25 | 0.633 [0.475, 0.791] | 0.575 |
| BGE-M3 | 0.771 [0.639, 0.885] | 0.651 |
| Hybrid BM25 + BGE-M3 | 0.774 [0.654, 0.880] | 0.650 |

The hybrid gains 0.141 [0.066, 0.220] in nDCG@5 over BM25 and is level with BGE-M3 alone.

### Grounded review QA (12 answerable, 6 unanswerable, prompt v1)

| Model | Answered | Abstained when unanswerable | Citations (relevant, direct) | Latency p50 / p95 |
|---|---|---|---|---|
| gemma4:12b | 12/12 | 6/6 | 46 (44, 37) | 5.1 s / 25.0 s |
| gemma3:4b | 10/12 | 6/6 | 29 (28, 24) | 2.1 s / 3.8 s |

As a control, gemma3:4b was given random reviews of the same product: it answered 4 of 12 answerable questions, with 7 of 8 citations marked relevant. A valid citation alone does not show that retrieval worked.

### Claim faithfulness (two LLM judges, kappa 0.92, lower grade)

| Model | Claims supported by their cited reviews |
|---|---|
| gemma4:12b | 41/42 [0.877, 0.996] |
| gemma3:4b | 27/29 [0.780, 0.981] |

### Hard filter extraction (24 requests, all fields correct)

| Extractor | All correct |
|---|---|
| Keyword rule | 0.38 |
| gemma3:4b alone | 0.54 |
| gemma4:12b alone | 0.12 |
| gemma3:4b for category and price, rule for satisfaction | 0.83 |
| gemma4:12b for category and price, rule for satisfaction | 0.88 |

"Alone" means the model picks the category from BM25 candidates and fills every field. gemma4:12b answered "high" satisfaction for every item. The hybrid with the rule was chosen after seeing that, so its scores are optimistic.

### Product search (41 queries)

Filters were correct for 41/41 queries and the results matched the rule-defined gold. These queries are templated paraphrases and the score is saturated. A blind audit of the top 3 results (123 results, kappa 0.73) is more informative:

| Judgment | Share |
|---|---|
| The product type that was asked for | 0.797 [0.691, 0.894] |
| That type or an accessory of it | 0.894 [0.805, 0.967] |

### Analytics (17 queries)

| Extractor | End to end correct |
|---|---|
| Keyword rule | 0.765 [0.529, 0.941] |
| gemma4:12b | 17/17 (exact 95% lower bound about 0.80) |

### Intent routing (112 queries, five intents)

| Router | Accuracy |
|---|---|
| Majority class | 0.321 [0.241, 0.411] |
| Keyword rule | 0.759 [0.679, 0.839] |
| gemma4:12b | 0.964 [0.929, 0.991] |

### Recommendation classifier baseline

A separate task: predict `recommended`, `not_recommended` or `no_idea` from review text only. Splits are grouped by product and text seen in validation or test is removed from training.

| Model | Validation | Test | Test, unique texts |
|---|---|---|---|
| Majority class | 0.294 | 0.294 | 0.290 |
| TF-IDF + logistic regression, 500k rows | 0.687 | 0.691 | 0.686 |
| TF-IDF + logistic regression, 3.28M rows (two runs) | 0.705 | 0.704 to 0.706 | 0.700 to 0.702 |

The metric is macro-F1. Per class on unique test texts: `recommended` 0.94, `not_recommended` 0.75, `no_idea` 0.42. This classifier has its own split, separate from the golden sets above.

## Evaluation protocol

This protocol was committed before any model is scored on a golden-set test split. The classifier baseline below has its own test split and already reports it.

**Models**

| Model | Role |
|---|---|
| `gemma4:12b` | local, main |
| `gemma3:4b` | local, baseline |
| `gemini-3.5-flash-lite` | hosted, additional comparison |

**Frozen settings, the same for every model, with no re-tuning**

- Review QA prompt `review_qa_v1`, reviews cut at 600 characters, 400 maximum output tokens.
- Hybrid retrieval with BGE-M3 and k = 5.
- Choose-mode extraction, with satisfaction from the keyword rule.
- The five-intent router prompt and the aspect prompt as recorded in `evals/ci/manifest.json`.

**Runs.** Each flow runs once per model on its test split.

| Flow | Test items | Reported |
|---|---|---|
| Retrieval (BM25, BGE-M3, hybrid; no chat model) | 18 questions | nDCG@5, recall, MRR |
| Review QA generation | 18 | answered, abstained, citation relevance |
| Hard filter extraction | 19 | per field and all correct, with the rule baseline |
| Product search | 31 | filters correct, precision and recall |
| Analytics | 17 | end to end correct, with the rule baseline |
| Intent routing | 110 | accuracy, with rule and majority baselines |

**Rules**

- Every result is reported with its sample size and an interval, including weak ones.
- An invalid or failed reply counts as wrong. A rate-limit or quota error stops the run, which is then resumed.
- The hosted model first runs once on development data to check the client, without tuning.
- Any change after a test result is a new experiment and is labelled as one.

**What the test splits are not blind to**

- The keyword rule for extraction was scored on all 43 hard items, including the test half, when the set was built. No model was scored on that half.
- The analytics intent definition for the router was written after reading some routing test queries.
- Routing labels come from the same models that wrote the queries.

### Test results

Each flow ran once per model. Raw outputs and the configuration of every run are in [`evals/results/final/test/`](evals/results/final/test/). Brackets are 95% intervals: bootstrap for retrieval and routing baselines, Wilson for counts. Citations from one answer are not independent, so their interval is approximate.

#### Review retrieval (12 answerable questions)

| Retriever | nDCG@5 | Recall@10 | MRR |
| --- | --- | --- | --- |
| BGE-M3 | 0.731 [0.584, 0.858] | 0.681 [0.559, 0.802] | 0.799 [0.618, 0.958] |
| BM25 | 0.635 [0.421, 0.820] | 0.634 [0.468, 0.790] | 0.847 [0.625, 1.000] |
| Hybrid BM25 + BGE-M3 | 0.771 [0.595, 0.904] | 0.715 [0.611, 0.824] | 0.931 [0.792, 1.000] |

Hybrid minus BM25 in nDCG@5: 0.136 [-0.013, 0.331]. Unlike on development data, the interval includes zero.

#### Models

| Measure | `gemma4:12b` | `gemma3:4b` | `gemini-3.5-flash-lite` |
| --- | --- | --- | --- |
| QA: answerable answered | 10/12 [0.552, 0.953] | 10/12 [0.552, 0.953] | 12/12 [0.757, 1.000] |
| QA: abstained when unanswerable | 6/6 [0.610, 1.000] | 6/6 [0.610, 1.000] | 5/6 [0.436, 0.970] |
| QA: citations relevant | 41/41 [0.914, 1.000] | 29/34 [0.699, 0.936] | 40/43 [0.814, 0.976] |
| Extraction: all fields | 8/19 [0.231, 0.637] | 9/19 [0.273, 0.683] | 7/19 [0.191, 0.590] |
| Search: exact result set | 30/31 [0.838, 0.994] | 28/31 [0.751, 0.967] | 31/31 [0.890, 1.000] |
| Analytics: end to end | 15/17 [0.657, 0.967] | 15/17 [0.657, 0.967] | 15/17 [0.657, 0.967] |
| Routing accuracy | 107/110 [0.923, 0.991] | 95/110 [0.787, 0.916] | 108/110 [0.936, 0.995] |

Baselines on the same items:

- Keyword rule, extraction (all fields): 5/19 [0.118, 0.488]
- Keyword rule, analytics: 5/17 [0.133, 0.531]
- Keyword rule, routing: 0.800 [0.727, 0.873]
- Majority class, routing: 0.327 [0.245, 0.409]

#### Reading the results

- Extraction is far weaker than on development data for every model. Satisfaction comes from the keyword rule, which missed every strong request without a marker word and every intensifier trap.
- The clearest difference between models is routing, where `gemma3:4b` is behind.
- The sets are small, and differences of one or two items do not rank the models.
- The hosted run logged some request errors. They were retried and no reply was lost.

## Limitations

- Category labels mix product types (the suitcase category holds buckles and covers). In the audit, about 20% of returned products were not the type asked for.
- Ranking among matching search results is not evaluated, because the gold marks every match as relevant.
- "Normal" satisfaction still requires a recommend rate of at least 0.7, because the extractor cannot tell "not mentioned" from "normal".
- Analytics category matching depends on wording, so everyday phrases can miss or resolve to another category.
- Review answers can include speculative claims, such as from a buyer who has not used the product.
- Review answers can silently skip half of a two-part question. A prompt change for both problems was tried and [rejected](docs/decisions/0012-review-qa-prompt-v3.md).
- Comparison has no golden set. It is built from evaluated components and smoke tested.
- The router's choice between comparison and search relies on the product selection, which was not evaluated.
- Development scores are optimistic where choices were made after reading development errors.
- The container and the Mac use different PyTorch builds. The reported assistant numbers come from the native Mac environment.
- The demo needs a local Ollama server.
- The satisfaction rule misses strong wording without a marker word, and intensifiers.
- The price unit in the data (rial or toman) is unverified.

## Decision records

| Record | Decision |
|---|---|
| [0001](docs/decisions/0001-core-stack.md) | Core stack |
| [0002](docs/decisions/0002-review-retrieval-v0.md) | Review retrieval, first version |
| [0003](docs/decisions/0003-review-retrieval-hybrid.md) | Hybrid retrieval with BGE-M3 |
| [0004](docs/decisions/0004-prompt-v2-rejected.md) | Keep review QA prompt v1 |
| [0005](docs/decisions/0005-larger-model-review-qa.md) | A larger open model for review QA |
| [0006](docs/decisions/0006-faithfulness-and-model-choice.md) | Faithfulness and model choice |
| [0007](docs/decisions/0007-product-search-flow.md) | Product search flow |
| [0008](docs/decisions/0008-intent-router.md) | LLM intent router (superseded by 0011) |
| [0009](docs/decisions/0009-search-type-audit.md) | Blind type audit of search results |
| [0010](docs/decisions/0010-analytics-flow.md) | Category analytics flow |
| [0011](docs/decisions/0011-five-intent-router.md) | Five-intent router |
| [0012](docs/decisions/0012-review-qa-prompt-v3.md) | Review QA prompt v3 rejected |

## Repository layout

```
src/digikala_assistant/
  data/         download, Parquet conversion, cleaning, review features, splits
  retrieval/    BM25, dense and hybrid review retrieval
  generation/   grounded answers, citation checks, comparison, aspect rewrite
  search/       product search
  analytics/    category statistics tools and extraction
  graph/        LangGraph agent and intent router
  llm/          provider-independent client, cache, retries, request ledger
  evaluation/   one module per experiment, metrics, CI gate
  classifier/   TF-IDF baseline with MLflow tracking
app/            demo and annotation tool
prompts/        versioned prompts
evals/          golden sets, results, CI manifest
docs/           data audit, annotation protocol, decision records
scripts/        commit helper, probes, Kaggle runner
tests/
```

## Future work

- A transformer fine-tune for the recommendation classifier, mainly for the `no_idea` class.
- Complaint and aspect extraction for category analytics.
- A product-type filter for search.
- A comparison golden set and a ranking evaluation for search.

## License

The code is released under the MIT License. See [LICENSE](LICENSE). The dataset has its own terms, described under [Data](#data).
