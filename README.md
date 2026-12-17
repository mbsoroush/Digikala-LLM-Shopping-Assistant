# Digikala LLM Shopping Assistant

![CI](https://github.com/mbsoroush/Digikala-LLM-Shopping-Assistant/actions/workflows/ci.yml/badge.svg)

A Persian-language shopping assistant built on public Digikala product and review data: product discovery, review-grounded question answering, product comparison, and category analytics for managers, plus a classifier that predicts whether a reviewer recommends a product.

> Unofficial project. Not affiliated with or endorsed by Digikala.

**Status: work in progress.** The data pipeline, a classifier baseline, the evaluation foundation, and the LLM client layer are built and tested. Retrieval, the agent, and the serving layer are planned and not built yet. The roadmap at the bottom marks which is which.

## Approach

- **Evaluation before optimization.** A golden query set and retrieval metrics come first. Each component (retriever, reranker, prompt, model) has to beat the previous baseline in a recorded ablation.
- **Measured data decisions.** Every cleaning rule comes from an audit finding and reports its effect size. See [`docs/data-audit.md`](docs/data-audit.md).
- **Reproducible by default.** Pinned dataset revision with a checksum manifest, a locked environment (`uv.lock`), seeded sampling, and CI on every push.
- **Provider-independent LLM layer.** The model is configuration. Every call is recorded in a ledger with tokens, latency, and cost.

## Results so far

### Data

Source: the public dataset `RadeAI/Digikala_comments_products`, pinned to revision `89c3133b169c8d3793db8834f56f32fee33d9db0`.

| Stage | Products | Reviews |
|---|---|---|
| Raw | 1,283,496 rows | 6,156,289 rows |
| After cleaning | 948,352 products (960,367 offers) | 6,153,060 reviews |
| Classifier training rows (kept) | | 3,284,138 |
| Validation / test rows | | 530,152 / 530,905 |
| RAG index sample | 16,644 products | 276,983 reviews |

### Recommendation classifier baseline

Task: predict `recommended`, `not_recommended`, or `no_idea` from review text only (title, body, pros, cons; no rating feature). Splits are grouped by product, stratified by vertical, and any text that occurs in validation or test is removed from training. Headline metric is macro-F1 on the test rows whose text is unique within the split.

| Model | Validation | Test | Test, unique texts |
|---|---|---|---|
| Always predict the majority class | 0.294 | 0.294 | 0.290 |
| TF-IDF + logistic regression, 500k training rows | 0.687 | 0.691 | 0.686 |
| TF-IDF + logistic regression, 3.28M training rows (two runs) | 0.705 | 0.704 to 0.706 | 0.700 to 0.702 |

Per-class F1 on the unique-text test set (full data): `recommended` 0.94, `not_recommended` 0.75, `no_idea` 0.42. The `no_idea` class is the weak one, and the transformer fine-tune is aimed at it.

## Evaluation set

The golden set is built from explicit rules over the cleaned tables, so the gold answers are computed exactly instead of being judged by a model.

- **Search items:** a category, an optional "cheap" rule (at or below the 30th price percentile within the category, only in categories with uniform prices), and a quality floor (at least 20 labeled reviews and a recommend rate of at least 70% or 85%). 72 candidates so far, 27 with a price rule.
- **Analytics items:** top brands by recommend rate, products with many reviews but a low recommend rate, and the share of not-recommended reviews per category. 34 candidates.
- **How the rules were set:** a manual audit of 5 first-generation items removed 16 of 67 gold products (24%). The causes were an undefined "cheap", loose category matching, and missing quality floors. Those findings led to the current rule-based generator. The audit file is kept in `evals/golden/audit/`.
- **Tooling:** a Streamlit annotation tool (`app/annotate.py`) records who verified each item and when. The remaining human labeling is planned as a small random audit sample, plus relevance labels for review-QA items.

## Architecture (planned)

```
question -> router -> search | review QA | compare | analytics
                         |
        structured filters + hybrid retrieval (BM25 + embeddings) -> reranker
                         |
        grounded generation with review-id citations -> claim verifier -> answer
```

## Repository layout

```
src/digikala_assistant/
  data/         download, Parquet conversion, cleaning, review features, splits
  classifier/   TF-IDF baseline with MLflow tracking
  evaluation/   golden-set schema, metrics, candidate generation, annotation logic
  llm/          provider-independent client, retries, request ledger
  indexing/ retrieval/ graph/ analytics/ api/   placeholders for upcoming components
app/            annotation tool
configs/        dataset manifest, split manifest
evals/golden/   candidate items, audit results
docs/           data audit, decision records
tests/
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for the project).

```bash
uv sync
uv run python -m digikala_assistant.data.download
uv run python -m digikala_assistant.data.to_parquet
uv run python -m digikala_assistant.data.clean
uv run python -m digikala_assistant.data.reviews
uv run python -m digikala_assistant.data.sampling
uv run python -m digikala_assistant.classifier.baseline
uv run python -m digikala_assistant.evaluation.candidates
uv run streamlit run app/annotate.py
uv run pytest
```

The raw data and derived Parquet files are not stored in the repository. The download step is pinned to a fixed dataset revision and records checksums in `configs/dataset_manifest.json`. Browse experiment runs with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Roadmap

- [x] Data pipeline: download, convert, clean, review features, product-grouped splits, index sample
- [x] Classifier baseline with experiment tracking
- [x] Evaluation foundation: schema, metrics, rule-based candidates, annotation tool
- [x] Provider-independent LLM client with retries and a request ledger
- [x] CI and pre-commit checks
- [ ] Golden set: seed queries, audit sample, review-QA and comparison items
- [ ] Retrieval: BM25 baseline, embedding comparison, hybrid search with reranking, ablations
- [ ] LLM provider comparison on Persian tasks
- [ ] Grounded generation with citation verification
- [ ] LangGraph agent (router, search, QA, comparison, analytics)
- [ ] Aspect-level analytics for category managers
- [ ] Transformer fine-tune for the recommendation classifier
- [ ] API, UI, Docker Compose, caching, observability
- [ ] Final evaluation report: quality, grounding, latency, cost, failure analysis

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
