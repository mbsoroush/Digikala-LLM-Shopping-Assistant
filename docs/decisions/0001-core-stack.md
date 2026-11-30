# 0001: Core stack

Status: accepted

## Context

The project is a Persian-language shopping assistant over roughly 1.3M Digikala
products and 6M reviews. It must run on a 16 GB laptop plus free cloud GPUs,
stay reproducible, and make every quality claim measurable.

## Decisions

- **Python 3.12, uv, committed `uv.lock`.** One command reproduces the
  environment locally, in CI, and later in Docker.
- **DuckDB and Parquet for the data layer.** Columnar files handle 6M rows on a
  laptop with SQL, and every cleaning step is a tested function with reported
  effect sizes.
- **LangGraph for orchestration, without LangChain's chains and retrievers.**
  The agent's control flow (routing, retries, verification) is explicit state in
  our own code. Model, vector store, and evaluation calls go through thin
  interfaces we own.
- **Provider-agnostic LLM client, free-tier API chosen by measured Persian
  quality.** The model is configuration, not architecture. Local models are the
  fallback.
- **Evaluation before optimization.** A golden query set and retrieval metrics
  come before any retriever is tuned. Each component must beat the previous
  baseline in a recorded ablation.

## Consequences

- More code to maintain than a framework-first approach, in exchange for
  debuggability and swappable components.
- Free-tier rate limits shape the batch jobs: they must be checkpointed and
  resumable.
