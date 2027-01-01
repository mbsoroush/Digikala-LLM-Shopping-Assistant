"""Write the test-split results from evals/results/final/test into the README."""

from __future__ import annotations

import json
from pathlib import Path

from digikala_assistant.evaluation.final_run import wilson

ROOT = Path("evals/results/final/test")
MODELS = {
    "gemma4:12b": "gemma4-12b",
    "gemma3:4b": "gemma3-4b",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
}
NAMES = {"bm25": "BM25", "bge-m3": "BGE-M3", "hybrid_bge-m3": "Hybrid BM25 + BGE-M3"}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def span(low: float, high: float) -> str:
    return f"[{low:.3f}, {high:.3f}]"


def count(successes: int, n: int) -> str:
    return f"{successes}/{n} {span(*wilson(successes, n))}"


def boot(values: list[float]) -> str:
    mean, low, high = values
    return f"{mean:.3f} {span(low, high)}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def model_rows() -> tuple[list[list[str]], list[str]]:
    columns: list[dict[str, str]] = []
    for slug in MODELS.values():
        folder = ROOT / slug
        qa = read(folder / f"generation_test_{slug}.json")["modes"]["hybrid"]["scores"]
        extraction = read(folder / f"extraction_llm_{slug}_test.json")["results"]
        search = read(folder / "product_search_test_paraphrase.json")
        analytics = read(folder / "analytics_test_paraphrase.json")
        routing = read(folder / f"routing_5intents_test_{slug}.json")
        hard = extraction["choose_rule"]["overall"]
        n_hard = int(hard["n"])
        n_search = search["params"]["n"]
        n_analytics = analytics["params"]["n"]
        route = routing["systems"]["llm"]
        columns.append(
            {
                "QA: answerable answered": count(qa["answered"], qa["answerable"]),
                "QA: abstained when unanswerable": count(
                    qa["abstained_unanswerable"], qa["unanswerable"]
                ),
                "QA: citations relevant": count(qa["cited_relevant"], qa["cited"]),
                "Extraction: all fields": count(round(hard["all"] * n_hard), n_hard),
                "Search: exact result set": count(
                    round(search["summary"]["pipeline_exact"][0] * n_search), n_search
                ),
                "Analytics: end to end": count(
                    round(analytics["summary"]["llm"]["e2e"][0] * n_analytics), n_analytics
                ),
                "Routing accuracy": count(round(route["accuracy"] * routing["n"]), routing["n"]),
            }
        )
    rows = [[name, *(column[name] for column in columns)] for name in columns[0]]

    first = ROOT / "gemma4-12b"
    rule = read(first / "extraction_llm_gemma4-12b_test.json")["results"]["rule"]["overall"]
    analytics = read(first / "analytics_test_paraphrase.json")
    routing = read(first / "routing_5intents_test_gemma4-12b.json")["systems"]
    n_rule, n_analytics = int(rule["n"]), analytics["params"]["n"]
    e2e = round(analytics["summary"]["rule"]["e2e"][0] * n_analytics)
    baselines = [
        f"- Keyword rule, extraction (all fields): {count(round(rule['all'] * n_rule), n_rule)}",
        f"- Keyword rule, analytics: {count(e2e, n_analytics)}",
        f"- Keyword rule, routing: {boot([routing['rule']['accuracy'], *routing['rule']['ci']])}",
        "- Majority class, routing: "
        + boot([routing["majority"]["accuracy"], *routing["majority"]["ci"]]),
    ]
    return rows, baselines


def section() -> str:
    retrieval = read(ROOT / "retrieval" / "review_retrieval_dense_test.json")
    metrics = ("ndcg@5", "recall@10", "mrr")
    retrieval_rows = [
        [NAMES[key], *(boot(config["metrics"][m]) for m in metrics)]
        for key, config in retrieval["configs"].items()
    ]
    gain = boot(retrieval["configs"]["hybrid_bge-m3"]["ndcg5_diff_vs_bm25"])
    rows, baselines = model_rows()
    parts = [
        "Each flow ran once per model. Raw outputs and the configuration of every run are in "
        "[`evals/results/final/test/`](evals/results/final/test/). Brackets are 95% intervals: "
        "bootstrap for retrieval and routing baselines, Wilson for counts. Citations from one "
        "answer are not independent, so their interval is approximate.",
        f"#### Review retrieval ({retrieval['n_answerable']} answerable questions)",
        table(["Retriever", "nDCG@5", "Recall@10", "MRR"], retrieval_rows),
        f"Hybrid minus BM25 in nDCG@5: {gain}. Unlike on development data, the interval "
        "includes zero.",
        "#### Models",
        table(["Measure", *(f"`{model}`" for model in MODELS)], rows),
        "Baselines on the same items:",
        "\n".join(baselines),
        "#### Reading the results",
        "- Extraction is far weaker than on development data for every model. Satisfaction comes "
        "from the keyword rule, which missed every strong request without a marker word and every "
        "intensifier trap.\n"
        "- The clearest difference between models is routing, where `gemma3:4b` is behind.\n"
        "- The sets are small, and differences of one or two items do not rank the models.\n"
        "- The hosted run logged some request errors. They were retried and no reply was lost.",
    ]
    return "\n\n".join(parts)


def main() -> None:
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    edits = [
        (
            "All results below are on development splits. The final run on the frozen test splits "
            "follows the [evaluation protocol](#evaluation-protocol) and has not been run yet.",
            "The frozen test splits were run once under the "
            "[evaluation protocol](#evaluation-protocol); see [test results](#test-results).",
        ),
        ("This section is committed before", "This protocol was committed before"),
        (
            "- The price unit in the data",
            "- The satisfaction rule misses strong wording without a marker word, and "
            "intensifiers.\n- The price unit in the data",
        ),
        ("Not run yet.", section()),
    ]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    readme.write_text(text, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()
