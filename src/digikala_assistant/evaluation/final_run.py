"""Run every flow of the evaluation protocol for one model and record the configuration.

Each flow is an existing evaluation module run as a subprocess into a per-model folder. A
finished flow leaves a marker and is not run again, so a run stopped by a quota error can be
resumed. Retrieval does not use a chat model and runs once per split. A test run needs a
clean working tree and a passing evaluation gate. Intervals for plain counts are 95% Wilson
intervals; citations from one answer are not independent, so that interval is approximate.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(add_completion=False)

PACKAGE = "digikala_assistant.evaluation"
RESULTS = Path("evals/results/final")
FLOWS = {
    "generation_eval": ["--modes", "hybrid", "--show", "0"],
    "extraction_llm": ["--modes", "choose_rule"],
    "product_search_eval": [],
    "analytics_eval": [],
    "routing_eval": [],
}


def wilson(successes: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return []
    share = successes / n
    denom = 1 + z * z / n
    centre = (share + z * z / (2 * n)) / denom
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def counted(successes: int, n: int) -> dict[str, Any]:
    return {"successes": successes, "n": n, "wilson95": wilson(successes, n)}


def intervals(folder: Path) -> dict[str, Any]:
    def read(pattern: str) -> dict[str, Any]:
        (path,) = folder.glob(pattern)
        return json.loads(path.read_text(encoding="utf-8"))

    qa = read("generation_*.json")["modes"]["hybrid"]["scores"]
    extraction = read("extraction_llm_*.json")["results"]
    search = read("product_search_*.json")
    report: dict[str, Any] = {
        "qa_answered": counted(qa["answered"], qa["answerable"]),
        "qa_abstained_unanswerable": counted(qa["abstained_unanswerable"], qa["unanswerable"]),
        "qa_citations_relevant": counted(qa["cited_relevant"], qa["cited"]),
    }
    for system in ("rule", "choose_rule"):
        row = extraction[system]["overall"]
        n = int(row["n"])
        for field, share in row.items():
            if field != "n":
                report[f"extraction_{system}_{field}"] = counted(round(share * n), n)
    for field, hits in search["filters_correct"].items():
        report[f"search_filter_{field}"] = counted(hits, search["params"]["n"])
    return report


def output(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def uncommitted() -> list[str]:
    lines = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return [line for line in lines if not line[3:].startswith(f"{RESULTS}/")]


def version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def configuration(model: str, split: str) -> dict[str, Any]:
    config: dict[str, Any] = {
        "model": model,
        "split": split,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": output("git", "rev-parse", "HEAD"),
        "clean_tree": not uncommitted(),
        "manifest": json.loads(Path("evals/ci/manifest.json").read_text(encoding="utf-8")),
        "python": sys.version.split()[0],
        "packages": {
            name: version(name)
            for name in ("torch", "sentence-transformers", "transformers", "google-genai")
        },
    }
    if not model.startswith("gemini"):
        listing = output("ollama", "list").splitlines()
        config["ollama_version"] = output("ollama", "--version")
        config["ollama_model"] = [line for line in listing if line.startswith(f"{model} ")]
    return config


def run_flow(module: str, folder: Path, split: str, extra: list[str]) -> None:
    marker = folder / f"{module}.done"
    if marker.exists():
        typer.echo(f"--- {module}: already done, skipped")
        return
    typer.echo(f"--- {module}")
    command = [sys.executable, "-m", f"{PACKAGE}.{module}", "--split", split]
    subprocess.run([*command, "--out-dir", str(folder), *extra], check=True)
    marker.write_text(datetime.now(UTC).isoformat(timespec="seconds") + "\n", encoding="utf-8")


@app.command()
def main(model: str, split: str = "dev", out_root: Path = RESULTS) -> None:
    if split not in ("dev", "test"):
        raise typer.BadParameter("split must be dev or test")
    if split == "test":
        if out_root != RESULTS:
            raise typer.BadParameter(f"test results go to {RESULTS}")
        if uncommitted():
            raise typer.BadParameter("commit or remove local changes before a test run")
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests/test_eval_gate.py"], check=True
        )

    folder = out_root / split / model.replace(":", "-")
    retrieval = out_root / split / "retrieval"
    folder.mkdir(parents=True, exist_ok=True)
    retrieval.mkdir(parents=True, exist_ok=True)
    config_path = folder / "config.json"
    if not config_path.exists():
        config = configuration(model, split)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    run_flow("dense_retrieval", retrieval, split, ["--models", "bge-m3"])
    for module, extra in FLOWS.items():
        run_flow(module, folder, split, ["--model", model, *extra])

    report = intervals(folder)
    text = json.dumps(report, indent=2) + "\n"
    (folder / "intervals.json").write_text(text, encoding="utf-8")
    typer.echo(f"done: {folder}")


if __name__ == "__main__":
    app()
