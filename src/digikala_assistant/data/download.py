"""Download the pinned Digikala dataset revision and record file checksums."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import typer
from huggingface_hub import hf_hub_download

REPO_ID = "RadeAI/Digikala_comments_products"
REVISION = "89c3133b169c8d3793db8834f56f32fee33d9db0"
FILES = ("digikala-products.csv", "digikala-comments.csv")

app = typer.Typer(add_completion=False)


def sha256sum(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


@app.command()
def main(
    raw_dir: Path = Path("data/raw"),
    manifest_path: Path = Path("configs/dataset_manifest.json"),
) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"repo_id": REPO_ID, "revision": REVISION, "files": {}}
    for name in FILES:
        local = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=name,
                revision=REVISION,
                local_dir=raw_dir,
            )
        )
        manifest["files"][name] = {
            "bytes": local.stat().st_size,
            "sha256": sha256sum(local),
        }
        typer.echo(f"{name}: {manifest['files'][name]['bytes']:,} bytes")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    typer.echo(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    app()
