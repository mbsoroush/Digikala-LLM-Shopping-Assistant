"""Command-line chat with the assistant (a development tool, not the product UI)."""

from __future__ import annotations

import typer

from digikala_assistant.graph.assemble import build_assistant

app = typer.Typer(add_completion=False)
HELP = "/select ID [ID]  choose products    /clear  clear the selection    /quit  exit"


@app.command()
def chat(model: str = "gemma4:12b", base_url: str = "http://localhost:11434") -> None:
    typer.echo("loading indexes and models, this takes a moment...")
    assistant = build_assistant(model, base_url)
    typer.echo(HELP)
    selected: list[int] = []
    while True:
        try:
            line = input("\nyou> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/clear":
            selected = []
            typer.echo("selection cleared")
            continue
        if line.startswith("/select"):
            try:
                selected = [int(part) for part in line.split()[1:]]
            except ValueError:
                typer.echo("usage: /select ID [ID]")
                continue
            for product_id in selected:
                typer.echo(f"selected {product_id}: {assistant.titles.get(product_id, '?')}")
            continue
        state = assistant.ask(line, selected)
        typer.echo(f"[{state['intent']}, {len(selected)} selected]")
        typer.echo(state["reply"])


if __name__ == "__main__":
    app()
