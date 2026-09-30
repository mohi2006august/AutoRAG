"""Command line entry point: `autorag <command>`."""

from __future__ import annotations

import typer

from autorag import __version__

app = typer.Typer(
    name="autorag",
    help="Self-optimising RAG: search, fine-tune and guard a retrieval pipeline.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def version() -> None:
    """Print the installed AutoRAG version."""
    typer.echo(__version__)


@app.callback()
def main() -> None:
    """AutoRAG Optimizer."""


if __name__ == "__main__":
    app()
