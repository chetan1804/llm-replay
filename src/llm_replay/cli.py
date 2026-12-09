"""The ``llm-replay`` command line (install with ``pip install "llm-replay-cli[cli]"``).

Commands:

* ``llm-replay stats [DIR]``: cassettes, interactions, tokens and the estimated
  USD each CI run saves by replaying instead of calling the API.
* ``llm-replay prune [DIR]``: delete cassettes no test used in the last run.
* ``llm-replay show CASSETTE``: list a cassette's interactions.
"""

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from .cassette import Cassette, Interaction
from .config import DEFAULT_CASSETTE_DIR, resolve_cassette_dir
from .errors import CassetteFormatError
from .stats import (
    DEFAULT_PRICES,
    USAGE_LOG_NAME,
    collect_stats,
    load_prices,
    unused_cassettes,
)

if TYPE_CHECKING:
    import typer

INSTALL_HINT = (
    "The llm-replay command line needs the [cli] extra:\n\n    pip install 'llm-replay-cli[cli]'\n"
)


def _money(value: float) -> str:
    return f"${value:,.4f}" if value < 1 else f"${value:,.2f}"


def _summary_line(interaction: Interaction) -> str:
    request, response = interaction.request, interaction.response
    return f"{request.method} {request.url} -> {response.status}"


def build_app() -> "typer.Typer":
    """Build the Typer application (imports typer and rich)."""
    import typer
    from rich.console import Console
    from rich.markup import escape
    from rich.syntax import Syntax
    from rich.table import Table

    app = typer.Typer(
        name="llm-replay",
        help="Inspect and maintain llm-replay cassettes.",
        no_args_is_help=True,
        add_completion=False,
    )
    console = Console(highlight=False)

    def default_dir(directory: Path | None) -> Path:
        return directory if directory is not None else resolve_cassette_dir()

    @app.command()
    def stats(
        directory: Annotated[
            Path | None,
            typer.Argument(help=f"Cassette directory (default: {DEFAULT_CASSETTE_DIR})."),
        ] = None,
        prices: Annotated[
            Path | None,
            typer.Option(help="YAML price table, USD per 1M tokens: 'model: [input, output]'."),
        ] = None,
        as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
    ) -> None:
        """Count cassettes, interactions and tokens, and estimate USD saved per CI run."""
        root = default_dir(directory)
        if not root.is_dir():
            console.print(f"[red]No cassette directory at {escape(str(root))}[/red]")
            raise typer.Exit(1)
        table_prices = load_prices(prices) if prices else DEFAULT_PRICES
        summary = collect_stats(root, table_prices)
        if as_json:
            typer.echo(json.dumps(summary.to_dict(), indent=2))
            return

        table = Table(title=f"llm-replay cassettes in {root}")
        table.add_column("cassette")
        table.add_column("calls", justify="right")
        table.add_column("streamed", justify="right")
        table.add_column("input tok", justify="right")
        table.add_column("output tok", justify="right")
        table.add_column("est. USD", justify="right")
        for item in summary.cassettes:
            table.add_row(
                escape(str(item.path.relative_to(root))),
                str(item.interactions),
                str(item.streamed),
                f"{item.input_tokens:,}",
                f"{item.output_tokens:,}",
                _money(item.cost),
            )
        table.add_section()
        table.add_row(
            f"[bold]{len(summary.cassettes)} cassettes[/bold]",
            f"[bold]{summary.interactions}[/bold]",
            "",
            f"[bold]{summary.input_tokens:,}[/bold]",
            f"[bold]{summary.output_tokens:,}[/bold]",
            f"[bold]{_money(summary.cost)}[/bold]",
        )
        console.print(table)
        console.print(
            f"Replaying these saves about [bold green]{_money(summary.cost)}[/bold green] "
            f"and {summary.total_tokens:,} tokens per CI run."
        )
        if summary.unpriced_models:
            console.print(
                "[yellow]No price for: "
                + escape(", ".join(sorted(summary.unpriced_models)))
                + " (counted as $0; pass --prices to add them).[/yellow]"
            )
        for path, error in summary.invalid:
            console.print(f"[red]Skipped {escape(str(path))}: {escape(error)}[/red]")

    @app.command()
    def prune(
        directory: Annotated[
            Path | None,
            typer.Argument(help=f"Cassette directory (default: {DEFAULT_CASSETTE_DIR})."),
        ] = None,
        log: Annotated[
            Path | None,
            typer.Option(help=f"Usage log from the last test run (default: DIR/{USAGE_LOG_NAME})."),
        ] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run", help="Only list them.")] = False,
        yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask to confirm.")] = False,
    ) -> None:
        """Delete cassettes that no test used in the last full test run.

        Run the whole suite first (the pytest plugin writes the usage log); a
        partial run (-k, a single file) would make the other cassettes look unused.
        """
        root = default_dir(directory)
        usage_log = log if log is not None else root / USAGE_LOG_NAME
        if not usage_log.is_file():
            console.print(
                f"[red]No usage log at {escape(str(usage_log))}.[/red] Run your full test "
                "suite first (the pytest plugin writes it), or pass --log."
            )
            raise typer.Exit(1)
        unused = unused_cassettes(root, usage_log)
        if not unused:
            console.print("Every cassette was used. Nothing to prune.")
            return
        console.print(f"{len(unused)} cassette(s) were not used in the last run:")
        for path in unused:
            console.print(f"  {escape(str(path.relative_to(root)))}")
        if dry_run:
            return
        if not yes and not typer.confirm("Delete them?", default=False):
            raise typer.Exit(1)
        for path in unused:
            path.unlink()
        console.print(f"[green]Deleted {len(unused)} cassette(s).[/green]")

    @app.command()
    def show(
        cassette: Annotated[Path, typer.Argument(help="Path to a cassette file.")],
        bodies: Annotated[
            bool, typer.Option("--bodies", "-b", help="Print request and response bodies.")
        ] = False,
    ) -> None:
        """List the interactions in a cassette."""
        if not cassette.is_file():
            console.print(f"[red]No cassette at {escape(str(cassette))}[/red]")
            raise typer.Exit(1)
        try:
            loaded = Cassette.load(cassette)
        except CassetteFormatError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(1) from exc

        table = Table(title=f"{escape(str(cassette))} ({len(loaded)} interactions)")
        table.add_column("#", justify="right")
        table.add_column("request")
        table.add_column("status", justify="right")
        table.add_column("kind")
        table.add_column("model")
        table.add_column("tokens in/out", justify="right")
        for number, interaction in enumerate(loaded.interactions, start=1):
            response, usage = interaction.response, interaction.usage
            kind = (
                f"{response.stream_format} stream, {len(response.stream)} events"
                if response.stream is not None
                else "body"
            )
            table.add_row(
                str(number),
                escape(f"{interaction.request.method} {interaction.request.url}"),
                str(response.status),
                kind,
                escape(usage.model or "") if usage else "",
                f"{usage.input_tokens:,}/{usage.output_tokens:,}" if usage else "",
            )
        console.print(table)
        if not bodies:
            return
        for number, interaction in enumerate(loaded.interactions, start=1):
            console.rule(escape(f"#{number} {_summary_line(interaction)}"))
            request, response = interaction.request, interaction.response
            if request.body:
                console.print("[bold]request body[/bold]")
                console.print(Syntax(request.body, "json", word_wrap=True))
            console.print("[bold]response[/bold]")
            if response.stream is not None:
                for event in response.stream:
                    console.print(event, markup=False)
            elif response.body:
                console.print(Syntax(response.body, "json", word_wrap=True))

    return app


def main(argv: list[str] | None = None) -> Any:
    """Entry point for the ``llm-replay`` script."""
    try:
        app = build_app()
    except ImportError:
        sys.stderr.write(INSTALL_HINT)
        return 1
    return app(args=argv, prog_name="llm-replay")
