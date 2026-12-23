"""CLI commands for interacting with and querying Graph databases (``cli graph ...``).

Provides:
- ``info``    : Display database location and node/relationship counts.
- ``explorer``: Launch the native BugScope graph visualizer.
- ``display`` : Generate an interactive HTML graph visualization (D3.js force-directed layout)
                and open it in the default web browser.
- ``schema``  : Generate an interactive HTML graph schema visualization (D3.js force-directed layout)
                and open it in the default web browser.
- ``query``   : Launch an interactive Textual TUI to test Cypher queries, explore
                schema tables, and run generic examples, or execute in batch mode.
- ``topology``: Per-partition databases, reference bundles, Parquet lake and assembly
                (see ``genai_graph.core.commands_topology``).

Every command accepts ``--partition`` to target one partition database when a
``graph_topology`` is configured.
"""

from __future__ import annotations

import shutil
import subprocess
import webbrowser
from pathlib import Path
from typing import Annotated

import typer
from genai_tk.main.cli import CliTopCommand
from rich.console import Console
from rich.table import Table

from genai_graph.kg.backend import LadybugBackend

console = Console()


def resolve_graph_db_path(db_path: str | None = None, partition: str | None = None) -> str:
    """Resolve database path from parameter, ``graph_topology``, ``graph_db.default``, ``docgraph.default``, or ``paths.kg_db``."""
    if db_path:
        return db_path

    from genai_graph.kg.topology import resolve_topology_db

    topo_db = resolve_topology_db(partition)
    if topo_db:
        return topo_db

    from genai_tk.config_mgmt.config_mngr import global_config
    from genai_tk.config_mgmt.file_patterns import resolve_config_path

    from genai_graph.agent.docgraph_agent import find_docgraph_db_path

    gdb_fallback: str | None = None
    try:
        gdb = global_config().get_str("graph_db.default", default=None)
        if gdb:
            gdb_fallback = resolve_config_path(gdb)
            if Path(gdb_fallback).exists():
                return gdb_fallback
    except Exception:
        pass

    dg_path = find_docgraph_db_path()
    if dg_path and Path(dg_path).exists():
        return dg_path

    if gdb_fallback:
        return gdb_fallback
    if dg_path:
        return dg_path

    console.print(
        "[red]Error: No database path provided and could not resolve from config ('graph_db.default' or 'docgraph.default.paths.kg_db').[/red]\n"
        "  Use [bold cyan]--db <path>[/bold cyan] or configure [bold cyan]graph_db.default[/bold cyan] in your project YAML."
    )
    raise typer.Exit(1)


class GraphCommands(CliTopCommand):
    """Commands for inspecting, visualizing, and querying Graph databases."""

    def get_description(self) -> tuple[str, str]:  # type: ignore[override]
        return "graph", "Graph database visualization and interactive Cypher query commands."

    def register_sub_commands(self, cli_app: typer.Typer) -> None:  # type: ignore[override]
        """Register ``graph`` subcommands on the given Typer application."""
        from genai_graph.core.commands_topology import topology_app

        cli_app.add_typer(topology_app, name="topology")

        @cli_app.command("info")
        def info(
            db_path: Annotated[
                str | None,
                typer.Option("--db", "-d", help="Path to the graph database. Defaults to graph_db.default."),
            ] = None,
            partition: Annotated[
                str | None,
                typer.Option("--partition", help="Partition database to use when graph_topology is configured."),
            ] = None,
        ) -> None:
            """Show the database path and node and relationship counts by type."""
            db_file = Path(resolve_graph_db_path(db_path, partition)).expanduser().resolve()
            if not db_file.exists():
                console.print(f"[red]Error: Graph database not found at:[/red] {db_file}")
                raise typer.Exit(1)

            backend = LadybugBackend()
            try:
                backend.connect(str(db_file), read_only=True)
                tables = backend.execute_get_as_df("CALL show_tables() RETURN name, type", union=False)
                counts: dict[str, list[tuple[str, int]]] = {"NODE": [], "REL": []}
                for name, table_type in tables[["name", "type"]].itertuples(index=False, name=None):
                    if table_type not in counts:
                        continue
                    quoted_name = str(name).replace("`", "``")
                    pattern = f"(n:`{quoted_name}`)" if table_type == "NODE" else f"()-[n:`{quoted_name}`]->()"
                    result = backend.execute_get_as_df(f"MATCH {pattern} RETURN count(n) AS count", union=False)
                    counts[table_type].append((str(name), int(result.iloc[0]["count"])))
            except Exception as exc:
                console.print(f"[red]Could not inspect graph database:[/red] {exc}")
                console.print("Close any process holding the database lock and check database permissions.")
                raise typer.Exit(1) from exc
            finally:
                backend.close()

            console.print(f"[bold]Database:[/bold] {db_file}")
            for table_type, title in (("NODE", "Nodes"), ("REL", "Relationships")):
                entries = sorted(counts[table_type])
                console.print(f"[bold]{title}:[/bold] {sum(count for _, count in entries)} ({len(entries)} types)")
                if entries:
                    table = Table(title=f"{title} by type")
                    table.add_column("Type")
                    table.add_column("Count", justify="right")
                    for name, count in entries:
                        table.add_row(name, str(count))
                    console.print(table)

        @cli_app.command("explorer")
        def explorer(
            db_path: Annotated[
                str | None,
                typer.Option("--db", "-d", help="Path to the graph database. Defaults to graph_db.default."),
            ] = None,
            partition: Annotated[
                str | None,
                typer.Option("--partition", help="Partition database to use when graph_topology is configured."),
            ] = None,
        ) -> None:
            """Open the graph in the native BugScope desktop application."""
            db_file = Path(resolve_graph_db_path(db_path, partition)).expanduser().resolve()
            if not db_file.exists():
                console.print(f"[red]Error: Graph database not found at:[/red] {db_file}")
                raise typer.Exit(1)

            if not db_file.is_file():
                console.print(f"[red]Error: BugScope requires a database file:[/red] {db_file}")
                raise typer.Exit(1)

            if not shutil.which("bugscope"):
                console.print(
                    "[red]BugScope was not found on PATH.[/red] Install it from "
                    "https://github.com/LadybugDB/bugscope and add its executable to PATH."
                )
                raise typer.Exit(1)

            console.print(f"Starting BugScope with database: {db_file}")
            console.print("[yellow]BugScope opens the database with write access.[/yellow]")
            console.print("If loading fails, check the BugScope window for database lock or storage-version errors.")
            try:
                result = subprocess.run(["bugscope", "--", str(db_file)], check=False)
            except FileNotFoundError as exc:
                console.print(
                    "[red]BugScope was not found on PATH.[/red] Install it from "
                    "https://github.com/LadybugDB/bugscope and ensure the bugscope executable is on PATH."
                )
                raise typer.Exit(1) from exc
            except OSError as exc:
                console.print(f"[red]Could not start BugScope:[/red] {exc}")
                raise typer.Exit(1) from exc
            except KeyboardInterrupt:
                raise typer.Exit(130) from None
            if result.returncode:
                console.print(
                    f"[red]BugScope exited with status {result.returncode}.[/red] Check its output above and "
                    "ensure its system libraries and a graphical session are available."
                )
                raise typer.Exit(1)

        @cli_app.command("display")
        def display(
            db_path: Annotated[
                str | None,
                typer.Option(
                    "--db",
                    "-d",
                    help="Path to Ladybug/Kùzu database directory. Defaults to graph_db.default.",
                ),
            ] = None,
            partition: Annotated[
                str | None,
                typer.Option("--partition", help="Partition database to use when graph_topology is configured."),
            ] = None,
            output: Annotated[
                str | None,
                typer.Option(
                    "--output",
                    "-o",
                    help="Destination path for generated HTML file. Defaults to ./<db_stem>_graph.html.",
                ),
            ] = None,
            query: Annotated[
                str,
                typer.Option(
                    "--query",
                    "-q",
                    help="Cypher query to fetch nodes and relationships for visualization.",
                ),
            ] = "MATCH (n)-[r]->(m) RETURN n, r, m",
            limit: Annotated[
                int,
                typer.Option(
                    "--limit",
                    "-l",
                    help="Maximum number of relationships to display (appended to query if LIMIT not specified).",
                ),
            ] = 1000,
            browser: Annotated[
                bool,
                typer.Option(
                    "--browser/--no-browser",
                    help="Automatically open generated HTML file in default web browser.",
                ),
            ] = True,
        ) -> None:
            """Create an interactive HTML graph visualization and open it in the browser."""
            from genai_graph.kg.export.html import generate_html

            resolved_db = resolve_graph_db_path(db_path, partition)
            db_file = Path(resolved_db)
            if not db_file.exists():
                console.print(f"[red]Error: Graph database not found at:[/red] {resolved_db}")
                raise typer.Exit(1)

            # Determine HTML destination path
            dest_path = Path(output).resolve() if output else Path.cwd() / f"{db_file.stem}_graph.html"
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            # Ensure LIMIT is respected
            effective_query = query.strip()
            if "LIMIT" not in effective_query.upper():
                effective_query = f"{effective_query} LIMIT {limit}"

            console.print(f"[dim]Connecting to database: {resolved_db}[/dim]")
            console.print(f"[dim]Visualization query: {effective_query}[/dim]")

            backend = LadybugBackend()
            backend.connect(resolved_db, read_only=True)

            try:
                generate_html(
                    connection=backend,
                    destination_file_path=str(dest_path),
                    query=effective_query,
                )
            except Exception as exc:
                console.print(f"[red]Failed to generate HTML graph visualization: {exc}[/red]")
                raise typer.Exit(1) from exc

            console.print(f"[bold green]✓ HTML graph visualization created:[/bold green] {dest_path}")

            if browser:
                file_url = dest_path.resolve().as_uri()
                console.print(f"[dim]🌐 Opening in browser: {file_url}[/dim]")
                webbrowser.open(file_url)

        @cli_app.command("schema")
        def schema(
            db_path: Annotated[
                str | None,
                typer.Option(
                    "--db",
                    "-d",
                    help="Path to Ladybug/Kùzu database directory or schema JSON file. Defaults to graph_db.default.",
                ),
            ] = None,
            partition: Annotated[
                str | None,
                typer.Option("--partition", help="Partition database to use when graph_topology is configured."),
            ] = None,
            output: Annotated[
                str | None,
                typer.Option(
                    "--output",
                    "-o",
                    help="Destination path for generated HTML file. Defaults to ./<db_stem>_schema.html.",
                ),
            ] = None,
            kg: Annotated[
                str | None,
                typer.Option(
                    "--kg",
                    help="Knowledge graph configuration name to visualize schema for.",
                ),
            ] = None,
            browser: Annotated[
                bool,
                typer.Option(
                    "--browser/--no-browser",
                    help="Automatically open generated HTML file in default web browser.",
                ),
            ] = True,
        ) -> None:
            """Create an interactive HTML graph schema visualization and open it in the browser."""
            import json as _json
            from typing import Any

            from genai_graph.kg.schema.schema_html import generate_schema_html
            from genai_graph.ui.graph_html.schema_inspect import introspect_schema_data

            schema_data: dict[str, Any] | None = None
            dest_stem: str = "graph"

            if kg:
                dest_stem = kg
                try:
                    from genai_graph.kg.manager import get_kg_manager

                    mgr = get_kg_manager()
                    json_path = mgr.get_schema_json_path_for(kg)
                    if json_path.exists():
                        schema_data = _json.loads(json_path.read_text(encoding="utf-8"))
                        console.print(f"[dim]Loaded schema from KG manager: {json_path}[/dim]")
                    else:
                        from genai_graph.kg.export.artifacts import export_schema_json

                        dest_json = export_schema_json(kg)
                        schema_data = _json.loads(dest_json.read_text(encoding="utf-8"))
                except Exception as exc:
                    console.print(f"[yellow]Could not resolve schema via KG manager for '{kg}': {exc}[/yellow]")

                if schema_data is None:
                    try:
                        from genai_graph.kg.schema.resolved import ResolvedSchema

                        resolved = ResolvedSchema.from_registry([kg])
                        schema_data = resolved.to_d3_json()
                    except Exception as exc:
                        console.print(f"[red]Error: Could not resolve schema for KG profile '{kg}': {exc}[/red]")
                        raise typer.Exit(1) from exc
            else:
                resolved_db = resolve_graph_db_path(db_path, partition)
                db_file = Path(resolved_db)
                if not db_file.exists():
                    console.print(f"[red]Error: Graph database not found at:[/red] {resolved_db}")
                    raise typer.Exit(1)

                dest_stem = db_file.stem

                # 1. Direct JSON schema file
                if db_file.is_file() and db_file.suffix == ".json":
                    try:
                        schema_data = _json.loads(db_file.read_text(encoding="utf-8"))
                        console.print(f"[dim]Loaded schema from JSON file: {db_file}[/dim]")
                    except Exception as exc:
                        console.print(f"[red]Error: Failed to parse schema JSON file {db_file}: {exc}[/red]")
                        raise typer.Exit(1) from exc

                # 2. Check for adjacent pre-generated schema JSON
                if schema_data is None:
                    adjacent_candidates = [
                        db_file.parent / f"{db_file.stem}_schema.json",
                        db_file.parent / f"{db_file.stem}-schema.json",
                        db_file.parent / "schema.json",
                    ]
                    for cand in adjacent_candidates:
                        if cand.exists():
                            try:
                                schema_data = _json.loads(cand.read_text(encoding="utf-8"))
                                console.print(f"[dim]Loaded schema metadata from: {cand}[/dim]")
                                break
                            except Exception:
                                pass

                # 3. Live database introspection
                if schema_data is None:
                    console.print(f"[dim]Introspecting schema from database: {resolved_db}[/dim]")
                    backend = LadybugBackend()
                    backend.connect(resolved_db, read_only=True)
                    try:
                        schema_data = introspect_schema_data(backend, graph_name=db_file.stem)
                    except Exception as exc:
                        console.print(f"[red]Failed to introspect schema from database: {exc}[/red]")
                        raise typer.Exit(1) from exc
                    finally:
                        backend.close()

            # Determine HTML destination path
            dest_path = Path(output).resolve() if output else Path.cwd() / f"{dest_stem}_schema.html"
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            node_count = len(schema_data.get("nodes", []))
            rel_count = len(schema_data.get("links", []))
            console.print(f"[dim]Schema summary: {node_count} node types, {rel_count} relationship types[/dim]")

            try:
                generate_schema_html(schema_data, destination_file_path=str(dest_path))
            except Exception as exc:
                console.print(f"[red]Failed to generate HTML schema visualization: {exc}[/red]")
                raise typer.Exit(1) from exc

            console.print(f"[bold green]✓ HTML schema visualization created:[/bold green] {dest_path}")

            if browser:
                file_url = dest_path.resolve().as_uri()
                console.print(f"[dim]🌐 Opening in browser: {file_url}[/dim]")
                webbrowser.open(file_url)

        @cli_app.command("query")
        def query(
            db_path: Annotated[
                str | None,
                typer.Option(
                    "--db",
                    "-d",
                    help="Path to Ladybug/Kùzu database directory. Defaults to graph_db.default.",
                ),
            ] = None,
            partition: Annotated[
                str | None,
                typer.Option("--partition", help="Partition database to use when graph_topology is configured."),
            ] = None,
            query_str: Annotated[
                str | None,
                typer.Option(
                    "--query",
                    "-q",
                    help="Cypher query to execute directly or pre-load in the TUI.",
                ),
            ] = None,
            batch: Annotated[
                bool,
                typer.Option(
                    "--batch",
                    "-b",
                    help="Execute query non-interactively and display results in terminal table.",
                ),
            ] = False,
            read_only: Annotated[
                bool,
                typer.Option(
                    "--read-only/--write",
                    help="Open database in read-only mode (default: True).",
                ),
            ] = True,
        ) -> None:
            """Enter an interactive TUI to test Cypher queries with predefined generic examples.

            Use --batch with -q to run a query non-interactively from the command line.

            Examples:
                cli graph query
                cli graph query --db data/kg/rfq_tree.db
                cli graph query -q "CALL show_tables() RETURN *" --batch
            """
            resolved_db = resolve_graph_db_path(db_path, partition)
            db_file = Path(resolved_db)
            if not db_file.exists():
                console.print(f"[red]Error: Graph database not found at:[/red] {resolved_db}")
                raise typer.Exit(1)

            if batch:
                if not query_str:
                    console.print("[red]Error: --query is required when using --batch mode.[/red]")
                    raise typer.Exit(1)

                backend = LadybugBackend()
                backend.connect(resolved_db, read_only=read_only)
                try:
                    from genai_graph.ui.textual.apps.cypher_tui import format_graph_df

                    df = backend.execute_get_as_df(query_str, union=True)
                    if df.empty:
                        console.print("[yellow]Query returned no results[/yellow]")
                        return

                    display_df = format_graph_df(df)
                    table = Table(title=f"Query Results ({len(display_df)} rows, {len(display_df.columns)} columns)")
                    for col in display_df.columns:
                        table.add_column(str(col), style="cyan")

                    max_rows = 50
                    for i, (_, row) in enumerate(display_df.iterrows()):
                        if i >= max_rows:
                            table.add_row(*["..." for _ in display_df.columns])
                            break
                        table.add_row(*[str(val) for val in row])

                    console.print(table)
                    if len(display_df) > max_rows:
                        console.print(f"[dim]Showing first {max_rows} of {len(display_df)} results[/dim]")
                except Exception as exc:
                    console.print(f"[red]Query error: {exc}[/red]")
                    raise typer.Exit(1) from exc
                return

            # Interactive TUI mode
            from genai_graph.ui.textual.apps.cypher_tui import run_cypher_tui

            run_cypher_tui(db_path=resolved_db, initial_query=query_str, read_only=read_only)
