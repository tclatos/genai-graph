"""``cli graph topology`` — per-partition databases, reference bundles, lake and assembly.

Sub-commands:
- ``status``            : Mode, partitions, pinned reference versions and published bundles.
- ``publish-reference`` : Export a configured shared bundle from a database as a new version.
- ``upgrade-reference`` : Move one partition (or all) to another version of a reference bundle.
- ``export``            : Export partition databases as Parquet bundles (the lake).
- ``lake-sql``          : Run DuckDB SQL over the partition bundles.
- ``assemble``          : Build one single database from all partition bundles.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

console = Console()
topology_app = typer.Typer(no_args_is_help=True, help="Per-partition graph databases, reference bundles and lake.")


def _topology():
    from genai_graph.kg.topology import GraphTopology

    topology = GraphTopology.from_config()
    if not topology.config.configured:
        console.print("[red]No graph_topology section configured.[/red]")
        raise typer.Exit(1)
    return topology


@topology_app.command("status")
def status() -> None:
    """Show the topology mode, partitions with their pinned references, and published bundles."""
    topology = _topology()
    cfg = topology.config
    console.print(f"[bold]Mode:[/bold] {cfg.mode}   [bold]partition key:[/bold] {cfg.partition_key}")
    console.print(f"[bold]Partition root:[/bold] {topology.partition_root}")
    console.print(f"[bold]Reference root:[/bold] {topology.reference_root}")

    refs = Table(title="Reference bundles")
    refs.add_column("Bundle")
    refs.add_column("Configured")
    refs.add_column("Published versions")
    for ref in cfg.shared:
        refs.add_row(ref.name, ref.version, ", ".join(topology.bundle_versions(ref.name)) or "-")
    console.print(refs)

    parts = Table(title="Partitions")
    parts.add_column("Partition")
    parts.add_column("Database")
    parts.add_column("Bundle")
    parts.add_column("Pinned references")
    from genai_graph.kg.graph_bundle import has_bundle

    for part in topology.list_partitions():
        db = topology.partition_db(part)
        pinned = topology.pinned_versions(part) if db.exists() else {}
        parts.add_row(
            part,
            "yes" if db.exists() else "-",
            "yes" if has_bundle(topology.partition_bundle_dir(part)) else "-",
            ", ".join(f"{k}@{v}" for k, v in sorted(pinned.items())) or "-",
        )
    console.print(parts)


@topology_app.command("publish-reference")
def publish_reference(
    name: Annotated[str, typer.Argument(help="Bundle name listed in graph_topology.shared (e.g. portfolio).")],
    source_db: Annotated[
        str | None,
        typer.Option("--from", help="Database to export from. Defaults to the reference database."),
    ] = None,
    version: Annotated[str | None, typer.Option("--version", help="Version label (default: today).")] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace an existing version.")] = False,
) -> None:
    """Export the tables of a configured shared bundle as a new immutable version."""
    from genai_graph.kg.topology import open_connection

    topology = _topology()
    src = source_db or str(topology.db_path(None))
    label = version or date.today().isoformat()
    with open_connection(src, read_only=True) as conn:
        manifest = topology.publish_configured(conn, name, label, source_db=src, overwrite=overwrite)
    rows = {t.name: t.rows for t in manifest.node_tables}
    console.print(f"[green]Published {name}@{label}[/green] from {src}: {rows}")


@topology_app.command("upgrade-reference")
def upgrade_reference(
    name: Annotated[str, typer.Argument(help="Reference bundle name.")],
    partitions: Annotated[
        list[str] | None, typer.Argument(help="Partitions to upgrade (all when omitted, plus the reference DB).")
    ] = None,
    version: Annotated[str, typer.Option("--version", help="Target version (default: latest).")] = "latest",
) -> None:
    """Re-pin partitions to another version of a reference bundle (explicit re-pricing)."""
    topology = _topology()
    targets: list[str | None] = list(partitions) if partitions else [*topology.list_partitions(), None]
    for part in targets:
        report = topology.upgrade_reference(part, name, version)
        console.print(
            f"{part or '<reference>'}: {name} {report.from_version or '-'} -> {report.to_version}, "
            f"removed {report.removed_nodes or '{}'}, cross edges {report.cross_edges_before} -> "
            f"{report.cross_edges_after}"
        )


@topology_app.command("export")
def export(
    partitions: Annotated[list[str] | None, typer.Argument(help="Partitions to export (all when omitted).")] = None,
) -> None:
    """Export partition databases as Parquet bundles (``<partition>/bundle``)."""
    topology = _topology()
    for part in partitions or topology.list_partitions():
        if not topology.partition_db(part).exists():
            console.print(f"[yellow]{part}: no database, skipped[/yellow]")
            continue
        manifest = topology.export_partition(part)
        total = sum(t.rows for t in manifest.node_tables)
        console.print(f"[green]{part}[/green]: {len(manifest.node_tables)} node tables, {total} nodes")


@topology_app.command("lake-sql")
def lake_sql(
    query: Annotated[str, typer.Argument(help="DuckDB SQL over the lake views (one view per graph table).")],
    partitions: Annotated[
        list[str] | None, typer.Option("--partition", "-p", help="Restrict to these partitions.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Max rows displayed.")] = 50,
) -> None:
    """Query every exported partition at once with DuckDB (``SHOW TABLES`` lists the views)."""
    topology = _topology()
    from genai_graph.kg.lake import lake_tables

    con = topology.lake(partitions)
    try:
        df = con.sql(query).df()
    except Exception as exc:
        console.print(f"[red]Lake query failed:[/red] {exc}")
        console.print(f"[dim]Views: {', '.join(lake_tables(con))}[/dim]")
        raise typer.Exit(1) from exc
    table = Table(title=f"{len(df)} row(s)")
    for col in df.columns:
        table.add_column(str(col))
    for row in df.head(limit).itertuples(index=False):
        table.add_row(*[str(v) for v in row])
    console.print(table)


@topology_app.command("assemble")
def assemble(
    target: Annotated[str | None, typer.Option("--target", help="Output database (default: single_db).")] = None,
    partitions: Annotated[
        list[str] | None, typer.Option("--partition", "-p", help="Partitions to include (default: all).")
    ] = None,
    no_export: Annotated[bool, typer.Option("--no-export", help="Use existing bundles as-is.")] = False,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace an existing target database.")] = False,
) -> None:
    """Build one single database from the reference bundles and every partition bundle."""
    topology = _topology()
    report = topology.assemble_single(target, partitions=partitions, export=not no_export, overwrite=overwrite)
    console.print(f"[green]Assembled {report.target}[/green]: {report.model_dump(exclude={'target'})}")
