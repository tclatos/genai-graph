"""Cross-partition Parquet lake over partition bundles, queried with DuckDB.

Each node or rel table found in at least one partition bundle becomes a DuckDB view that
unions the partition files (``UNION ALL BY NAME``, so schema drift between partitions is
tolerated) and adds the partition key column. Rel views also carry ``from_table`` and
``to_table``. Reference tables are exposed once, from the reference bundle version pinned
by the partitions (the configured version when partitions disagree).

Example:
    ```python
    from genai_graph.kg.topology import GraphTopology

    lake = GraphTopology.from_config().lake()
    lake.sql("SELECT partition, count(*) FROM LineItem GROUP BY ALL").show()
    lake.sql("SELECT * FROM PRICED_BY p JOIN GroupedRU g ON p.\\"to\\" = g.grouped_ru").df()
    ```
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from genai_graph.kg.graph_bundle import GraphBundleManifest, has_bundle

if TYPE_CHECKING:
    from genai_graph.kg.topology import GraphTopology


def _sql_str(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def open_lake(topology: GraphTopology, partitions: list[str] | None = None) -> Any:
    """Return an in-memory DuckDB connection with one view per table of the lake.

    Args:
        topology: Topology locating the partition bundles and reference bundles.
        partitions: Restrict to these partitions (all exported partitions when omitted).

    Returns:
        A ``duckdb.DuckDBPyConnection``; views are named after the graph tables.
    """
    import duckdb

    from genai_graph.kg.topology import normalize_partition

    key = topology.config.partition_key
    parts = [normalize_partition(p) for p in (partitions or topology.list_partitions())]
    node_sources: dict[str, list[str]] = defaultdict(list)
    rel_sources: dict[str, list[str]] = defaultdict(list)
    pinned: dict[str, set[str]] = defaultdict(set)

    for part in parts:
        bundle = topology.partition_bundle_dir(part)
        if not has_bundle(bundle):
            logger.warning("Lake: partition {} has no exported bundle ({}); skipped", part, bundle)
            continue
        manifest = GraphBundleManifest.read(bundle)
        for name, version in json.loads(manifest.metadata.get("reference_versions", "{}")).items():
            pinned[name].add(version)
        tag = f"{_sql_str(part)} AS {_ident(key)}"
        for table in manifest.node_tables:
            if (bundle / table.file).exists() and table.rows:
                node_sources[table.name].append(f"SELECT {tag}, * FROM read_parquet({_sql_str(bundle / table.file)})")
        for rel in manifest.rel_tables:
            for pair in rel.pairs:
                if (bundle / pair.file).exists() and pair.rows:
                    rel_sources[rel.name].append(
                        f"SELECT {tag}, {_sql_str(pair.from_table)} AS from_table, {_sql_str(pair.to_table)} AS "
                        f"to_table, * FROM read_parquet({_sql_str(bundle / pair.file)})"
                    )

    reference: dict[str, list[str]] = defaultdict(list)
    for ref in topology.config.shared:
        versions = pinned.get(ref.name) or set()
        version = next(iter(versions)) if len(versions) == 1 else ref.version
        if len(versions) > 1:
            logger.warning("Lake: partitions pin several {} versions {}; using {}", ref.name, versions, version)
        try:
            bundle = topology.reference_bundle_dir(ref.name, version)
        except FileNotFoundError:
            continue
        manifest = GraphBundleManifest.read(bundle)
        for table in manifest.node_tables:
            if (bundle / table.file).exists() and table.rows:
                reference[table.name].append(f"SELECT * FROM read_parquet({_sql_str(bundle / table.file)})")
        for rel in manifest.rel_tables:
            for pair in rel.pairs:
                if (bundle / pair.file).exists() and pair.rows:
                    reference[rel.name].append(
                        f"SELECT {_sql_str(pair.from_table)} AS from_table, {_sql_str(pair.to_table)} AS to_table, "
                        f"* FROM read_parquet({_sql_str(bundle / pair.file)})"
                    )

    con = duckdb.connect()
    for name, selects in {**node_sources, **rel_sources}.items():
        con.execute(f"CREATE OR REPLACE VIEW {_ident(name)} AS {' UNION ALL BY NAME '.join(selects)}")
    for name, selects in reference.items():
        if name in node_sources or name in rel_sources:
            continue
        con.execute(f"CREATE OR REPLACE VIEW {_ident(name)} AS {' UNION ALL BY NAME '.join(selects)}")
    logger.debug("Lake: {} partitions, {} views", len(parts), len(node_sources) + len(rel_sources) + len(reference))
    return con


def lake_tables(con: Any) -> list[str]:
    """Names of the views of a lake connection."""
    return [r[0] for r in con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal ORDER BY 1").fetchall()]
