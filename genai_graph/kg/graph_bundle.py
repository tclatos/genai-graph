"""Portable Parquet bundles of Ladybug tables: export, load and merge.

A *graph bundle* is a directory holding one Parquet file per node table and per
``(rel table, from, to)`` pair, plus a ``manifest.json`` that records the DDL of every
table, row counts and the index definitions to rebuild. Bundles are read straight from
the database catalog (``show_tables`` / ``table_info`` / ``show_connection``), so they
work for any schema without a ``GraphSchema`` object.

Bundles back three features of the graph topology (see ``genai_graph.kg.topology``):

- **Reference bundles** — immutable, versioned shared data (catalogs, taxonomies, rules)
  copied into every partition database and pinned there.
- **Partition bundles** — a partition's own tables, the unit of the cross-partition
  Parquet lake and of ``assemble_single``.
- **Assembly** — the union of several bundles loaded into one database.

Example:
    ```python
    import ladybug as lb

    from genai_graph.kg.graph_bundle import export_graph_bundle, load_graph_bundle

    src = lb.Connection(lb.Database("big.lbdb", read_only=True))
    export_graph_bundle(
        src,
        "ref/portfolio/v1",
        kind="reference",
        name="portfolio",
        version="v1",
        node_tables=["ServiceOffering", "GroupedRU"],
    )
    dst = lb.Connection(lb.Database("deal.lbdb"))
    load_graph_bundle(dst, "ref/portfolio/v1")
    ```
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from loguru import logger
from pydantic import BaseModel, Field

MANIFEST_FILE = "manifest.json"

BundleKind = Literal["reference", "partition", "assembly"]


class CypherExecutor(Protocol):
    """Anything that runs Cypher: a ``ladybug.Connection`` or a ``KgBackend``."""

    def execute(self, query: str, parameters: dict[str, Any] | None = ...) -> Any: ...


class BundleColumn(BaseModel):
    """One column of a node or rel table."""

    name: str
    type: str


class BundleNodeTable(BaseModel):
    """A node table stored in a bundle."""

    name: str
    primary_key: str
    columns: list[BundleColumn]
    file: str
    rows: int = 0

    def ddl(self) -> str:
        """Return the ``CREATE NODE TABLE IF NOT EXISTS`` statement for this table."""
        cols = ", ".join(f"`{c.name}` {c.type}" for c in self.columns)
        return f"CREATE NODE TABLE IF NOT EXISTS `{self.name}`({cols}, PRIMARY KEY(`{self.primary_key}`))"


class BundleRelPair(BaseModel):
    """One ``FROM a TO b`` pair of a rel table and the file holding its edges."""

    from_table: str
    to_table: str
    file: str
    rows: int = 0


class BundleRelTable(BaseModel):
    """A rel table stored in a bundle, possibly with several endpoint pairs."""

    name: str
    columns: list[BundleColumn] = Field(default_factory=list)
    pairs: list[BundleRelPair] = Field(default_factory=list)

    def ddl(self) -> str:
        """Return the ``CREATE REL TABLE IF NOT EXISTS`` statement for this table."""
        parts = [f"FROM `{p.from_table}` TO `{p.to_table}`" for p in self.pairs]
        parts += [f"`{c.name}` {c.type}" for c in self.columns]
        return f"CREATE REL TABLE IF NOT EXISTS `{self.name}`({', '.join(parts)})"


class BundleIndex(BaseModel):
    """A secondary index (FTS / HNSW) to rebuild after loading."""

    table: str
    name: str
    index_type: str
    definition: str


class GraphBundleManifest(BaseModel):
    """Manifest of a graph bundle directory."""

    kind: BundleKind
    name: str
    version: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    source_db: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)
    node_tables: list[BundleNodeTable] = Field(default_factory=list)
    rel_tables: list[BundleRelTable] = Field(default_factory=list)
    indexes: list[BundleIndex] = Field(default_factory=list)

    @property
    def table_names(self) -> set[str]:
        """Names of every node and rel table in the bundle."""
        return {t.name for t in self.node_tables} | {r.name for r in self.rel_tables}

    @property
    def node_table_names(self) -> set[str]:
        """Names of the node tables in the bundle."""
        return {t.name for t in self.node_tables}

    def schema_fingerprint(self) -> str:
        """Hash of the table DDL, independent of the data."""
        ddl = sorted(t.ddl() for t in self.node_tables) + sorted(r.ddl() for r in self.rel_tables)
        return hashlib.sha256("\n".join(ddl).encode()).hexdigest()[:16]

    def write(self, bundle_dir: str | Path) -> Path:
        """Write the manifest into *bundle_dir* and return its path."""
        path = Path(bundle_dir) / MANIFEST_FILE
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def read(cls, bundle_dir: str | Path) -> GraphBundleManifest:
        """Read the manifest of *bundle_dir*."""
        return cls.model_validate_json((Path(bundle_dir) / MANIFEST_FILE).read_text(encoding="utf-8"))


class BundleLoadReport(BaseModel):
    """Rows loaded per table by ``load_graph_bundle``."""

    bundle: str
    nodes: dict[str, int] = Field(default_factory=dict)
    rels: dict[str, int] = Field(default_factory=dict)
    indexes_created: list[str] = Field(default_factory=list)


def has_bundle(bundle_dir: str | Path) -> bool:
    """Return True when *bundle_dir* holds a bundle manifest."""
    return (Path(bundle_dir) / MANIFEST_FILE).is_file()


def _rows(executor: CypherExecutor, query: str, parameters: dict[str, Any] | None = None) -> list[list[Any]]:
    result = executor.execute(query, parameters or {})
    if isinstance(result, list):
        result = result[-1]
    rows: list[list[Any]] = []
    while result.has_next():
        rows.append(list(result.get_next()))
    return rows


def _scalar(executor: CypherExecutor, query: str, parameters: dict[str, Any] | None = None) -> Any:
    rows = _rows(executor, query, parameters)
    return rows[0][0] if rows else None


def _q(name: str) -> str:
    return f"`{name}`"


def _lit(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "\\'") + "'"


class CatalogTables(BaseModel):
    """Node and rel table definitions read from a live database catalog."""

    nodes: dict[str, BundleNodeTable] = Field(default_factory=dict)
    rels: dict[str, BundleRelTable] = Field(default_factory=dict)


def read_catalog(executor: CypherExecutor) -> CatalogTables:
    """Describe every node and rel table of a database (files left empty)."""
    catalog = CatalogTables()
    for _tid, name, kind, *_ in _rows(executor, "CALL show_tables() RETURN *"):
        info = _rows(executor, f"CALL table_info('{name}') RETURN *")
        if kind == "NODE":
            # table_info: property id, name, type, default expression, primary key
            cols = [BundleColumn(name=r[1], type=r[2]) for r in info]
            pk = next(r[1] for r in info if r[4])
            catalog.nodes[name] = BundleNodeTable(name=name, primary_key=pk, columns=cols, file="")
        elif kind == "REL":
            cols = [BundleColumn(name=r[1], type=r[2]) for r in info]
            pairs = [
                BundleRelPair(from_table=r[0], to_table=r[1], file="")
                for r in _rows(executor, f"CALL show_connection('{name}') RETURN *")
            ]
            catalog.rels[name] = BundleRelTable(name=name, columns=cols, pairs=pairs)
    return catalog


def read_indexes(executor: CypherExecutor) -> list[BundleIndex]:
    """Return the FTS / vector index definitions (primary-key indexes excluded)."""
    try:
        rows = _rows(executor, "CALL SHOW_INDEXES() RETURN *")
    except Exception as exc:
        logger.debug("SHOW_INDEXES unavailable: {}", exc)
        return []
    # table_name, index_name, index_type, property_names, extension_loaded, index_definition
    return [
        BundleIndex(table=r[0], name=r[1], index_type=str(r[2]), definition=str(r[5]))
        for r in rows
        if str(r[2]).upper() != "HASH" and r[5]
    ]


def export_graph_bundle(
    executor: CypherExecutor,
    bundle_dir: str | Path,
    *,
    kind: BundleKind,
    name: str,
    version: str,
    node_tables: Iterable[str] | None = None,
    exclude_tables: Iterable[str] = (),
    rel_targets: Iterable[str] = (),
    rel_tables: Iterable[str] | None = None,
    source_db: str = "",
    metadata: dict[str, str] | None = None,
) -> GraphBundleManifest:
    """Export tables of a database into a Parquet bundle.

    A rel pair is exported when its source table is exported and its target table is
    either exported or listed in *rel_targets* (edges into shared tables owned by a
    reference bundle).

    Args:
        executor: Connection on the source database.
        bundle_dir: Output directory (created; existing Parquet files are overwritten).
        kind: Bundle kind recorded in the manifest.
        name: Bundle name (e.g. ``portfolio`` or a partition id).
        version: Bundle version label.
        node_tables: Node tables to export; all except *exclude_tables* when omitted.
        exclude_tables: Node and rel tables never exported.
        rel_targets: Extra node tables that exported edges may point to.
        rel_tables: Restrict exported rel tables; all eligible when omitted.
        source_db: Source database path recorded in the manifest.
        metadata: Free-form string metadata recorded in the manifest.

    Returns:
        The written manifest.
    """
    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)
    catalog = read_catalog(executor)
    excluded = set(exclude_tables)
    wanted_nodes = set(node_tables) if node_tables is not None else set(catalog.nodes)
    wanted_nodes -= excluded
    missing = wanted_nodes - set(catalog.nodes)
    if missing:
        logger.warning("Bundle {}: node tables absent from the database: {}", name, sorted(missing))
    wanted_nodes &= set(catalog.nodes)
    targets = wanted_nodes | set(rel_targets)
    wanted_rels = (set(rel_tables) if rel_tables is not None else set(catalog.rels)) - excluded

    manifest = GraphBundleManifest(kind=kind, name=name, version=version, source_db=source_db, metadata=metadata or {})
    for table_name in sorted(wanted_nodes):
        spec = catalog.nodes[table_name]
        file = f"nodes_{table_name}.parquet"
        projection = ", ".join(f"n.{_q(c.name)} AS {_q(c.name)}" for c in spec.columns)
        executor.execute(f"COPY (MATCH (n:{_q(table_name)}) RETURN {projection}) TO {_lit(out / file)}")
        rows = int(_scalar(executor, f"MATCH (n:{_q(table_name)}) RETURN count(n)") or 0)
        manifest.node_tables.append(spec.model_copy(update={"file": file, "rows": rows}))

    for rel_name in sorted(wanted_rels):
        spec = catalog.rels[rel_name]
        pairs: list[BundleRelPair] = []
        for pair in spec.pairs:
            if pair.from_table not in wanted_nodes or pair.to_table not in targets:
                continue
            src_pk = catalog.nodes[pair.from_table].primary_key
            dst_pk = catalog.nodes[pair.to_table].primary_key
            file = f"edges_{rel_name}__{pair.from_table}__{pair.to_table}.parquet"
            projection = ", ".join(
                [f"a.{_q(src_pk)} AS `from`", f"b.{_q(dst_pk)} AS `to`"]
                + [f"r.{_q(c.name)} AS {_q(c.name)}" for c in spec.columns]
            )
            match = f"MATCH (a:{_q(pair.from_table)})-[r:{_q(rel_name)}]->(b:{_q(pair.to_table)})"
            executor.execute(f"COPY ({match} RETURN {projection}) TO {_lit(out / file)}")
            rows = int(_scalar(executor, f"{match} RETURN count(r)") or 0)
            pairs.append(pair.model_copy(update={"file": file, "rows": rows}))
        if pairs:
            manifest.rel_tables.append(spec.model_copy(update={"pairs": pairs}))

    exported = manifest.node_table_names
    manifest.indexes = [i for i in read_indexes(executor) if i.table in exported]
    manifest.write(out)
    logger.info(
        "Exported {} bundle {}@{}: {} node tables, {} rel tables -> {}",
        kind,
        name,
        version,
        len(manifest.node_tables),
        len(manifest.rel_tables),
        out,
    )
    return manifest


def _existing_columns(executor: CypherExecutor, table: str) -> dict[str, str]:
    return {r[1]: r[2] for r in _rows(executor, f"CALL table_info('{table}') RETURN *")}


def _existing_pairs(executor: CypherExecutor, rel: str) -> set[tuple[str, str]]:
    return {(r[0], r[1]) for r in _rows(executor, f"CALL show_connection('{rel}') RETURN *")}


def ensure_bundle_tables(executor: CypherExecutor, manifest: GraphBundleManifest) -> None:
    """Create missing tables, columns and rel pairs declared by *manifest*."""
    catalog = read_catalog(executor)
    for spec in manifest.node_tables:
        if spec.name not in catalog.nodes:
            executor.execute(spec.ddl())
            continue
        have = _existing_columns(executor, spec.name)
        for col in spec.columns:
            if col.name not in have:
                executor.execute(f"ALTER TABLE {_q(spec.name)} ADD {_q(col.name)} {col.type}")
    for spec in manifest.rel_tables:
        if spec.name not in catalog.rels:
            executor.execute(spec.ddl())
            continue
        have = _existing_columns(executor, spec.name)
        for col in spec.columns:
            if col.name not in have:
                executor.execute(f"ALTER TABLE {_q(spec.name)} ADD {_q(col.name)} {col.type}")
        pairs = _existing_pairs(executor, spec.name)
        for pair in spec.pairs:
            if (pair.from_table, pair.to_table) not in pairs:
                executor.execute(f"ALTER TABLE {_q(spec.name)} ADD FROM {_q(pair.from_table)} TO {_q(pair.to_table)}")


def _merge_nodes(executor: CypherExecutor, spec: BundleNodeTable, path: Path) -> None:
    sets = ", ".join(f"n.{_q(c.name)} = {_q(c.name)}" for c in spec.columns if c.name != spec.primary_key)
    query = f"LOAD FROM {_lit(path)} MERGE (n:{_q(spec.name)} {{{_q(spec.primary_key)}: {_q(spec.primary_key)}}})"
    executor.execute(query + (f" SET {sets}" if sets else ""))


def _merge_edges(
    executor: CypherExecutor, rel: BundleRelTable, pair: BundleRelPair, path: Path, pks: dict[str, str]
) -> None:
    sets = ", ".join(f"r.{_q(c.name)} = {_q(c.name)}" for c in rel.columns)
    query = (
        f"LOAD FROM {_lit(path)} "
        f"MATCH (a:{_q(pair.from_table)} {{{_q(pks[pair.from_table])}: `from`}}), "
        f"(b:{_q(pair.to_table)} {{{_q(pks[pair.to_table])}: `to`}}) "
        f"MERGE (a)-[r:{_q(rel.name)}]->(b)"
    )
    executor.execute(query + (f" SET {sets}" if sets else ""))


def load_graph_bundle(
    executor: CypherExecutor,
    bundle_dir: str | Path,
    *,
    mode: Literal["copy", "merge"] = "copy",
    rebuild_indexes: bool = True,
) -> BundleLoadReport:
    """Load a bundle into a database, creating its tables when missing.

    ``copy`` uses the bulk ``COPY FROM`` path for empty tables and falls back to an
    idempotent ``MERGE`` otherwise (or when an edge endpoint is missing). ``merge``
    always upserts, which makes loading the same rows from several bundles safe.

    Args:
        executor: Connection on the target database (read-write).
        bundle_dir: Bundle directory with a manifest.
        mode: ``copy`` (bulk when possible) or ``merge`` (always upsert).
        rebuild_indexes: Recreate the FTS / vector indexes recorded in the manifest.

    Returns:
        Rows present per loaded table after the load.
    """
    root = Path(bundle_dir)
    manifest = GraphBundleManifest.read(root)
    ensure_bundle_tables(executor, manifest)
    # Bulk COPY / MERGE invalidate FTS indexes bound to the old offsets: drop them first.
    dropped = _drop_indexes(executor, manifest) if rebuild_indexes else []
    report = BundleLoadReport(bundle=f"{manifest.name}@{manifest.version}")
    pks = {t.name: t.primary_key for t in read_catalog(executor).nodes.values()}

    for spec in manifest.node_tables:
        path = root / spec.file
        if spec.rows == 0 or not path.exists():
            continue
        count = int(_scalar(executor, f"MATCH (n:{_q(spec.name)}) RETURN count(n)") or 0)
        if mode == "copy" and count == 0:
            cols = ", ".join(_q(c.name) for c in spec.columns)
            executor.execute(f"COPY {_q(spec.name)}({cols}) FROM {_lit(path)}")
        else:
            _merge_nodes(executor, spec, path)
        report.nodes[spec.name] = int(_scalar(executor, f"MATCH (n:{_q(spec.name)}) RETURN count(n)") or 0)

    for rel in manifest.rel_tables:
        for pair in rel.pairs:
            path = root / pair.file
            if pair.rows == 0 or not path.exists():
                continue
            match = f"MATCH (:{_q(pair.from_table)})-[r:{_q(rel.name)}]->(:{_q(pair.to_table)})"
            count = int(_scalar(executor, f"{match} RETURN count(r)") or 0)
            copied = False
            if mode == "copy" and count == 0:
                try:
                    executor.execute(
                        f"COPY {_q(rel.name)} FROM {_lit(path)} (from='{pair.from_table}', to='{pair.to_table}')"
                    )
                    copied = True
                except Exception as exc:
                    logger.debug("COPY {} {}->{} failed, merging: {}", rel.name, pair.from_table, pair.to_table, exc)
            if not copied:
                _merge_edges(executor, rel, pair, path, pks)
            key = f"{rel.name}:{pair.from_table}->{pair.to_table}"
            report.rels[key] = int(_scalar(executor, f"{match} RETURN count(r)") or 0)

    if rebuild_indexes:
        wanted = {i.name: i for i in manifest.indexes} | {i.name: i for i in dropped}
        report.indexes_created = _create_indexes(executor, list(wanted.values()))
    logger.info("Loaded bundle {} ({} node tables, {} rel pairs)", report.bundle, len(report.nodes), len(report.rels))
    return report


def _load_index_extensions(executor: CypherExecutor) -> None:
    for ext in ("fts", "vector"):
        try:
            executor.execute(f"LOAD {ext}")
        except Exception as exc:
            logger.debug("LOAD {} skipped: {}", ext, exc)


def _drop_indexes(executor: CypherExecutor, manifest: GraphBundleManifest) -> list[BundleIndex]:
    _load_index_extensions(executor)
    tables = manifest.node_table_names
    dropped: list[BundleIndex] = []
    for index in read_indexes(executor):
        if index.table not in tables:
            continue
        drop = "DROP_FTS_INDEX" if index.index_type.upper() == "FTS" else "DROP_VECTOR_INDEX"
        executor.execute(f"CALL {drop}('{index.table}', '{index.name}')")
        dropped.append(index)
    return dropped


def _create_indexes(executor: CypherExecutor, indexes: list[BundleIndex]) -> list[str]:
    if not indexes:
        return []
    _load_index_extensions(executor)
    present = {i.name for i in read_indexes(executor)}
    created: list[str] = []
    for index in indexes:
        if index.name in present:
            continue
        try:
            executor.execute(index.definition.rstrip(";"))
            created.append(index.name)
        except Exception as exc:
            logger.warning("Could not rebuild index {} on {}: {}", index.name, index.table, exc)
    return created


def bundle_keys(bundle_dir: str | Path, table: str) -> list[str]:
    """Return the primary-key values of *table* in a bundle (empty when absent)."""
    import pyarrow.parquet as pq

    manifest = GraphBundleManifest.read(bundle_dir)
    spec = next((t for t in manifest.node_tables if t.name == table), None)
    path = Path(bundle_dir) / spec.file if spec else None
    if spec is None or path is None or not path.exists():
        return []
    return [str(v) for v in pq.read_table(path, columns=[spec.primary_key]).column(0).to_pylist()]


def bundle_digest(bundle_dir: str | Path) -> str:
    """Content hash of a bundle's Parquet files (order-independent of write time)."""
    manifest = GraphBundleManifest.read(bundle_dir)
    digest = hashlib.sha256()
    files = sorted([t.file for t in manifest.node_tables] + [p.file for r in manifest.rel_tables for p in r.pairs])
    for file in files:
        path = Path(bundle_dir) / file
        if path.exists():
            digest.update(file.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def manifest_summary(manifest: GraphBundleManifest) -> dict[str, int]:
    """Row counts per node table and per rel table (all pairs summed)."""
    summary = {t.name: t.rows for t in manifest.node_tables}
    summary.update({r.name: sum(p.rows for p in r.pairs) for r in manifest.rel_tables})
    return summary


def dump_json(data: dict[str, Any]) -> str:
    """Stable JSON used for GraphMeta string columns."""
    return json.dumps(data, sort_keys=True, ensure_ascii=False)
