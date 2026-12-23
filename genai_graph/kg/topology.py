"""Graph topology: one Ladybug database per partition, or one single database.

A *partition* is the unit of isolation of an application (an opportunity, a customer,
a project). Tables are either **partition-scoped** (owned by one partition) or
**shared** (reference data such as catalogs, taxonomies or rules, identical for every
partition). Shared tables are published once as immutable, versioned *reference
bundles* and copied into each partition database, where their version is pinned in a
``GraphMeta`` node until ``upgrade_reference`` moves it.

Two modes, chosen in config (``graph_topology``):

- ``per_partition`` — ``<partition_root>/<partition>/<partition_db_name>``. Calls without a
  partition resolve to the *reference database*, which holds only the shared bundles.
- ``single`` — every partition lives in ``single_db`` (legacy layout).

Cross-partition analytics read partition *bundles* (Parquet exports) through a DuckDB
lake, and ``assemble_single`` builds a single database from all partitions.

Example:
    ```yaml
    graph_topology:
      mode: per_partition
      partition_root: ${paths.data_root}/opportunities
      single_db: ${paths.data_root}/kg/rfq_tree.db
      reference_root: ${paths.data_root}/reference
      shared:
        - {name: portfolio, version: "2026-11-03"}
        - {name: presales_rules, version: latest}
    ```

    ```python
    from genai_graph.kg.topology import GraphTopology, use_partition

    topology = GraphTopology.from_config()
    with use_partition("alko"):
        db = topology.db_path()  # data/opportunities/alko/graph.lbdb, reference copied in
    ```
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import re
import shutil
import threading
from collections.abc import Callable, Generator
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, ParamSpec, TypeVar

from loguru import logger
from pydantic import BaseModel, Field

from genai_graph.kg.graph_bundle import (
    CypherExecutor,
    GraphBundleManifest,
    _rows,
    bundle_keys,
    dump_json,
    export_graph_bundle,
    has_bundle,
    load_graph_bundle,
    read_catalog,
)

GRAPH_META_TABLE = "GraphMeta"
_META_KEY = "meta"
_LATEST = "latest"

_CURRENT_PARTITION: ContextVar[str | None] = ContextVar("genai_graph_partition", default=None)
# Fallback for worker threads, which start with an empty context (set by `set_partition`).
_PROCESS_PARTITION: str | None = None
_MATERIALIZE_LOCK = threading.Lock()

_P = ParamSpec("_P")
_R = TypeVar("_R")


def current_partition() -> str | None:
    """Return the partition bound to the current context, else the process-wide one."""
    return _CURRENT_PARTITION.get() or _PROCESS_PARTITION


@contextlib.contextmanager
def use_partition(partition: str | None) -> Generator[str | None]:
    """Bind *partition* for the duration of the block (``None`` keeps the current one)."""
    if partition is None:
        yield current_partition()
        return
    token = _CURRENT_PARTITION.set(normalize_partition(partition))
    try:
        yield current_partition()
    finally:
        _CURRENT_PARTITION.reset(token)


def set_partition(partition: str | None) -> None:
    """Bind *partition* process-wide (one-partition CLI runs); worker threads inherit it."""
    global _PROCESS_PARTITION
    _PROCESS_PARTITION = normalize_partition(partition) if partition else None


def set_context_partition(partition: str | None) -> None:
    """Bind *partition* for the rest of the current context only (e.g. one Streamlit session thread)."""
    _CURRENT_PARTITION.set(normalize_partition(partition) if partition else None)


def bind_partition(
    param: str = "partition", *, process_wide: bool = False
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorator binding the partition from argument *param* while the function runs.

    Values that are not plain partition ids (paths, lists, empty) leave the context unchanged.
    ``process_wide`` also binds it for worker threads (single-partition CLI commands).

    Example:
        ```python
        @bind_partition("opportunity")
        def run(opportunity: str) -> None:
            resolve_db_path()  # -> data/opportunities/<opportunity>/graph.lbdb
        ```
    """

    def decorator(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                value = signature.bind_partial(*args, **kwargs).arguments.get(param)
            except TypeError:
                value = None
            if isinstance(value, list | tuple) and len(value) == 1:
                value = value[0]
            if not isinstance(value, str) or not value.strip() or "/" in value or "\\" in value:
                return fn(*args, **kwargs)
            global _PROCESS_PARTITION
            previous = _PROCESS_PARTITION
            if process_wide:
                _PROCESS_PARTITION = normalize_partition(value)
            try:
                with use_partition(value):
                    return fn(*args, **kwargs)
            finally:
                if process_wide:
                    _PROCESS_PARTITION = previous

        return wrapper

    return decorator


def normalize_partition(partition: str) -> str:
    """Canonical directory-safe partition id (``Network Rail`` -> ``network_rail``)."""
    clean = partition.strip().removeprefix("opportunity=").lower()
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    if not clean:
        raise ValueError(f"Invalid partition id: {partition!r}")
    return clean


class SharedBundleRef(BaseModel):
    """A reference bundle pinned by new partitions, and how to publish it."""

    name: str
    version: str = _LATEST
    attach: Literal["copy"] = "copy"
    node_tables: list[str] = Field(default_factory=list)
    rel_tables: list[str] | None = None
    rel_targets: list[str] = Field(default_factory=list)


class GraphTopologyConfig(BaseModel):
    """``graph_topology`` config section."""

    mode: Literal["per_partition", "single"] = "single"
    partition_key: str = "partition"
    partition_root: str = "data/partitions"
    partition_db_name: str = "graph.lbdb"
    bundle_dir_name: str = "bundle"
    single_db: str | None = None
    reference_root: str = "data/reference"
    reference_db: str | None = None
    shared: list[SharedBundleRef] = Field(default_factory=list)

    @property
    def configured(self) -> bool:
        """True when the section is present (a ``single_db`` or partition mode is set)."""
        return self.mode == "per_partition" or bool(self.single_db)


class GraphMetaRecord(BaseModel):
    """Contents of the ``GraphMeta`` node stored in every topology-managed database."""

    partition: str = ""
    topology_mode: str = ""
    reference_versions: dict[str, str] = Field(default_factory=dict)
    reference_schema: dict[str, str] = Field(default_factory=dict)
    partitions: list[str] = Field(default_factory=list)
    updated_at: str = ""


_GRAPH_META_DDL = (
    f"CREATE NODE TABLE IF NOT EXISTS {GRAPH_META_TABLE}(key STRING, partition STRING, topology_mode STRING, "
    "reference_versions STRING, reference_schema STRING, partitions STRING, updated_at STRING, PRIMARY KEY(key))"
)


def read_graph_meta(executor: CypherExecutor) -> GraphMetaRecord | None:
    """Return the ``GraphMeta`` record of a database, or None when absent."""
    import json

    if GRAPH_META_TABLE not in read_catalog(executor).nodes:
        return None
    rows = _rows(
        executor,
        f"MATCH (m:{GRAPH_META_TABLE} {{key: $k}}) RETURN m.partition, m.topology_mode, m.reference_versions, "
        "m.reference_schema, m.partitions, m.updated_at",
        {"k": _META_KEY},
    )
    if not rows:
        return None
    partition, mode, versions, schema, partitions, updated = rows[0]
    return GraphMetaRecord(
        partition=partition or "",
        topology_mode=mode or "",
        reference_versions=json.loads(versions or "{}"),
        reference_schema=json.loads(schema or "{}"),
        partitions=json.loads(partitions or "[]"),
        updated_at=updated or "",
    )


def write_graph_meta(executor: CypherExecutor, meta: GraphMetaRecord) -> None:
    """Create or replace the ``GraphMeta`` record."""
    import json

    executor.execute(_GRAPH_META_DDL)
    meta.updated_at = datetime.now(UTC).isoformat(timespec="seconds")
    executor.execute(
        f"MERGE (m:{GRAPH_META_TABLE} {{key: $k}}) SET m.partition = $p, m.topology_mode = $mode, "
        "m.reference_versions = $v, m.reference_schema = $s, m.partitions = $ps, m.updated_at = $u",
        {
            "k": _META_KEY,
            "p": meta.partition,
            "mode": meta.topology_mode,
            "v": dump_json(meta.reference_versions),
            "s": dump_json(meta.reference_schema),
            "ps": json.dumps(meta.partitions),
            "u": meta.updated_at,
        },
    )


class ReferenceUpgradeReport(BaseModel):
    """Effect of ``GraphTopology.upgrade_reference`` on one database."""

    partition: str
    bundle: str
    from_version: str
    to_version: str
    removed_nodes: dict[str, int] = Field(default_factory=dict)
    cross_edges_before: int = 0
    cross_edges_after: int = 0


class AssemblyReport(BaseModel):
    """Result of ``GraphTopology.assemble_single``."""

    target: str
    partitions: list[str]
    reference_versions: dict[str, str]
    nodes: dict[str, int] = Field(default_factory=dict)
    rels: dict[str, int] = Field(default_factory=dict)
    seconds: float = 0.0


def _open(path: str | Path, *, read_only: bool = False) -> tuple[Any, Any]:
    """Open a Ladybug database (reusing a process-wide shared one) and return (db, conn)."""
    import ladybug

    from genai_graph.kg.backend import shared_database_for
    from genai_graph.kg.connections import resolve_buffer_pool_size

    shared = shared_database_for(str(path))
    if shared is not None:
        return shared, ladybug.Connection(shared)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pool = resolve_buffer_pool_size()
    kwargs: dict[str, Any] = {"read_only": read_only}
    if isinstance(pool, int):
        kwargs["buffer_pool_size"] = pool
    db = ladybug.Database(str(path), **kwargs)
    return db, ladybug.Connection(db)


@contextlib.contextmanager
def open_connection(path: str | Path, *, read_only: bool = False) -> Generator[Any]:
    """Yield a raw ``ladybug.Connection`` on *path*, closing it afterwards."""
    db, conn = _open(path, read_only=read_only)
    try:
        yield conn
    finally:
        with contextlib.suppress(Exception):
            conn.close()
        del db


class GraphTopology:
    """Resolve, materialise and assemble partition databases from a ``GraphTopologyConfig``."""

    def __init__(self, config: GraphTopologyConfig) -> None:
        self.config = config

    @classmethod
    def from_config(cls, key: str = "graph_topology") -> GraphTopology:
        """Build from the ``graph_topology`` section of the global config."""
        from genai_tk.config_mgmt.config_mngr import global_config

        return cls(global_config().section(key, GraphTopologyConfig))

    @property
    def per_partition(self) -> bool:
        """True in ``per_partition`` mode."""
        return self.config.mode == "per_partition"

    # ── Paths ────────────────────────────────────────────────────────────────

    @property
    def partition_root(self) -> Path:
        """Directory holding one sub-directory per partition."""
        return Path(self.config.partition_root)

    @property
    def reference_root(self) -> Path:
        """Directory holding ``<bundle>/<version>/`` reference bundles."""
        return Path(self.config.reference_root)

    @property
    def reference_db(self) -> Path:
        """Database holding only the shared bundles (partition-less calls in per-partition mode)."""
        return Path(self.config.reference_db or self.reference_root / "reference.lbdb")

    @property
    def single_db(self) -> Path:
        """The single database (``single`` mode and ``assemble_single`` default target)."""
        if not self.config.single_db:
            raise ValueError("graph_topology.single_db is not configured")
        return Path(self.config.single_db)

    def partition_dir(self, partition: str) -> Path:
        """Directory of one partition."""
        return self.partition_root / normalize_partition(partition)

    def partition_db(self, partition: str) -> Path:
        """Database file of one partition."""
        return self.partition_dir(partition) / self.config.partition_db_name

    def partition_bundle_dir(self, partition: str) -> Path:
        """Parquet bundle (lake export) of one partition."""
        return self.partition_dir(partition) / self.config.bundle_dir_name

    def db_path(self, partition: str | None = None, *, materialize: bool = True) -> Path:
        """Return the database for *partition* (default: the context partition).

        In ``per_partition`` mode a missing database is created and the pinned reference
        bundles are copied into it, so every caller finds the shared tables.
        """
        if not self.per_partition:
            return self.single_db
        part = partition or current_partition()
        path = self.partition_db(part) if part else self.reference_db
        if materialize and not path.exists():
            self.materialize(part)
        return path

    def list_partitions(self) -> list[str]:
        """Partitions with a database or an exported bundle, sorted."""
        if not self.partition_root.is_dir():
            return []
        return sorted(
            p.name
            for p in self.partition_root.iterdir()
            if p.is_dir()
            and ((p / self.config.partition_db_name).exists() or has_bundle(p / self.config.bundle_dir_name))
        )

    # ── Reference bundles ────────────────────────────────────────────────────

    def bundle_versions(self, name: str) -> list[str]:
        """Published versions of a reference bundle, oldest first (by manifest date)."""
        root = self.reference_root / name
        if not root.is_dir():
            return []
        found = [(GraphBundleManifest.read(p).created_at, p.name) for p in root.iterdir() if has_bundle(p)]
        return [v for _, v in sorted(found)]

    def resolve_version(self, name: str, version: str = _LATEST) -> str:
        """Resolve ``latest`` to the newest published version of a bundle."""
        if version != _LATEST:
            return version
        versions = self.bundle_versions(name)
        if not versions:
            raise FileNotFoundError(f"No published version of reference bundle '{name}' under {self.reference_root}")
        return versions[-1]

    def reference_bundle_dir(self, name: str, version: str = _LATEST) -> Path:
        """Directory of a published reference bundle version."""
        return self.reference_root / name / self.resolve_version(name, version)

    def publish_reference(
        self,
        executor: CypherExecutor,
        name: str,
        version: str,
        *,
        node_tables: list[str],
        rel_tables: list[str] | None = None,
        rel_targets: list[str] | None = None,
        source_db: str = "",
        metadata: dict[str, str] | None = None,
        overwrite: bool = False,
    ) -> GraphBundleManifest:
        """Export shared tables of a database as an immutable reference bundle version.

        ``rel_targets`` lists node tables of *other* bundles that this bundle's edges may
        point to (e.g. rules pointing at portfolio offerings); they are not exported.
        """
        target = self.reference_root / name / version
        if has_bundle(target) and not overwrite:
            raise FileExistsError(f"Reference bundle {name}@{version} already exists at {target}")
        if target.exists():
            shutil.rmtree(target)
        return export_graph_bundle(
            executor,
            target,
            kind="reference",
            name=name,
            version=version,
            node_tables=node_tables,
            rel_targets=rel_targets or (),
            rel_tables=rel_tables,
            source_db=source_db,
            metadata=metadata,
        )

    def shared_ref(self, name: str) -> SharedBundleRef:
        """The configured reference bundle called *name*."""
        for ref in self.config.shared:
            if ref.name == name:
                return ref
        raise KeyError(f"Reference bundle '{name}' is not listed in graph_topology.shared")

    def publish_configured(
        self, executor: CypherExecutor, name: str, version: str, *, source_db: str = "", overwrite: bool = False
    ) -> GraphBundleManifest:
        """Publish a configured bundle using the tables declared in ``graph_topology.shared``."""
        ref = self.shared_ref(name)
        if not ref.node_tables:
            raise ValueError(f"graph_topology.shared[{name}].node_tables is empty — nothing to publish")
        return self.publish_reference(
            executor,
            name,
            version,
            node_tables=ref.node_tables,
            rel_tables=ref.rel_tables,
            rel_targets=ref.rel_targets,
            source_db=source_db,
            overwrite=overwrite,
        )

    def shared_tables(self, versions: dict[str, str] | None = None) -> set[str]:
        """Node and rel tables owned by the configured reference bundles."""
        tables: set[str] = set()
        for ref in self.config.shared:
            version = (versions or {}).get(ref.name, ref.version)
            with contextlib.suppress(FileNotFoundError):
                tables |= GraphBundleManifest.read(self.reference_bundle_dir(ref.name, version)).table_names
        return tables

    def shared_node_tables(self) -> set[str]:
        """Node tables owned by the configured reference bundles."""
        tables: set[str] = set()
        for ref in self.config.shared:
            with contextlib.suppress(FileNotFoundError):
                tables |= GraphBundleManifest.read(self.reference_bundle_dir(ref.name, ref.version)).node_table_names
        return tables

    # ── Materialisation and upgrades ─────────────────────────────────────────

    def ensure_references(self, executor: CypherExecutor, partition: str | None) -> GraphMetaRecord:
        """Copy every configured reference bundle missing from a database and pin its version."""
        meta = read_graph_meta(executor) or GraphMetaRecord(partition=partition or "", topology_mode=self.config.mode)
        changed = False
        for ref in self.config.shared:
            if ref.name in meta.reference_versions:
                continue
            try:
                bundle = self.reference_bundle_dir(ref.name, ref.version)
            except FileNotFoundError as exc:
                logger.warning("{} — partition {} created without it", exc, partition or "<reference>")
                continue
            load_graph_bundle(executor, bundle, mode="copy")
            manifest = GraphBundleManifest.read(bundle)
            meta.reference_versions[ref.name] = manifest.version
            meta.reference_schema[ref.name] = manifest.schema_fingerprint()
            changed = True
        if changed or read_graph_meta(executor) is None:
            write_graph_meta(executor, meta)
        return meta

    def materialize(self, partition: str | None) -> Path:
        """Create the database of *partition* (or the reference DB) with its pinned references."""
        path = self.partition_db(partition) if partition else self.reference_db
        with _MATERIALIZE_LOCK, open_connection(path) as conn:
            meta = self.ensure_references(conn, partition)
        logger.info("Materialised {} with references {}", path, meta.reference_versions)
        return path

    def pinned_versions(self, partition: str | None) -> dict[str, str]:
        """Reference versions pinned in a partition database (empty when not materialised)."""
        path = self.partition_db(partition) if partition else self.reference_db
        if not path.exists():
            return {}
        with open_connection(path, read_only=True) as conn:
            meta = read_graph_meta(conn)
        return meta.reference_versions if meta else {}

    def upgrade_reference(
        self, partition: str | None, name: str, version: str = _LATEST, *, executor: CypherExecutor | None = None
    ) -> ReferenceUpgradeReport:
        """Move a database to another version of a reference bundle.

        Rows are upserted, shared nodes absent from the new version are deleted (with
        their edges) and the bundle-internal edges are reloaded. Partition edges into
        surviving shared nodes are kept; the report counts the cross edges lost.
        """
        bundle = self.reference_bundle_dir(name, version)
        manifest = GraphBundleManifest.read(bundle)
        if executor is None:
            path = self.db_path(partition)
            with open_connection(path) as conn:
                return self.upgrade_reference(partition, name, version, executor=conn)

        meta = read_graph_meta(executor) or GraphMetaRecord(partition=partition or "", topology_mode=self.config.mode)
        report = ReferenceUpgradeReport(
            partition=partition or "",
            bundle=name,
            from_version=meta.reference_versions.get(name, ""),
            to_version=manifest.version,
        )
        catalog = read_catalog(executor)
        shared_nodes = manifest.node_table_names
        # Cross edges are partition-owned edges into this bundle; edges coming from other
        # shared bundles (e.g. rules -> offerings) are reference data, not deal data.
        other_shared = self.shared_node_tables() - shared_nodes
        cross = [
            (rel.name, pair.from_table, pair.to_table)
            for rel in catalog.rels.values()
            for pair in rel.pairs
            if pair.to_table in shared_nodes and pair.from_table not in shared_nodes | other_shared
        ]
        report.cross_edges_before = _count_edges(executor, cross)
        for rel in manifest.rel_tables:
            if rel.name in catalog.rels:
                for pair in rel.pairs:
                    executor.execute(f"MATCH (:`{pair.from_table}`)-[r:`{rel.name}`]->(:`{pair.to_table}`) DELETE r")
        for spec in manifest.node_tables:
            if spec.name not in catalog.nodes:
                continue
            keys = bundle_keys(bundle, spec.name)
            before = int(_rows(executor, f"MATCH (n:`{spec.name}`) RETURN count(n)")[0][0])
            executor.execute(
                f"MATCH (n:`{spec.name}`) WHERE NOT n.`{spec.primary_key}` IN $keys DETACH DELETE n", {"keys": keys}
            )
            after = int(_rows(executor, f"MATCH (n:`{spec.name}`) RETURN count(n)")[0][0])
            if before != after:
                report.removed_nodes[spec.name] = before - after
        load_graph_bundle(executor, bundle, mode="merge")
        report.cross_edges_after = _count_edges(executor, cross)
        meta.reference_versions[name] = manifest.version
        meta.reference_schema[name] = manifest.schema_fingerprint()
        write_graph_meta(executor, meta)
        logger.info(
            "Upgraded {} {} {} -> {} (removed {}, cross edges {} -> {})",
            partition or "<reference>",
            name,
            report.from_version or "-",
            report.to_version,
            report.removed_nodes,
            report.cross_edges_before,
            report.cross_edges_after,
        )
        return report

    # ── Lake export and single-database assembly ─────────────────────────────

    def export_partition(self, partition: str, *, executor: CypherExecutor | None = None) -> GraphBundleManifest:
        """Export a partition's own tables (and its edges into shared tables) as a Parquet bundle."""
        part = normalize_partition(partition)
        if executor is None:
            with open_connection(self.partition_db(part), read_only=True) as conn:
                return self.export_partition(part, executor=conn)
        meta = read_graph_meta(executor) or GraphMetaRecord(partition=part)
        shared = self.shared_tables(meta.reference_versions)
        out = self.partition_bundle_dir(part)
        if out.exists():
            shutil.rmtree(out)
        return export_graph_bundle(
            executor,
            out,
            kind="partition",
            name=part,
            version=datetime.now(UTC).strftime("%Y%m%dT%H%M%S"),
            exclude_tables=shared | {GRAPH_META_TABLE},
            rel_targets=shared,
            source_db=str(self.partition_db(part)),
            metadata={
                self.config.partition_key: part,
                "reference_versions": dump_json(meta.reference_versions),
            },
        )

    def assemble_single(
        self,
        target: str | Path | None = None,
        partitions: list[str] | None = None,
        *,
        export: bool = True,
        overwrite: bool = False,
    ) -> AssemblyReport:
        """Build one database holding the shared bundles once plus every partition.

        Partitions must pin the same reference versions (the shared tables exist once).
        Rows present in several partitions (content-addressed documents) are merged.
        """
        import time

        start = time.monotonic()
        parts = [normalize_partition(p) for p in (partitions or self.list_partitions())]
        if not parts:
            raise ValueError(f"No partition found under {self.partition_root}")
        target_path = Path(target) if target else self.single_db
        if target_path.exists():
            if not overwrite:
                raise FileExistsError(f"{target_path} exists — pass overwrite=True")
            _remove_db(target_path)

        manifests: list[GraphBundleManifest] = []
        for part in parts:
            if export and self.partition_db(part).exists():
                manifests.append(self.export_partition(part))
            else:
                manifests.append(GraphBundleManifest.read(self.partition_bundle_dir(part)))
        versions = _common_versions(manifests)

        report = AssemblyReport(target=str(target_path), partitions=parts, reference_versions=versions)
        with open_connection(target_path) as conn:
            for name, version in sorted(versions.items()):
                load_graph_bundle(conn, self.reference_bundle_dir(name, version), mode="copy", rebuild_indexes=False)
            for i, part in enumerate(parts):
                # The first bundle goes through bulk COPY; later ones upsert shared documents.
                loaded = load_graph_bundle(
                    conn, self.partition_bundle_dir(part), mode="copy" if i == 0 else "merge", rebuild_indexes=False
                )
                report.nodes.update(loaded.nodes)
                report.rels.update(loaded.rels)
            indexes = {i.name: i for m in manifests for i in m.indexes}
            from genai_graph.kg.graph_bundle import _create_indexes

            _create_indexes(conn, list(indexes.values()))
            write_graph_meta(
                conn,
                GraphMetaRecord(topology_mode="assembled", reference_versions=versions, partitions=parts),
            )
        report.seconds = round(time.monotonic() - start, 2)
        logger.info("Assembled {} partitions into {} in {:.1f}s", len(parts), target_path, report.seconds)
        return report

    def lake(self, partitions: list[str] | None = None) -> Any:
        """Return a DuckDB connection with one view per table over every partition bundle.

        Each view unions the partition files and adds a ``partition`` column (named after
        ``partition_key``); reference tables are exposed once from their pinned bundle.
        """
        from genai_graph.kg.lake import open_lake

        return open_lake(self, partitions)


def _count_edges(executor: CypherExecutor, pairs: list[tuple[str, str, str]]) -> int:
    total = 0
    for rel, src, dst in pairs:
        total += int(_rows(executor, f"MATCH (:`{src}`)-[r:`{rel}`]->(:`{dst}`) RETURN count(r)")[0][0])
    return total


def _common_versions(manifests: list[GraphBundleManifest]) -> dict[str, str]:
    import json

    versions: dict[str, str] = {}
    for manifest in manifests:
        pinned = json.loads(manifest.metadata.get("reference_versions", "{}"))
        for name, version in pinned.items():
            if versions.setdefault(name, version) != version:
                raise ValueError(
                    f"Partitions pin different versions of '{name}' ({versions[name]} vs {version}); "
                    "run upgrade_reference first"
                )
    return versions


def _remove_db(path: Path) -> None:
    for candidate in (path, path.with_name(path.name + ".wal")):
        if candidate.is_dir():
            shutil.rmtree(candidate)
        elif candidate.exists():
            candidate.unlink()


def resolve_topology_db(partition: str | None = None) -> str | None:
    """Return the topology database for *partition*, or None when no topology is configured."""
    try:
        topology = GraphTopology.from_config()
    except Exception as exc:
        logger.debug("graph_topology unavailable: {}", exc)
        return None
    if not topology.config.configured:
        return None
    return str(topology.db_path(partition))
