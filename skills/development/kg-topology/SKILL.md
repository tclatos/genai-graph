---
name: kg-topology
description: Work on genai-graph graph topology — one Ladybug database per partition vs one single database, versioned Parquet reference bundles pinned per partition (GraphMeta), upgrade_reference, partition binding (use_partition / bind_partition / --partition), the DuckDB Parquet lake and assemble_single. Use when adding a partitioned app, changing resolve_db_path routing, publishing or upgrading shared tables, or querying across partitions.
---

# Graph Topology & Partitioning

## Read First

- `docs/design/09_graph_topology_and_partitioning.md` — design, invariants, lifecycle
- `notebooks/04_graph_topology_and_partitioning.ipynb` — runnable walkthrough (tmp dir, no keys)
- `genai_graph/kg/topology.py` — `GraphTopologyConfig`, `GraphTopology`, partition ContextVar, `GraphMeta`
- `genai_graph/kg/graph_bundle.py` — Parquet bundle export/load (`GraphBundleManifest`)
- `genai_graph/kg/lake.py` — DuckDB views over bundles (`open_lake`, `lake_tables`)
- `genai_graph/core/commands_topology.py` — `cli graph topology …`
- `tests/integration_tests/test_graph_topology.py` — behaviour reference

## Configuration

```yaml
graph_topology:
  mode: per_partition            # or: single (legacy, one DB)
  partition_key: opportunity_id  # column name in lake views
  partition_root: ${paths.data_root}/opportunities   # <root>/<p>/graph.lbdb, bundle/
  reference_root: ${paths.data_root}/reference       # <root>/<bundle>/<version>/, reference.lbdb
  single_db: ${paths.data_root}/kg/rfq_tree.db
  shared:                        # loaded in order: a bundle may point at tables of earlier ones
    - name: portfolio
      version: latest            # version pinned by NEW partitions only
      node_tables: [ServiceOffering, GroupedRU]
    - name: presales_rules
      node_tables: [PresalesRule]
      rel_targets: [ServiceOffering, GroupedRU]   # shared tables its edges may point at
```

No section (or `mode: single`) → `resolve_db_path` behaves exactly as before.

## Invariants

1. **Shared data is immutable per version.** Publish a new version (`publish_reference` /
   `cli graph topology publish-reference`); never edit shared tables inside a partition DB.
2. **Pinned by default.** A partition keeps the versions recorded in its `GraphMeta` node until an
   explicit `upgrade_reference(partition, name, version)`. The upgrade report lists removed
   shared nodes and the partition edges lost with them.
3. **Edges go partition → shared only.** `GraphNode.scope` (`partition` / `shared`) is validated;
   a shared table pointing at partition data cannot be published.
4. **One copy of shared tables in a single DB.** `assemble_single()` refuses partitions pinning
   different versions — upgrade first.
5. **Partition-less calls hit `reference.lbdb`** (authoring of shared data, catalogue lookups).
   Cross-partition reads must iterate `list_partitions()` or use the lake — never assume one DB.

## Partition binding

```python
from genai_graph.kg.topology import bind_partition, use_partition, set_context_partition

with use_partition("alko"):            # ContextVar; resolve_db_path() -> partitions/alko/graph.lbdb
    ...

@bind_partition("opportunity", process_wide=True)   # CLI commands: bind from an argument
def run(opportunity: str) -> None: ...

set_context_partition(opp)             # Streamlit: per-session binding
```

Names are normalised (`"Network Rail"` → `network_rail`); path-like values are ignored.
Every `cli graph` command accepts `--partition P`.

## Common tasks

| Task | How |
|---|---|
| status | `cli graph topology status` / `topology.pinned_versions(p)` |
| publish shared tables | `cli graph topology publish-reference <name> --version V` |
| upgrade one partition | `cli graph topology upgrade-reference <name> <partition> [--version V]` |
| cross-partition SQL | `topology.export_partition(p)` then `topology.lake().sql(...)` / `cli graph topology lake-sql` |
| one DB from all | `topology.assemble_single(target, overwrite=True)` / `cli graph topology assemble` |

## Pitfalls

- Ladybug can't open the same file twice in one process: close a connection before
  `export_partition`/`upgrade_reference` on the same DB, or pass `executor=` to reuse it.
- Long-lived caches of a backend (e.g. `lru_cache` on a `_get_backend()`) pin the first DB
  resolved — clear them when the partition changes.
- Lake views exist only for tables with rows in at least one bundle; rel views expose
  `from_table`, `to_table`, `"from"`, `"to"` (quote the reserved names in SQL).

## Complements

- `kg-cli` (command group), `kg-document-graph` (outline cache shared across partitions via
  `paths.outline_cache_dir`), genai-tk `configuration`.
