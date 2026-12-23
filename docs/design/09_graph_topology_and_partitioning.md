# 09 — Graph Topology: Partition Databases, Shared Reference Bundles and the Deal Lake

**Status**: implemented (phases 0–2 of the
[modular graph database study](../studies/modular_graph_database_partitioning.md)) — 2026-12-23
**Code**: [topology.py](../../genai_graph/kg/topology.py), [graph_bundle.py](../../genai_graph/kg/graph_bundle.py),
[lake.py](../../genai_graph/kg/lake.py), [commands_topology.py](../../genai_graph/core/commands_topology.py)
**First consumer**: rfq-analyst (one graph database per opportunity)

---

## 1. Why

One Ladybug file used to be both the store of record and the query engine for every
opportunity. The *topology* layer separates three concerns:

| Concern | Storage | Owner |
|---|---|---|
| **Partition data** (one opportunity / customer / project) | its own database `<partition_root>/<p>/graph.lbdb` | the pipeline of that partition (single writer) |
| **Shared reference data** (catalogues, taxonomies, rules) | immutable, versioned Parquet *reference bundles* `<reference_root>/<name>/<version>/` | the authoring tool (portfolio load, rule studio) |
| **Cross-partition analytics** | Parquet *partition bundles* `<partition_root>/<p>/bundle/` read by DuckDB (the *lake*) | derived, rebuilt by `export_partition` |

A database is a disposable materialisation: partition bundle (optional) plus the pinned reference
bundles. The same pipeline code runs in both modes.

## 2. Modes

```yaml
graph_topology:
  mode: per_partition          # per_partition | single
  partition_key: opportunity_id
  partition_root: ${paths.data_root}/opportunities
  single_db: ${paths.data_root}/kg/rfq_tree.db
  reference_root: ${paths.data_root}/reference
  shared:
    - name: portfolio
      version: latest          # or a pinned version, e.g. "2026-11-03"
      node_tables: [PortfolioPillar, BusinessLine, ServiceDomain, ServiceOffering, GroupedRU]
    - name: presales_rules
      version: latest
      node_tables: [PresalesRule]
      rel_targets: [ServiceOffering, GroupedRU, PortfolioPillar]
```

`GraphTopologyConfig` is read with `global_config().section("graph_topology", ...)`. An absent
section means *not configured*, and `resolve_db_path` keeps its legacy behaviour.

| Mode | `db_path(partition)` | `db_path(None)` |
|---|---|---|
| `per_partition` | `<partition_root>/<p>/graph.lbdb`; created on first use with the pinned references copied in | the **reference database** `<reference_root>/reference.lbdb` (shared tables only: authoring, catalogue search) |
| `single` | `single_db` | `single_db` |

## 3. Binding the partition

Most of the code resolves its database through `resolve_db_path(db_path, profile, partition=None)`
(and `find_docgraph_db_path`). When no explicit partition is passed, `current_partition()` is used.
It has two layers:

1. a `ContextVar`: `use_partition(p)` (context manager), `set_context_partition(p)` (Streamlit
   sessions, one per script run);
2. a process-wide fallback: `set_partition(p)`, used because worker threads (Prefect task
   runners, thread pools) start with an empty context.

The `bind_partition(param="partition", *, process_wide=False)` decorator binds the value of a named
argument (a 1-element list is unwrapped; values containing a path separator are ignored, so a
source path never becomes a partition). `cli graph … --partition p` and the rfq CLI commands
taking an `opportunity` argument use it.

```python
from genai_graph.kg.topology import GraphTopology, bind_partition, use_partition

@bind_partition("opportunity")
def price(opportunity: str) -> None:
    db = resolve_db_path(None)        # -> data/opportunities/<opportunity>/graph.lbdb

with use_partition("alko"):
    GraphTopology.from_config().db_path()
```

## 4. Scope-aware schema

`GraphNode.scope: Literal["partition", "shared"]` (default `partition`). Schema validation rejects
edges **from shared to partition** tables: a shared table must never be edited per partition, so
any link to partition data is owned by the partition (for example `Requirement
-[:REQUESTS_SERVICE]-> ServiceOffering`, `LineItem -[:PRICED_BY]-> GroupedRU`,
`PriceQuote -[:GOVERNED_BY]-> PresalesRule`). Provenance that would point the other way is
stored as keys on the shared node. rfq-analyst's `PresalesRule.mined_from_json` replaced the
`MINED_FROM` edge for that reason.

## 5. Reference bundles

A bundle is a directory of Parquet files plus `manifest.json`: node tables (columns, primary key,
rows), rel tables (one file per FROM/TO pair), index definitions (FTS, HNSW) and a content digest.

| Operation | API / CLI | Effect |
|---|---|---|
| publish | `publish_configured(executor, name, version)` · `cli graph topology publish-reference NAME [--from DB] [--version]` | exports the configured `node_tables` (+ edges among them and toward `rel_targets`) to `<reference_root>/<name>/<version>/`; existing versions are immutable unless `--overwrite` |
| pin | automatic on materialisation | `ensure_references` copies each missing bundle (in config order) and records it in the `GraphMeta` node (`reference_versions`) |
| upgrade | `upgrade_reference(partition, name, version)` · `cli graph topology upgrade-reference NAME [P...]` | upserts the new rows, deletes shared nodes absent from the new version, reloads bundle-internal edges and indexes; partition→shared edges into surviving nodes are kept and the report counts the lost ones; updates `GraphMeta` |

**Pinned by default.** A partition keeps the reference version it was priced against, which gives
an audit trail of what was quoted. Upgrades are explicit and per partition.

Copy-in costs about 2 MiB per partition (most of it offering embeddings) and keeps every Cypher
query, cross edge and HNSW index unchanged. Mounting shared tables in place (icebug-disk) is
deferred; see the study §3 for the verified limits (no native↔external REL tables, no HNSW,
offset-bound FTS).

## 6. Partition bundles and the lake

`export_partition(p)` writes the partition's own tables, plus its edges into shared tables, to
`<partition_root>/<p>/bundle/`. Shared rows are not copied; the manifest records the pinned
reference versions. rfq-analyst calls it at the end of `rfq_pipeline_flow` (`lake_export` stage).
`cli graph topology export [P...]` refreshes it on demand.

`GraphTopology.lake(partitions=None)` (or `open_lake`) returns an in-memory DuckDB connection with
one view per table:

- partition tables are `UNION ALL BY NAME` over every bundle, with a leading `<partition_key>`
  column;
- rel views add `from_table` / `to_table` columns (one row per edge, `from`/`to` keys);
- shared tables come from the reference bundle version pinned by the partitions (with a warning
  if partitions disagree).

```bash
cli graph topology lake-sql "SELECT opportunity_id, count(*) FROM LineItem GROUP BY 1"
cli graph topology lake-sql "SHOW TABLES"
```

For graph-shaped cross-partition queries, `assemble_single(target)` (`cli graph topology assemble
[--target DB]`) builds one database from the shared bundles (loaded once) and every partition
bundle. It refuses partitions that pin different reference versions.

## 7. Operational rules

- **Single writer per partition DB**: the pipeline of that partition. Agents and UIs open the
  database of the selected partition.
- **The reference database is the only authoring space for shared tables.** For example,
  rfq-analyst's `RuleGraphStore` redirects writes there even when built for a partition, then
  publishes a new content-addressed bundle (`rules-<sha8>`) and pins it in the partition it was
  called for.
- **Security trimming stays on** inside a partition database (within-deal roles). Cross-customer
  isolation comes from the topology.
- **Content caches stay global** (for example the docgraph outline cache keyed by content digest),
  so duplicated documents across partitions are not re-summarised.
- Ladybug RSS with 10+ simultaneously open partition databases in one process is still to be
  measured (study open question 5).

## 8. Hands-on

[notebooks/04_graph_topology_and_partitioning.ipynb](../../notebooks/04_graph_topology_and_partitioning.ipynb)
runs the whole lifecycle in a temporary directory: publish, materialise, pin, upgrade, lake, assemble.
Agents working on this area load the `kg-topology` skill.

## 9. CLI summary

| Command | Purpose |
|---|---|
| `cli graph topology status` | mode, published reference versions, partitions with DB/bundle and pinned versions |
| `cli graph topology publish-reference NAME [--from DB] [--version V] [--overwrite]` | publish a shared bundle |
| `cli graph topology upgrade-reference NAME [P...] [--version V]` | re-pin partitions (all + reference DB when none given) |
| `cli graph topology export [P...]` | refresh partition bundles |
| `cli graph topology lake-sql QUERY [-p P] [--limit N]` | DuckDB SQL over the lake |
| `cli graph topology assemble [--target DB] [-p P] [--no-export] [--overwrite]` | build a single database |
| `cli graph <cmd> --partition P` | run any graph command against a partition database |
