# Modular Graph Database Design: Partitioned Deal Graphs and Shared Reference Data

**Status**: phases 0–2 implemented and promoted to [09_graph_topology_and_partitioning.md](../design/09_graph_topology_and_partitioning.md) (2026-12-23); phase 3 (mount mode) remains a study
**First consumer**: rfq-analyst (one graph per opportunity vs. one graph for all opportunities)
**Engine tested**: LadybugDB `ladybug==0.24.0` (release) and `0.24.0.dev20261222`
**Related**: [07_kg_backend_abstraction.md](../design/07_kg_backend_abstraction.md),
[01_knowledge_graph_architecture.md](../design/01_knowledge_graph_architecture.md),
[03_access_control_and_security_trimming.md](../design/03_access_control_and_security_trimming.md)

---

## 0. TL;DR

- **Question.** Can rfq-analyst choose between **one graph database per opportunity** (the target for
  the first product release) and **one database for all opportunities**, without duplicating the
  shared reference data: the Atos portfolio (pillars, business lines, domains, offerings), the
  Group Resource Units (GRU), and the presales rules?
- **Yes, if the storage unit becomes a Parquet bundle and the database becomes a disposable
  materialisation of one or more bundles.** Today a single Ladybug file
  (`data/kg/rfq_tree.db`, 333 MB, 7 opportunities) is both the store of record and the query
  engine. Split those roles. Each opportunity produces a *partition bundle*. The reference data is
  one *versioned, immutable shared bundle*. A small *topology* layer resolves `opportunity_id` to
  a database path and builds the databases.
- **Reference data is tiny.** Its six node tables export to **1.87 MiB** of Parquet (1.8 MiB of
  that is offering embeddings) and load into a fresh database in **0.19 s**. Copying those bytes
  into each database costs almost nothing. The real risk is **duplicating the source of truth**:
  N divergent copies with no record of which version each deal was priced against.
- **"Query in place" works, with sharp edges** (see §3, all verified):
  - `icebug-disk` tables can be mounted read-only by many databases at once. Traversal inside the
    reference subgraph works, and the mount persists across sessions.
  - **A REL table cannot link a native table to an icebug-disk table.** `Requirement →
    ServiceOffering` therefore becomes a key join, not an edge.
  - **HNSW vector indexes cannot be built** on icebug-disk tables. FTS indexes can, but they bind
    to row offsets. When the Parquet changed underneath, a stale FTS index **silently returned the
    wrong node**.
  - `ATTACH … (dbtype lbug)` is read-only and *replaces* the local database, so it cannot join
    across databases.
  - DuckDB-backed tables (`storage='alias.table'`) are documented but fail with *Unsupported
    storage option* in 0.24.0.
  - Arrow-memory tables can be edge targets, but their rows are gone after the database is
    reopened.
- **Recommendation.**
  1. **Release 1:** one database per opportunity, plus a **pinned copy-in** of a single versioned
     reference bundle. This avoids duplicating the source of truth and keeps every current Cypher
     query, cross edge and HNSW index unchanged.
  2. Make the schema **scope-aware now**: mark each node as partition or shared, allow edges only
     partition → shared, and give every cross edge a key column.
  3. Later, enable **mount mode** (icebug-disk) per table for large lookup catalogues, and a
     **single-DB mode** assembled from the same partition bundles.
  4. Answer cross-deal analytics from a Parquet/DuckDB "deal lake", not from Cypher across
     databases.

---

## 1. Current state (measured on the live rfq-analyst graph)

### 1.1 One file, every concern

`config/project.yaml` (`graph_db.default`), `config/docgraph.yaml` (`paths.kg_db`) and
`config/rfq_pipeline.yaml` (`db_path`) all point to one Ladybug file. More than 120 call sites go
through `resolve_default_db()` / `resolve_db_path()` ([docgraph_agent.py](../../genai_graph/agent/docgraph_agent.py)).
That single choke point makes a topology layer cheap to introduce.

Table inventory (counts on 2026-12-23):

| Layer | Node tables (rows) | Owner / write path |
|---|---|---|
| **Shared reference** | `PortfolioPillar` (24), `BusinessLine` (14), `ServiceDomain` (146), `ServiceOffering` (356, incl. 2 embedding columns), `GroupedRU` (191), `PresalesRule` (87) | `PortfolioGraphFactory.load_and_ingest` / `link_bridge` (portfolio Excel + GRU taxonomy + bridge YAML); `RuleGraphStore` (projection of `rules/*.yaml`) |
| **Document graph** (per deal) | `Folder` (13), `Document` (54), `MarkdownSection` (10 792), `SectionChunk` (8 598), `Image` (2 009) | genai-graph docgraph build (already staged as Parquet: `<db>_staging/`) |
| **Deal analysis** (per deal) | `Opportunity` (7), `Requirement` (502), `LineItem` (575), `PriceQuote` (372), `RUExtraction` (372), `RUDimensionAssessment` (4 092), `RfqAnalysis` (36), `RFQSummary` (6), `ExtractedFact` (1 726), `ExtractionRun` (19), `RuContractFact` (7 451), `Mismatch` (0), `DealPricingState` (1) | rfq-analyst pipeline stages, `FactStore`, P2W state |

Size is dominated by the document graph: about 48 MB per opportunity on average. The reference
layer is about 0.5 % of the file.

### 1.2 Relationship classification

All 37 REL tables are classified by where their endpoints live (from `CALL show_connection`):

| Class | Relationships | Implication |
|---|---|---|
| Shared → shared | `HAS_BUSINESS_LINE`, `HAS_DOMAIN`, `OFFERS`, `MAPS_TO_RU`, `APPLIES_TO_OFFERING`, `APPLIES_TO_GRU`, `APPLIES_TO_PILLAR` | Travel with the reference bundle |
| **Partition → shared** (cross edges) | `REQUESTS_SERVICE` (Opportunity/Requirement → ServiceOffering, 101), `PRICED_BY` (LineItem → GroupedRU, 508), `GOVERNED_BY` (PriceQuote → PresalesRule, 131), `CONCERNS_OFFERING` (Mismatch → ServiceOffering, 0) | Native edges only if the reference is materialised in the same database; otherwise key joins |
| **Shared → partition** (inverted) | `MINED_FROM` (PresalesRule → Mismatch, 0) | **Breaks partitioning.** A shared rule cannot point into N deal databases. Store provenance as `(opportunity_id, mismatch_id)` keys on the rule (the YAML is the source of truth anyway) |
| **Partition ↔ partition** (cross-deal) | `SIMILAR_DIVERGENCE` (Mismatch → Mismatch, 0) | Impossible across deal databases. Belongs to the cross-deal analytics layer (§5) |
| Partition-internal | the other 22 (`HAS_RFQ`, `CONTAINS`, `HAS_SECTION`, `EVIDENCED_BY`, `HAS_LINE_ITEM`, `HAS_QUOTE`, `ASSESSED_DIMENSION`, …) | Move with the opportunity unchanged |

The cross-edge surface is small: `REQUESTS_SERVICE` appears in 3 Python files, `PRICED_BY` in 2,
`GOVERNED_BY` in 2, `MAPS_TO_RU` in 3 and `APPLIES_TO_GRU` in 2. Several cross edges already
have a denormalised key next to them: `PriceQuote.grouped_ru`, `PriceQuote.rule_applied`,
`ServiceOffering.code`. A key-join fallback is therefore not a rewrite.

### 1.3 Identity is already partition-friendly

- Deal entities carry the opportunity in their primary key: `req_alko_…`, `li_alko_…`,
  `quote_alko_…`, `alko_ru_…`.
- Document-graph entities are content-addressed: `file_<hash>::n`, `mdfold_<hash>`,
  `content_hash`. One document is currently shared by all 7 opportunities and 20 documents are
  linked from several folders. A per-deal database will simply hold its own copy, and a union
  rebuild merges them back through `MERGE` on the same key.
- Ingestion already uses `LOAD FROM <arrow> MERGE` keyed by those primary keys
  ([staging.py](../../genai_graph/kg/document_graph/staging.py)). **Merging N partition bundles
  into one database is idempotent by construction.** Both topologies can be built from the same
  artifacts.

### 1.4 Operational pain the single file already shows

- `data/kg/` contains `corrupt_20261218_2243/`, `corrupt_20261218_2302/` and several pre-change
  backups. One corruption takes **every** deal down, and restoring rolls back every deal.
- One writer per file: two pipelines on two different deals serialise on the same lock.
- Connections cost about 120 MB of native working set each, and the buffer pool defaults to 8 GB
  ([connections.py](../../genai_graph/kg/connections.py)). These constraints get *more*
  important with N databases (§4.3).
- Scoping depends on discipline: 27 Cypher sites filter on `opportunity_id` and 35 start from
  `MATCH (o:Opportunity …)`. One missing filter leaks another customer's tender into an agent
  context. Per-deal databases make that leak impossible rather than unlikely.

---

## 2. Design space

The problem has three independent axes. Mixing them up is what makes the trade-offs look harder
than they are.

| Axis | Question | Options |
|---|---|---|
| **A. Deal partitioning** | Where do one opportunity's documents and analyses live? | A1 single DB · A2 DB per opportunity · A3 bundle-first, either topology |
| **B. Shared reference** | How does each DB see portfolio / GRU / rules? | B1 copy-in pinned snapshot · B2 mount in place (icebug-disk) · B3 `ATTACH` lbug · B4 DuckDB-backed tables · B5 Arrow memory tables · B6 application-level federation |
| **C. Cross-deal analytics** | How do we answer "across all deals" questions? | C1 fan-out over DBs · C2 Parquet/DuckDB deal lake · C3 assembled read-only portfolio graph |

---

## 3. Shared-reference options: verified behaviour

Every claim below was reproduced on 2026-12-23 with small scripts against `ladybug 0.24.0`.
The reproduction outline is in the appendix. The LadybugDB docs ("Scan data from various
sources", last updated 2026-12-02) describe more than the released wheel supports, so the table
records **observed** behaviour.

| Capability | B1 copy-in | B2 icebug-disk mount | B3 `ATTACH (dbtype lbug)` | B4 DuckDB storage | B5 Arrow memory |
|---|---|---|---|---|---|
| Works in 0.24.0 | ✅ | ✅ (`format='icebug-disk'` required; plain `storage='x.parquet'` → *Unsupported storage option*) | ✅ | ❌ *Unsupported storage option for node table* (release); dev build has no extension repo | ✅ |
| One physical copy shared by N DBs | ❌ (≈1.9 MiB per DB) | ✅ (two DBs mounted the same directory concurrently) | ✅ | ✅ (in principle) | ❌ (per process) |
| Persists across sessions | ✅ | ✅ (catalog stores the path; data read lazily) | ✅ | n/a | ❌ **catalog entry persists, rows do not.** After reopen the table is empty, edges vanish, and re-registration fails with *already exists in catalog* |
| Traversal inside reference (`OFFERS`, `MAPS_TO_RU`) | ✅ | ✅ both directions (rels must be generated as CSR by `icebug-format`) | ✅ | n/a | ✅ (CSR/FLAT rel tables) |
| **Native edge partition → shared** (`REQUESTS_SERVICE`) | ✅ | ❌ *Cannot mix icebug-disk tables with non-icebug-disk tables in CREATE REL TABLE* | ❌ (local DB is detached while attached) | n/a | ✅ in-session only |
| Key join partition ⋈ shared in one Cypher query | ✅ | ✅ (`MATCH (r:Requirement), (o:offering)-[:maps_to_ru]->(g) WHERE o.id = r.offering_code`) | ❌ | n/a | ✅ |
| Writable (`SET`, `CREATE`) | ✅ | ❌ *Cannot insert into icebug-disk-backed node table* | ❌ read-only | — | ❌ |
| HNSW vector index | ✅ | ❌ `CREATE_VECTOR_INDEX` fails (the index is built on internal rel tables, which hits the mixing rule). Brute-force `array_cosine_similarity` works | ❌ | — | — |
| FTS index | ✅ | ⚠️ builds and queries, **but binds to row offsets**: after the Parquet was rewritten with one extra row, `QUERY_FTS_INDEX('desk')` returned the wrong node, with no error. Drop and recreate fixes it | — | — | — |
| Picks up a refreshed snapshot | needs re-copy | immediately (this is also the hazard: no pinning unless paths are versioned) | — | — | — |

Also note:

- **B3 (`ATTACH … dbtype lbug`)** switches the session *to* the attached database. Only one can
  be attached, and the local one is invisible until `DETACH`. That fits "browse an archived deal
  on S3", not joins. **Rejected for shared reference.**
- **B4 (DuckDB-backed node/rel tables)** would be the most attractive option for rfq-analyst. The
  BGP pricing snapshot is already Parquet queried through DuckDB (`candidate_data.py`, the
  `04_rfq_pricing_duckdb_logica` notebook). It does not work today. **Re-test on every Ladybug
  upgrade.** It will likely share B2's restrictions: read-only, and possibly no native cross edges.
- **B5** is only useful for throw-away in-memory graphs (`lb.Database()` with no path), for
  example a per-request analytical graph. **Rejected for persistent databases.**
- **B6 (application-level federation)**: keep the reference in its own store and join in Python
  inside tools. It is the most flexible option, but agents lose single-query Cypher over the
  combined graph, which today's `execute_cypher`-style tools rely on. Keep it as the fallback for
  B4-like sources Ladybug cannot mount.

### 3.1 Copy-in (B1) versus mount (B2) for *this* reference data

| Criterion | B1 pinned copy-in | B2 icebug-disk mount |
|---|---|---|
| Source-of-truth duplication | **None**: one versioned bundle, copies are caches stamped with the bundle version | None |
| Byte duplication | 1.9 MiB × N deals (≈190 MiB at 100 deals) | 0 |
| Existing Cypher (cross edges `REQUESTS_SERVICE`, `PRICED_BY`, `GOVERNED_BY`) | unchanged | ~10 query sites rewritten as key joins; cross REL tables dropped |
| `search_offerings` (embedding similarity on 356 rows) | HNSW as today | brute-force cosine (adequate at this size, not at 100k rows) |
| Offering/rule FTS | as today | must be (re)built **per DB** after every snapshot change, or it silently returns wrong rows |
| Bridge curation (`link_bridge` rewrites `MAPS_TO_RU`) | per-DB rewrite, or rebuild bundle + re-pin | rebuild bundle (CSR regenerated by `icebug-format`), then re-mount |
| "Which portfolio was this deal priced against?" | explicit (`GraphMeta.reference_version`) | only if mount paths are versioned and recorded |
| Rolling out a portfolio update | `cli graph reference upgrade --all` (≈0.2 s/DB) | change one directory, but **every** FTS index must be rebuilt and pinned deals drift silently unless paths are versioned |
| Engine maturity risk | none (core feature) | icebug-disk is new (missing-version-metadata warnings on hand-written files; feature matrix still moving) |

**Conclusion:** for 1.9 MiB of edge-heavy, embedding-indexed taxonomy, mounting saves 190 MiB at
100 deals and costs native edges, HNSW and FTS safety. **Copy-in wins today.** Mounting wins for
**large, flat, lookup-style catalogues joined by key**, such as the BGP SKU/price snapshot or
historical price corridors, if they are ever promoted into the graph. Keep both behind one
switch (§4.2).

### 3.2 Rules for any shared table

The engine findings reduce to six rules. Each one makes B1 and B2 interchangeable per table.

1. **Shared bundles are immutable and versioned**: `reference/<name>/<version>/` plus a
   `manifest.json` with content hash and schema fingerprint. Never rewrite in place; the stale-FTS
   experiment shows why.
2. **Every database records what it uses**: a `GraphMeta` node holding `reference_versions`,
   `schema_fingerprint` and `partition_key`.
3. **Edges point partition → shared only.** No shared → partition edges (`MINED_FROM` moves to
   rule provenance keys) and no partition ↔ partition edges (`SIMILAR_DIVERGENCE` moves to the
   analytics layer).
4. **Every cross edge has a key column** on the partition side, such as
   `Requirement.offering_ids`, `LineItem.grouped_ru` or `PriceQuote.rule_applied`. In copy-in mode
   the edge also exists natively. In mount mode the key is the only link. The code can then start
   with a key join and use the edge when it exists.
5. **Indexes on shared tables are derived state** and are rebuilt whenever the pinned version
   changes, in both modes.
6. **Shared tables are read-only from the deal pipeline.** Writes go to the bundle builder
   (portfolio load, bridge rebuild, rule sync), never into a deal database.

---

## 4. Deal partitioning (axis A)

### 4.1 Trade-offs

| Criterion | A1 single DB | A2 DB per opportunity |
|---|---|---|
| Confidentiality / scoping | by convention (`opportunity_id` filters, folder scope) | **physical isolation**; deleting or archiving a deal is `rm -r`; shipping a deal to a reviewer is one directory |
| Blast radius of corruption / bad migration | all deals | one deal |
| Concurrent pipelines | serialised on one writer lock | parallel across deals (one writer per file) |
| Backups / restore | all or nothing | per deal, point-in-time per deal |
| Cross-deal queries (benchmarks, rule mining, "similar requirement in past deals") | native Cypher | needs layer C |
| Global FTS/HNSW across deals | one index | N indexes; cross-deal retrieval via C2 |
| Schema migrations | once | N times (needs a migration runner and per-DB `schema_fingerprint`) |
| Process resources | 1 Database, 1 buffer pool | up to N open Databases; needs an LRU of open handles and a smaller per-DB pool |
| Opportunity listing | `MATCH (o:Opportunity)` | a registry (directory scan of manifests, or a small catalogue) |
| Agent tools | unchanged | unchanged after DB resolution (tools already take a `db_path`) |

### 4.2 Bundle-first (A3): two topologies, one pipeline

Neither A1 nor A2 needs to be the *architecture*; each is a deployment choice. Make the Parquet
bundle the unit of record:

```text
data/
  reference/
    portfolio/2026-11-03+bridge.7/      # immutable shared bundle
      nodes/{PortfolioPillar,BusinessLine,ServiceDomain,ServiceOffering,GroupedRU}.parquet
      rels/{HAS_BUSINESS_LINE,HAS_DOMAIN,OFFERS,MAPS_TO_RU}.parquet
      icebug/                            # optional CSR export for mount mode
      manifest.json                      # version, content hash, schema fingerprint
    rules/approved.42/ ...
  opportunities/
    alko/
      bundle/{nodes,rels}/*.parquet      # docgraph staging + deal analysis tables
      bundle/manifest.json
      graph.lbdb                         # A2: materialised view of bundle + pinned reference
  kg/rfq_tree.db                         # A1: optional union of all bundles + reference
```

The document-graph half of the partition bundle already exists (`<db>_staging/` written by
`stage_document_graph_to_parquet`). The generic exporter (`export_parquet`,
`save_parquet_from_collector` in [artifacts.py](../../genai_graph/kg/export/artifacts.py))
covers the domain tables.

Proposed configuration (genai-graph, typed with Pydantic and read via `global_config().section()`):

```yaml
graph_topology:
  _model: genai_graph.kg.topology.GraphTopologyConfig
  default:
    mode: per_partition                 # per_partition | single
    partition_key: opportunity_id
    partition_db: ${paths.data_root}/opportunities/{partition}/graph.lbdb
    single_db: ${paths.data_root}/kg/rfq_tree.db
    buffer_pool_size: 1GB               # per open partition DB
    max_open_partitions: 4              # LRU in long-lived processes (Streamlit, MCP)
    shared:
      portfolio:
        bundle: ${paths.data_root}/reference/portfolio
        version: 2026-11-03+bridge.7    # pin; "latest" allowed in dev only
        attach: copy                    # copy | mount
      rules:
        bundle: ${paths.data_root}/reference/rules
        version: approved.42
        attach: copy
```

Schema side: generalise `GraphNode.external: bool` ([core.py](../../genai_graph/kg/schema/core.py))
into `scope: Literal["partition", "shared"]` plus `shared_bundle: str | None`. `GraphSchema`
validation then enforces rule 3 (edge direction) and rule 4 (key column on cross edges).
`create_schema()` emits a native table, a copy-in table or an icebug-disk mount according to
the topology.

Minimal API surface:

```python
from genai_graph.kg.topology import GraphTopology

topo = GraphTopology.from_config()                 # reads graph_topology.default
with topo.connection(partition="alko") as backend: # per_partition -> alko/graph.lbdb; single -> rfq_tree.db
    backend.execute("MATCH (r:Requirement)-[:REQUESTS_SERVICE]->(o:ServiceOffering) RETURN r, o")

topo.materialize(partition="alko")                 # bundle + pinned reference -> graph.lbdb
topo.upgrade_reference("portfolio", "2026-12-15", partitions="all")  # re-copy + reindex + GraphMeta
topo.assemble_single()                             # union of all bundles -> single_db (read-only analytics)
```

`resolve_db_path(db_path, profile)` gains an optional `partition=` argument and delegates to
`GraphTopology`. Because more than 120 call sites already funnel through it, the rfq-analyst
change is mostly passing `opportunity_id` where it is already known.

### 4.3 Engine resource rules for many databases

- Keep `connection(target)` keyed by `(thread, target)` (already implemented). Add an **LRU of open
  `Database` objects** with `max_open_partitions`; closing one releases its buffer pool.
- Per-partition `buffer_pool_size` of about 1 GB instead of the 8 GB default. Deal databases are
  around 50 MB.
- Open read-only for agents and UI; a single writer per partition (the pipeline).
- Load extensions (`fts`, `vector`) per Database. The FTS/vector teardown crash noted in
  `Ladybug Crash.md` (0.16.1) should be re-verified on 0.24, because N databases mean N teardowns.

---

## 5. Cross-deal analytics (axis C)

Per-deal databases remove native Cypher across deals. Today the need is real (benchmarks, rule
mining, outcome comparisons, the cross-deal account-facts report) but tabular.

| Option | Fit |
|---|---|
| **C1 fan-out**: open each partition read-only, run the same query, concatenate | simple and exact; O(N) opens (measured: open + `count(n)` takes 0.02–0.08 s warm, ≈0.5 s cold, even on the 333 MB file); fine for ≤ 50 deals and batch jobs |
| **C2 deal lake**: each partition bundle *is* Parquet with an `opportunity_id` column, so DuckDB (or Logica → DuckDB) queries `opportunities/*/bundle/nodes/Requirement.parquet` directly | **recommended default**; same pattern as the BGP snapshot notebook; supports vectors (DuckDB `vss`/brute force) for "similar requirement in past deals"; no graph engine involved |
| **C3 assembled portfolio graph**: `topo.assemble_single()` builds a read-only union DB (mode A1) on demand or nightly | when a graph-shaped cross-deal query is needed (`SIMILAR_DIVERGENCE`, multi-hop over many deals); idempotent thanks to PK `MERGE` |

C2 and C3 read the same bundles. The deal databases stay the only writers.

---

## 6. Recommendation and phasing

| Phase | Scope | Exit criterion |
|---|---|---|
| **0. Scope-aware schema** (genai-graph) | `GraphNode.scope`, edge-direction validation, `GraphMeta` node, `GraphTopologyConfig`, `GraphTopology.connection()` behind `resolve_db_path` | rfq schema validates with all shared tables tagged; `MINED_FROM` reported as a violation |
| **1. Release 1: per opportunity + copy-in** (rfq-analyst) | reference bundle builder (`portfolio load`, `bridge`, `rules sync` write `reference/<name>/<version>/`); per-deal `graph.lbdb` materialised from bundle + pinned reference; registry from manifests; Streamlit/MCP open DB by selected opportunity; `MINED_FROM` → rule provenance keys | full pipeline on Alko and one other deal in separate DBs gives the same pricing output as the single DB; `GraphMeta.reference_versions` set |
| **2. Single mode + deal lake** | `assemble_single()`; DuckDB views over partition bundles; rule mining and benchmarks moved to C2 | pricing benchmark and rule-mining reports identical in both modes |
| **3. Mount mode (opt-in, per table)** | `attach: mount` for large flat catalogues via `icebug-format`; key-join query helpers; FTS rebuild on re-pin; HNSW-free retrieval for mounted tables | BGP catalogue as mounted table with no per-deal copy; stale-index test (appendix §A.4) in CI |
| **Watch** | Ladybug DuckDB-backed storage (`storage='alias.table'`), icebug rel ↔ native rel mixing, HNSW on external tables | re-run appendix scripts on each Ladybug upgrade |

Why copy-in first, even though the goal is "no duplication":

- It removes the duplication that matters, the **source of truth**. There is one bundle per
  version, and each deal records which version it uses.
- It accepts about 2 MiB per deal of cache.
- It needs **zero query changes**, which matters for a first release.
- It keeps HNSW offering search.
- It avoids the silent wrong-row failure mode found with offset-bound FTS indexes on mutable
  mounted data.
- Rules 1–6 (§3.2) still go in now, so switching a table to mount later is a configuration change.

---

## 7. Decisions on the open questions (2026-12-23)

1. **Re-pricing on reference upgrade**: existing deals stay **pinned**; `upgrade_reference` is
   explicit and per deal.
2. **Bridge overrides per deal**: not needed. `maps_to_ru_overrides.yaml` stays global, and shared
   tables are never edited per deal.
3. **Shared documents and the LLM outline cache**: documents are duplicated per deal; the outline
   cache stays global (`data/cache/docgraph_outlines` in rfq-analyst, `paths.outline_cache_dir`
   in the docgraph profile).
4. **Access control**: folder-level security trimming stays on inside a deal database.
5. **Ladybug multi-database stability**: RSS measurement with many open databases is deferred
   ("we will see later").

---

## Appendix A: Reproduction outline (ladybug 0.24.0)

All scripts ran in a scratch directory; nothing touched the project databases except read-only
inspection.

**A.1 Plain Parquet storage is rejected; icebug-disk is accepted**

```cypher
CREATE NODE TABLE ServiceOffering(offering_id STRING, name STRING, PRIMARY KEY(offering_id))
  WITH (storage='/tmp/x/offering.parquet');                         -- Unsupported storage option
CREATE NODE TABLE ServiceOffering(...) WITH (storage='/tmp/x/offering.parquet', format='icebug-disk');  -- OK
CREATE REL TABLE REQUESTS_SERVICE(FROM Requirement TO ServiceOffering);
  -- Cannot mix icebug-disk tables with non-icebug-disk tables in CREATE REL TABLE.
CREATE (:ServiceOffering {offering_id:'o9'});  -- Cannot insert into icebug-disk-backed node table
```

**A.2 Shared reference subgraph mounted by two databases**

```bash
# DuckDB with nodes_offering, nodes_gru, edges_maps_to_ru(source, target) + schema.cypher
uvx --from "icebug-format[convert]" icebug-format --source-db ref.duckdb --schema schema.cypher
# -> ref_csr/{nodes_offering,nodes_gru,indices_maps_to_ru,indptr_maps_to_ru}.parquet + schema.cypher
```

Two databases (`oppA.lbdb`, `oppB.lbdb`) each ran the three `CREATE … WITH (storage='ref_csr/',
format='icebug-disk')` statements. Then:

- `MATCH (o:offering)-[:maps_to_ru]->(g:gru)` and the reverse direction returned correct rows in
  both databases, and again after reopening.
- A key join `MATCH (r:Requirement), (o:offering)-[:maps_to_ru]->(g) WHERE o.id = r.offering_code`
  worked.
- `CREATE_FTS_INDEX` / `QUERY_FTS_INDEX` worked on the mounted table.

**A.3 Vector index**: `CALL CREATE_VECTOR_INDEX('offv','idx','emb')` on an icebug-disk table fails
with the mixing error. `array_cosine_similarity(o.emb, $q)` ordering works.

**A.4 Stale FTS index (silent wrong result)**: FTS on `["o1: service desk", "o2: security soc"]`,
then the Parquet was rewritten as `["o0: cloud desk migration", "o1: service desk", "o2: …"]`.
`QUERY_FTS_INDEX(…, 'desk')` returned **only `o0`** (an offset-shifted hit, not the indexed `o1`).
`DROP_FTS_INDEX` + `CREATE_FTS_INDEX` returned `o0, o1` correctly.

**A.5 Arrow memory table**: `conn.create_arrow_table("GRU", tbl)`, a native `REL (FROM Req TO GRU)`
and an edge all worked in-session. After reopening, `GRU` existed in the catalog with no rows, the
edge query returned nothing, and `create_arrow_table("GRU", …)` failed with *already exists in
catalog*.

**A.6 DuckDB storage**: `INSTALL duckdb; LOAD duckdb; ATTACH 'ref.duckdb' AS ref (dbtype duckdb)`
succeeded. `CREATE NODE TABLE … WITH (storage='ref.offering')` failed with *Unsupported storage
option for node table: ref.offering*. The `0.24.0.dev20261222` build cannot download extensions
(404).

**A.7 Reference footprint**: exporting the six reference node tables from the live graph gave
24 + 14 + 146 + 356 + 191 + 87 rows and 1.87 MiB of Parquet (ServiceOffering 1.81 MiB). Loading
them into a fresh database with `CREATE NODE TABLE … AS LOAD FROM <arrow>` took 0.19 s.
