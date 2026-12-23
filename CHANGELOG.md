# Changelog (genai-graph)

All notable changes to genai-graph will be documented in this file.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) — [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Document-graph folder scope is enforced by the tools:** a `folder_id` given to
  `create_docgraph_agent` now pins `create_document_graph_tools(scope_folder_id=...)`
  (and the decision-navigation tools) to that folder subtree. Previously only the
  system prompt was scoped, so deep-agent sub-agents could read other folders of a
  shared graph (seen as one RFQ summary citing another customer's documents). Agent
  prompts also state that source documents live only in the graph, discouraging
  file-tool path guessing.

### Added

- **Graph topology: one database per partition or one single database** (design:
  [docs/design/09_graph_topology_and_partitioning.md](docs/design/09_graph_topology_and_partitioning.md)).
  - A `graph_topology` config section chooses between `per_partition` (for example one
    `graph.lbdb` per opportunity) and `single`.
  - `resolve_db_path` / `find_docgraph_db_path` now resolve the database of the current partition.
    The partition comes from `use_partition`, `set_partition`, `set_context_partition`, the
    `@bind_partition` decorator, or `--partition` on every `cli graph` command.
  - Shared reference data (catalogues, rules) is published once as immutable, versioned Parquet
    *reference bundles* and copied into each database. Its version is pinned in a `GraphMeta` node
    until an explicit `upgrade_reference`, so no source of truth is duplicated and each partition
    keeps an audit trail.
  - `GraphNode.scope` (`partition` / `shared`) is validated: edges may only go from partition data
    to shared data.
  - Partition bundles form a DuckDB *deal lake* for cross-partition analytics (`GraphTopology.lake()`).
    `assemble_single` rebuilds a single database from all bundles.
  - New `cli graph topology status|publish-reference|upgrade-reference|export|lake-sql|assemble`.
  - New modules: `genai_graph.kg.topology`, `genai_graph.kg.graph_bundle`, `genai_graph.kg.lake`.
- **Configurable outline cache:** `docgraph.<profile>.paths.outline_cache_dir` keeps the LLM outline
  cache (keyed by content digest) outside the database directory, so it is shared across partitions.
- **Graph inspection and BugScope:** `cli graph info` reports the resolved database
  path and node/relationship counts. `cli graph explorer` now launches the native
  BugScope application instead of the Docker-based Explorer, removing Docker-only
  flags and requiring an installed executable and a compatible database version.
- **Opt-in `auto_pdf` markdownize profile:** routes PDFs by sampled content using configured
  converter capabilities. The existing `docling` name remains an alias of the explicitly
  named `docling_ocr_images` instance. The default policy can send PDFs to Mistral OCR.
- **Content-aware document navigation:** prose/Q&A and small tables retain their
  content in outline input; only large numeric grids are sampled. Long narrative
  sections gain deterministic line-range summaries and explicit source-validity
  cautions remain visible. Flat converter headings can recover an uppercase
  document title's hierarchy. Original source text remains unchanged.
- **Bounded agent section reads:** shared line/character budgets, numbered source
  lines, explicit continuation (including oversized single-line rows), and
  budgeted child inclusion for short H1 introductions.
- **Evidence extraction paused:** fact/run extraction code, dedicated tests and
  docs are parked in [experiment/evidence](experiment/evidence/README.md).
  Ordinary source chunks/retrieval remain active. The uncommitted full-rows
  experiment has been removed.

- **Archived experiment — graph-backed evidence source units:** ingested sections have chunks even
  without embeddings. Existing graph sections can be backfilled with record-aware,
  source-spanned chunks and searched with native BM25 and optional model-checked
  HNSW/RRF. Folder scopes and document ACLs apply to snapshots and search. Validated
  facts, per-chunk statuses and fingerprinted extraction runs are persisted in
  the graph and reused when compatible. Legacy chunk schemas migrate on access.
- Archived graph evidence snapshots apply canonical defaults to null or missing defaulted
  properties on legacy Document rows while retaining required-field validation.
- Archived extraction run fingerprints include resolved model options, including inline
  reasoning and provider-routing settings, so option changes invalidate old runs.
- Shared relationship schema upgrades add missing endpoint pairs in place rather
  than dropping other factories' citation edges. Evidence loading validates stored
  source spans even if old upgrades removed edges; `repair_citations` restores them
  without re-extraction.
- Archived native evidence search uses a configurable fixed per-ranking candidate pool
  (default 50), so requesting more output rows does not alter the top results.
- Distinct converter variants are no longer discarded solely because their filenames share a stem.
- Decision-navigation context files now resolve package resource paths even when the tool factory is called directly.
- **Archived evidence engine (`genai_graph.evidence`)**: a generic, domain-agnostic engine for
  evidence-complete corpus analysis, with LinkML fact profiles, graph-native
  quoted extraction and retrieval, and evidence packs with listed overflow.
  The root `FactExtractor`, `ExtractedFact`, and `CorpusEvidence` now use graph
  sources; the obsolete parallel filesystem corpus and index have been removed.

  See the [on-hold experiment](experiment/evidence/README.md).
- **LinkML Diamond Architecture — Epistemic Mixin, Pluggable Stage-4 Reconcilers & `linkml-map` Stage-2a (`genai_graph.kg`)**:
  - Added reusable epistemic provenance & resolution LinkML mixin [genai_graph/kg/schema/epistemic.yaml](genai_graph/kg/schema/epistemic.yaml) (`epistemic_schema_path()`) defining `SourceArtifact`, `UnresolvedObservation`, `ResolvedAs`, `CandidateResolution`, `GroundedConcept`, and `CandidateConcept` (`ontology_layer: epistemic`).
  - Added [genai_graph/kg/reconcile/](genai_graph/kg/reconcile/) with the `@runtime_checkable` `Reconciler` protocol, discriminated `ReconcilerConfig` union, `RegistryReconciler` (case/accent/punctuation-normalized matching across scalar and multivalued `STRING[]` fields, optional `observation_where` / `registry_where` Cypher filters, `NaN`-safe pandas cell handling, and `RESOLVED_AS` / `CANDIDATE_RESOLUTION` edge materialization), and `ConceptGrounder` (3-tier grounding over reference LinkML taxonomies: `ALIAS_EXACT` → vector cosine top-$K$ → `rapidfuzz` lexical fallback, automatic full-URI-to-CURIE compaction, `GroundedConcept` + `CANDIDATE_CONCEPT` edges, and `top_candidates()` for dynamic `Literal[...]` narrowing).
  - Extended `LinkMLGraphFactory` in [genai_graph/kg/factories/linkml_factory.py](genai_graph/kg/factories/linkml_factory.py) with `reconcilers` + `reconcile_graph_extra` (Stage 4) and `transform_specs` + `get_transform_functions` + `remap_view_foreign_keys` + `apply_transform_spec` (Stage 2a `linkml-map` transformation accepting both `BaseModel` instances and raw JSON/YAML `dict` payloads without source Pydantic codegen, automatically rewriting intra-view foreign keys when node PKs change, binding `ctx(...)` `IngestContext` expressions, supporting `filter_rows`, and tracking spec/schema hashes in `config_fingerprint()` and Parquet `manifest.json`).
- **Interactive Streamlit Benchmark Dashboard (`cli bench web`)**:
  - Added `cli bench web` subcommand in [genai_graph/core/commands_bench.py](genai_graph/core/commands_bench.py) to launch the Streamlit benchmark outcomes explorer on any profile and port.
  - Added [genai_graph/ui/streamlit/components/bench_browser.py](genai_graph/ui/streamlit/components/bench_browser.py) providing a reusable benchmark outcomes browser with KPI summary cards (strict accuracy %, weighted accuracy %, groundedness %, average tool calls), multi-criteria filtering (verdict, document, text query), master-detail comparison (question, gold answer, model response, judge rationale), and step-by-step tool execution traces and DecisionRAG navigation evidence packs.
  - Added [genai_graph/ui/streamlit/pages/demos/bench_browser.py](genai_graph/ui/streamlit/pages/demos/bench_browser.py) as the standalone page runner.
- **Reusable Document Graph & PDF Section Inspector (`docgraph_inspector.py`)**:
  - Added [genai_graph/ui/streamlit/components/docgraph_inspector.py](genai_graph/ui/streamlit/components/docgraph_inspector.py) enabling section-by-section navigation for long documents.
  - Renders Markdown text, tables, and resolved embedded images/figures (`data/markdown_multi/images/`).
  - Added `find_document_pdf()` for automatic origin/pattern source PDF resolution, and `render_pdf_view()` with native Streamlit PDF display and base64 iframe fallback.
  - Provides both tabbed layout and side-by-side **Split Screen** comparison between Markdown sections and the original source PDF.

### Fixed

- **Benchmark Dataset Loading Document Filtering**: In [genai_graph/ui/textual/apps/bench_tui.py](genai_graph/ui/textual/apps/bench_tui.py), updated `load_bench_dataset_with_results` to filter questions by `cfg.files.docs` and `cfg.question_ids` while preserving any questions with recorded runs/scores, ensuring uningested documents do not clutter TUI or CLI question views.
- **Synchronous Document Graph Section Enrichment**: Added `get_document_sections_full()` in [genai_graph/ui/streamlit/components/docgraph_view.py](genai_graph/ui/streamlit/components/docgraph_view.py) for synchronous callers (preventing coroutine iteration errors in Streamlit scripts) while retaining `fetch_document_sections_full()` for async callers. Fixed Cypher query syntax for non-structural relationship exclusions.

  - **`genai_graph/ui/graph_html/`**: Extracted canonical D3 force and d3-dag Sugiyama HTML rendering engines, templates, graph models (`models.py`), sibling limiting algorithms (`algorithms.py`), Cypher query builder (`query_builder.py`), and Kùzu schema/table introspection (`schema_inspect.py`).
  - **`genai_graph/ui/config/`**: Integrated `GraphDisplayConfig` (aliased as `DocGraphVisualizationConfig`) backed by `genai-tk`'s `ConfigModel` for declarative YAML resolution via `ui.display.graph`.
  - **`genai_graph/ui/streamlit/`**: Reorganized pages into `pages/demos/` and `pages/settings/`. Built a reusable `graph_viewer` component (`render_graph_visualization`) eliminating duplicated visualizer code. Removed duplicated `webapp/ui_components/` in favor of `genai_tk.ui.streamlit.components`.
  - **`genai_graph/ui/textual/`**: Consolidated all Textual terminal applications into `apps/` (`CypherQueryApp`, `DocumentGraphApp`, `BenchViewerApp`).

#### Knowledge Graph Visualization Configuration
- **DocGraph Visualization Configuration Model**: Added `DocGraphVisualizationConfig` and `resolve_visualization_config` in `genai_graph.bench.config` (re-exported via `genai_graph.bench`, `genai_graph.agent`, and `genai_graph.kg.export`). Supports declarative configuration of `top_node_type` (default: `"Opportunity"`), `default_exclude_node_types` (default: `["Image", "MarkdownSection"]`), `max_hops` (default: 6), `default_layout`, and `default_limit` via `docgraph.yaml` profiles or global configuration.
- **Demo Visualization Config Resolution**: Updated `genai_graph/webapp/pages/demos/kg_visualization.py` to auto-resolve default excluded node types from profile configuration.

### Fixed

- **Circular Import between Textual Apps and Benchmark Engine**: Resolved circular import where importing `genai_graph.ui.textual.apps.cypher_tui` triggered eager initialization of `bench_tui`, leading to premature import of `BenchQuestionDetail` from uninitialized module. Replaced eager imports in [genai_graph/ui/textual/apps/__init__.py](genai_graph/ui/textual/apps/__init__.py) and [genai_graph/bench/__init__.py](genai_graph/bench/__init__.py) with PEP 562 lazy attribute loading (`__getattr__`) and `TYPE_CHECKING` guards.
- **Tree-sitter Language Fallback in `CypherQueryApp`**: Added safe editor language detection (`_detect_editor_language`) in [genai_graph/ui/textual/apps/cypher_tui.py](genai_graph/ui/textual/apps/cypher_tui.py) so that environments where `tree-sitter` is present without the `sql` grammar gracefully fall back to plain text instead of crashing with `LanguageDoesNotExist`.
- **Document Graph Outline Extraction JSON Control Characters**: Heading titles derived from tabular lines or signature blocks containing literal tabs (`\t`) and ASCII control characters are now sanitized in `_strip_surrounding_emphasis` ([genai_graph/kg/document_graph/tree_parser.py](genai_graph/kg/document_graph/tree_parser.py)), `_clean_markdown_for_prompt`, and `_render_headings_block` ([genai_graph/kg/document_graph/outline_extract.py](genai_graph/kg/document_graph/outline_extract.py)). In addition, branch summarization now matches headings tolerantly with `_titles_match` so normalized whitespace in LLM JSON output aligns with document headings without triggering strict JSON parsing errors or dropping section summaries.

### Changed

- **Tabular Entity and Relationship Inspection in `cli graph query`**:
  - Implemented `format_graph_df` in [genai_graph/ui/textual/apps/cypher_tui.py](genai_graph/ui/textual/apps/cypher_tui.py) (re-exported via [genai_graph/kg/query/__init__.py](genai_graph/kg/query/__init__.py)) to unpack graph entities into structured tabular columns across both interactive TUI and `--batch` CLI modes.
  - **Node tables**: Unpacks properties into individual columns, removes internal system fields (`_ID`), and hides redundant `_LABEL` in single-table views.
  - **Relationship tables**: Unpacks edges into `source_type`, `source` (name and ID summary), `relationship` type, any relationship-specific properties, `target_type`, and `target` (name and ID summary), stripping internal metadata (`_ID`, `_SRC`, `_DST`).
  - **Sidebar UX**: Selecting a table or relationship in the TUI sidebar now auto-executes the query immediately and renders into `DataTable` with row indices and line-break normalization.
  - **CSV Export**: Exports cleaned tabular DataFrames with genuine property columns.
- **Decision-model validator rename followed through**: `BaseDecisionModel.validate_question_count` was renamed to `validate_request` in `genai-tk` and now also enforces per-question option and level caps. The `ScriptedDecisionModel` test double in `tests/unit_tests/agent/test_decision_navigator.py` calls the renamed method. Navigator docs ([docs/design/06_decision_model_navigation.md](docs/design/06_decision_model_navigation.md), [docs/studies/decision_model_navigation.md](docs/studies/decision_model_navigation.md)) now describe `batch_invoke` chunking by the model's batching limit (`recommended_batch_size`, falling back to `max_questions`) rather than by `max_questions` alone.

### Added

#### Layered DAG Visualization
- **Configurable Layout Orientation**: Added orientation support (`orientation="TB"` vs `orientation="LR"`) to `generate_dag_html` and `_generate_dag_html_content` in `genai_graph.kg.export.dag_html`. Defaults to top-down (`TB`) orientation for vertical hierarchy flow with generous layer height and horizontal sibling spacing, while retaining left-to-right (`LR`) as an option.

#### Knowledge Graph Core & Embedded Ladybug
- **Buffer Pool Scaling**: Increased default Ladybug buffer pool ceiling to 8GB, with graceful `buffer_pool_size: 0` fallback when unset to prevent out-of-memory crashes during bulk loading.
- **Batch MERGE Optimization**: Optimized bulk relationship insertion routines to eliminate accidental Cartesian cross-products and memory pool exhaustion.
- **Scoped Schema Introspection Caching**: Scoped table and relationship metadata introspection cache directly to backend instances to prevent stale cache contamination across concurrent test fixtures or multi-database sessions.
- **Provider Role Alignment**: Aligned `config/providers/providers.yaml` with the `genai-tk` Inversion of Control (IoC) architecture using role-based class fields (`chat_class`, `embeddings_class`, `decision_class`).

#### Hierarchical Document Graph (DocGraph)
- **Typed, Self-Describing IDs**: Document Graph ids now carry their kind: `srcfold_<hash>` (folder of original sources), `mdfold_<hash>` (folder of Markdown), and `file_<hash>` (source file). The 16-hex digest is XXH3-64 over the node content. A source-folder id is computed over the original files, so `rfq ingest` can print the id of the exact inputs it processed.
- **Single Document Identity**: The separate Markdown hash (`markdown_hash` / `mdfile_`) was removed. It duplicated `file_<hash>` for UTF-8 LF Markdown and only differed for CRLF or non-UTF-8 files. `MarkdownSection`, `SectionChunk`, and `Image` now reference `content_hash`, so section ids read `file_<hash>::<sequence>`. Existing databases must be rebuilt, and a line-ending-only change to a source file now yields a new document id.
- **Node Timestamps and Metadata Map**: `Folder` and `Document` nodes gain a `metadata` map (`MAP(STRING, STRING)`) for extra information, so new fields need no schema change. Root folders accept caller metadata through `build_document_graph(..., root_metadata=...)`.
- **`cli docgraph ls`**: Lists the subfolders and documents of a folder (by id, prefix, or name), or describes one file. Supports `-r` for recursion, `-l` for descriptions and section counts, and `--yaml`. Replaces `cli docgraph folder-toc`.
- **Vectorless Agentic Navigation**: Implemented hierarchical document tree decomposition (`Folder` -> `Document` -> `MarkdownSection` -> `SectionChunk`), allowing autonomous agents to explore document outlines without consuming context window budget on full-text vectors.
- **Dynamic Query Relaxation**: Added automated relaxation of restrictive boolean search constraints and extension-agnostic document name resolution in `search_sections`.
- **Parquet Staging & Image Support**: Added intermediate Parquet staging pipeline for high-throughput batch loading, and added `Image` node type with base64 payload representation.
- **DocGraph Terminal TUI**: Enhanced interactive terminal TUI with mouse text selection support and clean Markdown table rendering.

#### Document Graph Tools
- **Declarative Tool Factory**: Added `create_docgraph_tools` factory in `genai_graph.agent` that resolves database configuration automatically and instantiates all 6 Document Graph navigation tools (`get_folder_toc`, `get_document_toc`, `get_section_content`, `search_sections`, `query_image`, `list_documents`) for direct reference in agent profile YAML.

#### Graph Commands & Cypher Query TUI
- **Top-Level `cli graph` Command Group**: Introduced `GraphCommands` (`cli graph`) providing `display`, `schema`, and `query` subcommands across `genai-graph` and downstream projects such as `rfq-pricing`.
- **Interactive Graph Schema Visualization (`cli graph schema`)**: Added `cli graph schema` subcommand in [genai_graph/core/commands_graph.py](genai_graph/core/commands_graph.py) to generate interactive D3.js force-directed HTML schema visualizations (`./<db_stem>_schema.html`). Inspects table structures, primary keys, field types, and relationship endpoints directly from live Ladybug/Kùzu databases via `introspect_schema_data` in [genai_graph/ui/graph_html/schema_inspect.py](genai_graph/ui/graph_html/schema_inspect.py), with support for direct schema JSON files and `--kg` profile resolution.
- **Interactive Graph Display (`cli graph display`)**: Generates an interactive D3.js force-directed HTML graph visualization from a Cypher query with automatic browser opening, custom query overrides, and limit flags.
- **Interactive Cypher Query TUI (`cli graph query`)**: Textual terminal user interface for testing and exploring Cypher queries. Features live schema table introspection (nodes and relationships), curated generic and Document Graph example queries with one-click editor population, query execution with timing and row count metrics, scrollable tabular result display, and CSV export. Includes batch execution mode (`--batch -q "..."`).

#### Enterprise Access Control & Security Trimming
- **Early-Binding Security Trimming**: Integrated document-level authorization and tenant isolation directly into Ladybug Cypher execution (`WHERE d.tenant_id = $tenant_id AND ...`).
- **Parameterized Security Clauses**: Sanitized security parameter injection to strictly eliminate Cypher injection vulnerabilities.
- **Fail-Closed Security Invariant**: Enforced fail-closed authorization semantics ensuring unauthorized nodes are never retrieved or visible.
- **Principal Propagation**: Seamless flow of user identity, roles, and group claims from outer HTTP/CLI requests through the agent harness into graph query tools.

#### Orthogonal Ingestion Routing
- **Rule-Selected Ingestion Routing**: Connected gitignore-style pathspec route tables (`config/ingest_routes.yaml`) to parallel Prefect sub-workflows (PDF OCR, Docling Office conversion, Web page fetchers, Git repository ingestion).
- **Single-Writer Fan-In**: Isolated concurrent Markdown conversion into staging directories, resolving embedded Ladybug database write locks with a single atomic build pass.

#### Model Context Protocol (MCP 2.0)
- **MCP 2.0 Document Graph Server**: Exposed Document Graph navigation tools (`list_documents`, `get_document_outline`, `get_section_content`, `search_sections`, `query_cypher`) over MCP 2.0 with `stdio` and `sse` transports for external IDEs (VS Code, Cursor, Windsurf) and agents.

#### Benchmarking & Evaluation
- **OfficeQA Pro V2 Ingestion**: Added ingestion pipeline for the OfficeQA Pro V2 JSON corpus (249 documents) and implemented dual reward scoring (official Databricks exact-match evaluator + LLM judge rubric).

#### Documentation Architecture
- **Didactic Numbered Curriculum**: Reorganized architectural documentation into a 5-part numbered curriculum in `docs/design/` (`01_knowledge_graph_architecture.md`, `02_document_graph_decomposition.md`, `03_access_control_and_security_trimming.md`, `04_rule_selected_ingest_routing.md`, `05_mcp_and_agent_navigation.md`).
- **Promoted Implemented Studies**: Promoted rule-selected ingestion routing from `studies/` to core design, ensuring `docs/studies/` contains only unimplemented research and external surveys.
