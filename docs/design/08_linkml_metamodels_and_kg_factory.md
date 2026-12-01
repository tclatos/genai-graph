# Design 08: LinkML Metamodels, Declarative KG Compilation & Ontology Alignment

## 1. Architectural Motivation: Bridging Extraction Schemas and Formal Ontologies

Constructing an enterprise Knowledge Graph (KG) from heterogeneous sources—technical schematics, engineering schedules, regulatory matrices, commercial spreadsheets, and relational catalogs—confronts a fundamental modeling dilemma:

1. **Pure Bottom-Up Schemas (Source-Induced DTOs):**
   Schemas designed around individual document types or database tables maximize LLM/VLM extraction recall. They use the terminology printed on the page, keep JSON Schemas compact for constrained decoding, and tolerate missing or ambiguous fields. Left unchecked, however, bottom-up schemas degenerate into isolated data silos: polymorphic "catch-all" classes, untyped string-array foreign keys, inconsistent identifiers across document types, and zero semantic interoperability with external tools.
2. **Pure Top-Down Ontologies (Industry Standards):**
   Domain standards—such as **IEC CIM** (power grids), **ISO 15926 / IOF** (process & industrial engineering), **HL7 FHIR / SNOMED CT** (healthcare), **FIBO** (finance), or **BFO** (upper formal ontology)—offer rigorous conceptual distinctions, persistent IRIs, and cross-organization interoperability. Yet passing a top-down standard directly to an LLM structured-output pipeline fails systematically in practice.

### 1.1 Four General Failure Modes of Direct Top-Down Ontology Extraction

| Failure Mode | Underlying Mechanism | Concrete Engineering Consequence |
|---|---|---|
| **1. Constrained-Decoding Grammar Explosion** | LLM `json_schema` decoding compiles schemas into finite-state token grammars. Deep inheritance trees, hundreds of `$defs`, and wide polymorphic `anyOf` unions exceed provider state limits or dilute attention. | A standard industrial ontology routinely spans **500–1,500 classes** and megabytes of JSON Schema—far beyond what an LLM or VLM can populate reliably from a single page or table. |
| **2. Epistemic vs. Ontological Mismatch** | **Ontologies model reality** (complete, timeless world-state). **Documents record observations** (partial, view-specific assertions with footnotes, blank cells, OCR noise, and cross-document contradictions). | On an engineering schematic lacking a legend, tag `CB-402` is visibly a switching device, whereas a strict standard forces an immediate, potentially hallucinated choice between `CircuitBreaker`, `LoadBreakSwitch`, or `Disconnector`. |
| **3. Granularity & Reification Impedance** | Exchange standards normalize relationships into micro-topological primitives (e.g., `ConnectivityNode`, `Terminal`, `MeasurementValueSource`) that are never written explicitly in human tables. | Asking an LLM to synthesize normalized topological join nodes while reading a tabular schedule forces hallucinated intermediate IDs and brittle graph wiring. |
| **4. Standard Incompleteness, Extensions & "False Friends"** | International standards represent consensus subsets. They omit company-specific or national operational procedures, and frequently contain **homonym traps** (*false friends*) across sub-packages. | A term like `Protection` or `Route` in a standard's physical-equipment package often means something incompatible with a site safety-isolation matrix or commercial service bundle. |

### 1.2 LinkML as the Unifying Architectural Keystone

[LinkML](https://linkml.io/) (*Linked Data Modeling Language*; Moxon SAT, Solbrig H, Unni DR, et al., *"LinkML: an open data modeling framework"*, **GigaScience**, 2026;15:giaf152, [doi:10.1093/gigascience/giaf152](https://doi.org/10.1093/gigascience/giaf152)) resolves this tension by separating **conceptual metamodel definitions** from **downstream technical projections**.

Instead of maintaining disconnected LLM extraction models, Python domain classes, SQL/Cypher DDL scripts, and ontology mapping spreadsheets, `genai-tk` and `genai-graph` use LinkML YAML contracts as a **layered single source of truth** that simultaneously drives:
- **LLM/VLM Structured Extraction** (`genai-tk`: `LinkMLContract` + `LinkMLProcessor`),
- **Declarative Property Graph Compilation & Batch Ingestion** (`genai-graph`: `LinkMLSchemaCompiler` + `LinkMLGraphFactory`), and
- **Ontology Alignment & Bilingual/Semantic Querying** (`ResolvedSchema` v2 + Ladybug `_ontology_*` grounding).

---

## 2. Layered LinkML Metamodel Architecture

### 2.1 Package Boundary Invariant (`genai-tk` vs. `genai-graph`)

The LinkML stack enforces a strict unidirectional dependency boundary so structured extraction remains usable in lightweight applications without a graph database:

```mermaid
flowchart LR
    subgraph TK["genai-tk (Extraction & Schema Authority)"]
        YAML["LinkML YAML Schemas\n(.yaml + imports)"]
        CONTRACT["LinkMLContract\n(SchemaView + closure_hash)"]
        DOCS["SchemaDocumentation &\nEnumDocumentation"]
        CHECK["linkml_validator.py\n(cli linkml check)"]
        PROC["LinkMLProcessor\n(clean_json_schema + 3-tier recovery)"]
        YAML --> CONTRACT --> DOCS
        CONTRACT --> CHECK
        CONTRACT --> PROC
    end

    subgraph GRAPH["genai-graph (Property Graph Compilation & Runtime)"]
        VOCAB["kg_annotations.yaml\n(kg_* Metamodel Vocabulary)"]
        LINT["kg_annotations_lint.py\n(cli linkml validate)"]
        COMP["LinkMLSchemaCompiler\n(5-Pass GraphSchema v2)"]
        FACT["LinkMLGraphFactory\n(4-Stage Hookable Pipeline)"]
        RES["ResolvedSchema v2\n(Markdown / D3 / HTML / Cypher)"]
        LBUG[("Embedded Ladybug DB\n+ Parquet Cache")]
        VOCAB --> LINT
        LINT --> COMP --> FACT --> LBUG
        COMP --> RES
    end

    CONTRACT --> COMP
    DOCS --> RES
    CONTRACT --> LINT
```

- **`genai_tk.extra.structured`** *never* imports `genai_graph`. It owns `LinkMLContract`, `SchemaDocumentation`, `EnumDocumentation` (capturing permissible-value `values`, `hierarchy`, `aliases`, and ontology `meanings`), `validate_linkml_for_extraction()`, and `LinkMLProcessor`.
- **`genai_graph.kg`** consumes `LinkMLContract` and `SchemaDocumentation`, layering the `kg_*` graph-projection metamodel (`kg_annotations.yaml`), static graph-annotation linter (`kg_annotations_lint.py`), `LinkMLSchemaCompiler`, `extract_graph_data_v2()`, and `LinkMLGraphFactory`.

---

### 2.2 The Three Metamodel Layers Inside a LinkML Contract

A single LinkML `.yaml` schema in `genai-graph` weaves together three orthogonal layers of metadata:

#### Layer 1 — Structural & Validation Metamodel (Native LinkML)
Built on LinkML's four core element types (`classes`, `slots`/`attributes`, `enums`, `types`):
- `tree_root: true` designates document extraction batches or catalog container views.
- `identifier: true` declares canonical primary keys; `required: true` and `multivalued: true` govern cardinality.
- `inlined_as_list: true` ensures multivalued child objects serialize as JSON arrays (`list[Child]`) rather than keyed dictionaries.

#### Layer 2 — Ontology Grounding & Prompt Guidance Layer (Zero-Token `linkml_meta`)
- **Semantic Anchoring:** `prefixes` declares standard namespaces (`cim:`, `iso15926:`, `fhir:`, `skos:`, `prov:`). Classes and slots carry `class_uri`, `slot_uri`, and graded SKOS alignments:
  - `exact_mappings`: Identical intensional semantics (`PowerTransformer` ↔ `cim:PowerTransformer`).
  - `close_mappings`: Overlapping engineering concept with minor jurisdictional differences (`IsolationZone` ↔ `cim:ClearanceDocument`).
  - `narrow_mappings` / `broad_mappings`: Subtype or supertype granularity differences.
  - `related_mappings`: Associative cross-paradigm links.
- **Enum Concept Grounding:** Every `permissible_value` in an enumeration can declare `meaning: cim:Breaker` plus domain counterpart annotations (`ontology_counterpart: cim:ProtectedSwitch`), bridging flat LLM discriminator enums to deep standard class hierarchies.
- **Epistemic Tagging:** `annotations: {ontology_layer: epistemic}` distinguishes observation/provenance artifacts (`SourceDocument`, `UnresolvedElement`, `ValidationReport`) from physical or commercial domain entities (`ontology_layer: domain`).
- **OntoGPT Prompt Annotations:** `prompt`, `prompt.examples`, `prompt.note`, and `prompt.skip` colocate extraction instructions next to slot definitions.

> **Why Layer 2 Costs Zero Decoding Overhead:** `PydanticGenerator` emits Layer 2 and Layer 3 metadata inside `json_schema_extra={"linkml_meta": ...}`. `LinkMLProcessor.clean_json_schema()` strips `linkml_meta` recursively before sending the schema to LLM APIs, while `LinkMLSchemaCompiler` reads the full metadata at graph-compilation time via `SchemaView`.

#### Layer 3 — Property Graph Projection Vocabulary (`kg_annotations.yaml`)
LinkML's native metamodel targets trees (JSON/YAML) and RDF triples, not labeled Property Graphs with typed multi-endpoint relationship tables, embedded `STRUCT` columns, and batch PyArrow `MERGE` policies. `genai_graph/kg/schema/kg_annotations.yaml` defines a minimal, convention-over-configuration extension vocabulary:

##### A. Class-Level `kg_*` Annotations

| Annotation | Range / Syntax | Default (Convention) | Semantics |
|---|---|---|---|
| `kg_role` | `node \| edge \| view_root \| embedded \| json \| external \| ignore` | `view_root` if `tree_root`; `node` if `identifier`/`id` present; `ignore` if `epistemic` without `id`; else `embedded` | Explicit architectural role in `LinkMLSchemaCompiler`. |
| `kg_table` | `string` | LinkML class name | Decouples extraction DTOs from canonical Ladybug `NODE TABLE` names. Multiple LinkML classes can target the **same** `kg_table` (columns are unioned automatically). |
| `kg_key_from` | `string` | `identifier: true` slot, `"id"`, or `"AUTO_ID"` | Primary key column in Ladybug. |
| `kg_key_template` | `string` | `None` | Deterministic PK template combining instance slots, `IngestContext` keys, slugs, and short hashes: e.g. `"{context.project_id}_req_{slug:topic}_{sha256_8}"`. |
| `kg_name_from` / `kg_name_template` | `string` | First of `name`, `title`, `identifiant`, `id` | Human-readable display label (`name` column), supporting slot and context interpolation (e.g. `"{type} {code}"` or `"{context.parent_name} [{context.slot_name}]"`). |
| `kg_merge_policy` | `default \| prefer_specific_enum` | `default` | Controls cross-view property fusion when multiple documents emit the same canonical primary key. |
| `kg_project_grounding` | `boolean` | Auto-enabled when domain mappings exist | Projects `_ontology_curie`, `_ontology_uri`, `_ontology_counterpart`, and `_ontology_subschema` `STRING` columns onto the node table. |
| `kg_extra_columns` | Flow/block YAML dict `{col: DDL_TYPE}` | `{}` | Declares runtime/context columns on the Ladybug table (e.g. `"{project_id: STRING, resolution_status: STRING}"`). |
| `kg_context_links` | YAML block-scalar list | `[]` | Binds `IngestContext` keys to node columns and emits anchor relationships to/from external nodes (e.g. `(Project)-[:HAS_REQUIREMENT]->(Requirement)`). |
| `kg_index_fields` / `kg_embed_template` | `list[str]` / `string` | `[]` / `None` | Configures single-field or template-rendered vector embeddings (`FLOAT[dim]`). |
| `kg_anchor_slot` | `string` (on `view_root`) | `None` | Designates a provenance node slot (e.g. `source: SourceDocument`) that anchors extracted entities in the view. |
| `kg_discriminator_path` / `kg_discriminator_values` | `string` / `list[str]` | `None` | Deterministic JSON dot-path routing for multi-view directories without heuristic guessing. |

##### B. Slot-Level `kg_*` Annotations

| Annotation | Applies To | Semantics |
|---|---|---|
| `kg_relation` | Inlined child node slot or primitive FK (`*_id`, `*_ids`) | Relationship table name (`CREATE REL TABLE <NAME>`). |
| `kg_target` | FK slot, inline edge, or context link | Target class or `kg_table` label(s). Supports **polymorphic target lists** (`"Equipment, LogicalSection"`), resolved against extracted or DB keys! |
| `kg_relation_direction` | Slot with `kg_relation` | `"out"` `(Self)-[:REL]->(Target)` (default) or `"in"` `(Target)-[:REL]->(Self)`. |
| `kg_storage` | Sub-model / list / excluded slot | `"struct"` (typed Ladybug `STRUCT(...)`), `"json"` (serialized JSON `STRING` with `kg_json_shape: list \| kv_dict`), or `"exclude"` (strip from node table when projected purely as edges). |
| `kg_anchor_relation` | Child node slot on `view_root` | Emits `(AnchorNode)-[:REL]->(ChildNode)` automatically for every item in the slot. |
| `kg_ignore` | Any slot | Excludes transient/epistemic fields from node and edge property tables. |

##### C. Reified Edge Classes (`kg_role: edge`) — Four Unified Flavors

Property graphs shine when relationships carry rich typed metadata (states, quotes, confidence scores, rule provenance). `LinkMLSchemaCompiler` compiles four distinct edge modeling patterns from declarative YAML:

```yaml
classes:
  # Flavor 1 — Reified Binary Edge with Typed Properties
  SwitchPositionRequirement:
    annotations:
      kg_role: edge
      kg_relation: REQUIRES_POSITION
      kg_from_slot: route_id
      kg_from_target: ControlRoute
      kg_to_slot: switch_id
      kg_to_target: FieldEquipment
    attributes:
      route_id: {required: true}
      switch_id: {required: true}
      required_position: {range: SwitchPositionEnum, required: true}
      locking_phase: {range: LockingPhaseEnum}

  # Flavor 2 — Inline Parent-Scoped Citation Edge (Co-habiting with DocumentGraph)
  SectionCitation:
    annotations:
      kg_role: edge
      kg_relation: EVIDENCED_BY
      kg_from_parent: true
      kg_to_slot: section_id
      kg_target: MarkdownSection          # External DocumentGraph node!
      kg_prop_map: "{verbatim_quote: quote}"
    attributes:
      section_id: {required: true}
      doc_name: {}
      verbatim_quote: {required: true}

  # Flavor 3 — Conditional / XOR Multi-Target Dispatch Edge
  SafetyInterlockRule:
    annotations:
      kg_role: edge
      kg_from_slot: zone_id
      kg_from_target: IsolationZone
      kg_dispatch_targets: |
        blocked_route_id: [ControlRoute, BLOCKS_ROUTE]
        blocked_permit_id: [OperatingPermit, BLOCKS_PERMIT]
    attributes:
      zone_id: {required: true}
      blocked_route_id: {}
      blocked_permit_id: {}
      interlock_state: {required: true}

  # Flavor 4 — Hyper-Edge Auxiliary Projection (Preserving N-ary Release/Context Links)
  RouteInterlockCondition:
    annotations:
      kg_role: edge
      kg_relation: GOVERNED_BY_INTERLOCK
      kg_from_slot: route_id
      kg_from_target: ControlRoute
      kg_to_slot: signal_id
      kg_to_target: FieldEquipment
      kg_aux_relations: |
        - slot: release_section_ids
          relation: RELEASED_BY_SECTION
          from_endpoint: source
          target: DetectionSection
          prop_slots: [interlock_mode]
    attributes:
      route_id: {required: true}
      signal_id: {required: true}
      interlock_mode: {required: true}
      release_section_ids: {multivalued: true}
```

---

### 2.3 Static Validation of `kg_*` Annotations (`kg_annotations_lint.py`)

LinkML's `yaml_loader` enforces a subtle metamodel constraint: every entry under `annotations:` must have a **scalar** value (`str`, `int`, `float`, `bool`). Writing a raw nested YAML list or mapping directly under `annotations:` crashes `SchemaView` loading with `TypeError: Annotation.__init__()`. Structured annotations (`kg_context_links`, `kg_dispatch_targets`, `kg_extra_columns`, `kg_prop_map`, `kg_aux_relations`) must therefore be written as YAML `|` block scalars or quoted flow strings.

`genai_graph/kg/schema/kg_annotations_lint.py` (exposed via `cli linkml validate` and integrated into `cli linkml check`) enforces five static checks in CI:
1. **Pass 0 Raw-YAML Pre-Check (`KG_NON_SCALAR_ANNOTATION`):** Parses raw YAML before `SchemaView` runs, pinpointing exact `Class.slot.kg_*` paths that contain unquoted nested dicts/lists and suggesting `|` block-scalar syntax.
2. **Vocabulary & Typo Detection (`KG_UNKNOWN_ANNOTATION`):** Validates all `kg_*` keys against `VALID_CLASS_KG_ANNOTATIONS` and `VALID_SLOT_KG_ANNOTATIONS` with fuzzy `difflib` suggestions.
3. **Structured Payload Syntax:** Validates `kg_extra_columns` Ladybug DDL types (`STRING`, `INT64`, `DOUBLE`, `BOOL`, `FLOAT[dim]`, `STRUCT(...)`, `MAP(...)`), `kg_context_links`, `kg_dispatch_targets`, `kg_prop_map`, and `kg_aux_relations`.
4. **Induced Slot Cross-References (`KG_MISSING_SLOT_REF`):** Verifies `kg_key_from`, `kg_name_from`, `kg_from_slot`, `kg_to_slot`, `kg_anchor_slot`, and template placeholders against `SchemaView.class_induced_slots()`.
5. **Cross-Schema & External Target Verification (`KG_UNKNOWN_TARGET`):** Verifies every `kg_target`, `kg_from_target`, and `kg_to_target` resolves to a LinkML class, a `kg_table` alias across the co-compiled schema set, or a declared `--external-node` (such as `MarkdownSection` or `Project`).

---

## 3. Inside `LinkMLSchemaCompiler`: 5-Pass Compilation to `GraphSchema` v2

`LinkMLSchemaCompiler` (`genai_graph/kg/factories/linkml_factory.py`) compiles `1..N` LinkML YAML schemas plus optional `external_nodes` (`list[GraphNode]`) into an immutable **`CompiledLinkMLPlan`** containing a `GraphSchema` v2, `SchemaDocumentation`, ontology grounding dictionary, and per-class extraction specs.

```mermaid
flowchart TD
    S["1..N LinkML YAML Contracts\n+ external_nodes: list[GraphNode]"] --> P1
    P1["Pass 1: Contract Closure & Role Inference\n- Compute transitive closure_hashes\n- Merge SchemaDocumentation & EnumDocumentation\n- Classify every class: node | edge | view_root | embedded | json | external | ignore"] --> P2
    P2["Pass 2: Node Compilation (NodeCompileSpec)\n- Resolve PK/name templates & context_links\n- Union columns when N classes share 1 kg_table\n- Map embedded STRUCTs vs JSON columns\n- Inject _ontology_* extra columns"] --> P3
    P3["Pass 3: Edge Compilation (EdgeClassSpec)\n- Compile binary, inline from_parent, XOR dispatch,\n  and hyper-edge aux_relations\n- Infer edge property Python/DDL types"] --> P4
    P4["Pass 4: View-Root Compilation (ViewRootSpec)\n- Bind kg_anchor_slot provenance relations\n- Register deterministic discriminator paths"] --> P5
    P5["Pass 5: Deduplicated GraphRelation & GraphSchema v2\n- Merge multi-endpoint relation definitions\n- Attach SchemaDocumentation + ontology_grounding"]
```

### Key Compilation Mechanics

1. **Many-to-One DTO-to-Table Projection (`kg_table` Unioning):**
   Extraction schemas frequently define distinct LinkML classes for specialized assessments or view-specific DTOs (for example, 11 typed dimension-assessment classes in a commercial contract schema) that all represent facets of a single canonical graph entity (`DimensionAssessment`). When Pass 2 encounters multiple LinkML classes sharing `kg_table: DimensionAssessment`, it unions their `json_fields`, `explicit_excluded_fields`, `extra_columns`, and non-overlapping scalar Pydantic fields into a single canonical `GraphNode` and Ladybug table.
2. **Multi-Endpoint `CREATE REL TABLE` & Self-Healing Schema Evolution (`extract.py`):**
   In Ladybug/Kùzu, a relationship name like `EVIDENCED_BY` or `HAS_ANALYSIS` often connects multiple `(SourceLabel, TargetLabel)` pairs (e.g., `Requirement -> MarkdownSection`, `LineItem -> MarkdownSection`, `DimensionAssessment -> MarkdownSection`). `create_schema()` v2:
   - Groups all `GraphRelation` objects by `relation.name`, verifies property type consistency across pairs, and emits a single multi-endpoint DDL statement:
     ```cypher
     CREATE REL TABLE IF NOT EXISTS EVIDENCED_BY(
         FROM Requirement TO MarkdownSection,
         FROM LineItem TO MarkdownSection,
         FROM DimensionAssessment TO MarkdownSection,
         quote STRING
     )
     ```
   - Idempotently adds newly introduced node or edge properties via `ALTER TABLE <T> ADD <col> <TYPE> DEFAULT ...`.
   - Detects pre-existing single-pair relationship tables in incremental databases (`_ensure_multi_endpoint_rel_table`) and automatically migrates existing edges into the upgraded multi-pair table without data loss.
   - Skips DDL creation for `external: True` tables (`Document`, `MarkdownSection`) when they already exist in a co-habiting `DocumentGraph` database.
3. **Unified DDL ↔ PyArrow Schema Parity (`merge.py`):**
   `_build_node_arrow_schema()` constructs an explicit `pyarrow.Schema` from `GraphNode` (`primary_key_field`, `name`, `_original_name`, scalar fields, `pa.struct(...)` for embedded classes, `pa.string()` for `json_fields`, `pa.list_(pa.float64())` for embeddings, `extra_columns`, `_created_at`, `_updated_at`) that mirrors `create_schema()` column-for-column.
4. **Ontology-Aware `ResolvedSchema` v2 (`resolved.py`):**
   `ResolvedSchema.from_graph_schema()` consumes `GraphSchema.documentation` and `GraphSchema.ontology_grounding` to render:
   - `.to_markdown()`: Enriches node headers with `[Ontology: cim:Switch (IS+IL)]` and enum tables with `(meaning: cim:Breaker; aliases: CB)` so **Text-to-Cypher** agents can translate standard industry terms into local table/enum queries even when the underlying schema uses domain-local or non-English identifiers.
   - `.to_d3_json()` / `.to_html()`: Losslessly round-trips node ontology metadata and enum meanings into interactive schema explorers.

---

## 4. Inside `LinkMLGraphFactory`: The 4-Stage Knowledge Graph Creation Pipeline

`LinkMLGraphFactory` subclasses `KgFactory` directly, decoupling **how data arrives** from **how graph entities are validated, fused, and merged**.

```mermaid
sequenceDiagram
    participant Src as Input Source (Memory / JSON / YAML)
    participant F as LinkMLGraphFactory
    participant V as Stage 2 Hooks (Normalize & Validate)
    participant E as Stage 3a: extract_graph_data_v2
    participant DB as Stage 3b: Ladybug DB (Arrow LOAD FROM)
    participant R as Stage 4: reconcile_graph

    Src->>F: RecordEnvelope(instance, root_class_name, IngestContext)
    F->>V: normalize_envelope(env) -> canonical IDs
    F->>V: validate_envelope(env) -> Tier-2 deterministic report
    F->>E: extract_envelopes(envelopes, CompiledLinkMLPlan, backend)
    E->>DB: Batch PK lookups (_query_existing_db_keys & prefer_specific_enum)
    E-->>F: NodeDataCollection + list[RelationshipRecord] + warnings
    F->>DB: merge_nodes_batch (LOAD FROM arrow_table MERGE)
    F->>DB: merge_relationships_batch (Chunked 2,000-row Arrow LOAD FROM MERGE SET)
    F->>R: reconcile_graph(backend, result) -> Stage 4 cross-doc resolution & Tier-3 Cypher
    R-->>F: reconciliation_metrics
```

### Stage 1 — Pluggable Envelope Acquisition & Deterministic Routing
Inputs are wrapped in `RecordEnvelope(key, root_class_name, instance, context=IngestContext(...), content_hash)`:
- **In-Memory Batches (`ingest_models`):** Prefect tasks and interactive services pass validated Pydantic models + `IngestContext(opportunity_id=..., site_nom=...)` directly with zero disk I/O.
- **Directory & Catalog Discovery (`ingest_into_backend`):** Scans flat or nested `.json`/`.yaml` directories without locking projects into `<RootClassName>/*.json` folder names. When a schema defines multiple `view_root` classes, `_resolve_root_class_for_payload()` routes each file deterministically via:
  1. Single-root fast path,
  2. Explicit `_root_class` or `extraction_manifest.json` entry,
  3. Declared `kg_discriminator_path` + `kg_discriminator_values`, or
  4. Strict Pydantic validation against declared view roots.

### Stage 2 — Pre-Ingest Normalization & Tier-2 Deterministic Validation
Before any database write occurs, two overridable hooks execute per `RecordEnvelope`:
- **`normalize_envelope(envelope)`:** Synthesizes canonical, scope-prefixed business keys (preventing numeric ID collisions across sites or deals) and normalizes surface formatting.
- **`validate_envelope(envelope)`:** Runs pure-Python **Tier-2 intra-document validation**—checking rules that JSON Schema / Pydantic cannot express, such as internal foreign-key existence (`REF_NOT_FOUND`), XOR mutual exclusion across optional slots, acyclic composition graphs (DFS cycle detection), and domain state invariants.

### Stage 3 — `extract_graph_data_v2()` & High-Throughput PyArrow `LOAD FROM` Merge

1. **Recursive Context Propagation & JSON Shaping:**
   When traversing inlined child node slots, `extract_graph_data_v2()` clones `IngestContext` with `parent_pk`, `parent_name`, `parent_label`, and `slot_name`, allowing child nodes to mint deterministic composite keys (`"{context.project_id}_{slug:parent_name}_{slot_name}"`) without polluting the LLM extraction schema. Slots marked `kg_storage: json` with `kg_json_shape: kv_dict` automatically fold `list[KeyValueFact]` into compact JSON objects (`{"rto": "4h", "availability": "99.9%"}`).
2. **Instance-Level Ontology Projection (`resolve_linkml_instance_grounding`):**
   For every domain node, the extractor inspects its discriminator enum value (e.g., `type = BREAKER`), looks up `pv.meaning` and counterpart annotations in `SchemaView` (falling back to class-level SKOS mappings), expands CURIEs to full IRIs, and populates `_ontology_curie`, `_ontology_uri`, `_ontology_counterpart`, and `_ontology_subschema`.
3. **Order-Independent Entity Fusion (`_merge_node_properties`):**
   In multi-view extraction, a schematic diagram may observe equipment `EQ-6807` with generic `type = UNKNOWN` and `tracks = ["T1"]`, while an interlocking schedule observes `EQ-6807` with specific `type = SIGNAL` and `tracks = []`. Under `kg_merge_policy: prefer_specific_enum`:
   - Generic fallback enum tokens (`UNKNOWN`, `INCONNU`, `OTHER`, `UNSPECIFIED`, ...) **never overwrite** a specific enum value—nor its derived `_ontology_*` URI or display `name`—regardless of document ingestion order!
   - Multivalued list properties (`tracks`) merge via deterministic order-preserving set union.
   - JSON dictionary strings (`facts`) deep-merge keys across views.
   - On incremental runs against an existing Ladybug DB, `_reconcile_prefer_specific_with_db()` pre-fetches matching primary keys so existing specific DB rows are equally protected.
4. **Co-Habiting External FK Resolution (`_query_existing_db_keys`):**
   Pending edges first check intra-batch node keys; any unresolved endpoints are checked via a single batched `MATCH (n:Label) WHERE n.pk IN $cands` query per target table against Ladybug. Dangling references are handled according to `dangling_reference_policy` (`"warn"`, `"error"`, `"create_unresolved"`, or `"ignore"`).
5. **Vectorized PyArrow `LOAD FROM` Node & Relationship Merging (`merge.py`):**
   - **Nodes (`merge_nodes_batch`):** Scans typed PyArrow tables directly via `LOAD FROM arrow_table MERGE (n:Label {pk: pk}) ON CREATE SET ... ON MATCH SET ...` (excluding vector-indexed `*_embedding` columns on `ON MATCH` to respect Ladybug's index update invariant).
   - **Relationships (`merge_relationships_batch`):** Groups edges by `(from_type, to_type, rel_name)`, folds duplicate `(from_id, to_id)` pairs, introspects `REL TABLE` column types via `CALL table_info(...)`, builds typed PyArrow columns (`__p_<col>`), and executes chunked (`2,000` rows) vectorized merges:
     ```cypher
     LOAD FROM arrow_rel_table
     MATCH (from:Requirement {requirement_id: from_id}),
           (to:MarkdownSection {section_id: to_id})
     MERGE (from)-[r:EVIDENCED_BY]->(to)
     SET r.quote = CASE WHEN __p_quote IS NOT NULL AND __p_quote <> '' THEN __p_quote ELSE r.quote END
     ```
     Empirically, vectorized `LOAD FROM` merges `2,000` property-carrying edges in **~62 ms** vs. **~4,460 ms** for row-by-row parameterized Cypher (**>70× speedup**).
6. **Content-Addressed Fingerprinting & Parquet Bundle Cache:**
   `compute_source_fingerprint()` hashes `(factory_class, closure_hashes, per_file_sha256)`. Unchanged bundles bypass LLM/extraction work and reload pre-merged Arrow tables directly from Parquet.

### Stage 4 — Cross-Document Reconciliation & Tier-3 Graph Coherence
Once all views are merged into Ladybug, `reconcile_graph(backend, result)` executes cross-document reasoning that no single-document extractor can perform:
- **Deterministic Entity Resolution:** Matches `UnresolvedElement` labels harvested from visual schematics against authoritative registry/catalog nodes ingested from tabular schedules, creating explicit `RESOLVED_AS` (exact unique match) or `CANDIDATE_RESOLUTION` (ambiguous/multi-match) edges at **zero LLM cost**.
- **Tier-3 Cypher Ontological Checks:** Runs graph-wide Cypher queries detecting cross-view contradictions (e.g., an asset linked to conflicting parent zones across two documents, or a control route referencing an equipment subtype incompatible with its role).

---

## 5. The Meet-in-the-Middle ("Diamond") Architecture for Ontology Alignment

### 5.1 Solving the General Ontology Alignment Problem

Rather than forcing LLMs into a bloated top-down standard or settling for an ungrounded bottom-up silo, `genai-graph` implements a **Meet-in-the-Middle ("Diamond") Architecture**:

```mermaid
flowchart TD
    TOP["🏛️ TOP-DOWN: Industry Standard Ontology (OWL / XSD)\ne.g. IEC CIM, ISO 15926, HL7 FHIR, FIBO\nNormalized into Read-Only Reference LinkML (.yaml)"]

    BOT["📄 BOTTOM-UP: Raw Technical & Enterprise Sources\nSchematics/CAD · Control Matrices · Prose Tenders · ERP Catalogs"]

    LEFT["🔍 Bottom-Up Acquisition Views (LinkML tree_root)\n- Native source terminology (high LLM/VLM recall)\n- Compact schemas (<20 classes per view)\n- Epistemic escape hatches (UNKNOWN, UnresolvedElement)\n- Verbatim section/coordinate citations"]

    RIGHT["🧭 Top-Down Semantic Governance\n- Disambiguates homonym traps ('False Friends')\n- Reveals physical vs. functional counterpart dualities\n- Sharpens slot definitions & scoped enum glossaries\n- Isolates Local / Jurisdictional Extension Profile"]

    CENTER["💎 CANONICAL CORE & PROPERTY GRAPH (Ladybug DB)\n- Shared Canonical Entities + Local Extensions\n- Zero-token linkml_meta SKOS mappings & enum meanings\n- Commutative prefer_specific_enum cross-view fusion\n- Stage 4 Reconciliation + _ontology_curie / _ontology_uri"]

    BOT -->|"1. Empirical source induction"| LEFT
    TOP -->|"2. Semantic diff & prompt curation"| RIGHT
    LEFT -->|"3. Stage 1-3 LinkMLGraphFactory"| CENTER
    RIGHT -->|"4. Formal URI & counterpart grounding"| CENTER
    TOP -.->|"Design-time oracle & future SHACL/RDF export"| CENTER
```

### 5.2 How the Diamond Architecture Is Implemented Today

1. **Reference Standard Compilation (Top Apex):**
   External OWL ontologies and XML Schemas (XSD) are converted offline into a normalized, read-only LinkML reference schema (often 500–1,000+ classes). This artifact is **never** sent to an LLM; it serves as a machine-queryable dictionary during schema design and validation.
2. **Bilateral "Semantic Diff" & Prompt Feedback (Right Edge → Left Edge):**
   Comparing initial bottom-up document views against the reference ontology systematically uncovers four alignment patterns:
   - **Direct / Close Anchors:** Mapped via `exact_mappings` / `close_mappings` and enum `meaning` CURIEs.
   - **False Friends (Homonym Traps):** Prevents mapping superficially similar terms with incompatible meanings (e.g., a commercial *Schedule Path* vs. a safety-critical *Interlocking Route*, or a *Crossing Barrier* vs. an *Electrical Isolation Zone*).
   - **Physical vs. Functional Counterpart Duality:** Many engineering standards split an asset into a *physical infrastructure entity* (drawn on CAD/schematics) and a *functional control entity* (referenced in switching/interlocking logic). Our metamodel unifies them under a canonical site-scoped node for seamless Cypher traversal while recording both standard roles via `meaning` + `ontology_counterpart`!
   - **Explicit Local Extension Profile:** Concepts specific to an organization, jurisdiction, or regulatory regime where the international standard is silent receive first-class URIs under the project's own namespace rather than being shoehorned into inappropriate standard classes.
3. **Wave-Ordered Multi-View Ingestion & Glossary Feedback:**
   Orchestration flows execute **Wave 1 (Authoritative Tabular Registries & Catalogs)** before **Wave 2 (Visual Schematics & Narrative Documents)**, injecting Wave 1's verified entity inventory as a compact prompt variable into Wave 2 extractions, followed by Stage 4 deterministic reconciliation in Ladybug.

### 5.3 Current Limitations of Our Diamond Implementation & How to Improve It

While the architecture is proven in production, five targeted improvements will make it fully general and turnkey across any new domain:

| # | Current Implementation Gap | Proposed Architectural Improvement |
|---|---|---|
| **1** | **Unverified External CURIE Targets:** `kg_annotations_lint.py` validates internal `kg_*` graph targets, but does not yet verify that `exact_mappings: [cim:Breaker]` or `meaning: fhir:Observation` actually exist in the reference ontology file. | **Add `cli linkml check-alignment <app_schema.yaml> --reference <standard.yaml>`:** Cross-check every `class_uri`, `slot_uri`, `*_mappings`, and enum `meaning` CURIE against the compiled reference `SchemaView`, flagging typos, deprecated standard classes, and domain/range mismatches in CI. |
| **2** | **Imperative Python Hooks for Structural Reshaping:** Simple DTO-to-table projections (`kg_table` + `kg_key_template`) are declarative, but complex structural mappings (splitting one flat row into multiple domain nodes, unit conversions, or enum recoding) still live in Python `normalize_envelope()` overrides. | **Integrate `linkml-map` (`ObjectTransformer`) as Declarative Stage 2a** (detailed in Section 7 below), replacing custom Python normalization code with validated YAML `TransformationSpecification` files. |
| **3** | **Project-Specific Epistemic Reconciliation Code:** Each domain project currently defines its own `UnresolvedElement` class and Stage 4 `reconcile_graph()` Cypher queries. | **Standardize a Built-In Epistemic Mixin & Reconciler in `genai-graph`:** Provide a reusable `epistemic.yaml` LinkML import (`SourceArtifact`, `UnresolvedObservation`, `ResolutionEdge`) and a configurable `RegistryReconciler` stage in `LinkMLGraphFactory`. |
| **4** | **Static Enum Ceiling (~50–80 Permissible Values):** Static LinkML enums work well up to ~50 values, but binding directly to a 5,000-concept clinical or industrial taxonomy overflows prompt glossaries and constrained-decoding grammars. | **Two-Stage Retrieval-Grounded Dynamic Enums:** Pair LinkML `reachable_from` dynamic enum specifications with `EmbeddingsStore` / BM25 candidate retrieval—fetching top-$K$ ($K \le 15$) standard concepts per mention and dynamically synthesizing a `Literal[...]` Pydantic constraint at extraction time. |
| **5** | **One-Way Grounding (Into Ladybug Only):** Domain nodes carry `_ontology_curie` and `_ontology_uri` inside Ladybug, but exporting them back to standard RDF/Turtle, JSON-LD, or industry XML requires custom scripts. | **Generic JSON-LD / RDF / SHACL Export Bridge (`cli graph export-rdf`):** Use `SchemaView` mappings + `_ontology_uri` columns to serialize any Ladybug subgraph into JSON-LD or Turtle and validate it with LinkML's `ShaclGenerator` (`pyshacl`) for external digital-thread exchange. |

---

## 6. Candid Evaluation: Benefits and Limitations of LinkML

### 6.1 Summary of Benefits
- **Unified Contract Across Teams:** Domain experts, data engineers, and AI engineers collaborate on readable YAML (`description`, `examples`, `permissible_values`) rather than deciphering Python ASTs or OWL Manchester syntax (Moxon et al., 2026).
- **Decoupled Evolution:** Prompt guidance (`prompt.*`), ontology mappings (`*_mappings`, `meaning`), and Property Graph storage (`kg_*`) evolve without breaking LLM JSON Schemas (`clean_json_schema()`).
- **Zero Vendor / Compiler Lock-In:** Standard Python ecosystem (`pydantic` v2, `pyarrow`, `linkml-runtime`) with deterministic CI gates (`check`, `validate`, `validate-drift`).

### 6.2 Practical Limitations & How `genai-tk` / `genai-graph` Mitigate Them

| LinkML Limitation | Root Cause in Upstream LinkML | Mitigation in Our Stack |
|---|---|---|
| **1. `PydanticGenerator` Feature Gaps** | LinkML supports 10+ target generators; `PydanticGenerator` has partial coverage (~47% full / 52% partial on upstream compliance suites): `inlined: true` on keyed classes emits `dict[str, Union[str, T]]`, enum `is_a`/`inherits` drops parent values, and dynamic enums emit unconstrained `str`. | **`cli linkml check` (`linkml_validator.py`)** statically blocks all three footguns (`INLINED_AS_DICT`, `ENUM_INHERITANCE_DROPPED`, `DYNAMIC_ENUM_UNCONSTRAINED`) before codegen runs. |
| **2. Scalar-Only `annotations:` Parser** | `linkml-runtime` models `Annotation.value` as `Any` in metamodel docs, but `yaml_loader` rejects nested lists/dicts under `annotations:`. | Structured `kg_*` tags use YAML `\|` block scalars parsed via `yaml.safe_load()`, guarded by Pass 0 of **`kg_annotations_lint.py`**. |
| **3. No Native Property-Graph Metamodel** | LinkML models object trees and RDF triples; it lacks native constructs for attributed edges (`REL TABLE` properties), XOR edge dispatch, or upsert merge policies. | **`kg_annotations.yaml` + `LinkMLSchemaCompiler`** add first-class Property Graph semantics (`kg_role: edge`, `kg_dispatch_targets`, `kg_aux_relations`, `kg_merge_policy`). |
| **4. Post-Parse Referential & Rule Enforcement** | `PydanticGenerator` does not compile LinkML `rules` (preconditions/postconditions) or check `inlined: false` foreign-key integrity across sibling lists. | **Stage 2 `validate_envelope()`** (intra-document referential/invariant checks) + **Stage 3 `_query_existing_db_keys()`** (batch + DB FK resolution). |
| **5. Verbose Generated Code for Multi-Class Shared Tables** | Defining 10+ specialized LinkML assessment classes generates 10+ distinct Python classes even when they share 90% of slots and project to one DB table. | LinkML `is_a` / `mixins` reduce YAML duplication, and `LinkMLSchemaCompiler` automatically unions sibling classes sharing `kg_table`. |

---

## 7. Study & Integration Blueprint: `linkml-map` (`https://linkml.io/linkml-map/`)

### 7.1 What `linkml-map` Is and How Its Metamodel Works

[**LinkML-Map**](https://linkml.io/linkml-map/) (`linkml-map` package, schema `https://w3id.org/linkml/transformer`) is the official declarative data-transformation and schema-profiling engine in the LinkML ecosystem. Its core artifact is a YAML **`TransformationSpecification`** that maps instances of a **Source LinkML Schema** into instances of a **Target LinkML Schema**:

- **`class_derivations` (`ClassDerivation`):** Declares how each target class is populated (`populated_from: SourceClass`), supports multi-table **`joins`** (`source_key` / `lookup_key`), and controls bulk structural copying via **`copy_directives`**.
- **`slot_derivations` (`SlotDerivation` — scoped inside each `ClassDerivation`):**
  - **Direct & Dot-Path Mapping:** `populated_from: source_slot` or reference traversal (`populated_from: org_id.name`).
  - **Safe Python Expressions (`expr`):** Evaluated in a sandboxed `asteval` interpreter (e.g., `expr: "'{site_code}_EQ_' + str(raw_id).strip()"` or `expr: "monthly_qty * 12"`), plus constant injection (`value:`).
  - **Dimensional Unit Conversion (`unit_conversion`):** Automatic UCUM/SI conversion via `pint` (`target_unit: MW` from `kW`).
  - **Stringification & Delimited Lists (`stringification`):** Splits/joins pipe- or comma-delimited tabular strings into multivalued lists (`delimiter: '|'`), or serializes nested objects.
  - **Nested `object_derivations` & `value_mappings`:** Reshapes nested sub-objects inline and applies precedence-ordered lookup tables.
  - **Relationship Inversion (`inverse_of`):** Flips parent-to-child containment into child-to-parent foreign keys (or vice versa).
- **`enum_derivations` (`EnumDerivation` & `PermissibleValueDerivation`):** Declaratively translates source vocabulary tokens (e.g., `"8x5"`, `"Mon-Fri business hours"`) into canonical target enum values (`SW_8X5`).
- **Execution Engines & CLI Tooling:**
  - **`ObjectTransformer` (Production Python Engine):** Executes the full specification row-by-row or object-by-object, coercing outputs to target slot ranges, resolving permissible values, and supporting JSON, YAML, JSONL, TSV/CSV (streaming), and Parquet.
  - **`validate-spec`:** Statically validates a `TransformationSpecification` against both source and target `SchemaView`s before runtime (catching nonexistent source slots or uncoerced range overrides).
  - **`derive-schema` (`SchemaMapper`):** Compiles an implicit target LinkML schema ("profile") from a source schema + transformation spec.
  - **`invert`:** Automatically inverts reversible transformation specs (renames, `unit_conversion`, `stringification`—note that arbitrary `expr` formulas are non-invertible).
  - *Important Caveat:* `SQLCompiler` / `DuckDBTransformer` in upstream `linkml-map` is currently an **experimental stub** supporting only plain `populated_from` column renames; any `expr`, `unit_conversion`, or complex derivation must run through **`ObjectTransformer`**.

---

### 7.2 Why `linkml-map` Complements (Rather Than Replaces) `LinkMLSchemaCompiler`

A critical architectural insight is recognizing the exact boundary between **`linkml-map`** and **`LinkMLSchemaCompiler` + `extract_graph_data_v2`**:

| Responsibility | `linkml-map` (`ObjectTransformer`) | `LinkMLSchemaCompiler` + `LinkMLGraphFactory` |
|---|---|---|
| **Primary Abstraction** | **Model-to-Model** (`Source Tree/Table` → `Target Tree/Table`) | **Model-to-Property-Graph** (`Canonical Models` → `Ladybug Nodes & Rel Tables`) |
| **Unit conversion, `expr` formulas & enum recoding** | **Native, declarative & statically validated (`validate-spec`)** | Currently requires custom Python `normalize_envelope()` code |
| **Schema subsetting / profiling from huge standards** | **Native (`derive-schema` + `copy_directives`)** | Manual authoring |
| **Bidirectional export to external exchange formats** | **Native (`ObjectTransformer` + `invert`)** | Currently manual |
| **Multi-endpoint `CREATE REL TABLE` & `ALTER TABLE` DDL** | Not supported (no Property Graph backend) | **Native (`create_schema` v2)** |
| **Stateful cross-document fusion (`prefer_specific_enum`)** | Stateless per-record/join transform | **Native (`_merge_node_properties` + DB reconciliation)** |
| **Co-habiting `DocumentGraph` FK lookup & PyArrow `LOAD FROM`** | Not supported | **Native (`_query_existing_db_keys` + vectorized `merge.py`)** |

Together, they form a **zero-boilerplate declarative pipeline**:
1. **`linkml-map`** handles **horizontal / vertical model translation** (Bottom-Up View DTOs or Legacy CSVs $\rightarrow$ Canonical Domain Entities, and Canonical Entities $\rightarrow$ Standard Exchange Payloads).
2. **`LinkMLSchemaCompiler` + `LinkMLGraphFactory`** handles **graph materialization, cross-document fusion, and Ladybug execution**.

---

### 7.3 Four High-Impact Integration Patterns for `genai-tk` & `genai-graph`

#### Pattern 1 — Declarative Stage 2a Normalization in `LinkMLGraphFactory`
Today, subclasses of `LinkMLGraphFactory` override `normalize_envelope()` in Python to mint canonical site/deal IDs, harmonize units, or reshape legacy dicts. By adding an optional `transform_specs: dict[str, Path]` attribute to `LinkMLGraphFactory`, Stage 2a becomes 100% declarative YAML:

```yaml
# transforms/datasheet_to_canonical.map.yaml
id: https://example.org/transforms/datasheet_to_canonical
title: Map Bottom-Up Equipment Datasheet View to Canonical Grid Entities
source_schema: ../schema/views/equipment_datasheet_view.yaml
target_schema: ../schema/canonical/grid_core.yaml

class_derivations:
  FieldEquipment:
    populated_from: ExtractedDatasheetRow
    slot_derivations:
      id:
        expr: "'EQ_' + upper(substation_code) + '_' + str(tag_number).strip()"
      identifiant:
        populated_from: tag_number
      type:
        populated_from: raw_category
      rated_power_mw:
        populated_from: rated_power_kw
        unit_conversion:
          source_unit: kW
          target_unit: MW
      feeder_ids:
        populated_from: connected_feeders_csv
        stringification:
          delimiter: ","
          reversed: true

enum_derivations:
  EquipmentKindEnum:
    populated_from: RawDatasheetCategoryEnum
    permissible_value_derivations:
      CIRCUIT_BREAKER:
        populated_from: CB
      DISCONNECTOR:
        populated_from: DISC
      UNKNOWN:
        populated_from: UNSPECIFIED
```

**Benefits:**
- Eliminates imperative Python DTO-reshaping code (`normalize_envelope` / `migrate_legacy_*`).
- `IngestContext` fields (`project_id`, `site_code`, `source_key`) can be injected into `ObjectTransformer` session bindings so `expr` formulas have full access to runtime context.
- CI validates every mapping file statically via `linkml-map validate-spec` whenever either the view schema or canonical schema changes!

#### Pattern 2 — Top-Down Standard Profiling via `derive-schema`
When onboarding a new domain governed by a 700-class standard ontology (`iec_cim.yaml` or `iso15926.yaml`), architects can write a concise `TransformationSpecification` selecting the 15 relevant classes and slots (`copy_directives`), then run `linkml-map derive-schema` to generate a clean, LLM-sized canonical schema that automatically retains provenance links to the parent standard.

#### Pattern 3 — Bidirectional Standard Exchange Export (`Canonical KG -> Standard Payload`)
To export reconciled entities from Ladybug into an external simulation or regulatory tool:
1. Query canonical nodes and relationships from Ladybug into dicts,
2. Run `ObjectTransformer` with a `canonical_to_standard.map.yaml` spec (or an automatically `invert`-ed spec for symmetric mappings), and
3. Validate the resulting payload against the standard's LinkML/SHACL schema.

#### Pattern 4 — Unified Tabular / ERP Catalog Ingestion (`joins` + Streaming CSV/Parquet)
Legacy ERP exports and multi-sheet spreadsheets often require joining a header table with a line-item or bridge table before graph ingestion. `linkml-map`'s streaming `joins:` capability transforms multi-CSV/TSV/Parquet inputs into validated canonical LinkML objects that feed directly into `LinkMLGraphFactory.ingest_models()`, unifying `TableBackedFactory` and `LinkMLGraphFactory` under a single declarative contract.

### 7.4 Recommended Phased Rollout for `linkml-map`

1. **Phase A (`genai-tk` Optional Extra & CLI):** Add `linkml-map` to the `linkml` optional dependency group in `genai-tk`, and expose `cli linkml map-check <spec.yaml>` (wrapping `validate-spec`) plus `cli linkml map-data` in `commands_linkml.py`.
2. **Phase B (`LinkMLGraphFactory` Stage 2a Integration):** Add `transform_specs: dict[str, str | Path] = Field(default_factory=dict)` (keyed by source `root_class_name`) on `LinkMLGraphFactory`. When present, `normalize_envelope()` runs `ObjectTransformer.map_object()` (injecting `envelope.context` fields) and validates the transformed target Pydantic instance before Stage 2b (`validate_envelope`) and Stage 3 (`extract_graph_data_v2`).
3. **Phase C (Graph Export Bridge):** Add `LinkMLGraphFactory.export_mapped_objects(backend, spec_path)` to project canonical Ladybug subgraphs into external standard exchange models via `ObjectTransformer`.

---

## 8. References & Cross-Links

- **LinkML Foundational Paper:** Moxon SAT, Solbrig H, Unni DR, et al. *"LinkML: an open data modeling framework."* **GigaScience**. 2026;15:giaf152. [https://doi.org/10.1093/gigascience/giaf152](https://doi.org/10.1093/gigascience/giaf152)
- **LinkML-Map Documentation:** [https://linkml.io/linkml-map/](https://linkml.io/linkml-map/)
- **Implementation Modules:**
  - `genai_graph/kg/schema/kg_annotations.yaml` — Declarative `kg_*` metamodel extension schema
  - `genai_graph/kg/schema/kg_annotations_lint.py` — Static raw-YAML and `SchemaView` target validator
  - `genai_graph/kg/factories/linkml_factory.py` — `LinkMLSchemaCompiler`, `extract_graph_data_v2`, and `LinkMLGraphFactory`
  - `genai_graph/kg/ingest/extract.py` & `genai_graph/kg/ingest/merge.py` — Multi-endpoint DDL evolution & vectorized PyArrow `LOAD FROM` batch merging
  - `genai_graph/kg/schema/resolved.py` — Ontology-aware `ResolvedSchema` v2
- **Related Design & Domain Guides:**
  - [01_knowledge_graph_architecture.md](01_knowledge_graph_architecture.md) — Ladybug Embedded Engine & Batch MERGE Mechanics
  - [02_document_graph_decomposition.md](02_document_graph_decomposition.md) — Hierarchical Document Graph (`Document` / `MarkdownSection` co-habitation)
  - [../general/ontologies_semantic_layer.md](../general/ontologies_semantic_layer.md) — Ontologies, Semantic Layers, and the Agentic "Meaning Stack"
  - `genai-tk/docs/linkml.md` — Structured Extraction with `LinkMLContract` & `LinkMLProcessor`
