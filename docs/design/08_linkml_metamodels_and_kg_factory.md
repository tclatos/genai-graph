# Design 08: LinkML Metamodels, Declarative KG Compilation & Ontology Alignment

## 1. Architectural Motivation: Bridging Extraction Schemas and Formal Ontologies

Constructing an enterprise Knowledge Graph (KG) from heterogeneous sources—technical schematics, engineering schedules, regulatory matrices, commercial spreadsheets, and relational catalogs—confronts a fundamental modeling dilemma:

1. **Pure Bottom-Up Schemas (Source-Induced Data Transfer Objects (DTOs) ):**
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
| `kg_target` | FK slot, inline edge, context link, or edge class | Target class or `kg_table` label(s). Supports **polymorphic target lists** (`"Equipment, LogicalSection"`), resolved against extracted or DB keys! |
| `kg_from_target` | FK slot or edge class | Source node class or `kg_table` label(s) for a standalone edge class. |
| `kg_endpoint` | Slot on an edge class | Explicit endpoint role: `"from"` (source) or `"to"` (target). |
| `kg_from` / `kg_to` | Slot on an edge class | Boolean flag designating slot as source (`kg_from: true`) or target (`kg_to: true`). |
| `kg_relation_direction` | Slot with `kg_relation` | `"out"` `(Self)-[:REL]->(Target)` (default) or `"in"` `(Target)-[:REL]->(Self)`. |
| `kg_storage` | Sub-model / list / excluded slot | `"struct"` (typed Ladybug `STRUCT(...)`), `"json"` (serialized JSON `STRING` with `kg_json_shape: list \| kv_dict`), or `"exclude"` (strip from node table when projected purely as edges). |
| `kg_anchor_relation` | Child node slot on `view_root` | Emits `(AnchorNode)-[:REL]->(ChildNode)` automatically for every item in the slot. |
| `kg_ignore` | Any slot | Excludes transient/epistemic fields from node and edge property tables. |

##### C. Reified Edge Classes (`kg_role: edge`) & Convention-Over-Configuration

Property graphs shine when relationships carry rich typed metadata (states, quotes, confidence scores, rule provenance).

> **Why `kg_from_slot` and `kg_to_slot` exist (Document-to-Graph Impedance Match):**
> In a native Property Graph database, an edge table natively links `FROM NodeA TO NodeB`; it does not store foreign key columns.
> However, LinkML extraction models represent data extracted by LLMs or spreadsheets as flat JSON/Pydantic DTOs (e.g. `{"route_id": "R1", "switch_id": "SW1", "position": "NORMAL"}`).
> `kg_from_slot` and `kg_to_slot` bridge this impedance match by telling the graph compiler which object fields hold the primary keys of the endpoints, and automatically stripping those fields from the edge's property table in Ladybug so they are not duplicated as properties.

###### Convention-Over-Configuration Inference Rules

To eliminate redundant boilerplate, `LinkMLSchemaCompiler` automatically infers missing annotations:
1. **Endpoint Slot Inference:**
   - Conventional names (`source_id`, `from_id`, `src_id` / `target_id`, `to_id`, `dst_id`) are resolved automatically without annotations.
   - If target classes are declared (`kg_from_target`, `kg_target`), slots whose names match the target (e.g. `itineraire_id` $\rightarrow$ `Itineraire`, `equipement_id` $\rightarrow$ `EquipementFerroviaire`) are automatically bound as `from_slot` and `to_slot`.
   - Slots can alternatively carry slot-level `range` (pointing to a node class), `kg_endpoint: from|to`, or `kg_from: true` / `kg_to: true`.
2. **Target Class Inference:**
   - If `kg_from_target` or `kg_target` is omitted, the compiler inspects slot LinkML ranges and slot name stems against all known node classes.
   - `kg_to_target` is unified into `kg_target` (both accepted; `kg_target` preferred).
3. **Relation Name Inference:**
   - If `kg_relation` is omitted, it defaults to `UPPER_SNAKE_CASE` of the class name, automatically stripping suffixes like `Edge`, `Relation`, `Rel`, and `Requirement` (e.g. `DeviceLockRequirement` $\rightarrow$ `DEVICE_LOCK`).

###### Four Unified Flavors

```yaml
classes:
  # Flavor 1 — Reified Binary Edge with Typed Properties (Concise vs Explicit)
  # Concise (recommended): zero from_slot/to_slot, unified kg_target, inferred relation
  SwitchPositionRequirement:
    annotations:
      kg_role: edge
      kg_from_target: ControlRoute
      kg_target: FieldEquipment
      # kg_from_slot: route_id     <-- inferred from route_id -> ControlRoute
      # kg_to_slot: switch_id      <-- inferred from switch_id -> FieldEquipment
      # kg_relation: REQUIRES_POS  <-- optional override (defaults to SWITCH_POSITION)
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
      kg_target: MarkdownSection          # External DocumentGraph node!
      # kg_to_slot: section_id             <-- inferred from section_id -> MarkdownSection
      kg_prop_map: "{verbatim_quote: quote}"
    attributes:
      section_id: {required: true}
      doc_name: {}
      verbatim_quote: {required: true}

  # Flavor 3 — Conditional / XOR Multi-Target Dispatch Edge
  SafetyInterlockRule:
    annotations:
      kg_role: edge
      kg_from_target: IsolationZone
      # kg_from_slot: zone_id              <-- inferred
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
      kg_from_target: ControlRoute
      kg_target: FieldEquipment
      # kg_from_slot: route_id, kg_to_slot: signal_id <-- inferred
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
   Extraction schemas frequently define distinct LinkML classes for specialized assessments or view-specific Data Transfer Objects (DTOs) (for example, 11 typed dimension-assessment classes in a commercial contract schema) that all represent facets of a single canonical graph entity (`DimensionAssessment`). When Pass 2 encounters multiple LinkML classes sharing `kg_table: DimensionAssessment`, it unions their `json_fields`, `explicit_excluded_fields`, `extra_columns`, and non-overlapping scalar Pydantic fields into a single canonical `GraphNode` and Ladybug table.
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
    participant V as Stage 2 Hooks (linkml-map, Normalize & Validate)
    participant E as Stage 3a: extract_graph_data_v2
    participant DB as Stage 3b: Ladybug DB (Arrow LOAD FROM)
    participant R as Stage 4: Reconcilers & Tier-3 Cypher

    Src->>F: RecordEnvelope(instance_or_dict, root_class_name, IngestContext)
    F->>V: apply_transform_spec(env) -> linkml-map + remap_view_foreign_keys
    F->>V: normalize_envelope(env) -> post-map edge/epistemic IDs
    F->>V: validate_envelope(env) -> Tier-2 deterministic report
    F->>E: extract_envelopes(envelopes, CompiledLinkMLPlan, backend)
    E->>DB: Batch PK lookups (_query_existing_db_keys & prefer_specific_enum)
    E-->>F: NodeDataCollection + list[RelationshipRecord] + warnings
    F->>DB: merge_nodes_batch (LOAD FROM arrow_table MERGE)
    F->>DB: merge_relationships_batch (Chunked 2,000-row Arrow LOAD FROM MERGE SET)
    F->>R: reconcile_graph(backend, result) -> RegistryReconciler, ConceptGrounder, extra hook
    R-->>F: reconciliation_metrics
```

### Stage 1 — Pluggable Envelope Acquisition & Deterministic Routing
Inputs are wrapped in `RecordEnvelope(key, root_class_name, instance, context=IngestContext(...), content_hash)`:
- **In-Memory Batches (`ingest_models`):** Prefect tasks and interactive services pass validated Pydantic models—or raw JSON/YAML `dict`s matched to `transform_specs`—plus `IngestContext(opportunity_id=..., site_nom=...)` directly with zero disk I/O.
- **Directory & Catalog Discovery (`ingest_into_backend`):** Scans flat or nested `.json`/`.yaml` directories without locking projects into `<RootClassName>/*.json` folder names. When a schema defines multiple `view_root` classes, `_resolve_root_class_for_payload()` routes each file deterministically via:
  1. Single-root fast path,
  2. Explicit `_root_class` or `extraction_manifest.json` entry,
  3. Declared `kg_discriminator_path` + `kg_discriminator_values`,
  4. `transform_specs` source-schema slot matching (allowing raw legacy JSON/YAML files to enter Stage 2a without generated source Pydantic classes), or
  5. Strict Pydantic validation against declared view roots.

### Stage 2 — Declarative `linkml-map` Transformation, Normalization & Tier-2 Validation
Before any database write occurs, three sequential steps execute per `RecordEnvelope`:
- **Stage 2a-1 (`apply_transform_spec`):** When `transform_specs` registers a `TransformationSpecification` for `envelope.root_class_name`, `LinkMLGraphFactory` transforms the payload via `linkml-map`'s `ObjectTransformer` (exposing `IngestContext` and domain helpers via `get_transform_functions()` as `ctx(...)`), automatically rewrites intra-view foreign keys via `remap_view_foreign_keys()` whenever node primary keys are reminted, and validates the output against the target `view_root` Pydantic model.
- **Stage 2a-2 (`normalize_envelope`):** Optional Python hook for post-map adjustments that depend on multi-item indexing or cross-list promotion (e.g., deterministic edge IDs or promoting untyped references).
- **Stage 2b (`validate_envelope`):** Runs pure-Python **Tier-2 intra-document validation**—checking rules that JSON Schema / Pydantic cannot express, such as internal foreign-key existence (`REF_NOT_FOUND`), XOR mutual exclusion across optional slots, acyclic composition graphs (DFS cycle detection), and domain state invariants.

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

### Stage 4 — Cross-Document Reconciliation, Concept Grounding & Tier-3 Graph Coherence
Once all views are merged into Ladybug, `reconcile_graph(backend, result)` executes configured `Reconciler`s (`genai_graph.kg.reconcile`) in order, followed by the domain `reconcile_graph_extra()` hook:
- **`RegistryReconciler` (Deterministic Entity Resolution):** Matches unresolved observation nodes (e.g., `UnresolvedObservation` from `epistemic.yaml` or domain equivalents) against authoritative registry/catalog tables using case-, accent-, and punctuation-normalized matching across scalar and multivalued (`STRING[]`) fields (with optional `observation_where` / `registry_where` Cypher filters), creating explicit `RESOLVED_AS` (unique match) or `CANDIDATE_RESOLUTION` (ambiguous/multi-match) edges at **zero LLM cost**.
- **`ConceptGrounder` (3-Tier Taxonomy Grounding):** Grounds free-text mentions against a reference LinkML taxonomy via (1) normalized exact alias lookup (`ALIAS_EXACT`), (2) vector cosine top-$K$ retrieval, and (3) `rapidfuzz` lexical fallback (`WRatio`), writing `_ontology_curie` / `grounding_score` on grounded nodes and `CANDIDATE_CONCEPT` edges toward `GroundedConcept` nodes for human review.
- **Tier-3 Cypher Ontological Checks (`reconcile_graph_extra`):** Runs domain-specific graph-wide Cypher queries detecting cross-view contradictions (e.g., an asset linked to conflicting parent zones across two documents, or a control route referencing an equipment subtype incompatible with its role).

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
    TOP -.->|"Design-time oracle, check-alignment & ConceptGrounder"| CENTER
```

### 5.2 Core Mechanisms of the Diamond Architecture

1. **Reference Standard Compilation & CURIE Alignment Gate (Top Apex → Right Edge):**
   External OWL ontologies and XML Schemas (XSD) are converted offline into a normalized, read-only LinkML reference schema (often 500–1,000+ classes). This artifact is **never** sent to an LLM; instead, it serves as:
   - A design-time dictionary during schema authoring,
   - A CI alignment authority via **`cli linkml check-alignment <app_schema.yaml> --reference <standard.yaml>`** (and `--reference/-r` on `cli linkml check` / `validate`), which verifies every `class_uri`, `slot_uri`, `*_mappings`, enum `meaning`, and `ontology_counterpart` CURIE—catching unknown targets (with fuzzy suggestions), undeclared or sibling-namespace prefixes (`KG_ALIGN_PREFIX_MISMATCH`), deprecated targets, and `class_uri`↔`slot` kind mismatches (`KG_ALIGN_KIND_MISMATCH`), and
   - A runtime lookup taxonomy for `ConceptGrounder`.
2. **Bilateral "Semantic Diff" & Prompt Feedback (Right Edge → Left Edge):**
   Comparing initial bottom-up document views against the reference ontology systematically uncovers four alignment patterns:
   - **Direct / Close Anchors:** Mapped via `exact_mappings` / `close_mappings` and enum `meaning` CURIEs.
   - **False Friends (Homonym Traps):** Prevents mapping superficially similar terms with incompatible meanings (e.g., a commercial *Schedule Path* vs. a safety-critical *Interlocking Route*, or a *Crossing Barrier* vs. an *Electrical Isolation Zone*).
   - **Physical vs. Functional Counterpart Duality:** Many engineering standards split an asset into a *physical infrastructure entity* (drawn on CAD/schematics) and a *functional control entity* (referenced in switching/interlocking logic). Our metamodel unifies them under a canonical site-scoped node for seamless Cypher traversal while recording both standard roles via `meaning` + `ontology_counterpart`.
   - **Explicit Local Extension Profile:** Concepts specific to an organization, jurisdiction, or regulatory regime where the international standard is silent receive first-class URIs under the project's own namespace rather than being shoehorned into inappropriate standard classes.
3. **Declarative Model Translation via `linkml-map` (Left Edge → Center):**
   Instead of writing imperative Python adapters to align primary keys, convert units, or recode source vocabularies across views, `LinkMLGraphFactory.transform_specs` runs statically validated `linkml-map` YAML specifications (`cli linkml map-check --strict`) at Stage 2a, paired with `remap_view_foreign_keys()` to keep intra-document foreign keys consistent (detailed in Section 7).
4. **Standardized Epistemic Layer & Wave-Ordered Reconciliation (Bottom → Center):**
   - **Reusable Epistemic Mixin (`genai_graph/kg/schema/epistemic.yaml`):** Provides `SourceArtifact`, `UnresolvedObservation`, `ResolvedAs`, `CandidateResolution`, `GroundedConcept`, and `CandidateConcept` (`ontology_layer: epistemic`) so observation uncertainty and provenance stay cleanly separated from domain assertions.
   - **Wave-Ordered Ingestion & Glossary Feedback:** Orchestration flows execute **Wave 1 (Authoritative Tabular Registries & Catalogs)** before **Wave 2 (Visual Schematics & Narrative Documents)**, injecting Wave 1's verified entity inventory as a compact prompt variable into Wave 2 extractions, followed by Stage 4 `RegistryReconciler` and `ConceptGrounder` execution in Ladybug.

### 5.3 The Grounding Reconciler (`ConceptGrounder`) as the Runtime Diamond Keystone

#### 5.3.1 Architectural Role: Connecting the Top Apex to Bottom-Up Observations
In the Diamond architecture (Section 5.1), the top apex represents an authoritative, formal industry ontology (such as IEC CIM, railML 3.2, FIBO, or ISO 15926) containing hundreds or thousands of classes and standardized permissible values. Conversely, the bottom apex represents heterogeneous engineering sources where concepts appear as free-text strings, abbreviations, local codes, or noisy OCR tokens (e.g., `"VP"`, `"aiguille talon"`, `"signal lumineux d'arrêt"`, `"voie de service"`).

If the extraction pipeline forces the LLM to choose directly among 1,000 top-down standard classes during page processing:
- The finite-state token grammar explodes, diluting LLM attention (Failure Mode 1),
- The extractor hallucinates intermediate topological join entities (Failure Mode 3), and
- Token latency and cost increase dramatically.

If the pipeline performs no semantic grounding, the resulting graph degenerates into an ungrounded string silo without standard interoperability.

**`ConceptGrounder` (`genai_graph/kg/reconcile/concept.py`) is the runtime keystone that resolves this tension.** Operating as a deterministic Stage-4 reconciler inside `LinkMLGraphFactory`, it grounds free-text mentions extracted by bottom-up views against the read-only LinkML reference taxonomy, decoupling high-recall bottom-up extraction from strict semantic governance.

```mermaid
flowchart LR
   subgraph Input["Extracted Mention"]
       M["Free-Text Mention\ne.g. 'Voie principale', 'VP', 'signal lumineux'"]
   end

   subgraph Grounder["ConceptGrounder 3-Tier Pipeline"]
       T1["Tier 1: Normalized Exact & Alias Match\nnormalize_match_value() O(1) dict\nScore = 1.0 (ALIAS_EXACT)"]
       T2["Tier 2: Semantic Vector Retrieval\nInMemoryVectorStore (genai-tk get_embeddings)\nCosine similarity Score in [0.0, 1.0]"]
       T3["Tier 3: Bounded Lexical Permutation\nrapidfuzz WRatio\nScore in [0.0, 1.0] (lexical:matched)"]
   end

   subgraph Outcome["Epistemic Decision & Graph Write"]
       G["Score >= ground_threshold (0.85)\n-> Write _ontology_curie on Node\nStatus: GROUNDED"]
       C["ground_threshold > Score >= candidate_threshold (0.60)\n-> Materialize CANDIDATE_CONCEPT Rel\nStatus: CANDIDATES / AMBIGUOUS"]
       U["Score < candidate_threshold\n-> Status: UNGROUNDED\n(Taxonomy gap / Out-of-vocabulary)"]
   end

   M --> T1
   T1 -->|No match| T2
   T2 -->|No embedder / error| T3
   T1 -->|Hit| G
   T2 --> Outcome
   T3 --> Outcome
```

#### 5.3.2 Three-Tier Retrieval Mechanics
1. **Tier 1 — $O(1)$ Normalized Exact & Alias Match (`ALIAS_EXACT`):**
   The reconciler indexes all reference permissible values, class titles, descriptions, and LinkML `aliases:` into a normalized hash map (`normalize_match_value`, performing Unicode NFKD normalization, diacritic stripping, punctuation collapse, and whitespace normalization).
   - *Performance:* $O(1)$ lookup, $<0.1\,\text{ms}$ latency, zero token cost.
   - *Precision:* $1.0$, immediately resolving standard synonyms and approved operational acronyms (e.g., `"VP"` $\rightarrow$ `rtm:MainTrack`).
2. **Tier 2 — Semantic Vector Top-$K$ Retrieval (`InMemoryVectorStore`):**
   When exact matching misses, `ConceptGrounder` delegates to `langchain_core.vectorstores.InMemoryVectorStore` initialized with embeddings resolved directly from `genai-tk` (`get_embeddings(embeddings=config.embeddings_id, cache_embeddings=True)`).
   - Each concept entry is vectorized in memory combining its canonical label, synonyms, and description.
   - Vector similarity is evaluated via cosine distance, handling paraphrases and domain conceptual descriptions without external vector database dependencies.
3. **Tier 3 — Bounded Lexical Permutation Fallback (`rapidfuzz` `WRatio`):**
   When embeddings are unavailable or vector search encounters an out-of-vocabulary exception, the grounder falls back to `rapidfuzz.process.extract` with `WRatio` scoring, tolerating character transpositions, accents, and OCR noise.

#### 5.3.3 Epistemic Separation & Batch Graph Writes
In accordance with the Diamond architecture's epistemic invariants (`genai_graph/kg/schema/epistemic.yaml`):
- **Definitive Resolutions ($\ge 0.85$):** Write canonical CURIEs (`_ontology_curie`) and scores directly onto the domain node, leaving the domain graph clean and uncluttered.
- **Ambiguous & Review Candidates ($0.60 \le \text{score} < 0.85$):** Never pollute canonical domain fields with uncertain data. Instead, they materialize `CANDIDATE_CONCEPT` edges targeting `GroundedConcept` nodes (`create_grounded_concept_node()`), preserving candidate score, match method, and verbatim matched label for human-in-the-loop audit.
- **Batching & DDL Delegation:** Graph writes are collected in-memory and flushed in vectorized batches (`UNWIND $batch AS item MERGE ...`), while table schemas are pre-declared in `GraphSchema` via `epistemic.py`, eliminating ad-hoc DDL queries at runtime.

---

### 5.4 Candid Evaluation of Concept Grounding: Pros, Limits & Improvements

#### 5.4.1 Summary of Strengths
1. **Zero-Token Fast Path:** Over 65–85% of real-world domain mentions hit Tier 1 exact/alias matches, executing in microseconds with zero LLM API cost.
2. **Lightweight & In-Memory:** By leveraging `InMemoryVectorStore`, the reconciler requires no heavy external vector databases (Chroma, PgVector, Qdrant) for taxonomy lookup.
3. **Auditability & Epistemic Cleanliness:** Sub-threshold proposals are never lost or forcefully rounded; they become first-class graph edges (`CANDIDATE_CONCEPT`) queryable via Cypher for quality assurance.
4. **Decoupled Architecture:** Document extractors remain simple, focusing on textual fidelity without needing access to a 1,000-class standard taxonomy.

#### 5.4.2 Inherent Limitations of the Current Approach

| Limitation | Technical Mechanism | Concrete Failure Mode |
|---|---|---|
| **1. Context-Blind Mention Matching** | `ground(mention)` operates exclusively on the isolated mention string, ignoring neighboring nodes in the Property Graph. | A mention `"Section"` on an electrical schematic should ground to an electrical isolation zone, whereas the same word on an interlocking table should ground to a track occupancy section (`TvdSection`). Isolated vector search cannot tell them apart. |
| **2. Polysemy & False Friends** | Similar strings map to overlapping vector spaces despite orthogonal domain semantics. | Sub-packages of large standards frequently share vocabulary (e.g. `Route` as a physical geometric track alignment vs. `Route` as a signaling route locking path). |
| **3. Static Threshold Rigidity** | Global scalar thresholds (`ground_threshold=0.85`, `candidate_threshold=0.60`) treat all ontology packages uniformly. | Dense taxonomy branches with fine-grained subtypes (e.g., 20 distinct types of signals) require narrower disambiguation thresholds than sparse top-level categories. |
| **4. Cold-Start Jargon on Dense Embeddings** | General-purpose embedding models (e.g. OpenAI text-embedding-3, Qwen) have weak representations for proprietary industrial acronyms (e.g. `ZEP`, `DMT`, `PCD`, `Au`). | Dense vector retrieval can score irrelevant concepts higher than the true acronym match if the acronym was not in the model's pretraining corpus. |

#### 5.4.3 Delivered Implementation: Fast System 1 Decision Model Arbitration (`genai-tk`)

To resolve the gap between vector retrieval (fast but context-blind) and human review (slow and manual), `ConceptGrounder` (`genai_graph/kg/reconcile/concept.py`) provides an automated **Tier 2.5: System 1 Decision Model** integrated with `genai-tk`'s calibrated decision framework (`genai_tk/core/decision_models/`, Design 04).

##### The Categorical `Choice` Primitive for Concept Arbitration
Instead of generating conversational text or prompting a full System 2 LLM, `ConceptGrounder` evaluates narrow, structured classification questions in sub-100ms using the **`Choice`** primitive:

```mermaid
flowchart TD
   subgraph Retrieval["Tier 2: Vector Top-K Retrieval"]
       M["Mention: 'section de voie non electrifiee'"] --> RET["InMemoryVectorStore Retrieval"]
       RET --> CANDS["Top 3 Candidates:\n1. rtm:NonElectrifiedTrackSection (score: 0.78)\n2. rtm:NeutralSection (score: 0.74)\n3. rtm:SidingTrack (score: 0.65)"]
   end

   subgraph Decision["Tier 2.5: System 1 Decision Model (genai-tk)"]
       STATE["Structured Context:\n- Parent Node: Voie {electrifiee: false}\n- Document: Fiche 2A2\n- Neighbor: PosteAiguillage {type: PAI}"]
       QUEST["ChoiceQuestion:\n'Given the engineering context, which standard concept\nbest classifies this track element?'"]
       DM["DecisionModel (Choice Primitive)\nEvaluates State + Candidates"]
       CANDS --> DM
       STATE --> DM
       QUEST --> DM
       DM --> PROB["Calibrated Probabilities:\nrtm:NonElectrifiedTrackSection: 0.92\nrtm:NeutralSection: 0.05\nrtm:SidingTrack: 0.03"]
   end

   subgraph Action["Automated Resolution"]
       PROB -->|Max P >= 0.85| RES["Promote to GROUNDED\nMethod: DECISION_MODEL_CHOICE\nConfidence: 0.92"]
       PROB -->|Max P < 0.85| HUM["Emit CANDIDATE_CONCEPT\nRetain Decision Probabilities for Curation"]
   end
```

##### Declarative Configuration API
Decision models can be configured either declaratively in `ConceptGrounderConfig` or injected directly:

```python
from genai_graph.kg.reconcile import ConceptGrounder, ConceptGrounderConfig, ConceptGroundingPair

grounder = ConceptGrounder(
    config=ConceptGrounderConfig(
        reference_schema="ontology/railml.enriched.yaml",
        pairs=[
            ConceptGroundingPair(
                node_label="ElementNonResolu",
                mention_field="libelle",
                context_fields=["type_objet", "document"],  # Graph context queried from Ladybug
                status_field="resolution_status",
            )
        ],
        decision_model_id="default",  # Resolves from config/app_conf.yaml (e.g. clef_flash@openrouter)
        decision_threshold=0.85,      # Calibrated threshold for promotion to GROUNDED
        decision_top_k=5,             # Upper bound of candidates passed to Choice criteria
    )
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `decision_model_id` | `str \| None` | `None` | Decision model profile alias (`"default"`, `"fast"`, `"fake"`) resolved via `genai-tk`'s `DecisionModelFactory`. |
| `decision_model` | `BaseDecisionModel \| str \| None` | `None` | Directly injected model instance (e.g. `FakeDecisionModel`, `ChatModelDecisionModel`, or custom). |
| `decision_threshold` | `float` | `0.85` | Calibrated probability threshold required to promote an ambiguous or sub-threshold candidate to `GROUNDED`. |
| `decision_top_k` | `int` | `5` | Maximum number of top candidates passed to the `Choice` criteria dictionary ($1 \le k \le 15$). |
| `decision_instructions` | `str \| None` | `None` | Optional custom prompt instructions; defaults to a domain-grounding classification prompt. |
| `context_fields` | `list[str]` | `[]` | Attributes on `ConceptGroundingPair` extracted from the Property Graph node to construct `state.context`. |

##### Two Arbitration Scenarios Handled by Tier 2.5
1. **Ambiguous Exact Aliases (Homonyms / Polysemy):**
   In large reference taxonomies such as `railML 3.2`, the same lexical label often matches multiple distinct concepts (for instance, `WorkZone` matches both the infrastructure track class `railml:WorkZone` and the key-lock usage enum permissible value `railml:tKeyLockUse.workZone`).
   - *Baseline without Decision Model:* Marked `status="AMBIGUOUS"`, forcing manual human triage.
   - *With Tier 2.5:* The decision model evaluates the `state` (e.g., `{"doc_name": "7V1-1", "type_objet": "ZEP_ELEMENTAIRE"}`) against the criteria. When $P(\text{railml:WorkZone}) \ge 0.85$, it resolves the homonym immediately to `GROUNDED` (`method="DECISION_MODEL_CHOICE"`).
2. **Sub-Threshold Vector / Lexical Proposals ($0.60 \le \text{score} < 0.85$):**
   When the top retrieval candidate falls below `ground_threshold`, isolated text similarity cannot distinguish a close match from an unrelated concept.
   - *Evaluation:* The top-$K$ candidates become categorical criteria in `Choice`.
   - *Promotion:* If one candidate reaches $P \ge 0.85$, it is promoted to `GROUNDED`.
   - *Calibrated Curation:* If $P < 0.85$, candidates are retained as `CANDIDATE_CONCEPT` edges with their calibrated decision probabilities recorded in `r.score` and `r.method="DECISION_MODEL_CANDIDATE"`, allowing downstream curation tools to rank proposals with probabilistic confidence.

##### Empirical Validation on Standard Infrastructure & Enterprise Graphs
- **Automated Homonym Resolution:** Verified on reference `railML 3.2` taxonomy: `WorkZone` with `context={"doc_name": "protection_matrix", "track_element": "WorkZone"}` automatically disambiguated from key-lock usage enum permissible values to canonical class `railml:WorkZone` ($P \ge 0.85$, `DECISION_MODEL_CHOICE`).
- **Graph Reconciliation & Context Projection:** Tested on ungrounded observation nodes with `context_fields=["element_type", "document"]`: Cypher queries interpolate node properties into `state.context`, write canonical CURIEs to `_ontology_curie`, and increment `decision_model_invocations` and `decision_model_grounded` metrics.
- **Offline / CI Robustness:** Integrates with `config/app_conf.yaml` (`decision_model_id="fake"` in offline CI, fast cloud decision endpoints in production), with graceful fallback to standard retrieval candidates if decision endpoints become temporarily unreachable.

#### 5.4.4 Concrete Roadmap of Improvements
1. **Graph-Context Expansion in Retrieval:** *(Delivered)* `ConceptGroundingPair.context_fields: list[str]` extracts Property Graph node properties (`["type_objet", "document"]`) into structured `context` for Tier-2.5 decision arbitration. Future work can optionally interpolate this into vector query strings.
2. **Two-Stage Extraction-Time Dynamic Enums:** Use `ConceptGrounder.top_candidates(mention, k)` during extraction to synthesize runtime `Literal[...]` types, constraining the LLM decoder to valid standard concepts on the fly.
3. **Active Learning Feedback Loop:** When domain experts approve or correct a `CANDIDATE_CONCEPT` edge in the curation UI, automatically append the observed mention to `aliases:` in the reference LinkML YAML, turning future instances into instant $O(1)$ Tier-1 exact matches.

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

## 7. `linkml-map` in the Diamond Architecture: Benefits, Mechanics & Examples

### 7.1 What `linkml-map` Is and Why It Matters

[**LinkML-Map**](https://linkml.io/linkml-map/) (`linkml-map` package, schema `https://w3id.org/linkml/transformer`) is the official declarative data-transformation and schema-profiling engine in the LinkML ecosystem. Its core artifact is a YAML **`TransformationSpecification`** mapping instances of a **Source LinkML Schema** into instances of a **Target LinkML Schema**:

- **`class_derivations` (`ClassDerivation`):** Declares how each target class is populated (`populated_from: SourceClass`), supports multi-table **`joins`** (`source_key` / `lookup_key`), row filtering (`filter_rows`), and bulk structural copying via **`copy_directives`** (`copy_all`, `include`, `exclude`).
- **`slot_derivations` (`SlotDerivation` — scoped inside each `ClassDerivation`):**
  - **Direct & Dot-Path Mapping:** `populated_from: source_slot` or reference traversal (`populated_from: org_id.name`).
  - **Safe Python Expressions (`expr`):** Evaluated in `linkml-map` 0.6's restricted `simpleeval` engine (`EvalWithCompoundTypes` with SQL-style `None` propagation, `coalesce`, `case`, `slugify`, `upper`/`lower`, `contains`, `slot('prev_slot')`, and custom `extension_functions` such as `ctx(...)`), plus constant injection (`value:`).
  - **Dimensional Unit Conversion (`unit_conversion`):** Automatic UCUM/SI conversion via `pint` (`target_unit: MW` from `kW`).
  - **Stringification & Delimited Lists (`stringification`):** Splits/joins delimited tabular strings into multivalued lists (`delimiter: ','`), or serializes nested objects.
  - **Nested `class_derivations` & `value_mappings`:** Reshapes nested objects inline and applies lookup tables.
  - **Relationship Inversion (`inverse_of`):** Flips parent-to-child containment into child-to-parent foreign keys (or vice versa).
- **`enum_derivations` (`EnumDerivation` & `PermissibleValueDerivation`):** Declaratively translates source vocabulary tokens (e.g., `"VOIE_PRINCIPALE"`) into canonical target enum values (`MAIN_TRACK`).
- **Execution & Tooling (`genai-tk` + `genai-graph`):**
  - **`ObjectTransformer` (`build_object_transformer()`):** Executes specs in-memory over Python dicts or Pydantic models, with `copy_directives` materialized automatically so same-schema or profile specs only declare modified slots.
  - **`cli linkml map-check <spec.yaml> [--strict]` (`validate_map_spec_file()`):** Statically validates structural syntax, source/target schema references, expression slot bindings, and `ctx(...)` usage in CI before runtime.
  - **`cli linkml map-data <spec.yaml> <input.json>`:** Runs ad-hoc transformations from the CLI for debugging and fixture inspection.
  - **`derive-schema` & `invert`:** Compiles an implicit target profile schema from a source schema + spec, or automatically inverts reversible specs (renames, `unit_conversion`, `stringification`).

---

### 7.2 Complementary Boundary: `linkml-map` vs. `LinkMLSchemaCompiler`

A key architectural principle of the Diamond implementation is keeping a clean boundary between **`linkml-map`** and **`LinkMLSchemaCompiler` + `LinkMLGraphFactory`**:

| Responsibility | `linkml-map` (`ObjectTransformer`) | `LinkMLSchemaCompiler` + `LinkMLGraphFactory` |
|---|---|---|
| **Primary Abstraction** | **Model-to-Model** (`Source View/Table` → `Target Model`) | **Model-to-Property-Graph** (`Canonical Models` → `Ladybug Nodes & Rel Tables`) |
| **Canonical ID minting, unit conversion & enum recoding** | **Native, declarative & statically validated (`map-check`)** | Delegated to Stage 2a (`transform_specs`) |
| **Intra-view FK rewriting (`*_id`/`*_ids`) on PK remint** | Stateless per-object | **Native (`remap_view_foreign_keys` via `CompiledLinkMLPlan`)** |
| **Standard subsetting / profiling from large ontologies** | **Native (`derive-schema` + `copy_directives`)** | Consumes the resulting profile schema |
| **Multi-endpoint `CREATE REL TABLE` & `ALTER TABLE` DDL** | Not supported (no Property Graph backend) | **Native (`create_schema` v2)** |
| **Stateful cross-document fusion (`prefer_specific_enum`)** | Stateless per-record/join transform | **Native (`_merge_node_properties` + DB reconciliation)** |
| **Co-habiting `DocumentGraph` FK lookup & PyArrow `LOAD FROM`** | Not supported | **Native (`_query_existing_db_keys` + vectorized `merge.py`)** |

Together, they form a **declarative end-to-end pipeline**:
1. **`linkml-map`** handles **horizontal / vertical model translation**—aligning bottom-up extraction views, legacy JSON/YAML payloads, or tabular CSVs into canonical domain entities (and projecting canonical entities out toward standard profiles).
2. **`LinkMLSchemaCompiler` + `LinkMLGraphFactory`** handles **intra-view FK consistency, graph materialization, cross-document fusion, and Ladybug execution**.

---

### 7.3 Concrete Examples in the Diamond Architecture

#### Example 1 — Cross-View Canonical Identity Alignment (Same-Schema Normalization)
When multiple extraction views (`VueW8Pose`, `Vue7V1ZEP`, `Vue2A2Itineraire`, `VueDiagrammePCD`) extract the same domain entities with document-local IDs (e.g., `EQUIPEMENT_6807`), a single `linkml-map` spec normalizes every entity's primary key across all four views while `copy_directives` passes all ~100+ unchanged slots through verbatim:

```yaml
# scnf_mistral/schema/transforms/railway_identity.map.yaml
id: https://w3id.org/sncf/railway/transforms/identity
title: Canonical Cross-View Identity Alignment for Railway Views
source_schema:
  name: railway_ontology
  source_file: ../railway.yaml
target_schema:
  name: railway_ontology
  source_file: ../railway.yaml

copy_directives:
  "*":
    copy_all: true

class_derivations:
  VueDiagrammePCD:
    populated_from: VueDiagrammePCD
  SiteFerroviaire:
    populated_from: SiteFerroviaire
    slot_derivations:
      id:
        expr: "ctx('designator_id', 'SITE', coalesce(nom, id), False)"
  EquipementFerroviaire:
    populated_from: EquipementFerroviaire
    slot_derivations:
      id:
        expr: "ctx('designator_id', 'EQUIPEMENT', coalesce(identifiant, id), True)"
  ProtectionFerroviaire:
    populated_from: ProtectionFerroviaire
    slot_derivations:
      id:
        expr: "ctx('bucket_id', 'PROTECTION', coalesce(type, 'INCONNU'), coalesce(identifiant, id), True)"
```

Wiring this spec into `RailwayGraphFactory.transform_specs` replaces 10+ per-entity normalization loops and all manual per-slot FK rewriting loops:
- `LinkMLGraphFactory.get_transform_functions()` binds `ctx(...)` to scope-aware designator builders.
- `LinkMLGraphFactory.apply_transform_spec()` runs `ObjectTransformer`, then calls `remap_view_foreign_keys()` using `CompiledLinkMLPlan` metadata to rewrite every intra-view FK (`voie_ids`, `signal_origine_id`, `CondamnationProtection.protection_id`, `ExigenceItineraire.*_ids`, etc.) automatically.
- `cli linkml map-check railway_identity.map.yaml --strict` validates the entire spec in CI with zero warnings.

#### Example 2 — Bottom-Up Legacy / View DTO Reshaping (Units, Enums, Filtering & Context)
When a bottom-up extraction view or legacy JSON feed uses different class/slot names, units, or enum tokens than the canonical KG schema, `transform_specs` accepts **raw JSON/YAML dicts directly** (without requiring generated source Pydantic models):

```yaml
# transforms/datasheet_to_canonical.map.yaml
source_schema:
  name: legacy_shapes
  source_file: legacy.yaml
target_schema:
  name: canonical_kg
  source_file: canonical.yaml

class_derivations:
  CanonicalView:
    populated_from: LegacyDiagramPayload
    filter_rows: "{statut} == 'ACTIF'"
    slot_derivations:
      assets:
        populated_from: elements

  # Element derivations for inlined_as_list slots must be declared at top level
  CanonicalAsset:
    populated_from: LegacyDiagramElement
    slot_derivations:
      id:
        expr: "upper(slugify({signal_name}))"
      name:
        populated_from: signal_name
      km_post:
        populated_from: longueur_m
        unit_conversion:
          source_unit: m
          target_unit: km
      track_type:
        populated_from: type_enum
      site:
        expr: "ctx('site_nom')"

enum_derivations:
  CanonicalTrackType:
    populated_from: LegacyTrackType
    permissible_value_derivations:
      MAIN_TRACK:
        populated_from: VOIE_PRINCIPALE
      SERVICE_TRACK:
        populated_from: VOIE_DE_SERVICE
```

#### Example 3 — Top-Down Standard Profiling (`derive-schema`) & Tabular Joins (`joins:`)
- **Standard Profiling:** When onboarding a 700-class standard (`iec_cim.yaml`, `railml.enriched.yaml`), architects can select a compact subset of classes and slots with `copy_directives` and run `linkml-map derive-schema` to compile a clean, LLM-sized canonical profile that preserves standard URIs.
- **Tabular Joins:** Multi-CSV/TSV/Parquet ERP exports can join header and line-item tables via `joins:` (`source_key` / `lookup_key`) into canonical LinkML objects before calling `LinkMLGraphFactory.ingest_models()`.

#### Operational Boundaries to Keep in Mind
- **Top-level element derivations for `inlined_as_list`:** `ObjectTransformer._map_value_by_range()` resolves list item types against top-level `class_derivations` by `populated_from`; always declare inlined element derivations at top level rather than nested under a slot derivation.
- **Heterogeneous multi-list fan-in & indexed IDs:** Concatenating two distinct typed object lists into a single target list (since `populated_from` is single-source and `sources:` is XOR) or minting 1-based enumerate-indexed IDs remains cleaner in concise `preprocess_raw_payload()` / `normalize_envelope()` hooks.
- **Cache invalidation:** `LinkMLGraphFactory.config_fingerprint()` and Parquet `manifest.json` automatically hash all `transform_specs` files and their referenced source/target schemas.

---

## 8. Future Roadmap & Next Improvements

With the core Diamond architecture, `linkml-map` Stage 2a pipeline, and Stage 4 reconcilers in place, five high-value extensions can be built next:

### 8.1 Generic JSON-LD / RDF Export & SHACL Validation (`cli graph export-rdf`)
Today, domain nodes inside Ladybug carry verified `_ontology_curie`, `_ontology_uri`, `_ontology_counterpart`, and `_ontology_subschema` columns, but semantic grounding stops at the database boundary.
- **Export Bridge:** Add `LinkMLGraphFactory.export_mapped_objects(backend, spec_path)` and `cli graph export-rdf` to serialize any Ladybug subgraph into **JSON-LD** or **RDF/Turtle** using `SchemaView` mappings (`class_uri`, `slot_uri`, `prefixes`) and node `_ontology_uri` columns, keeping `ontology_layer: epistemic` nodes in a separate provenance graph (`prov:Entity`, `prov:wasDerivedFrom`).
- **SHACL Validation:** Pipe exported RDF graphs through LinkML's `ShaclGenerator` + `pyshacl` to verify structural and cardinality conformance against external industry profiles (e.g., IEC CIM, railML, or HL7 FHIR) before digital-thread exchange.
- **Bidirectional Exchange (`invert`):** Pair `export_mapped_objects` with `linkml-map`'s `ObjectTransformer` and `invert` to emit standard XML/JSON payloads from canonical Ladybug entities.

### 8.2 Extraction-Time Two-Stage Dynamic Enums
`ConceptGrounder` currently grounds free-text mentions **after** ingestion (Stage 4), while exposing `top_candidates(mention, k)` as a building block.
- **Next Step:** Integrate `ConceptGrounder.top_candidates()` directly into `LinkMLProcessor` (`genai-tk`) for slots annotated with LinkML `reachable_from` dynamic enums or large taxonomies (1,000–5,000+ concepts): Stage 1 extracts candidate mentions, retrieves top-$K$ ($K \le 15$) standard concepts via vector/BM25 search, and Stage 2 synthesizes a compact `Literal[...]` Pydantic constraint for constrained decoding.

### 8.3 High-Volume Tabular ETL via `linkml-map` DuckDB Join Engine
Upstream `linkml-map` 0.6 includes a set-based DuckDB join engine (`transform_block_via_join` / `DataLoader`) alongside `ObjectTransformer`.
- **Next Step:** Wire `LinkMLGraphFactory` to stream large CSV/Parquet ERP catalogs through `linkml-map`'s DuckDB join engine before vectorized PyArrow `LOAD FROM` merging, unifying `TableBackedFactory` and `LinkMLGraphFactory` for multi-million-row enterprise catalogs.

### 8.4 Human-in-the-Loop Curation UI for `CANDIDATE_*` Edges
Stage-4 `RegistryReconciler` and `ConceptGrounder` already persist `CANDIDATE_RESOLUTION` and `CANDIDATE_CONCEPT` edges with `score`, `matched_on`, and `method` properties in Ladybug.
- **Next Step:** Add a lightweight Streamlit / Textual curation view allowing domain experts to accept or reject candidate edges, persisting confirmed mappings as `MANUAL` overrides or `aliases` in the reference/application LinkML YAML.

### 8.5 Scoped Reconciliation & CI Alignment Gates
- **Context-Scoped `RegistryReconciler`:** Extend `RegistryPair` with optional join/scope expressions (e.g., matching only within the same `SiteFerroviaire` or `Opportunity` node) so multi-tenant or multi-site databases never require bespoke `Reconciler` subclasses for simple scoped lookups.
- **CI Gates Everywhere:** Add `cli linkml check-alignment --strict` and `cli linkml map-check --strict` into standard `just lint` / GitHub Actions workflows across consuming repositories.

---

## 9. References & Cross-Links

- **LinkML Foundational Paper:** Moxon SAT, Solbrig H, Unni DR, et al. *"LinkML: an open data modeling framework."* **GigaScience**. 2026;15:giaf152. [https://doi.org/10.1093/gigascience/giaf152](https://doi.org/10.1093/gigascience/giaf152)
- **LinkML-Map Documentation:** [https://linkml.io/linkml-map/](https://linkml.io/linkml-map/)
- **Implementation Modules:**
  - `genai_tk/extra/structured/linkml_alignment.py` — Cross-schema CURIE alignment validator (`cli linkml check-alignment`)
  - `genai_tk/extra/structured/linkml_map_adapter.py` — `linkml-map` `ObjectTransformer` builder & CLI (`map-check`, `map-data`)
  - `genai_graph/kg/schema/kg_annotations.yaml` — Declarative `kg_*` metamodel extension schema
  - `genai_graph/kg/schema/kg_annotations_lint.py` — Static raw-YAML and `SchemaView` target validator
  - `genai_graph/kg/schema/epistemic.yaml` — Reusable epistemic provenance & resolution LinkML mixin (`epistemic_schema_path()`)
  - `genai_graph/kg/reconcile/` — Pluggable Stage-4 `Reconciler` protocol, `RegistryReconciler`, and 3-tier `ConceptGrounder`
  - `genai_graph/kg/factories/linkml_factory.py` — `LinkMLSchemaCompiler`, `extract_graph_data_v2`, and `LinkMLGraphFactory`
  - `genai_graph/kg/ingest/extract.py` & `genai_graph/kg/ingest/merge.py` — Multi-endpoint DDL evolution & vectorized PyArrow `LOAD FROM` batch merging
  - `genai_graph/kg/schema/resolved.py` — Ontology-aware `ResolvedSchema` v2
- **Related Design & Domain Guides:**
  - [01_knowledge_graph_architecture.md](01_knowledge_graph_architecture.md) — Ladybug Embedded Engine & Batch MERGE Mechanics
  - [02_document_graph_decomposition.md](02_document_graph_decomposition.md) — Hierarchical Document Graph (`Document` / `MarkdownSection` co-habitation)
  - [../general/ontologies_semantic_layer.md](../general/ontologies_semantic_layer.md) — Ontologies, Semantic Layers, and the Agentic "Meaning Stack"
  - `genai-tk/docs/linkml.md` — Structured Extraction with `LinkMLContract` & `LinkMLProcessor`
