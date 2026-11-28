# Replacing BAML with LinkML

**Status:** proposal, not implemented  
**Revision:** 5 — adds a `genai-tk`-first implementation sequence and a selective review of OntoGPT at commit `b8f3dee7ea7c315a9be892b30a6a263ac4f1e873`; retains the verified `ekg-atos` relationship-property findings  
**Pilot:** `scnf-mistral` (the repository name is intentionally spelled `scnf`)  
**Goal:** make LinkML the single hand-maintained source for extraction schemas, domain semantics, enum documentation, and graph mapping, while removing BAML without replacing it with another large framework.

## 1. Executive recommendation

Proceed with LinkML, but with a substantially smaller design than the previous revision.

1. **LinkML YAML is the authoritative schema.** It defines classes, slots, enums, descriptions, identifiers, semantic URIs/mappings, extraction roots, and a small set of graph-mapping annotations.
2. **Use the official `linkml/linkml` toolchain only.** Pin its version and generate Pydantic v2 modules at build time. Do not add a compiler abstraction, an `ohi` adapter, or a compiler-parity framework to this migration.
3. **Generate Pydantic models; do not generate Python dynamically at runtime.** Runtime code uses the generated module for validation and `SchemaView` for LinkML metadata that Pydantic cannot faithfully retain.
4. **Add a direct `LinkMLGraphFactory` derived from `KgFactory`, not `JsonFileBackedFactory`.** It takes a LinkML schema and a root class as its schema input. It accepts validated Pydantic objects directly and can optionally load JSON/YAML instance files without BAML's `<ModelName>/*.json` directory convention.
5. **Reuse `genai-tk` model configuration and LangChain structured output.** Replace BAML function invocation with a small Pydantic structured processor based on `get_llm()` / `LlmFactory` and `with_structured_output()`. Do not create an OpenAI-only provider layer.
6. **Implement the replacement in `genai-tk` before graph migration.** Translate the simple Resume and DeliveryNote test models, add the Pydantic processor, and provide neutral `structured run` / `structured extract` CLI commands. Prove generation, prompting, validation, caching, and workflows without requiring `genai-graph`.
7. **Move prompts to versioned Markdown/text resources.** LinkML describes the output contract; prompts describe document-specific evidence and extraction policy. Provider client declarations do not belong in either one.
8. **Make schema documentation neutral and typed.** `ResolvedSchema` should consume LinkML-backed documentation through `GraphSchema` and the registry. Text-to-Cypher then receives class, field, relation, enum, and permissible-value descriptions without parsing BAML.
9. **Pilot one simple graph view after the toolkit slice.** Start with W8/POSE, followed by PCD, 7V1, and 2A1/2A2. The latter two require relation-bearing facts and should not constrain the first graph vertical slice.
10. **Reuse OntoGPT patterns selectively.** Adopt useful LinkML prompt annotations, audit metadata, and optional ontology-grounding ideas, but do not adopt its pseudo-YAML protocol, runtime code generation, identity generation, generic merge logic, or parallel LLM stack.

The `ekg-atos` review adds two requirements to the reusable design: preserve the existing target-node `p_*_` relationship-property behavior for compatibility, and support explicit LinkML edge classes for relation-specific or n-ary facts. It also shows that canonical graph models can be broader than the DTOs exposed to an extraction LLM.

The important boundary is:

```text
LinkML source
  ├── build: generated Pydantic v2 models
  ├── runtime: SchemaView metadata and graph mapping
  └── prompts: compact enum/value glossary when needed

Document -> configured LangChain model -> validated Pydantic extraction
         -> deterministic normalization and validation
         -> LinkMLGraphFactory / generic graph ingestion
         -> Ladybug

GraphSchema + LinkML documentation -> ResolvedSchema -> schema Markdown/JSON/HTML
                                                         └── text-to-Cypher
```

## 2. What the previous revision got right—and what to remove

### Keep

- LinkML as a durable, reviewable semantic source.
- Generated Pydantic v2 models as the executable extraction and ingestion contract.
- Small, view-specific extraction roots over shared domain classes.
- Prompts separated from ontology definitions.
- Deterministic validation and identity normalization outside the LLM.
- Existing Ladybug ingestion, exports, and Cypher query layers unless a concrete incompatibility is found.

### Remove from the migration scope

The previous revision spent most of its effort on concerns that are not prerequisites for replacing BAML:

- a compiler-neutral abstraction and semantic fingerprint framework;
- an `ohi` evaluation adapter and cross-compiler conformance matrix;
- SHACL, OWL, RDF, and a generalized contract-bundle build system;
- a new OpenAI-specific extraction provider and registry;
- generic spreadsheet/PDF/image source-adapter frameworks;
- a candidate/canonical split for the simple `scnf-mistral` pilot before a concrete need is demonstrated;
- detailed railway modeling rules repeated across architecture, prompts, tests, and acceptance sections.

These may be useful later, but including them would obscure the actual migration and multiply risk. `ohi` can be evaluated independently after the LinkML design works; it is not part of this proposal.

### Correct the repository caveat

The previous revision said that `json_factory.py` was unavailable and inferred behavior from public documentation. The local implementation and tests are available and are authoritative:

- [json_factory.py](../../genai_graph/kg/factories/json_factory.py)
- [markdown_baml_factory.py](../../genai_graph/kg/factories/markdown_baml_factory.py)
- [test_json_factory.py](../../tests/unit_tests/test_json_factory.py)

All exact statements below come from those local sources rather than inferred public APIs.

## 3. Verified current architecture

### 3.1 BAML currently has four distinct responsibilities

BAML is not only a schema language in these projects:

1. domain classes and enums;
2. generated Pydantic models and clients;
3. LLM functions containing prompts, media inputs, client selection, and output parsing;
4. a secondary source of class/field/enum descriptions for schema documentation.

A replacement must handle all four. Replacing only `.baml` class syntax with LinkML would leave the runtime and documentation dependencies intact.

The generic BAML invocation and description parsing live in `genai-tk`, notably [baml_util.py](../../../genai-tk/genai_tk/extra/structured/baml_util.py) and [baml_processor.py](../../../genai-tk/genai_tk/extra/structured/baml_processor.py). They are not implemented inside `genai-graph`.

### 3.2 `JsonFileBackedFactory` is a file convention, not an ontology compiler

[JsonFileBackedFactory](../../genai_graph/kg/factories/json_factory.py):

- requires `build_schema().root_model_class`;
- discovers `<data_root>/**/<RootModelName>/*.json` by default;
- excludes `manifest.json`;
- validates each JSON object with `root_model_class.model_validate()`;
- maintains a class-level `(data_root, model_name)` discovery cache.

It does not read BAML itself. Its BAML coupling is the expected output layout and documentation. A LinkML factory therefore does not need to inherit from it merely because extracted instances may be cached as JSON.

The generic orchestration currently special-cases `JsonFileBackedFactory` to obtain keys in [tasks.py](../../genai_graph/orchestration/tasks.py). A direct factory should instead expose a neutral `get_all_keys()` capability on `KgFactory`, allowing orchestration to stop depending on the JSON subclass.

### 3.3 `MarkdownBamlFactory` is inline extraction plus file discovery

[MarkdownBamlFactory](../../genai_graph/kg/factories/markdown_baml_factory.py):

- discovers Markdown files;
- delegates to a subclass's `extract_from_markdown()`;
- caches the returned model as JSON;
- uses file modification time for cache freshness;
- integrates with `DocumentMixin`.

The checked-out `scnf-mistral` pilot does not use this class. Its main consumer found during this review is [rainbow_review.py](../../../ekg-atos/ekg_atos/schema/rainbow_review.py) in `ekg-atos`. This distinction matters: the pilot should not be designed as a subclass rename of `MarkdownBamlFactory`.

### 3.4 `GraphSchema` already provides the right ingestion boundary

[core.py](../../genai_graph/kg/schema/core.py) confirms that:

- `GraphNode` wraps a Pydantic class and identity/display policy;
- `GraphRelation` connects two `GraphNode` objects;
- `GraphSchema` traverses root Pydantic models to deduce node and relation paths;
- `p_*_` fields are treated as relationship properties;
- the registry merges schemas by node label and relation endpoint/name.

This layer should remain. LinkML should compile into it rather than replace Ladybug table creation or MERGE logic.

There is, however, a concrete gap for the railway models: generic relationship extraction currently expects relationship targets to be nested objects. The railway views use fields such as `voie_ids`, `section_ids`, and `protection_id` containing string identifiers. [extract.py](../../genai_graph/kg/ingest/extract.py) does not currently resolve a primitive target value as a node key. Direct LinkML ingestion must add explicit support for non-inlined references; merely generating a `GraphSchema` is insufficient.

### 3.5 The actual `scnf-mistral` pipeline is more specialized than the old study assumed

The local pilot has:

- a shared French ontology in [ontologie_ferroviaire_commune.baml](../../../scnf-mistral/scnf_mistral/baml_src/ontologie_ferroviaire_commune.baml);
- view schemas and prompts for PCD, 2A2, 7V1, and W8/POSE;
- an older English `RailwayDiagram` model in `rail_schema_extraction.OLD.baml`;
- generated imports from `scnf_mistral.baml_client.types` throughout graph code and tests;
- filename-based routing in [railway_routes.yaml](../../../scnf-mistral/config/railway_routes.yaml);
- PDF conversion, BAML invocation, JSON caching, and graph construction in [railway_flow.py](../../../scnf-mistral/scnf_mistral/workflow/railway_flow.py);
- a second invocation path in [railway_commands.py](../../../scnf-mistral/scnf_mistral/commands/railway_commands.py);
- BAML-based expert reports in [expert_reports.py](../../../scnf-mistral/scnf_mistral/graph/expert_reports.py).

[RailwayGraphFactory](../../../scnf-mistral/scnf_mistral/graph/factory.py) inherits `JsonFileBackedFactory`, but its main pipeline parses JSON itself, guesses the model from dictionary signatures in `parse_railway_model()`, passes an in-memory model to `build_ladybug_graph()`, and manually creates node and relationship records for each view. It also overrides JSON discovery to search both model subdirectories and the root directory.

Therefore, “keep the current KG layer intact” applies to `genai-graph` primitives, not to all of `RailwayGraphFactory`. The pilot is an opportunity to remove:

- signature-based model guessing;
- duplicate English/French schema declarations over time;
- hand-maintained node/relation lists in [schema.py](../../../scnf-mistral/scnf_mistral/graph/schema.py);
- the unnecessary extract → JSON → reparse path when an in-memory Pydantic result is already available.

### 3.6 Text-to-Cypher does not read BAML directly

[text2cypher.py](../../genai_graph/kg/query/text2cypher.py) reads the stored schema Markdown produced during graph creation/export. It has no BAML import.

The BAML dependency sits upstream in schema resolution:

- [_helpers.py](../../genai_graph/kg/schema/_helpers.py) wraps `parse_baml_content()` and produces `{"classes", "fields", "enums"}` dictionaries;
- [resolved.py](../../genai_graph/kg/schema/resolved.py) accepts those dictionaries as `descriptions` and renders enums and values to Markdown;
- [doc_generator.py](../../genai_graph/kg/schema/doc_generator.py) and [artifacts.py](../../genai_graph/kg/export/artifacts.py) feed the stored artifacts used by query prompts.

Two current weaknesses are relevant:

1. `ResolvedSchema.from_registry()` does not inject a project's BAML `file_map`; standard exports therefore rely on `GraphNode`, Pydantic field metadata, docstrings, and enum fallback values.
2. `generate_schema_description()` computes `baml_docs`, but `format_schema_description()` does not pass that argument to `ResolvedSchema.from_graph_schema()`. The argument is effectively ignored on that path.

This is a design problem to fix, not a BAML parser to port. LinkML documentation should travel with `GraphSchema` through the registry so all renderers receive it consistently.

There is also a serialization gap: `ResolvedSchema.to_d3_json()` omits `enums`, and `from_json_file()` reconstructs `enums=[]`. The LinkML migration should include enum metadata in canonical JSON round trips so the Markdown, JSON, and HTML projections do not diverge.

### 3.7 The complete `ekg-atos` KG is feasible, but exercises more than schema translation

The BAML source directory contains four schemas: [common_entities.baml](../../../ekg-atos/ekg_atos/baml_src/schema/common_entities.baml), [rainbow_review.baml](../../../ekg-atos/ekg_atos/baml_src/schema/rainbow_review.baml), [architecture_doc.baml](../../../ekg-atos/ekg_atos/baml_src/schema/architecture_doc.baml), and [rfq_analyse.baml](../../../ekg-atos/ekg_atos/baml_src/schema/rfq_analyse.baml).

Most constructs have a direct LinkML equivalent:

- enums and descriptions become `enums` and `permissible_values`;
- required/optional scalar fields become slots with `required`;
- `Type[]` becomes `multivalued: true` with the same range;
- nested classes become class-ranged, inlined slots;
- `ReviewedOpportunity`, `SWArchitectureDocument`, and `RFQAnalysis` become explicit extraction roots;
- root-to-child relations are compiled from the same slots instead of handwritten lists.

The RFQ schema also demonstrates why embedded classes matter: `Evidence`, `PricingItem`, and `SubmissionInstructions` are traceability or value objects, not necessarily independent graph nodes. LinkML graph annotations must distinguish embedded/value objects from `kg_node` classes rather than turning every class into a node.

#### Verified relationship-property behavior

The current BAML schemas put `p_*_` attributes on the **target** Pydantic class. `GraphSchema` excludes those fields from node properties, and generic extraction copies them to each applicable incoming relation.

An in-memory extraction using the actual `ReviewedOpportunityGraph` and generated BAML models produced:

```text
Customer -[HAS_CONTACT]-> Person: role=Sponsor
ReviewedOpportunity -[HAS_TEAM_MEMBER]-> Person: role=Lead
ReviewedOpportunity -[HAS_PARTNER]-> Partner: role=Subcontractor
ReviewedOpportunity -[HAS_RISK]-> RiskAnalysis: mitigation_strategy=Reserve, risk_description=Budget
ReviewedOpportunity -[HAS_COMPETITOR]-> Competitor: name=CAP, comment=Incumbent
```

This covers the existing uses in `common_entities.baml`, `rainbow_review.baml`, and `architecture_doc.baml`: `Person.p_role_`, `Partner.p_role_`, `RiskAnalysis.p_mitigation_strategy_`, `RiskAnalysis.p_risk_description_`, `Competitor.p_name_`, `Competitor.p_comment_`, `TechnicalComponent.p_purpose_`, and `Solution.p_purpose_`.

Therefore, an equivalent graph does **not** require a new relationship-property language. Keeping the same `p_*_` attributes in LinkML-generated Pydantic models preserves current behavior. The LinkML compiler must add tests for this convention because current `ekg-atos` tests check model imports but do not assert graph relationship properties.

The limitation is semantic: these properties are target-class-scoped, not declared independently on one relation. If the same target class is used by several relations, the same property definitions are available on each. For relation-specific schemas, multiple endpoints, or an edge with its own identity, use an explicit edge class instead.

#### Non-BAML graph sources remain separate

The complete KG is not produced by BAML alone:

- [crm_export.py](../../../ekg-atos/ekg_atos/schema/crm_export.py) maps table rows into canonical `Opportunity`, `Customer`, `Person`, and `WinLoss` models;
- [stratnav.py](../../../ekg-atos/ekg_atos/schema/stratnav.py) maps Neo4j nodes and relations, including many explicit relation-property mappings;
- [learned_graph.py](../../../ekg-atos/ekg_atos/schema/learned_graph.py) creates `POSSIBLE_OFFERING` relations with a computed `similarity_score`.

These paths must remain table/Neo4j/similarity factories. LinkML replaces the extracted domain models they share, not their source-specific import logic. Computed similarity properties do not belong in an LLM extraction schema.

#### Canonical models require an extraction projection

[common_nodes.py](../../../ekg-atos/ekg_atos/schema/common_nodes.py) currently subclasses BAML-generated `Customer`, `Opportunity`, `Partner`, and `Geo`. Canonical `Customer` adds CRM/Neo4j fields and nested services; canonical `Opportunity` adds `lead` and `win_loss` and overrides `customer`. [canonical_nodes.py](../../../ekg-atos/ekg_atos/schema/canonical_nodes.py) also defines graph identity and embedding policy, including a pinned embedding model for `L3.description`.

Initially, those subclasses can remain while their base imports switch from BAML-generated to LinkML-generated classes. For the final LinkML-only state, define canonical classes and their graph policy in LinkML and use explicit extraction DTOs plus deterministic DTO→canonical mapping where the canonical model contains source-specific fields. Do not expose CRM/Neo4j-only fields to the Rainbow LLM merely to reuse one Python class.

This is a concrete reason to allow an extraction projection in `ekg-atos`; it does not justify duplicating candidate and canonical ontologies in the simpler railway pilot.

#### Compatibility spikes required before full translation

- BAML `map<string, string>` currently generates `dict[str, str]`. Prove the exact pinned LinkML/Pydantic representation before migrating `metadata`; otherwise use an explicit key/value-entry model. These fields are embedded or ignored, so this does not block graph generation.
- BAML `@alias` is used on enum values and fields. LinkML `aliases` are metadata, not interchangeable runtime values. Preserve aliases through prompt guidance and deterministic input normalization, and snapshot the actual extraction schema rather than assuming equivalence.
- Optional lists, enum serialization, field aliases, and `extra="forbid"` must be tested against existing JSON because generated defaults can change cache and ingestion behavior.

The workflows in [graph_construction.yaml](../../../ekg-atos/config/workflows/graph_construction.yaml) provide the appropriate parity targets: `one_rainbow`, `rainbow_add_crm`, `stratnav_subset_rainbow_crm`, and `rainbow_stratnav_learned`, subject to local fixture/data availability.

**Conclusion:** the BAML schemas can be rewritten in LinkML and used to generate a similar graph. Simple nested relations are straightforward; existing `p_*_` properties are compatible; explicit edge classes cover richer cases. The real migration work is canonical type sharing, extraction projections, aliases/maps, and cross-factory parity—not replacing Ladybug ingestion.

## 4. LinkML capabilities and limits that affect the design

### 4.1 Use build-time Pydantic generation

The official Pydantic generator supports Pydantic v2 and emits class docstrings and `Field(description=...)` metadata. It also supports aliases, requiredness, cardinality constraints, enum serialization, and configurable extra-field behavior.

Generated code is derived output: do not hand-edit it and do not rewrite its formatting to look hand-written. Add a project command such as:

```bash
uv run linkml generate pydantic schema/railway.yaml --extra-fields forbid
```

The exact pinned CLI flags belong in one project build command or `just` target. CI should regenerate and fail on drift.

### 4.2 Use `SchemaView` for authoritative metadata

`linkml_runtime.utils.schemaview.SchemaView` loads local LinkML YAML and exposes the typed metamodel, including classes, induced slots, enums, permissible values, descriptions, annotations, identifiers, and imports. Use it instead of parsing YAML with regular expressions or relying on generated Python implementation details.

One `LinkMLContract` object in `genai-tk` should own:

- schema path and content hash;
- generated module/package and root-class resolution;
- a cached `SchemaView`;
- neutral schema documentation;
- the compact enum glossary needed by extraction prompts.

It must not import `genai-graph`. Graph-annotation compilation remains in `genai-graph`, which already depends on `genai-tk`, and consumes the contract's `SchemaView` and generated root class. This dependency direction lets the CLI and extraction runtime be tested without Ladybug or any graph factory.

### 4.3 Do not expect JSON Schema to retain enum-value descriptions

The official LinkML JSON Schema documentation explicitly states that additional metadata about enumeration values is lost in translation: permissible values become a string `enum`, while their descriptions are not represented as value-level JSON Schema metadata.

Consequences:

- `model_json_schema()` is sufficient for provider shape generation only after compatibility tests;
- it is not a complete documentation channel;
- `ResolvedSchema` must obtain enum and permissible-value descriptions from `SchemaView`;
- if extraction quality depends on those descriptions, the extractor should append a compact LinkML-generated enum glossary to the prompt rather than customizing a compiler or assuming the provider sees them.

Class and slot descriptions should still be tested through the generated Pydantic schema because they guide structured extraction.

### 4.4 Restrict the initial LinkML profile

Use a small, well-understood subset first:

- classes and conservative `is_a` inheritance;
- attributes/slots, ranges, `required`, and `multivalued`;
- `identifier`, `inlined`, and `inlined_as_list`;
- enums and permissible-value descriptions;
- `tree_root` for extraction roots;
- prefixes, `class_uri`, `slot_uri`, and mappings when useful;
- project-owned graph annotations.

Defer rules, dynamic enums, complex boolean expressions, computed defaults, and compiler-specific extensions. SHACL/OWL generation is optional and is not required for the Ladybug property-graph pilot.

## 5. Target design

### 5.1 One LinkML package, shared domain classes, explicit extraction roots

A possible pilot layout is:

```text
scnf-mistral/
  schema/
    railway.yaml             # shared domain classes, enums, URIs, graph annotations
    views.yaml               # VueW8Pose, VueDiagrammePCD, Vue7V1ZEP, Vue2A2Itineraire
  prompts/
    common_extraction.fr.md
    w8_pose.fr.md
    pcd.fr.md
    zep_7v1.fr.md
    itinerary_2a.fr.md
    expert_reports/
  scnf_mistral/
    generated/
      railway.py           # generated; never edited
```

Separate files are for organization, not separate ontologies. `views.yaml` imports the shared railway schema. Each route names its root explicitly, so `parse_railway_model()` no longer needs to infer a model from keys.

Do not introduce a second set of candidate classes in the first railway slice. Preserve the current view contracts where practical, then normalize IDs and references deterministically before ingestion. If LLM-generated IDs prove unreliable, make extraction-only IDs optional and assign canonical IDs in post-processing; do not ask the LLM to be the identity authority. In `ekg-atos`, explicit extraction DTOs are justified only where canonical classes contain CRM/Neo4j-only fields; map those DTOs to shared canonical LinkML models deterministically.

### 5.2 Minimal graph annotations

LinkML already expresses most of the structure. Only graph-specific information that cannot be inferred should be added.

Illustrative fragment:

```yaml
id: https://example.org/scnf/railway
name: railway
prefixes:
  railway: https://example.org/scnf/railway/
  linkml: https://w3id.org/linkml/
default_prefix: railway
default_range: string

classes:
  ProtectionFerroviaire:
    description: Protection ferroviaire explicitement classe par la source.
    annotations:
      kg_node: true
      kg_key_from: id
      kg_name_from: identifiant
    attributes:
      id:
        identifier: true
        required: true
      identifiant:
        required: true
      type:
        range: TypeProtectionFerroviaire
        required: true

  VueW8Pose:
    tree_root: true
    attributes:
      protections:
        range: ProtectionFerroviaire
        multivalued: true
        inlined_as_list: true
        annotations:
          kg_relation: A_POUR_PROTECTION

enums:
  TypeProtectionFerroviaire:
    description: Categorie metier d'une protection ferroviaire.
    permissible_values:
      ZEP_ELEMENTAIRE:
        description: Zone elementaire de protection explicitement classee comme ZEP.
      GROUPEMENT_ZEP:
        description: Groupement de ZEP explicitement identifie.
      INCONNU:
        description: Categorie non etablie par la source.
```

Initial annotation vocabulary:

- class: `kg_node`, `kg_key_from`, `kg_name_from`, `kg_table_name`, `kg_index_fields`, `kg_embedded`;
- slot: `kg_relation`, `kg_ignore`;
- native edge class: `kg_edge`, `kg_relation`, `kg_from_slot`, and `kg_to_slot`; ordinary non-endpoint attributes become relationship properties.

The existing `p_*_` target-node convention remains supported for compatibility and does not require new annotations.

Defaults should cover common cases: a class with `identifier: true` uses that slot as `key_from`; `name`, `nom`, `identifiant`, or the identifier can provide display-name fallbacks. Exceptional Python naming/key functions can remain in a small project hook rather than being serialized into the ontology.

### 5.3 Direct `LinkMLGraphFactory`

The new factory implements `KgFactory` directly:

```text
LinkMLGraphFactory
  input:
    schema_path
    root_class
    generated_module
    optional data_root / include / exclude
  build_schema():
    LinkML + generated Pydantic root -> GraphSchema + documentation
  get_struct_data_by_key():
    JSON/YAML instance -> generated root model
  direct ingestion:
    existing Pydantic root -> generic extract/load path without JSON reparse
```

It does not inherit `JsonFileBackedFactory` and does not require a directory named after the root model. JSON remains a valid optional cache/interchange format; it is not the schema authority.

To integrate cleanly with current orchestration:

- add neutral `get_all_keys()` to `KgFactory` (default empty);
- implement it in file/table-backed factories and `LinkMLGraphFactory`;
- replace the JSON-specific discovery branch in `ingest_bundle_task` with the neutral method;
- keep `initial_load` as the explicit override;
- implement `get_all_file_paths()` when `DocumentMixin` provenance is desired.

### 5.4 Support non-inlined references explicitly

A LinkML slot can have a class range while using `inlined: false`; the generated Pydantic representation can then contain target identifiers rather than nested target objects. The graph compiler knows the target class from LinkML even when Python sees `str` or `list[str]`.

For example, `EquipementFerroviaire.voie_ids` can declare range `Voie`, `multivalued: true`, `inlined: false`, and `kg_relation: SUR_VOIE`.

The compiler should emit an explicit relation path from the source object to the reference slot. Generic extraction should then:

1. iterate each source object;
2. read each primitive target identifier;
3. resolve it against the target node's configured key;
4. create the relationship only when the target exists;
5. report dangling references instead of silently dropping them.

This requires focused changes and tests in `GraphSchema`/relation mapping and `extract_graph_data()`. It is preferable to retaining the railway-specific manual relationship loops.

Relation-bearing facts such as `PositionAppareilItineraire`, `EnclenchementItineraire`, and `CondamnationProtection` should use the native edge-class mapping below when current edge-property semantics must be preserved. Implement simple edge-class support in the reusable factory, but defer migrating these three railway cases until the 7V1/2A2 stage. Do not force the simple W8/PCD extraction pilot to exercise every n-ary case.

### 5.5 Relationship properties: compatibility and native edge classes

Support two explicit representations.

**Compatibility representation:** retain BAML's current `p_*_` attributes on target classes. LinkML generates the same Pydantic fields; `GraphSchema` excludes them from nodes and extraction attaches them to incoming relations. Use this for the first `ekg-atos` parity tests because it is the smallest semantic change.

**Native LinkML property-graph representation:** define an edge as a class with non-inlined source/target references and ordinary attributes for edge properties. This follows LinkML's documented node-and-edge-class pattern for property graphs.

```yaml
classes:
  HasPartner:
    description: Participation of a partner in a reviewed opportunity.
    annotations:
      kg_edge: true
      kg_relation: HAS_PARTNER
      kg_from_slot: source
      kg_to_slot: target
    attributes:
      source:
        range: ReviewedOpportunity
        required: true
        inlined: false
      target:
        range: Partner
        required: true
        inlined: false
      role:
        description: Role of this partner in this opportunity.
        required: false
```

The compiler maps this to `GraphRelation(from_node=ReviewedOpportunityNode, to_node=PartnerNode, name="HAS_PARTNER", properties={"role": str})`. Endpoint slots are not node properties; `role` is read from the edge instance. This model is relation-specific and extends naturally to additional attributes or provenance.

Do not model computed relations such as `POSSIBLE_OFFERING.similarity_score` as LLM output. Their explicit `GraphRelation.properties` declarations remain in the similarity/import factory configuration.

### 5.6 Neutral schema documentation for every consumer

Introduce a typed, framework-neutral model in `genai-tk`, for example:

```text
SchemaDocumentation
  classes: class name -> description
  fields: class name -> field name -> description
  enums: enum name -> EnumDocumentation
  EnumDocumentation:
    description
    values: value name -> description
```

Attach it to `GraphSchema` and populate it from `LinkMLContract`. `GraphRegistry.build_combined_schema()` merges documentation alongside nodes and relations and reports conflicting definitions. `ResolvedSchema.from_graph_schema()` reads this documentation by default; `from_registry()` and all exports then work without project-specific BAML injection.

During migration, existing BAML dictionaries can be adapted to this neutral model at the boundary so non-migrated projects continue to work. That adapter is temporary and disappears when those projects migrate. New code must not call `_parse_baml_descriptions()`.

Text-to-Cypher needs no LinkML-specific branch: it continues reading the generated Markdown, now with complete LinkML descriptions and enum values.

### 5.7 Implement the BAML replacement in `genai-tk` first

The first implementation slice should not require `genai-graph`, Ladybug, or a railway schema. Translate the existing Resume and DeliveryNote test models to LinkML. Resume covers flat required fields and lists; DeliveryNote covers nested objects, optional scalar values, numeric values, and multilingual prompts. Add a small enum fixture specifically to verify permissible-value descriptions.

`LinkMLContract` and `PydanticStructuredProcessor[T]` belong in `genai-tk`; `genai-graph` already depends on `genai-tk`, so this avoids duplicate schema loading and lets the same generated models serve extraction and graph ingestion. Put LinkML dependencies behind a new optional `linkml` feature, just as BAML is optional today.

The processor is conceptually:

```text
PydanticStructuredProcessor[T]
  model_cls (required)
  prompt resource
  llm identifier
  cache configuration
  extract(source, content) -> T
  abatch_analyze_documents(...) -> list[T]
```

Implementation uses the existing configured `BaseChatModel` and `with_structured_output(model_cls)`, followed by local `model_cls.model_validate()` validation. Require `model_cls` rather than deducing it from the first result, and keep source metadata outside the domain object instead of injecting a `document_id` field into it.

Use native structured output first. A strict fallback for fake models or providers without native support can append JSON Schema, parse JSON, and validate with Pydantic. [ChatModelDecisionModel](../../../genai-tk/genai_tk/core/decision_models/chat_adapter.py) already demonstrates this general pattern, but its silent default result after a parse failure must not be copied: malformed output, refusal, and validation failure must remain visible and eligible for bounded retry. Do not introduce a pseudo-YAML parser.

Support synchronous and asynchronous batch calls and reuse existing cache/tracing facilities. Once the text path passes, add PDF/image message-content construction using LangChain content blocks and the selected model's declared capabilities. Do not assume every provider accepts raw PDFs. Test the pilot's actual OpenRouter models and provide a clear capability error; rendering to images is a fallback, not a reason to build a new provider registry. Keep BAML streaming out of scope.

### 5.8 Preserve the CLI and workflow experience with named extraction configs

LinkML defines classes, not executable functions. A named extraction configuration therefore replaces the BAML function name while preserving the current command shape:

```bash
uv run cli structured run resume -i "John Smith; SW engineer"
uv run cli structured run delivery_note --file note.md --out-dir ./output
uv run cli structured extract ./docs ./output --config delivery_note --pathspec '**/*.md'
```

An illustrative configuration is:

```yaml
structured:
  delivery_note:
    schema: tests/linkml_src/delivery_note.yaml
    root_class: DeliveryNote
    generated_module: tests.generated.delivery_note
    prompt: tests/prompts/delivery_note.md
    llm: default
```

The root class is explicit; there is no return-type inspection or model-signature guessing. `run` and `extract` should delegate to neutral `structured_run` and `structured_extract` workflows and reuse the existing file resolution, pathspec filtering, batching, output writing, and `ManifestCache` behavior. Extract shared logic from [baml_flow.py](../../../genai-tk/genai_tk/workflow/prefect/flows/baml_flow.py) rather than cloning it. Keep `cli baml` and the BAML workflows as temporary legacy entry points until downstream consumers migrate.

The CLI may retain `<RootClass>/*.json` as an output convention for compatibility. That convention must not become a requirement of `LinkMLGraphFactory`. Cache freshness must include the source, LinkML schema/import closure, prompt, resolved model and generation options, and normalization/validation version. The current BAML fingerprint covers neither the full prompt nor all of these inputs.

Use one pinned project command around the official LinkML Pydantic generator and CI drift detection. Do not generate Python dynamically when a CLI command runs. Optional `structured list` and `structured show-prompt` commands can follow the working `run`/`extract` slice.

### 5.9 Reuse OntoGPT patterns selectively

OntoGPT confirms that LinkML, generated Pydantic models, and `SchemaView` can drive a practical extraction system. Its current implementation also makes the boundary between reusable ideas and unnecessary infrastructure clear.

**Adopt in the toolkit slice:**

- Schema-driven prompt annotations compatible with OntoGPT where semantics match: `prompt` for a slot-specific instruction, `prompt.examples` for examples, and `prompt.skip` for fields populated outside extraction.
- A generated enum glossary containing both permissible values and their descriptions. OntoGPT's current SPIRES prompt adds enum value names; this design must also preserve the descriptions through `SchemaView`.
- Auditable extraction metadata: source ID, prompt and schema hashes, resolved model, optional raw response, and validation outcomes. Reuse existing tracing and manifests rather than requiring a new result wrapper around every returned domain object.
- A library of small reviewed schemas and fixtures, plus commands to inspect configuration and render the effective prompt after the basic CLI works.

`prompt.skip` has an important limit: it changes prompt generation but does not remove a field from the Pydantic model's provider-facing JSON Schema. Use an explicit extraction DTO when a canonical-only field must not be exposed to the LLM, as in `ekg-atos`; do not treat an annotation as a security or contract boundary.

**Evaluate only when a concrete need exists:**

- Ontology grounding through OAK annotators, `id_prefixes`, permissible-value `meaning`, and `linkml-term-validator`. These are relevant when extracted labels must resolve to external ontology CURIEs, not for ordinary railway enums or internally assigned identifiers.
- SPIRES-style recursive class extraction and text chunking for schemas or documents that demonstrably exceed reliable single-pass extraction. Any such implementation needs deterministic, identifier-based entity reconciliation and reviewed merge rules.
- Source-span capture and detailed validation reports where they improve review or debugging beyond the existing tracing.

**Do not copy or adopt:**

- the pseudo-YAML/semicolon-delimited completion protocol and its heuristic parser;
- runtime copying of custom schemas into OntoGPT's installed template package followed by dynamic Pydantic generation;
- automatic UUID assignment as domain identity;
- generic chunk merging that appends/deduplicates lists and overwrites scalar fields without domain identity rules;
- a second LiteLLM client, credential, and cache stack, or a mandatory dependency on OntoGPT/OAK.

Use OntoGPT as a BSD-3-Clause reference implementation. If code is copied rather than reimplemented, retain the applicable license notices.

### 5.10 Prompts, validation, fusion, and reports

Port each BAML function according to its actual responsibility:

- `Extraire...`: Markdown prompt + generated Pydantic root + structured processor.
- `Valider...`: deterministic Python validators for IDs, references, cardinality, target types, and forbidden presentation fields. Do not port LLM validation as the authority.
- `Fusionner...`: deterministic typed merge where rules are algorithmic; if an LLM merge is genuinely needed, call the same structured processor with the same root type.
- `RedigerRapportExpert...`: plain versioned prompt + `get_llm()` returning Markdown; no Pydantic output schema is needed.

The existing anti-hallucination rules are valuable and should be moved, not rewritten from memory. Domain descriptions belong in LinkML; document-layout and evidentiary rules belong in prompts.

## 6. Caching and reproducibility

Current pilot extraction caching primarily checks PDF hash and function name, with a fallback that accepts an existing JSON file. `MarkdownBamlFactory` uses modification time. Neither is sufficient for the new contract.

An extraction cache key should include:

- source content hash and prepared-media hash;
- LinkML source/import hash and generated root;
- prompt content hash;
- provider/model identifier and relevant generation options;
- deterministic normalization/validation version.

Persist the validated model JSON as a cache artifact plus a small manifest. The graph factory may read that artifact, but the in-memory path must not require it.

A `LinkMLGraphFactory` configuration fingerprint should include the schema content hash, not merely its path. Generated-module drift checks belong in CI. Avoid introducing a separate semantic-fingerprint infrastructure until the simple content hashes prove insufficient.

## 7. Pilot and migration plan

### Phase 0 — Freeze baselines and choose the pilot contracts

- Capture current `genai-tk` Resume and DeliveryNote outputs and CLI/workflow behavior, including output layout, manifest skipping, model overrides, and representative failures.
- Capture current W8/POSE and PCD JSON, graph node/relation counts, schema Markdown, and representative text-to-Cypher prompts.
- Add reviewed positive/negative fixtures for enum descriptions, required fields, nested objects, references, and dangling IDs.
- Record current extraction latency, failures, and model settings for comparison.
- Keep `rail_schema_extraction.OLD.baml` and the legacy English path untouched during the first graph slice; migrate or remove it only after the French LinkML path is accepted.
- Capture representative `ekg-atos` Rainbow fixtures and expected `HAS_CONTACT`, `HAS_TEAM_MEMBER`, `HAS_PARTNER`, `HAS_RISK`, `HAS_COMPETITOR`, `USED_TECHNOLOGY`, and `USED_SOLUTION` properties; record available combined-workflow baselines.

**Exit:** toolkit and graph behavior are replayable; Resume is the first toolkit contract, DeliveryNote the second, and W8/POSE the first graph pilot; `ekg-atos` relationship-property fixtures provide a reusable property-graph compatibility target.

### Phase 1 — Prove LinkML extraction and equivalent CLI workflows in `genai-tk`

In `genai-tk`:

- add an optional, pinned `linkml`/`linkml-runtime` feature and one project-owned Pydantic generation command with CI drift detection;
- implement `LinkMLContract` using `SchemaView`, schema/import hashing, generated-module root resolution, neutral documentation, and the enum glossary, with no `genai-graph` imports;
- translate Resume and DeliveryNote into small LinkML fixtures and add a focused enum-description fixture;
- implement `PydanticStructuredProcessor[T]` over `get_llm()`/`LlmFactory` and `with_structured_output()`, with local revalidation, a strict JSON fallback where needed, bounded retries, sync/async batch execution, and tracing;
- add neutral `structured_run`/`structured_extract` workflows and `cli structured run`/`extract`, extracting shared file, batching, output, and manifest logic rather than duplicating the BAML flow;
- implement compatible `prompt`, `prompt.examples`, and `prompt.skip` annotations where useful, while testing that skipped canonical fields require an extraction DTO when they must leave the provider schema;
- make cache manifests cover source, schema/import closure, prompt, model/options, and normalization version;
- test success, malformed output, validation failure, retry, refusal/error propagation, output layout, and cache invalidation with fake models; run opt-in real-model comparisons against the BAML fixtures;
- after text extraction passes, add PDF/image content blocks and explicit capability checks, with opt-in tests for the configured vision models.

**Exit:** Resume and DeliveryNote produce validated generated Pydantic objects through Python and the new CLI/workflows without BAML or `genai-graph`; cache and output behavior meet the captured baseline, and no OntoGPT runtime dependency is introduced.

### Phase 2 — Add neutral LinkML documentation to `genai-graph`

In `genai-graph`:

- consume `LinkMLContract` and neutral `SchemaDocumentation` from `genai-tk`;
- attach documentation to `GraphSchema` and merge it in `GraphRegistry`, reporting conflicts;
- update `ResolvedSchema` to consume neutral documentation and preserve enums in JSON round trips;
- remove the ignored-BAML-argument behavior from schema generation call paths;
- add tests for class, field, enum, and permissible-value descriptions in direct, registry, Markdown, and JSON paths;
- run a generator compatibility spike for `p_*_` fields, aliases, optional lists, and `map<string, string>`/`dict[str, str]` equivalents before translating the full `ekg-atos` package;
- keep a small temporary adapter for existing BAML description dictionaries until downstream consumers migrate.

**Exit:** a tiny LinkML schema produces identical documentation through direct and registry-based `ResolvedSchema` paths without BAML parsing.

### Phase 3 — Implement the direct graph factory

In `genai-graph`:

- compile the minimal graph annotations into `GraphNode`, `GraphRelation`, and `GraphSchema` using the toolkit contract's `SchemaView` and generated root;
- implement `LinkMLGraphFactory(KgFactory)` with direct Pydantic ingestion and optional JSON/YAML loading;
- add neutral `get_all_keys()` orchestration and remove the JSON-specific discovery dependency;
- add non-inlined identifier-reference relationship extraction with dangling-reference diagnostics;
- preserve target-node `p_*_` relationship properties and compile native `kg_edge` classes with endpoint slots and typed property attributes;
- cover root nodes, nested lists, inherited attributes, custom labels/keys, references, cache fingerprints, and `DocumentMixin` provenance;
- add an `ekg-atos`-shaped fixture proving the five verified Rainbow property-bearing relation cases and one native edge-class case.

**Exit:** a small graph is built from LinkML plus Pydantic objects without `JsonFileBackedFactory`, BAML directory layout, or handwritten `GraphNode`/`GraphRelation` lists; relationship properties pass parity tests.

### Phase 4 — Migrate W8/POSE, then PCD

In `scnf-mistral`:

- translate the shared French classes/enums needed by W8 and PCD into LinkML, preserving descriptions and adding conservative semantic URIs/mappings only where justified;
- define `VueW8Pose` and `VueDiagrammePCD` roots and graph annotations;
- generate the Pydantic module and move extraction prompts to Markdown;
- change route entries to name `schema_path`, `root_class`, and prompt resource explicitly;
- replace BAML invocation with the structured processor and pass the resulting model directly to the LinkML factory;
- replace LLM validation with deterministic validators;
- compare graph content and schema documentation with the Phase 0 baseline;
- verify that text-to-Cypher schema Markdown contains LinkML enum-value descriptions.

**Exit:** W8 and PCD run end to end without BAML, model-signature guessing, JSON reparse, or handwritten graph schema duplication; reviewed semantic quality is at least comparable to the baseline.

### Phase 5 — Migrate 7V1 and 2A1/2A2

- Add the remaining shared classes and views.
- Use native LinkML edge classes for position, interlocking, and condemnation facts when preserving current property-bearing edge semantics; use fact nodes only after a reviewed modeling decision.
- Port deterministic merge/validation rules and the two-panel itinerary prompts.
- Remove `parse_railway_model()` and the per-view manual node/relationship loops once generic ingestion covers them.
- Migrate the legacy English sample through a reviewed conversion, then remove the obsolete `.OLD.baml` path and duplicate schema declarations.

**Exit:** all current railway extraction views use the same LinkML package and generic graph path, with no dangling references and reviewed regression fixtures.

### Phase 6 — Remove BAML, prove `ekg-atos` parity, and roll out

- Convert expert-report functions to plain prompts and `get_llm()`.
- Delete `scnf_mistral/baml_client`, `.baml` sources, BAML route fields, regeneration hooks, and direct dependencies after all call sites are gone.
- Update README, architecture docs, skills, tests, and changelogs in the same changes as the code.
- Migrate `ekg-atos` in bounded steps: shared entities first, then Rainbow, architecture, and RFQ extraction roots; switch canonical base imports to LinkML-generated models before replacing the canonical subclasses with LinkML canonical classes plus explicit extraction DTO mappings.
- Keep CRM, Stratnav/Neo4j, and similarity factories; verify their canonical models and relation-property mappings against the combined workflows rather than rewriting them as LLM extraction.
- Migrate other `MarkdownBamlFactory`/`BamlStructuredProcessor` consumers to the generic structured processor and LinkML factory.
- Remove BAML adapters and dependencies from `genai-graph`/`genai-tk` only after repository searches and downstream test suites show no remaining consumers.

**Exit:** the pilot has no BAML runtime or generated-client dependency; `ekg-atos` can generate equivalent node/relation tables and property values across available extraction, CRM, Neo4j, and learned-graph baselines; framework-wide removal follows demonstrated downstream migration.

## 8. Validation and acceptance criteria

The proposal is successful when:

### Schema and generation

- LinkML is the only hand-maintained domain/extraction schema in the migrated path.
- One schema edit regenerates Pydantic models, graph mapping, and documentation without editing `graph/schema.py`.
- Generated modules import under Python 3.12 and pass positive/negative Pydantic fixtures.
- CI detects stale generated artifacts and unresolved imports.

### Direct graph ingestion

- `LinkMLGraphFactory` is a `KgFactory`, not a `JsonFileBackedFactory`.
- It accepts in-memory Pydantic roots directly and does not require `<RootModelName>/` directories.
- Nested objects and non-inlined identifier references produce the expected nodes and relations.
- Dangling references and ambiguous graph mappings fail visibly.
- Existing Ladybug schema creation, MERGE, Parquet, HTML, and Cypher behavior remains covered by regression tests.
- Existing target-node `p_*_` fields produce the same relation properties as the verified BAML path.
- Native LinkML edge classes create typed relations with properties, exclude endpoint slots from node data, and reject missing endpoints.
- `ekg-atos` canonical types retain their labels, keys, embedding policy, and cross-factory deduplication; extraction DTOs do not leak CRM/Neo4j-only fields into LLM contracts.

### Documentation and text-to-Cypher

- Class, slot, relation, enum, and permissible-value descriptions originate in LinkML.
- Direct, registry, Markdown, JSON, and HTML schema paths expose consistent documentation.
- Enum metadata survives canonical JSON serialization round trips.
- Text-to-Cypher receives the enriched schema without importing or parsing BAML.

### Extraction and pilot quality

- Structured output uses existing `genai-tk` model configuration and local Pydantic revalidation.
- Resume and DeliveryNote pass Python and CLI/workflow regression tests before railway graph migration begins.
- `cli structured run` and `cli structured extract` use named extraction configs with explicit roots and require neither BAML function introspection nor runtime code generation.
- Prompts, schema/imports, source media, model/options, and normalization changes invalidate extraction caches.
- OntoGPT-compatible prompt annotations and enum glossaries have focused tests; malformed structured output never becomes a silent default object.
- The implementation has no mandatory OntoGPT/OAK dependency and no pseudo-YAML response parser.
- W8/POSE, PCD, 7V1, and itinerary fixtures meet reviewed entity/relation thresholds.
- Deterministic validators replace LLM authority for structural and referential correctness.
- No spreadsheet cells, coordinates, styling, or drawing geometry become railway-domain objects.

### Repository quality

Run the relevant commands with `uv` in each changed repository:

```bash
uv run pytest
uv run ruff check .
uv run cli skills validate --all
```

Use each repository's narrower documented test commands during iteration and its full suite before completion. Update documentation, skills, and changelogs together with implementation changes.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| LinkML-generated Pydantic differs from BAML-generated shapes | Snapshot generated JSON Schema and run current JSON fixtures before changing extraction. |
| Enum-value descriptions disappear from provider JSON Schema | Read them through `SchemaView`; add a generated prompt glossary and test `ResolvedSchema` output. |
| Generic ingestion cannot resolve string references | Implement and test non-inlined references before migrating PCD and later views. |
| N-ary facts overcomplicate the first slice | Start with W8/PCD; test native edges with a small fixture and migrate complex railway facts only for 7V1/2A2. |
| Multiple railway root types encourage signature guessing | Route configuration names the generated root explicitly. |
| Generated code is edited or drifts | One generation command, checked-in output if chosen, and CI regeneration checks. |
| Provider PDF support differs | Use existing model metadata/capabilities, integration tests, and explicit errors or image rendering. |
| Cache returns output from another schema/prompt/model | Content-hash all semantic inputs and store a manifest. |
| Framework changes break BAML consumers prematurely | Keep a temporary documentation adapter and remove framework BAML only after downstream migration. |
| Custom graph naming/key logic is forced into LinkML | Support common field defaults and retain a small Python hook for exceptions. |
| BAML aliases or maps change the generated JSON contract | Snapshot the pinned generator output; normalize aliases explicitly and use a key/value model if exact scalar-map generation is unavailable. |
| Canonical `ekg-atos` models expose unrelated source fields to extraction | Use explicit extraction DTOs and deterministic mapping to canonical LinkML models. |
| `prompt.skip` is mistaken for removal from the provider schema | Test generated JSON Schema and use extraction DTOs for fields the LLM must not see. |
| OntoGPT adoption duplicates existing infrastructure or imports fragile parsing | Reuse selected annotations and grounding/validation ideas only; retain `genai-tk` model, workflow, and cache infrastructure. |
| Relationship properties are attached to the wrong relation | Test target-scoped `p_*_` compatibility and use relation-specific native edge classes for new or ambiguous cases. |

## 10. Final position

LinkML is a good fit here because it can unify the domain model, generated Pydantic validation, semantic mappings, enum documentation, and graph annotations. The migration should nevertheless remain focused:

- one official compiler;
- one generated Pydantic module per schema package;
- one runtime metadata reader (`SchemaView`);
- one reusable `LinkMLContract` and structured processor in `genai-tk`;
- one neutral CLI/workflow path proved on Resume and DeliveryNote before graph migration;
- one direct `KgFactory` implementation in `genai-graph`;
- one neutral documentation path through `GraphSchema` and `ResolvedSchema`.

The direct factory removes a file-layout coupling, not the need for instance data. The text-to-Cypher simplification comes from carrying LinkML documentation through the canonical schema pipeline, not from writing another source-text parser. OntoGPT contributes selected prompt, grounding, and validation patterns without becoming another runtime stack. The `genai-tk` slice first proves extraction and operational behavior; `scnf-mistral` then proves direct graph ingestion incrementally, while `ekg-atos` supplies the compatibility target for relationship properties, canonical models, and mixed-source graph parity.

## 11. References

### Local implementation evidence

- [Graph schema core](../../genai_graph/kg/schema/core.py)
- [Resolved schema](../../genai_graph/kg/schema/resolved.py)
- [Schema helpers](../../genai_graph/kg/schema/_helpers.py)
- [Schema documentation generator](../../genai_graph/kg/schema/doc_generator.py)
- [Schema export artifacts](../../genai_graph/kg/export/artifacts.py)
- [Text-to-Cypher](../../genai_graph/kg/query/text2cypher.py)
- [Generic graph extraction](../../genai_graph/kg/ingest/extract.py)
- [Factory orchestration](../../genai_graph/orchestration/tasks.py)
- [JSON factory](../../genai_graph/kg/factories/json_factory.py)
- [Markdown BAML factory](../../genai_graph/kg/factories/markdown_baml_factory.py)
- [BAML utilities](../../../genai-tk/genai_tk/extra/structured/baml_util.py)
- [BAML processor](../../../genai-tk/genai_tk/extra/structured/baml_processor.py)
- [BAML CLI commands](../../../genai-tk/genai_tk/extra/structured/commands_baml.py)
- [BAML workflows](../../../genai-tk/genai_tk/workflow/prefect/flows/baml_flow.py)
- [Existing structured-output and JSON-fallback pattern](../../../genai-tk/genai_tk/core/decision_models/chat_adapter.py)
- [LLM factory](../../../genai-tk/genai_tk/core/factories/llm_factory.py)
- [Railway factory](../../../scnf-mistral/scnf_mistral/graph/factory.py)
- [Railway graph schema](../../../scnf-mistral/scnf_mistral/graph/schema.py)
- [Railway workflow](../../../scnf-mistral/scnf_mistral/workflow/railway_flow.py)
- [Railway routes](../../../scnf-mistral/config/railway_routes.yaml)
- [EKG shared BAML entities](../../../ekg-atos/ekg_atos/baml_src/schema/common_entities.baml)
- [EKG Rainbow BAML schema](../../../ekg-atos/ekg_atos/baml_src/schema/rainbow_review.baml)
- [EKG architecture BAML schema](../../../ekg-atos/ekg_atos/baml_src/schema/architecture_doc.baml)
- [EKG RFQ BAML schema](../../../ekg-atos/ekg_atos/baml_src/schema/rfq_analyse.baml)
- [EKG canonical model extensions](../../../ekg-atos/ekg_atos/schema/common_nodes.py)
- [EKG canonical graph nodes](../../../ekg-atos/ekg_atos/schema/canonical_nodes.py)
- [EKG CRM factory](../../../ekg-atos/ekg_atos/schema/crm_export.py)
- [EKG Stratnav/Neo4j mappings](../../../ekg-atos/ekg_atos/schema/stratnav.py)
- [EKG learned relations](../../../ekg-atos/ekg_atos/schema/learned_graph.py)
- [EKG graph workflows](../../../ekg-atos/config/workflows/graph_construction.yaml)

### External documentation

- [OntoGPT repository at the reviewed revision](https://github.com/monarch-initiative/ontogpt/tree/b8f3dee7ea7c315a9be892b30a6a263ac4f1e873)
- [OntoGPT SPIRES prompt generation, recursion, and parsing](https://github.com/monarch-initiative/ontogpt/blob/b8f3dee7ea7c315a9be892b30a6a263ac4f1e873/src/ontogpt/engines/spires_engine.py)
- [OntoGPT SchemaView, prompt annotations, and ontology grounding](https://github.com/monarch-initiative/ontogpt/blob/b8f3dee7ea7c315a9be892b30a6a263ac4f1e873/src/ontogpt/engines/knowledge_engine.py)
- [OntoGPT custom-template runtime generation](https://github.com/monarch-initiative/ontogpt/blob/b8f3dee7ea7c315a9be892b30a6a263ac4f1e873/src/ontogpt/io/template_loader.py)
- [OntoGPT template schema reference](https://github.com/monarch-initiative/ontogpt/blob/b8f3dee7ea7c315a9be892b30a6a263ac4f1e873/skills/ontogpt-author-template/references/schema-reference.md)
- [LinkML Pydantic generator](https://linkml.io/linkml/generators/pydantic.html)
- [LinkML JSON Schema generator and enum limitation](https://linkml.io/linkml/generators/json-schema.html)
- [LinkML imports](https://linkml.io/linkml/schemas/imports.html)
- [LinkML URIs and mappings](https://linkml.io/linkml/schemas/uris-and-mappings.html)
- [LinkML annotations](https://linkml.io/linkml/schemas/annotations.html)
- [LinkML property-graph modeling with node and edge classes](https://linkml.io/linkml/howtos/model-property-graphs.html)
- [LinkML runtime SchemaView](https://github.com/linkml/linkml-runtime)
- [Pydantic JSON Schema](https://docs.pydantic.dev/latest/concepts/json_schema/)
- [LangChain structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
