"""Declarative, Multi-View, Context-Aware LinkML Knowledge Graph Factory.

Supersedes ``JsonFileBackedFactory`` and ``extract_graph_data`` v1 with:
- ``LinkMLSchemaCompiler``: compiles 1..N LinkML YAML contracts + minimal ``kg_*``
  annotations and native LinkML constructs into a unified ``GraphSchema`` v2,
  ``SchemaDocumentation``, and ontology grounding metadata.
- ``extract_graph_data_v2``: supports multi-view roots, DTO-to-canonical table
  mapping (``kg_table``), composite PK templates (``kg_key_template``), non-inlined
  foreign keys, all four ``kg_edge`` flavors (binary, inline citation, XOR dispatch,
  polymorphic / hyper-edge auxiliary links), ``IngestContext`` anchors, external
  DB target resolution (DocumentGraph co-habitation), ``kg_storage: json``, and
  ``prefer_specific_enum`` + list-union entity fusion.
- ``LinkMLGraphFactory``: 4-stage hookable ingestion pipeline supporting in-memory
  Pydantic batches, flat/nested JSON/YAML directories, manifest discriminators,
  curated YAML catalogs, and content-addressed Parquet caching.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from genai_tk.config_mgmt.config_mngr import global_config
from genai_tk.extra.structured.linkml_contract import (
    LinkMLContract,
    SchemaDocumentation,
    get_annotation_value,
)
from genai_tk.utils.hashing import buffer_digest
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, SkipValidation

from genai_graph.kg.backend import KgBackend, LadybugBackend
from genai_graph.kg.embeddings_handler import EmbeddingsHandler
from genai_graph.kg.factories.base import KgFactory
from genai_graph.kg.ingest.extract import RelationshipRecord, create_schema
from genai_graph.kg.ingest.merge import (
    NodeDataCollection,
    NodeTypeRegistry,
    merge_nodes_batch,
    merge_relationships_batch,
)
from genai_graph.kg.manager import KgManager
from genai_graph.kg.reconcile import Reconciler, ReconcilerConfig, run_reconcilers
from genai_graph.kg.schema.core import GraphNode, GraphRelation, GraphSchema, _normalize_key
from genai_graph.kg.schema.kg_annotations_lint import infer_edge_endpoints

# Generic / fallback enum values that should never overwrite a more specific enum value
DEFAULT_GENERIC_ENUM_VALUES: frozenset[str] = frozenset(
    {
        "INCONNU",
        "INCONNUE",
        "UNKNOWN",
        "AUTRE",
        "OTHER",
        "NON_PRECISE",
        "NON_PRECISEE",
        "UNSPECIFIED",
        "EQUIPEMENT_DE_VOIE",
        "SECTION_LOGIQUE",
    }
)


def _enum_str(val: Any) -> str | None:
    if val is None:
        return None
    return str(val.value if hasattr(val, "value") else val)


def _is_truthy(val: Any) -> bool:
    return val in (True, "true", "True", "1", 1)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip()).strip("-").lower()
    return slug or "item"


def _parse_annotation_obj(raw: Any) -> Any:
    """Parse structured YAML/JSON annotations from LinkML Annotation values (flow or `|` block strings)."""
    if raw is None:
        return None
    if hasattr(raw, "_as_dict"):
        raw = raw._as_dict
    if isinstance(raw, (dict, list, int, float, bool)):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if (
            (stripped.startswith("{") and stripped.endswith("}"))
            or (stripped.startswith("[") and stripped.endswith("]"))
            or "\n" in stripped
            or stripped.startswith("- ")
        ):
            try:
                parsed = yaml.safe_load(stripped)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except Exception:
                return raw
    return raw


def _parse_str_list(raw: Any) -> list[str]:
    """Parse a LinkML annotation into a list of strings (supports YAML list or comma/pipe-separated string)."""
    parsed = _parse_annotation_obj(raw)
    if parsed is None:
        return []
    if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    s = str(parsed).strip()
    if not s:
        return []
    if "," in s:
        return [part.strip() for part in s.split(",") if part.strip()]
    if "|" in s:
        return [part.strip() for part in s.split("|") if part.strip()]
    return [s]


# ---------------------------------------------------------------------------
# Public Envelope & Context Models
# ---------------------------------------------------------------------------


class IngestContext(BaseModel):
    """Runtime execution metadata bound to an ingested model or batch."""

    model_config = ConfigDict(extra="allow")

    source_key: str | None = None
    opportunity_id: str | None = None
    folder_id: str | None = None
    site_nom: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    def get_value(self, key: str) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            if val is not None:
                return val
        if self.model_extra and key in self.model_extra:
            return self.model_extra[key]
        return self.extra.get(key)


class RecordEnvelope(BaseModel):
    """Wraps a validated Pydantic root/view instance (or raw source dict for Stage-2a mapping)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    key: str
    root_class_name: str
    instance: Annotated[BaseModel | dict[str, Any], SkipValidation]
    context: IngestContext = Field(default_factory=IngestContext)
    content_hash: str = ""


class LinkMLIngestResult(BaseModel):
    """Structured result of a LinkMLGraphFactory ingestion run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    nodes_data: NodeDataCollection = Field(default_factory=NodeDataCollection)
    relationships: list[RelationshipRecord] = Field(default_factory=list)
    records_processed: int = 0
    total_nodes: int = 0
    total_relationships: int = 0
    new_relationships_created: int = 0
    node_counts: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    validation_reports: list[Any] = Field(default_factory=list)
    reconciliation_metrics: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False


# ---------------------------------------------------------------------------
# Internal Compiler Specifications
# ---------------------------------------------------------------------------


class ContextLinkSpec(BaseModel):
    """Context-driven column and optional anchor relationship."""

    context_key: str
    column: str | None = None
    target_label: str | None = None
    relation: str | None = None
    direction: Literal["in", "out"] = "in"


class SlotRelationSpec(BaseModel):
    """Compiled relationship rule from a slot on a node or view_root."""

    slot_name: str
    relation_name: str
    target_labels: list[str]
    direction: Literal["out", "in"] = "out"
    inlined: bool = False
    multivalued: bool = False
    keep_column: bool = True
    description: str = ""


class AuxEdgeRelationSpec(BaseModel):
    """Auxiliary relation emitted from an edge class (e.g. hyper-edge `section_ids` on `EnclenchementItineraire`)."""

    slot_name: str
    relation_name: str
    from_endpoint: Literal["source", "target"] = "source"
    target_labels: list[str]
    prop_slots: list[str] = Field(default_factory=list)
    description: str = ""


class EdgeClassSpec(BaseModel):
    """Compiled specification for a LinkML class with `kg_role: edge` / `kg_edge: true`."""

    class_name: str
    from_parent: bool = False
    from_slot: str | None = None
    from_targets: list[str] = Field(default_factory=list)
    to_slot: str | None = None
    to_targets: list[str] = Field(default_factory=list)
    relation_name: str | None = None
    relation_from_slot: str | None = None
    dispatch_targets: dict[str, tuple[str, str]] = Field(default_factory=dict)
    """slot_name -> (target_label, relation_name) for conditional/XOR edges."""
    prop_map: dict[str, str] = Field(default_factory=dict)
    """source_slot_name -> edge_property_name."""
    property_types: dict[str, Any] = Field(default_factory=dict)
    """edge_property_name -> Python type or DDL type."""
    ignored_slots: set[str] = Field(default_factory=set)
    project_grounding: bool = False
    discriminator_slot: str | None = None
    discriminator_enum: str | None = None
    aux_relations: list[AuxEdgeRelationSpec] = Field(default_factory=list)
    description: str = ""


class NodeCompileSpec(BaseModel):
    """Compiled extraction & merge metadata for a node class."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    class_name: str
    table_name: str
    pydantic_class: type[BaseModel]
    graph_node: GraphNode
    key_from: str = "id"
    key_template: str | None = None
    name_from: str = "id"
    name_template: str | None = None
    merge_policy: Literal["default", "prefer_specific_enum"] = "default"
    project_grounding: bool = False
    discriminator_slot: str | None = None
    discriminator_enum: str | None = None
    embed_template: str | None = None
    embed_column: str | None = None
    json_shapes: dict[str, str] = Field(default_factory=dict)
    """slot_name -> 'list' | 'kv_dict'."""
    slot_relations: list[SlotRelationSpec] = Field(default_factory=list)
    inline_edge_slots: dict[str, str] = Field(default_factory=dict)
    """slot_name -> edge_class_name."""
    context_links: list[ContextLinkSpec] = Field(default_factory=list)


class ViewRootSpec(BaseModel):
    """Compiled specification for a `tree_root` view container."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    class_name: str
    pydantic_class: type[BaseModel]
    is_also_node: bool = False
    anchor_slot: str | None = None
    anchor_target_label: str | None = None
    anchor_relations: dict[str, str] = Field(default_factory=dict)
    """root_slot_name -> relation_name from anchor node to child node(s)."""
    node_slots: dict[str, tuple[str, bool]] = Field(default_factory=dict)
    """root_slot_name -> (node_class_name, multivalued)."""
    edge_slots: dict[str, tuple[str, bool]] = Field(default_factory=dict)
    """root_slot_name -> (edge_class_name, multivalued)."""
    discriminator_path: str | None = None
    discriminator_values: list[str] = Field(default_factory=list)


class CompiledLinkMLPlan(BaseModel):
    """Complete compiled schema + extraction plan for LinkMLGraphFactory."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    schema_obj: GraphSchema
    contracts: list[LinkMLContract] = Field(default_factory=list)
    node_specs: dict[str, NodeCompileSpec] = Field(default_factory=dict)
    """Keyed by LinkML class_name."""
    nodes_by_label: dict[str, GraphNode] = Field(default_factory=dict)
    """Keyed by Ladybug table label."""
    edge_specs: dict[str, EdgeClassSpec] = Field(default_factory=dict)
    """Keyed by LinkML edge class_name."""
    view_roots: dict[str, ViewRootSpec] = Field(default_factory=dict)
    """Keyed by LinkML root class_name."""
    closure_hashes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Ontology Grounding Helper (Generic over any LinkML SchemaView)
# ---------------------------------------------------------------------------


def resolve_linkml_class_grounding(sv: Any, cls_name: str) -> dict[str, Any]:
    """Extract class-level ontology mappings and subschema metadata from SchemaView."""
    cls_def = sv.get_class(cls_name)
    if cls_def is None:
        return {}
    anns = getattr(cls_def, "annotations", None)
    layer = str(get_annotation_value(anns, "ontology_layer") or "domain")
    subschema = get_annotation_value(anns, "railml_subschema") or get_annotation_value(anns, "ontology_subschema")

    exact = [str(x) for x in (cls_def.exact_mappings or [])]
    close = [str(x) for x in (cls_def.close_mappings or [])]
    broad = [str(x) for x in (cls_def.broad_mappings or [])]
    related = [str(x) for x in (cls_def.related_mappings or [])]
    class_uri = str(cls_def.class_uri) if cls_def.class_uri else None

    primary: str | None = None
    counterparts: list[str] = []
    if exact:
        primary = exact[0]
        counterparts.extend(exact[1:])
    elif close:
        primary = close[0]
        counterparts.extend(close[1:])
    elif broad:
        primary = broad[0]
        counterparts.extend(broad[1:])
    elif related:
        primary = related[0]
        counterparts.extend(related[1:])
    elif class_uri:
        primary = class_uri

    primary_uri: str | None = None
    if primary:
        try:
            primary_uri = str(sv.expand_curie(primary))
        except Exception:
            primary_uri = primary

    out: dict[str, Any] = {"ontology_layer": layer}
    if primary:
        out["primary_curie"] = primary
    if primary_uri:
        out["primary_uri"] = primary_uri
    if counterparts:
        out["counterpart_curies"] = counterparts
    if subschema:
        out["subschema"] = str(subschema)
    if exact:
        out["exact_mappings"] = exact
    if close:
        out["close_mappings"] = close
    if broad:
        out["broad_mappings"] = broad
    if related:
        out["related_mappings"] = related
    if class_uri:
        out["class_uri"] = class_uri
    return out


def resolve_linkml_instance_grounding(
    sv: Any,
    cls_name: str,
    item_data: dict[str, Any],
    disc_slot: str | None,
    disc_enum: str | None,
    class_grounding: dict[str, Any],
) -> dict[str, str]:
    """Compute `_ontology_*` string columns for a concrete entity dict."""
    primary_curie: str | None = None
    counterparts: list[str] = []

    if disc_slot and disc_enum:
        disc_val = _enum_str(item_data.get(disc_slot))
        if disc_val:
            enum_def = sv.get_enum(disc_enum)
            if enum_def and enum_def.permissible_values and disc_val in enum_def.permissible_values:
                pv = enum_def.permissible_values[disc_val]
                if pv.meaning:
                    primary_curie = str(pv.meaning)
                pv_anns = getattr(pv, "annotations", None)
                for cp_key in ("railml_il_counterpart", "railml_is_counterpart", "ontology_counterpart"):
                    cp = get_annotation_value(pv_anns, cp_key)
                    if cp:
                        counterparts.append(str(cp))

    if primary_curie is None:
        primary_curie = class_grounding.get("primary_curie")
        for cp in class_grounding.get("counterpart_curies") or []:
            if cp not in counterparts:
                counterparts.append(str(cp))

    primary_uri = ""
    if primary_curie:
        try:
            primary_uri = str(sv.expand_curie(primary_curie) or primary_curie)
        except Exception:
            primary_uri = primary_curie

    return {
        "_ontology_curie": primary_curie or "",
        "_ontology_uri": primary_uri,
        "_ontology_counterpart": ", ".join(counterparts),
        "_ontology_subschema": str(class_grounding.get("subschema") or ""),
    }


# ---------------------------------------------------------------------------
# LinkML Schema Compiler
# ---------------------------------------------------------------------------


def _format_name_template(
    template: str,
    data: dict[str, Any],
    fallback_fields: tuple[str, ...],
    default: str,
    context: IngestContext | None = None,
) -> str:
    """Format a human-readable display label from `kg_name_template` without rendering 'None'."""

    def _lookup(field: str) -> str:
        if field.startswith("context.") and context is not None:
            cval = context.get_value(field.split(".", 1)[1])
            return str(_enum_str(cval) or "").strip()
        val = _enum_str(data.get(field))
        if (val is None or val == "") and context is not None:
            val = _enum_str(context.get_value(field))
        return val.strip() if val else ""

    def _repl(match: re.Match[str]) -> str:
        return _lookup(match.group(1).strip())

    rendered = re.sub(r"\{([a-zA-Z0-9_.]+)\}", _repl, template)
    rendered = re.sub(r"\s+", " ", rendered).strip()
    # If all placeholders were empty (only static prefix left or empty), fall back
    has_any_field = any(bool(_lookup(m)) for m in re.findall(r"\{([a-zA-Z0-9_.]+)\}", template))
    if rendered and has_any_field:
        return rendered
    for fb in fallback_fields:
        val = _enum_str(data.get(fb))
        if val and val.strip():
            return val.strip()
    return default


def render_key_template(template: str, data: dict[str, Any], context: IngestContext) -> str:
    """Render a deterministic primary key from `kg_key_template` using instance data and `IngestContext`."""
    opp_val = str(context.get_value("opportunity_id") or data.get("opportunity_id") or "").strip()
    opp_slug = _slugify(opp_val) if opp_val else ""

    # Pre-compute sha256_8 over "<opp_slug>::<primary_slug>" when present
    slug_val = str(data.get("service_area_slug") or data.get("slug") or data.get("name") or "").strip()
    norm_slug = _slugify(slug_val) if slug_val else "item"
    sha_seed = f"{opp_slug}::{norm_slug}" if opp_slug else norm_slug
    sha256_8 = hashlib.sha256(sha_seed.encode("utf-8")).hexdigest()[:8]

    def _repl(match: re.Match[str]) -> str:
        expr = match.group(1).strip()
        if expr == "sha256_8":
            return sha256_8
        if expr.startswith("slug:context."):
            ck = expr.split("slug:context.", 1)[1]
            return _slugify(str(context.get_value(ck) or ""))
        if expr.startswith("context."):
            ck = expr.split(".", 1)[1]
            cval = context.get_value(ck)
            if ck == "opportunity_id" and cval:
                return _slugify(str(cval))
            return str(cval or "")
        if expr.startswith("slug:"):
            fk = expr.split(":", 1)[1]
            fval = data.get(fk) or context.get_value(fk) or ""
            return _slugify(str(fval))
        val = data.get(expr)
        if val is None:
            val = context.get_value(expr)
        return str(_enum_str(val) or "")

    rendered = re.sub(r"\{([^}]+)\}", _repl, template).strip()
    return _normalize_key(rendered)


class LinkMLSchemaCompiler:
    """Compiles 1..N LinkML YAML schemas into a unified `GraphSchema` v2 and `CompiledLinkMLPlan`."""

    def __init__(
        self,
        schema_paths: Sequence[str | Path] | str | Path,
        generated_modules: dict[str, str | ModuleType] | str | ModuleType,
        root_classes: list[str] | None = None,
        external_nodes: list[GraphNode] | None = None,
        project_ontology_grounding: bool = True,
    ) -> None:
        if isinstance(schema_paths, (str, Path)):
            self.schema_paths = [Path(schema_paths)]
        else:
            self.schema_paths = [Path(p) for p in schema_paths]
        self.generated_modules = generated_modules
        self.root_classes = root_classes
        self.external_nodes = list(external_nodes or [])
        self.project_ontology_grounding = project_ontology_grounding

    def _resolve_module_for(self, schema_path: Path, cls_name: str) -> ModuleType:
        gm = self.generated_modules
        target: str | ModuleType | None = None
        if isinstance(gm, dict):
            target = gm.get(cls_name) or gm.get(schema_path.stem) or gm.get(schema_path.name) or next(iter(gm.values()))
        else:
            target = gm
        if isinstance(target, ModuleType):
            return target
        if not target:
            raise ValueError(f"No generated_module configured for {cls_name} ({schema_path})")
        return importlib.import_module(target)

    def _resolve_pydantic_class(self, schema_path: Path, cls_name: str) -> type[BaseModel]:
        mod = self._resolve_module_for(schema_path, cls_name)
        cls = getattr(mod, cls_name, None)
        if cls is None or not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            raise AttributeError(f"Generated module '{mod.__name__}' has no Pydantic BaseModel '{cls_name}'")
        return cls

    @staticmethod
    def _infer_class_role(cls_def: Any) -> str:
        anns = getattr(cls_def, "annotations", None)
        explicit_role = get_annotation_value(anns, "kg_role")
        if explicit_role:
            return str(explicit_role).strip().lower()
        if _is_truthy(get_annotation_value(anns, "kg_ignore")):
            return "ignore"
        if _is_truthy(get_annotation_value(anns, "kg_external")):
            return "external"
        if _is_truthy(get_annotation_value(anns, "kg_edge")):
            return "edge"
        if _is_truthy(get_annotation_value(anns, "kg_embedded")):
            return "embedded"
        if _is_truthy(get_annotation_value(anns, "kg_node")):
            return "node"
        if getattr(cls_def, "tree_root", False):
            return "view_root"
        if get_annotation_value(anns, "kg_key_from") or get_annotation_value(anns, "kg_key_template"):
            return "node"
        attrs = getattr(cls_def, "attributes", None) or {}
        for attr_name, attr_def in attrs.items():
            if getattr(attr_def, "identifier", False) or attr_name == "id":
                return "node"
        if str(get_annotation_value(anns, "ontology_layer") or "") == "epistemic" and "id" not in attrs:
            return "ignore"
        return "embedded"

    @staticmethod
    def _map_linkml_range_to_py_type(sv: Any, range_name: str | None, multivalued: bool = False) -> Any:
        base: Any = str
        if range_name == "integer":
            base = int
        elif range_name in ("float", "double", "decimal"):
            base = float
        elif range_name == "boolean":
            base = bool
        return list[base] if multivalued else base

    def compile(self) -> CompiledLinkMLPlan:
        contracts: list[LinkMLContract] = [LinkMLContract(sp) for sp in self.schema_paths]
        closure_hashes = [c.closure_hash for c in contracts]

        # Merge documentation across all contracts
        merged_classes_doc: dict[str, str] = {}
        merged_fields_doc: dict[str, dict[str, str]] = {}
        merged_enums_doc: dict[str, Any] = {}
        for contract in contracts:
            doc = contract.get_schema_documentation()
            merged_classes_doc.update({k: v for k, v in doc.classes.items() if v})
            for ck, fm in doc.fields.items():
                merged_fields_doc.setdefault(ck, {}).update(fm)
            merged_enums_doc.update(doc.enums)
        documentation = SchemaDocumentation(
            classes=merged_classes_doc,
            fields=merged_fields_doc,
            enums=merged_enums_doc,
        )

        # Register external nodes first
        nodes_by_label: dict[str, GraphNode] = {}
        graph_nodes: list[GraphNode] = []
        for ext_node in self.external_nodes:
            ext_copy = ext_node.model_copy(update={"external": True, "explicitly_defined": True})
            nodes_by_label[ext_copy.label] = ext_copy
            graph_nodes.append(ext_copy)

        # Pass 1: classify all classes across contracts
        class_roles: dict[str, str] = {}
        class_to_contract: dict[str, LinkMLContract] = {}
        class_to_table: dict[str, str] = {}

        for contract in contracts:
            sv = contract.schemaview
            for cls_name, cls_def in sv.all_classes().items():
                role = self._infer_class_role(cls_def)
                class_roles[cls_name] = role
                class_to_contract[cls_name] = contract
                anns = getattr(cls_def, "annotations", None)
                tbl = get_annotation_value(anns, "kg_table")
                class_to_table[cls_name] = str(tbl) if tbl else cls_name

        # Filter reachable classes if root_classes was explicitly specified
        allowed_classes: set[str] | None = None
        if self.root_classes:
            allowed_classes = set()
            for rc in self.root_classes:
                c = class_to_contract.get(rc)
                if c is not None:
                    allowed_classes.update(c.get_reachable_classes(rc))

        node_specs: dict[str, NodeCompileSpec] = {}
        edge_specs: dict[str, EdgeClassSpec] = {}
        view_roots: dict[str, ViewRootSpec] = {}
        ontology_grounding: dict[str, dict[str, Any]] = {}

        # Pass 2: compile node classes (and tree_roots that are also nodes)
        for cls_name, role in class_roles.items():
            if allowed_classes is not None and cls_name not in allowed_classes:
                continue
            contract = class_to_contract[cls_name]
            sv = contract.schemaview
            cls_def = sv.get_class(cls_name)
            anns = getattr(cls_def, "annotations", None)

            is_node = role == "node" or (role == "view_root" and _is_truthy(get_annotation_value(anns, "kg_node")))
            if not is_node:
                continue

            pyd_cls = self._resolve_pydantic_class(contract.schema_path, cls_name)
            table_name = class_to_table[cls_name]
            induced_slots = {s.name: s for s in sv.class_induced_slots(cls_name)}

            # Determine primary key field & template
            key_template_raw = get_annotation_value(anns, "kg_key_template")
            key_template = str(key_template_raw) if key_template_raw else None
            key_from_ann = get_annotation_value(anns, "kg_key_from")
            if key_from_ann:
                key_from = str(key_from_ann)
            else:
                id_slots = [s.name for s in induced_slots.values() if getattr(s, "identifier", False)]
                if id_slots:
                    key_from = id_slots[0]
                elif "id" in induced_slots or "id_source" in induced_slots or key_template:
                    key_from = "id"
                else:
                    key_from = "AUTO_ID"

            # Determine name_from / name_template
            name_template_raw = get_annotation_value(anns, "kg_name_template")
            name_template = str(name_template_raw) if name_template_raw else None
            name_from_ann = get_annotation_value(anns, "kg_name_from")
            fallback_candidates = (
                "name",
                "nom",
                "title_en",
                "identifiant",
                "nom_fichier",
                "titre",
                "id_source",
                "destination",
                key_from if key_from != "AUTO_ID" else "id",
            )
            if name_from_ann:
                name_from_str = str(name_from_ann)
            else:
                name_from_str = next((c for c in fallback_candidates if c in induced_slots), key_from)

            if name_template:
                tmpl = name_template
                fb_tuple = tuple(c for c in fallback_candidates if c in induced_slots or c == key_from)

                def _make_name_fn(
                    _t: str = tmpl, _fb: tuple[str, ...] = fb_tuple
                ) -> Callable[[dict[str, Any], str], str]:
                    def _name_fn(data: dict[str, Any], node_type: str) -> str:
                        return _format_name_template(_t, data, _fb, f"{node_type}_unnamed")

                    return _name_fn

                name_from_cfg: Any = _make_name_fn()
            else:
                name_from_cfg = name_from_str

            # Discriminator slot for ontology grounding
            disc_slot: str | None = None
            disc_enum: str | None = None
            all_enums = sv.all_enums()
            for candidate_disc in ("type", "type_source", "nature", "kind"):
                if candidate_disc in induced_slots and str(induced_slots[candidate_disc].range) in all_enums:
                    disc_slot = candidate_disc
                    disc_enum = str(induced_slots[candidate_disc].range)
                    break

            cls_grounding = resolve_linkml_class_grounding(sv, cls_name)
            if cls_grounding:
                ontology_grounding[table_name] = cls_grounding

            proj_ann = get_annotation_value(anns, "kg_project_grounding")
            if proj_ann is not None:
                proj_grounding = _is_truthy(proj_ann)
            else:
                has_semantic_map = bool(
                    cls_grounding.get("primary_curie")
                    or cls_grounding.get("subschema")
                    or (disc_enum and merged_enums_doc.get(disc_enum) and merged_enums_doc[disc_enum].meanings)
                )
                proj_grounding = (
                    self.project_ontology_grounding
                    and has_semantic_map
                    and cls_grounding.get("ontology_layer") != "epistemic"
                )

            extra_columns: dict[str, str] = {}
            raw_extra_cols = _parse_annotation_obj(get_annotation_value(anns, "kg_extra_columns"))
            if isinstance(raw_extra_cols, dict):
                for ec_k, ec_v in raw_extra_cols.items():
                    extra_columns[str(ec_k)] = str(ec_v)

            if proj_grounding:
                extra_columns.setdefault("_ontology_curie", "STRING")
                extra_columns.setdefault("_ontology_uri", "STRING")
                extra_columns.setdefault("_ontology_counterpart", "STRING")
                extra_columns.setdefault("_ontology_subschema", "STRING")

            # Context links on class
            context_links: list[ContextLinkSpec] = []
            raw_ctx_links = _parse_annotation_obj(get_annotation_value(anns, "kg_context_links"))
            if isinstance(raw_ctx_links, list):
                for item in raw_ctx_links:
                    if isinstance(item, dict) and item.get("context_key"):
                        col_name = item.get("column")
                        if col_name and col_name not in induced_slots:
                            extra_columns[str(col_name)] = "STRING"
                        tgt = item.get("from_external_node") or item.get("target")
                        direction: Literal["in", "out"] = (
                            "in" if item.get("from_external_node") or item.get("direction") == "in" else "out"
                        )
                        context_links.append(
                            ContextLinkSpec(
                                context_key=str(item["context_key"]),
                                column=str(col_name) if col_name else None,
                                target_label=str(tgt) if tgt else None,
                                relation=str(item["relation"]) if item.get("relation") else None,
                                direction=direction,
                            )
                        )

            # Inspect slots for storage, embedded structs, FKs, and inline edges
            json_fields: set[str] = set()
            json_shapes: dict[str, str] = {}
            explicit_excluded: set[str] = set()
            embedded_classes: list[type[BaseModel]] = []
            slot_relations: list[SlotRelationSpec] = []
            inline_edge_slots: dict[str, str] = {}

            for s_name, slot in induced_slots.items():
                s_anns = getattr(slot, "annotations", None)
                if _is_truthy(get_annotation_value(s_anns, "kg_ignore")):
                    explicit_excluded.add(s_name)
                    continue

                ctx_from = get_annotation_value(s_anns, "kg_context_from")
                if ctx_from:
                    c_tgt = get_annotation_value(s_anns, "kg_target")
                    c_rel = get_annotation_value(s_anns, "kg_relation") or get_annotation_value(
                        s_anns, "kg_relation_inverse"
                    )
                    c_dir: Literal["in", "out"] = (
                        "in"
                        if get_annotation_value(s_anns, "kg_relation_inverse")
                        or get_annotation_value(s_anns, "kg_relation_direction") == "in"
                        else "out"
                    )
                    context_links.append(
                        ContextLinkSpec(
                            context_key=str(ctx_from),
                            column=s_name,
                            target_label=str(c_tgt) if c_tgt else None,
                            relation=str(c_rel) if c_rel else None,
                            direction=c_dir,
                        )
                    )

                storage_mode = str(get_annotation_value(s_anns, "kg_storage") or "").strip().lower()
                s_range = str(slot.range) if slot.range else ""
                range_role = class_roles.get(s_range, "")

                if storage_mode == "exclude":
                    explicit_excluded.add(s_name)

                if storage_mode == "json" or range_role == "json":
                    json_fields.add(s_name)
                    shape = str(get_annotation_value(s_anns, "kg_json_shape") or "list")
                    json_shapes[s_name] = shape

                # Inline edge class on node (e.g. RequirementItem.citations -> SectionCitation)
                if range_role == "edge":
                    inline_edge_slots[s_name] = s_range
                    if storage_mode != "json":
                        explicit_excluded.add(s_name)
                    continue

                # Embedded struct class
                if (
                    (storage_mode == "struct" or (range_role == "embedded" and storage_mode != "json"))
                    and not getattr(slot, "multivalued", False)
                    and s_range in class_to_contract
                ):
                    emb_cls = self._resolve_pydantic_class(class_to_contract[s_range].schema_path, s_range)
                    embedded_classes.append(emb_cls)

                # Slot-level relationship (inlined child node OR non-inlined / primitive FK)
                rel_name = get_annotation_value(s_anns, "kg_relation")
                raw_target = get_annotation_value(s_anns, "kg_target")
                target_has_id = (
                    class_to_contract[s_range].schemaview.get_identifier_slot(s_range) is not None
                    if s_range in class_to_contract
                    else True
                )
                is_inlined_node = range_role == "node" and bool(
                    getattr(slot, "inlined", False) or getattr(slot, "inlined_as_list", False) or not target_has_id
                )

                if rel_name or is_inlined_node or (range_role in ("node", "external") and not is_inlined_node):
                    target_items = _parse_str_list(raw_target)
                    if target_items:
                        targets = [class_to_table.get(t, t) for t in target_items]
                    elif range_role in ("node", "external"):
                        targets = [class_to_table.get(s_range, s_range)]
                    else:
                        targets = []

                    if targets and (rel_name or is_inlined_node):
                        eff_rel_name = str(rel_name or f"HAS_{s_name.upper()}")
                        rel_dir: Literal["out", "in"] = (
                            "in"
                            if str(get_annotation_value(s_anns, "kg_relation_direction") or "out") == "in"
                            else "out"
                        )
                        if is_inlined_node and storage_mode != "json":
                            explicit_excluded.add(s_name)
                        slot_relations.append(
                            SlotRelationSpec(
                                slot_name=s_name,
                                relation_name=eff_rel_name,
                                target_labels=targets,
                                direction=rel_dir,
                                inlined=is_inlined_node,
                                multivalued=bool(getattr(slot, "multivalued", False)),
                                keep_column=not is_inlined_node and s_name not in explicit_excluded,
                                description=slot.description or "",
                            )
                        )

            idx_fields = _parse_str_list(get_annotation_value(anns, "kg_index_fields"))
            embed_template = get_annotation_value(anns, "kg_embed_template")
            embed_col = get_annotation_value(anns, "kg_embed_column")
            if embed_template and embed_col:
                # Try resolving default embedding dimension for DDL
                dim = 1024
                try:
                    from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory

                    ef = EmbeddingsFactory(embeddings="default")
                    if ef.info and ef.info.dimension:
                        dim = ef.info.dimension
                except Exception:
                    pass
                extra_columns.setdefault(str(embed_col), f"FLOAT[{dim}]")

            merge_pol_raw = str(get_annotation_value(anns, "kg_merge_policy") or "default")
            merge_policy: Literal["default", "prefer_specific_enum"] = (
                "prefer_specific_enum" if merge_pol_raw == "prefer_specific_enum" else "default"
            )

            gnode = nodes_by_label.get(table_name)
            if gnode is None:
                gnode = GraphNode(
                    node_class=pyd_cls,
                    table_name=table_name if table_name != pyd_cls.__name__ else None,
                    extra_classes=embedded_classes,
                    name_from=name_from_cfg,
                    key_from=key_from,
                    description=cls_def.description or cls_def.title or "",
                    index_fields=idx_fields,
                    json_fields=json_fields,
                    extra_columns=extra_columns,
                    explicit_excluded_fields=explicit_excluded,
                    explicitly_defined=True,
                )
                nodes_by_label[table_name] = gnode
                graph_nodes.append(gnode)
            else:
                # Multiple LinkML DTO classes projecting onto the same canonical `kg_table`:
                # union json_fields, extra_columns, and scalar fields absent from the primary class!
                from genai_graph.kg.ingest.arrow_utils import arrow_type_contains_struct, pydantic_annotation_to_arrow
                from genai_graph.kg.ingest.extract import _get_ladybug_type

                merged_json = set(gnode.json_fields) | json_fields
                merged_ec = dict(gnode.extra_columns)
                merged_ec.update(extra_columns)
                base_fields = set(getattr(gnode.node_class, "model_fields", {}).keys())
                for mf_name, mf_info in getattr(pyd_cls, "model_fields", {}).items():
                    if (
                        mf_name in base_fields
                        or mf_name in explicit_excluded
                        or mf_name in ("created_at", "updated_at")
                    ):
                        continue
                    if mf_name in json_fields:
                        merged_ec.setdefault(mf_name, "STRING")
                    else:
                        arr_t = pydantic_annotation_to_arrow(mf_info.annotation)
                        if not arrow_type_contains_struct(arr_t):
                            merged_ec.setdefault(mf_name, _get_ladybug_type(mf_info.annotation))
                gnode.json_fields = merged_json
                gnode.extra_columns = merged_ec
                gnode.explicit_excluded_fields = set(gnode.explicit_excluded_fields) | explicit_excluded

            node_specs[cls_name] = NodeCompileSpec(
                class_name=cls_name,
                table_name=table_name,
                pydantic_class=pyd_cls,
                graph_node=gnode,
                key_from=key_from,
                key_template=key_template,
                name_from=name_from_str,
                name_template=name_template,
                merge_policy=merge_policy,
                project_grounding=proj_grounding,
                discriminator_slot=disc_slot,
                discriminator_enum=disc_enum,
                embed_template=str(embed_template) if embed_template else None,
                embed_column=str(embed_col) if embed_col else None,
                json_shapes=json_shapes,
                slot_relations=slot_relations,
                inline_edge_slots=inline_edge_slots,
                context_links=context_links,
            )

        # Pass 3: compile edge classes (`kg_role == "edge"`)
        for cls_name, role in class_roles.items():
            if role != "edge":
                continue
            if allowed_classes is not None and cls_name not in allowed_classes:
                continue
            contract = class_to_contract[cls_name]
            sv = contract.schemaview
            cls_def = sv.get_class(cls_name)
            anns = getattr(cls_def, "annotations", None)
            induced_slots = {s.name: s for s in sv.class_induced_slots(cls_name)}

            from_parent = _is_truthy(get_annotation_value(anns, "kg_from_parent"))
            explicit_from_slot = get_annotation_value(anns, "kg_from_slot")
            explicit_to_slot = get_annotation_value(anns, "kg_to_slot")
            explicit_rel_name = get_annotation_value(anns, "kg_relation")
            rel_from_slot = get_annotation_value(anns, "kg_relation_from_slot")

            explicit_from_targets = [
                class_to_table.get(t, t) for t in _parse_str_list(get_annotation_value(anns, "kg_from_target"))
            ]
            explicit_to_targets = [
                class_to_table.get(t, t)
                for t in _parse_str_list(
                    get_annotation_value(anns, "kg_to_target") or get_annotation_value(anns, "kg_target")
                )
            ]

            (
                from_slot,
                from_targets,
                to_slot,
                to_targets,
                rel_name,
            ) = infer_edge_endpoints(
                cls_name=cls_name,
                induced_slots=induced_slots,
                class_to_table=class_to_table,
                from_parent=from_parent,
                explicit_from_slot=str(explicit_from_slot) if explicit_from_slot else None,
                explicit_from_targets=explicit_from_targets or None,
                explicit_to_slot=str(explicit_to_slot) if explicit_to_slot else None,
                explicit_to_targets=explicit_to_targets or None,
                explicit_relation=str(explicit_rel_name) if explicit_rel_name else None,
                explicit_relation_from_slot=str(rel_from_slot) if rel_from_slot else None,
            )

            raw_dispatch = _parse_annotation_obj(get_annotation_value(anns, "kg_dispatch_targets"))
            dispatch_targets: dict[str, tuple[str, str]] = {}
            if isinstance(raw_dispatch, dict):
                for d_slot, d_val in raw_dispatch.items():
                    if isinstance(d_val, (list, tuple)) and len(d_val) == 2:
                        dispatch_targets[str(d_slot)] = (
                            class_to_table.get(str(d_val[0]), str(d_val[0])),
                            str(d_val[1]),
                        )

            raw_prop_map = _parse_annotation_obj(get_annotation_value(anns, "kg_prop_map"))
            prop_map = {str(k): str(v) for k, v in raw_prop_map.items()} if isinstance(raw_prop_map, dict) else {}

            raw_aux = _parse_annotation_obj(get_annotation_value(anns, "kg_aux_relations"))
            aux_relations: list[AuxEdgeRelationSpec] = []
            aux_slots: set[str] = set()
            if isinstance(raw_aux, list):
                for ax in raw_aux:
                    if isinstance(ax, dict) and ax.get("slot") and ax.get("relation") and ax.get("target"):
                        ax_slot = str(ax["slot"])
                        aux_slots.add(ax_slot)
                        ax_t = ax["target"]
                        ax_targets = (
                            [class_to_table.get(str(x), str(x)) for x in ax_t]
                            if isinstance(ax_t, list)
                            else [class_to_table.get(str(ax_t), str(ax_t))]
                        )
                        aux_relations.append(
                            AuxEdgeRelationSpec(
                                slot_name=ax_slot,
                                relation_name=str(ax["relation"]),
                                from_endpoint="target" if ax.get("from_endpoint") == "target" else "source",
                                target_labels=ax_targets,
                                prop_slots=[str(p) for p in (ax.get("prop_slots") or [])],
                                description=str(ax.get("description") or ""),
                            )
                        )

            ignored_slots: set[str] = {"id"} | aux_slots | set(dispatch_targets.keys())
            if from_slot:
                ignored_slots.add(str(from_slot))
            if to_slot:
                ignored_slots.add(str(to_slot))
            for s_name, s_def in induced_slots.items():
                if _is_truthy(get_annotation_value(getattr(s_def, "annotations", None), "kg_ignore")):
                    ignored_slots.add(s_name)

            # Discriminator for edge ontology meaning
            all_enums = sv.all_enums()
            disc_slot = None
            disc_enum = None
            for cand in ("type", "position", "nature"):
                if cand in induced_slots and str(induced_slots[cand].range) in all_enums:
                    disc_slot = cand
                    disc_enum = str(induced_slots[cand].range)
                    break

            proj_edge_grounding = _is_truthy(get_annotation_value(anns, "kg_project_grounding"))

            property_types: dict[str, Any] = {}
            for s_name, s_def in induced_slots.items():
                if s_name in ignored_slots:
                    continue
                # If prop_map is explicitly given on an inline citation edge, only include mapped or non-ignored props
                if from_parent and prop_map and s_name not in prop_map:
                    continue
                out_prop = prop_map.get(s_name, s_name)
                property_types[out_prop] = self._map_linkml_range_to_py_type(
                    sv, str(s_def.range) if s_def.range else "string", bool(getattr(s_def, "multivalued", False))
                )

            if proj_edge_grounding:
                property_types["railml_meaning"] = str

            edge_specs[cls_name] = EdgeClassSpec(
                class_name=cls_name,
                from_parent=from_parent,
                from_slot=str(from_slot) if from_slot else None,
                from_targets=from_targets,
                to_slot=str(to_slot) if to_slot else None,
                to_targets=to_targets,
                relation_name=str(rel_name) if rel_name else None,
                relation_from_slot=str(rel_from_slot) if rel_from_slot else None,
                dispatch_targets=dispatch_targets,
                prop_map=prop_map,
                property_types=property_types,
                ignored_slots=ignored_slots,
                project_grounding=proj_edge_grounding,
                discriminator_slot=disc_slot,
                discriminator_enum=disc_enum,
                aux_relations=aux_relations,
                description=cls_def.description or "",
            )

        # Pass 4: compile view_root classes
        for cls_name, role in class_roles.items():
            if allowed_classes is not None and cls_name not in allowed_classes:
                continue
            contract = class_to_contract[cls_name]
            sv = contract.schemaview
            cls_def = sv.get_class(cls_name)
            if role != "view_root" and not getattr(cls_def, "tree_root", False):
                continue
            if self.root_classes and cls_name not in self.root_classes:
                continue

            pyd_cls = self._resolve_pydantic_class(contract.schema_path, cls_name)
            anns = getattr(cls_def, "annotations", None)
            anchor_slot_raw = get_annotation_value(anns, "kg_anchor_slot")
            anchor_slot = str(anchor_slot_raw) if anchor_slot_raw else None
            anchor_target_label: str | None = None

            induced_slots = {s.name: s for s in sv.class_induced_slots(cls_name)}
            if anchor_slot and anchor_slot in induced_slots:
                a_range = str(induced_slots[anchor_slot].range)
                anchor_target_label = class_to_table.get(a_range, a_range)

            anchor_relations: dict[str, str] = {}
            node_slots: dict[str, tuple[str, bool]] = {}
            edge_slots: dict[str, tuple[str, bool]] = {}

            for s_name, s_def in induced_slots.items():
                s_range = str(s_def.range) if s_def.range else ""
                is_mv = bool(getattr(s_def, "multivalued", False))
                s_anns = getattr(s_def, "annotations", None)
                if s_range in node_specs:
                    node_slots[s_name] = (s_range, is_mv)
                    if anchor_slot and s_name != anchor_slot:
                        a_rel = get_annotation_value(s_anns, "kg_anchor_relation") or get_annotation_value(
                            s_anns, "kg_relation"
                        )
                        if a_rel:
                            anchor_relations[s_name] = str(a_rel)
                elif s_range in edge_specs:
                    edge_slots[s_name] = (s_range, is_mv)

            disc_path = get_annotation_value(anns, "kg_discriminator_path")
            disc_vals = _parse_str_list(get_annotation_value(anns, "kg_discriminator_values"))

            view_roots[cls_name] = ViewRootSpec(
                class_name=cls_name,
                pydantic_class=pyd_cls,
                is_also_node=cls_name in node_specs,
                anchor_slot=anchor_slot,
                anchor_target_label=anchor_target_label,
                anchor_relations=anchor_relations,
                node_slots=node_slots,
                edge_slots=edge_slots,
                discriminator_path=str(disc_path) if disc_path else None,
                discriminator_values=disc_vals,
            )

        # Pass 5: assemble deduplicated GraphRelation list across all views, nodes, and edge classes
        graph_relations: list[GraphRelation] = []
        rel_index: dict[tuple[str, str, str], GraphRelation] = {}

        def _add_graph_relation(
            from_lbl: str,
            to_lbl: str,
            rel_name: str,
            desc: str = "",
            props: dict[str, Any] | None = None,
        ) -> None:
            fn = nodes_by_label.get(from_lbl)
            tn = nodes_by_label.get(to_lbl)
            if fn is None or tn is None:
                return
            rk = (from_lbl, to_lbl, rel_name)
            existing = rel_index.get(rk)
            if existing is not None:
                if props:
                    merged = dict(existing.properties or {})
                    merged.update(props)
                    existing.properties = merged
                return
            gr = GraphRelation(
                from_node=fn,
                to_node=tn,
                name=rel_name,
                description=desc,
                properties=dict(props) if props else None,
            )
            rel_index[rk] = gr
            graph_relations.append(gr)

        # 5a. Anchor relations from view_roots
        for vr in view_roots.values():
            if vr.anchor_target_label:
                for s_name, rel_name in vr.anchor_relations.items():
                    child_cls_name, _ = vr.node_slots[s_name]
                    child_label = node_specs[child_cls_name].table_name
                    _add_graph_relation(
                        vr.anchor_target_label,
                        child_label,
                        rel_name,
                        desc=f"{vr.anchor_target_label} -> {child_label}",
                    )

        # 5b. Node slot relations, inline edges, and context links
        for nspec in node_specs.values():
            for sr in nspec.slot_relations:
                for tgt_lbl in sr.target_labels:
                    if sr.direction == "out":
                        _add_graph_relation(nspec.table_name, tgt_lbl, sr.relation_name, desc=sr.description)
                    else:
                        _add_graph_relation(tgt_lbl, nspec.table_name, sr.relation_name, desc=sr.description)

            for _s_name, edge_cls_name in nspec.inline_edge_slots.items():
                espec = edge_specs.get(edge_cls_name)
                if espec and espec.from_parent and espec.relation_name:
                    for tgt_lbl in espec.to_targets:
                        _add_graph_relation(
                            nspec.table_name,
                            tgt_lbl,
                            espec.relation_name,
                            desc=espec.description,
                            props=espec.property_types or None,
                        )

            for cl in nspec.context_links:
                if cl.target_label and cl.relation:
                    if cl.direction == "in":
                        _add_graph_relation(cl.target_label, nspec.table_name, cl.relation)
                    else:
                        _add_graph_relation(nspec.table_name, cl.target_label, cl.relation)

        # 5c. Standalone edge classes
        for espec in edge_specs.values():
            if espec.from_parent:
                continue
            if espec.dispatch_targets:
                for _d_slot, (tgt_lbl, r_name) in espec.dispatch_targets.items():
                    for src_lbl in espec.from_targets:
                        _add_graph_relation(
                            src_lbl,
                            tgt_lbl,
                            r_name,
                            desc=espec.description,
                            props=espec.property_types or None,
                        )
            elif espec.relation_name:
                for src_lbl in espec.from_targets:
                    for tgt_lbl in espec.to_targets:
                        _add_graph_relation(
                            src_lbl,
                            tgt_lbl,
                            espec.relation_name,
                            desc=espec.description,
                            props=espec.property_types or None,
                        )

            for ax in espec.aux_relations:
                src_candidates = espec.from_targets if ax.from_endpoint == "source" else espec.to_targets
                ax_props: dict[str, Any] = {}
                for ps in ax.prop_slots:
                    ax_props[ps] = str
                for src_lbl in src_candidates:
                    for tgt_lbl in ax.target_labels:
                        _add_graph_relation(
                            src_lbl,
                            tgt_lbl,
                            ax.relation_name,
                            desc=ax.description,
                            props=ax_props or None,
                        )

        root_pydantic_classes = [vr.pydantic_class for vr in view_roots.values()]
        primary_root = root_pydantic_classes[0] if root_pydantic_classes else None

        schema_obj = GraphSchema(
            root_model_class=primary_root,
            nodes=graph_nodes,
            relations=graph_relations,
            merged_root_classes=root_pydantic_classes[1:] if len(root_pydantic_classes) > 1 else [],
            documentation=documentation,
            ontology_grounding=ontology_grounding,
        )

        return CompiledLinkMLPlan(
            schema_obj=schema_obj,
            contracts=contracts,
            node_specs=node_specs,
            nodes_by_label=nodes_by_label,
            edge_specs=edge_specs,
            view_roots=view_roots,
            closure_hashes=closure_hashes,
        )


# ---------------------------------------------------------------------------
# Multi-View Context-Aware Graph Data Extraction v2
# ---------------------------------------------------------------------------


def _merge_node_properties(
    existing: dict[str, Any],
    incoming: dict[str, Any],
    merge_policy: Literal["default", "prefer_specific_enum"],
) -> dict[str, Any]:
    """Merge two property dicts for the same canonical PK across views or DB rows (order-independent)."""
    merged = dict(existing)

    incoming_is_generic = False
    if merge_policy == "prefer_specific_enum":
        for disc_k in ("type", "nature", "kind"):
            inc_d = incoming.get(disc_k)
            old_d = existing.get(disc_k)
            if (
                isinstance(inc_d, str)
                and isinstance(old_d, str)
                and old_d
                and inc_d.upper() in DEFAULT_GENERIC_ENUM_VALUES
                and old_d.upper() not in DEFAULT_GENERIC_ENUM_VALUES
            ):
                incoming_is_generic = True
                break

    for k, v in incoming.items():
        if k == "_created_at":
            continue
        if v is None or v == "":
            continue
        old_v = merged.get(k)
        if incoming_is_generic and (k.startswith("_ontology_") or k == "name") and old_v:
            continue
        if isinstance(v, list) and isinstance(old_v, list):
            # Union non-empty list items preserving deterministic order
            combined = list(old_v)
            for item in v:
                if item not in combined and item is not None and item != "":
                    combined.append(item)
            merged[k] = combined
        elif isinstance(v, str) and v in ("{}", "[]") and old_v not in (None, "", "{}", "[]"):
            continue
        elif isinstance(v, str) and isinstance(old_v, str) and v.startswith("{") and old_v.startswith("{"):
            try:
                d_old = json.loads(old_v)
                d_new = json.loads(v)
                if isinstance(d_old, dict) and isinstance(d_new, dict):
                    merged[k] = json.dumps({**d_old, **d_new}, ensure_ascii=False, default=str)
                else:
                    merged[k] = v
            except Exception:
                merged[k] = v
        elif merge_policy == "prefer_specific_enum" and isinstance(v, str) and isinstance(old_v, str) and old_v:
            if v.upper() in DEFAULT_GENERIC_ENUM_VALUES and old_v.upper() not in DEFAULT_GENERIC_ENUM_VALUES:
                # Never downgrade a specific enum (e.g. SIGNAL) back to INCONNU / EQUIPEMENT_DE_VOIE!
                continue
            merged[k] = v
        elif merge_policy == "prefer_specific_enum" and k.startswith("_ontology_") and not v and old_v:
            continue
        else:
            merged[k] = v
    return merged


def _query_existing_db_keys(
    backend: KgBackend,
    label: str,
    pk_field: str,
    candidates: set[str],
) -> set[str]:
    """Batch-query existing primary keys for `label` in Ladybug once per target table."""
    if not candidates:
        return set()
    cand_list = sorted(candidates)
    try:
        df = backend.execute_get_as_df(
            f"MATCH (n:{label}) WHERE n.{pk_field} IN $cands RETURN n.{pk_field} AS pk",
            {"cands": cand_list},
            union=False,
        )
        if df is None or df.empty or "pk" not in df.columns:
            return set()
        return {str(v) for v in df["pk"].dropna()}
    except Exception as exc:
        logger.debug(f"DB target lookup skipped for {label}.{pk_field}: {exc}")
        return set()


def _reconcile_prefer_specific_with_db(
    backend: KgBackend,
    label: str,
    pk_field: str,
    records_by_pk: dict[str, dict[str, Any]],
) -> None:
    """Ensure incremental merges into an existing DB also respect `prefer_specific_enum` and list union."""
    if not records_by_pk:
        return
    try:
        df = backend.execute_get_as_df(
            f"MATCH (n:{label}) WHERE n.{pk_field} IN $pks RETURN n",
            {"pks": sorted(records_by_pk.keys())},
            union=False,
        )
        if df is None or df.empty or "n" not in df.columns:
            return
        for _, row in df.iterrows():
            existing_node = row["n"]
            if isinstance(existing_node, dict):
                pk_val = str(existing_node.get(pk_field) or "")
                if pk_val in records_by_pk:
                    records_by_pk[pk_val] = _merge_node_properties(
                        existing_node, records_by_pk[pk_val], "prefer_specific_enum"
                    )
    except Exception as exc:
        logger.debug(f"Incremental prefer_specific_enum DB check skipped for {label}: {exc}")


def extract_graph_data_v2(
    envelopes: list[RecordEnvelope],
    plan: CompiledLinkMLPlan,
    *,
    backend: KgBackend | None = None,
    resolve_existing_db_targets: bool = True,
    dangling_reference_policy: Literal["warn", "error", "create_unresolved", "ignore"] = "warn",
    compute_embeddings: bool = True,
) -> tuple[NodeDataCollection, list[RelationshipRecord], list[str]]:
    """Extract unified nodes and relationships from 1..N `RecordEnvelope`s."""
    nodes_by_pk: dict[str, dict[str, dict[str, Any]]] = {lbl: {} for lbl in plan.nodes_by_label}
    pending_rels: list[tuple[str, str, list[str], str, str, dict[str, Any]]] = []
    """(from_label, from_id, candidate_to_labels, to_id, rel_name, props)"""
    warnings_out: list[str] = []
    embeddings_handlers: dict[str, EmbeddingsHandler] = {}

    class_to_contract: dict[str, LinkMLContract] = {}
    for c in plan.contracts:
        for cn in c.schemaview.all_classes():
            class_to_contract[cn] = c

    def _add_or_merge_node(nspec: NodeCompileSpec, raw_obj: Any, ctx: IngestContext) -> str | None:
        if raw_obj is None:
            return None
        item_data = raw_obj.model_dump() if hasattr(raw_obj, "model_dump") else dict(raw_obj)

        # Normalize Enum values to string values
        for k, v in list(item_data.items()):
            if isinstance(v, Enum):
                item_data[k] = v.value

        # Handle SourceDocument `id_source` -> `id` convention automatically
        if nspec.key_from == "id" and not item_data.get("id") and item_data.get("id_source"):
            item_data["id"] = str(item_data["id_source"])

        # Populate context-bound columns before key/name templates run
        for cl in nspec.context_links:
            c_val = ctx.get_value(cl.context_key)
            if c_val is not None and cl.column and not item_data.get(cl.column):
                item_data[cl.column] = str(c_val)

        # Compute PK (always a str after the None guard below)
        pk_val: str | None
        if nspec.key_template and not item_data.get(nspec.key_from):
            pk_val = render_key_template(nspec.key_template, item_data, ctx)
            item_data[nspec.key_from] = pk_val
        else:
            pk_val = nspec.graph_node.get_key_value(item_data, nspec.table_name)
            if pk_val is None:
                return None
            pk_col = "id" if (nspec.key_from == "AUTO_ID" or callable(nspec.key_from)) else nspec.key_from
            item_data[pk_col] = pk_val

        # Preserve _original_name and compute display name
        if "name" in item_data and item_data["name"] is not None:
            item_data["_original_name"] = str(item_data["name"])
        if nspec.name_template:
            item_data["name"] = _format_name_template(
                nspec.name_template,
                item_data,
                (nspec.name_from, nspec.key_from, "id"),
                f"{nspec.table_name}_unnamed",
                context=ctx,
            )
        else:
            item_data["name"] = nspec.graph_node.get_name_value(item_data, nspec.table_name)

        # Extract inlined child nodes, slot relations, and inline edge classes BEFORE stripping excluded fields
        for sr in nspec.slot_relations:
            slot_val = (
                getattr(raw_obj, sr.slot_name, None) if hasattr(raw_obj, sr.slot_name) else item_data.get(sr.slot_name)
            )
            if slot_val is None or slot_val == "" or slot_val == []:
                continue
            vals = slot_val if isinstance(slot_val, list) else [slot_val]
            for v in vals:
                if v is None or v == "":
                    continue
                if sr.inlined:
                    # Recursively extract child node with parent & slot provenance in IngestContext
                    child_cls_name = type(v).__name__ if hasattr(v, "model_dump") else ""
                    child_spec = plan.node_specs.get(child_cls_name)
                    if child_spec is None and sr.target_labels:
                        child_spec = next(
                            (ns for ns in plan.node_specs.values() if ns.table_name == sr.target_labels[0]),
                            None,
                        )
                    if child_spec is not None:
                        child_ctx = ctx.model_copy(
                            update={
                                "extra": {
                                    **ctx.extra,
                                    "parent_pk": pk_val,
                                    "parent_name": str(
                                        item_data.get(nspec.name_from) or item_data.get("name") or pk_val
                                    ),
                                    "parent_label": nspec.table_name,
                                    "slot_name": sr.slot_name,
                                }
                            }
                        )
                        child_pk = _add_or_merge_node(child_spec, v, child_ctx)
                        if child_pk:
                            # Support legacy p_*_ properties on target child!
                            edge_props: dict[str, Any] = {}
                            v_dict = v.model_dump() if hasattr(v, "model_dump") else (v if isinstance(v, dict) else {})
                            for fn in getattr(child_spec.pydantic_class, "model_fields", {}):
                                if fn.startswith("p_") and fn.endswith("_") and v_dict.get(fn) is not None:
                                    edge_props[fn[2:-1]] = (
                                        _enum_str(v_dict[fn]) if isinstance(v_dict[fn], Enum) else v_dict[fn]
                                    )
                            if sr.direction == "out":
                                pending_rels.append(
                                    (
                                        nspec.table_name,
                                        pk_val,
                                        [child_spec.table_name],
                                        child_pk,
                                        sr.relation_name,
                                        edge_props,
                                    )
                                )
                            else:
                                pending_rels.append(
                                    (
                                        child_spec.table_name,
                                        child_pk,
                                        [nspec.table_name],
                                        pk_val,
                                        sr.relation_name,
                                        edge_props,
                                    )
                                )
                else:
                    target_id = _normalize_key(str(_enum_str(v)))
                    if sr.direction == "out":
                        pending_rels.append(
                            (nspec.table_name, pk_val, sr.target_labels, target_id, sr.relation_name, {})
                        )
                    else:
                        for t_lbl in sr.target_labels:
                            pending_rels.append((t_lbl, target_id, [nspec.table_name], pk_val, sr.relation_name, {}))

        # Inline child edge slots (e.g. RequirementItem.citations -> EVIDENCED_BY)
        for s_name, edge_cls_name in nspec.inline_edge_slots.items():
            espec = plan.edge_specs.get(edge_cls_name)
            raw_edges = getattr(raw_obj, s_name, None) if hasattr(raw_obj, s_name) else item_data.get(s_name)
            if isinstance(raw_edges, str) and raw_edges.strip().startswith("["):
                try:
                    raw_edges = json.loads(raw_edges)
                except Exception:
                    raw_edges = None
            if not espec or not raw_edges:
                continue
            edge_items = raw_edges if isinstance(raw_edges, list) else [raw_edges]
            for e_item in edge_items:
                _process_edge_item(espec, e_item, parent_label=nspec.table_name, parent_pk=pk_val)

        # Context anchor relationships (e.g. Opportunity -[:HAS_REQUIREMENT]-> Requirement)
        for cl in nspec.context_links:
            if cl.target_label and cl.relation:
                c_val = ctx.get_value(cl.context_key) or (item_data.get(cl.column) if cl.column else None)
                if c_val:
                    c_id = _normalize_key(str(c_val))
                    if cl.direction == "in":
                        pending_rels.append((cl.target_label, c_id, [nspec.table_name], pk_val, cl.relation, {}))
                    else:
                        pending_rels.append((nspec.table_name, pk_val, [cl.target_label], c_id, cl.relation, {}))

        # Format `kg_storage: json` fields (including `kv_dict` conversion for `list[DomainFact]`)
        for jf in nspec.graph_node.json_fields:
            raw_jval = item_data.get(jf)
            if raw_jval is None:
                item_data[jf] = "{}" if nspec.json_shapes.get(jf) == "kv_dict" else "[]"
            elif isinstance(raw_jval, str):
                item_data[jf] = raw_jval
            elif nspec.json_shapes.get(jf) == "kv_dict" and isinstance(raw_jval, list):
                kv_out: dict[str, Any] = {}
                for entry in raw_jval:
                    ed = entry.model_dump() if hasattr(entry, "model_dump") else entry
                    if isinstance(ed, dict) and ed.get("name") is not None:
                        kv_out[str(ed["name"])] = ed.get("value", "")
                item_data[jf] = json.dumps(kv_out, ensure_ascii=False, default=str)
            else:
                item_data[jf] = json.dumps(raw_jval, ensure_ascii=False, default=str)

        # Project ontology grounding columns (`_ontology_*`)
        if nspec.project_grounding:
            contract = class_to_contract.get(nspec.class_name)
            if contract is not None:
                cls_g = plan.schema_obj.ontology_grounding.get(nspec.table_name, {})
                g_cols = resolve_linkml_instance_grounding(
                    contract.schemaview,
                    nspec.class_name,
                    item_data,
                    nspec.discriminator_slot,
                    nspec.discriminator_enum,
                    cls_g,
                )
                for gk, gv in g_cols.items():
                    if gv or gk not in item_data:
                        item_data[gk] = gv

        # Default extra columns (e.g. statut_resolution on ElementNonResolu)
        for ec_name in nspec.graph_node.extra_columns:
            if ec_name not in item_data and not ec_name.endswith("_embedding"):
                if ec_name == "statut_resolution":
                    item_data[ec_name] = "NON_RESOLU"
                elif ec_name == "extracted_at":
                    item_data[ec_name] = datetime.now(UTC).isoformat(timespec="seconds")

        # Remove excluded fields
        for excl in nspec.graph_node.excluded_fields:
            item_data.pop(excl, None)

        # Compute embeddings if configured (`index_fields` or `embed_template`)
        if compute_embeddings:
            _populate_node_embeddings(nspec, item_data, embeddings_handlers)

        now = datetime.now(UTC).isoformat()
        item_data.setdefault("_created_at", now)
        item_data["_updated_at"] = now

        bucket = nodes_by_pk.setdefault(nspec.table_name, {})
        if pk_val in bucket:
            bucket[pk_val] = _merge_node_properties(bucket[pk_val], item_data, nspec.merge_policy)
        else:
            bucket[pk_val] = item_data

        return pk_val

    def _process_edge_item(
        espec: EdgeClassSpec,
        e_obj: Any,
        *,
        parent_label: str | None = None,
        parent_pk: str | None = None,
    ) -> None:
        if e_obj is None:
            return
        e_data = e_obj.model_dump() if hasattr(e_obj, "model_dump") else dict(e_obj)

        # Extract edge properties
        props: dict[str, Any] = {}
        for s_name, val in e_data.items():
            if s_name in espec.ignored_slots or val is None or val == "":
                continue
            if espec.from_parent and espec.prop_map and s_name not in espec.prop_map:
                continue
            prop_key = espec.prop_map.get(s_name, s_name)
            props[prop_key] = _enum_str(val) if isinstance(val, Enum) else val

        if espec.project_grounding and espec.discriminator_slot and espec.discriminator_enum:
            contract = class_to_contract.get(espec.class_name)
            disc_val = _enum_str(e_data.get(espec.discriminator_slot))
            if contract is not None and disc_val:
                enum_def = contract.schemaview.get_enum(espec.discriminator_enum)
                if enum_def and enum_def.permissible_values and disc_val in enum_def.permissible_values:
                    pv = enum_def.permissible_values[disc_val]
                    if pv.meaning:
                        props["railml_meaning"] = str(pv.meaning)

        # Flavor 2: Inline parent-scoped edge (e.g. SectionCitation)
        if espec.from_parent:
            if not parent_label or not parent_pk or not espec.to_slot or not espec.relation_name:
                return
            to_id_raw = e_data.get(espec.to_slot)
            if not to_id_raw:
                return
            pending_rels.append(
                (parent_label, parent_pk, espec.to_targets, _normalize_key(str(to_id_raw)), espec.relation_name, props)
            )
            return

        if not espec.from_slot or not espec.from_targets:
            return
        from_id_raw = e_data.get(espec.from_slot)
        if not from_id_raw:
            return
        from_id = _normalize_key(str(from_id_raw))
        from_lbl = espec.from_targets[0]

        # Flavor 3: Conditional / XOR multi-target dispatch (e.g. CondamnationProtection)
        if espec.dispatch_targets:
            for d_slot, (tgt_lbl, r_name) in espec.dispatch_targets.items():
                tgt_val = e_data.get(d_slot)
                if tgt_val:
                    pending_rels.append((from_lbl, from_id, [tgt_lbl], _normalize_key(str(tgt_val)), r_name, props))
            return

        # Flavor 1 & 4: Standard / polymorphic / enum-dispatched binary edge (+ hyper-edge aux relations)
        rel_name = (
            str(_enum_str(e_data.get(espec.relation_from_slot))) if espec.relation_from_slot else espec.relation_name
        )
        to_id_raw = e_data.get(espec.to_slot) if espec.to_slot else None
        if rel_name and to_id_raw and espec.to_targets:
            to_id = _normalize_key(str(to_id_raw))
            pending_rels.append((from_lbl, from_id, espec.to_targets, to_id, rel_name, props))

            # Auxiliary hyper-edge relations (e.g. EnclenchementItineraire.section_ids -> LIBERE_PAR_SECTION)
            for ax in espec.aux_relations:
                ax_vals = e_data.get(ax.slot_name)
                if not ax_vals:
                    continue
                ax_list = ax_vals if isinstance(ax_vals, list) else [ax_vals]
                anchor_id = from_id if ax.from_endpoint == "source" else to_id
                anchor_lbl = from_lbl if ax.from_endpoint == "source" else espec.to_targets[0]
                ax_props: dict[str, Any] = {}
                for ps in ax.prop_slots:
                    pv = e_data.get(ps)
                    if pv is not None:
                        ax_props[ps] = _enum_str(pv) if isinstance(pv, Enum) else pv
                for ax_target_val in ax_list:
                    if ax_target_val:
                        pending_rels.append(
                            (
                                anchor_lbl,
                                anchor_id,
                                ax.target_labels,
                                _normalize_key(str(ax_target_val)),
                                ax.relation_name,
                                ax_props,
                            )
                        )

    # Walk all envelopes
    for env in envelopes:
        inst = env.instance
        ctx = env.context
        cls_name = env.root_class_name or type(inst).__name__

        vr = plan.view_roots.get(cls_name)
        if vr is not None:
            if vr.is_also_node and cls_name in plan.node_specs:
                _add_or_merge_node(plan.node_specs[cls_name], inst, ctx)

            anchor_pk: str | None = None
            if vr.anchor_slot and vr.anchor_slot in vr.node_slots:
                anchor_cls_name, _ = vr.node_slots[vr.anchor_slot]
                anchor_obj = getattr(inst, vr.anchor_slot, None)
                if anchor_obj is not None:
                    anchor_pk = _add_or_merge_node(plan.node_specs[anchor_cls_name], anchor_obj, ctx)

            for s_name, (child_cls_name, is_mv) in vr.node_slots.items():
                if s_name == vr.anchor_slot:
                    continue
                slot_val = getattr(inst, s_name, None)
                if slot_val is None:
                    continue
                items = slot_val if is_mv else [slot_val]
                child_spec = plan.node_specs[child_cls_name]
                a_rel = vr.anchor_relations.get(s_name)
                for item in items:
                    child_pk = _add_or_merge_node(child_spec, item, ctx)
                    if child_pk and anchor_pk and vr.anchor_target_label and a_rel:
                        pending_rels.append(
                            (vr.anchor_target_label, anchor_pk, [child_spec.table_name], child_pk, a_rel, {})
                        )

            for s_name, (edge_cls_name, is_mv) in vr.edge_slots.items():
                slot_val = getattr(inst, s_name, None)
                if slot_val is None:
                    continue
                items = slot_val if is_mv else [slot_val]
                espec = plan.edge_specs[edge_cls_name]
                for item in items:
                    _process_edge_item(espec, item)

        elif cls_name in plan.node_specs:
            _add_or_merge_node(plan.node_specs[cls_name], inst, ctx)
        else:
            # Match by table_name fallback (e.g. canonical Requirement / LineItem / PriceQuote models)
            matched_spec = next((ns for ns in plan.node_specs.values() if ns.table_name == cls_name), None)
            if matched_spec is not None:
                _add_or_merge_node(matched_spec, inst, ctx)
            else:
                warnings_out.append(f"Unrecognized envelope class '{cls_name}' for key '{env.key}'")

    # Reconcile `prefer_specific_enum` nodes against existing DB rows if incremental backend is provided
    if backend is not None and resolve_existing_db_targets:
        for nspec in plan.node_specs.values():
            if nspec.merge_policy == "prefer_specific_enum":
                pk_col = "id" if (nspec.key_from == "AUTO_ID" or callable(nspec.key_from)) else nspec.key_from
                _reconcile_prefer_specific_with_db(
                    backend, nspec.table_name, pk_col, nodes_by_pk.get(nspec.table_name, {})
                )

    # Resolve pending relationships against intra-batch nodes first, then batch DB lookup per target label
    unresolved_by_label: dict[str, set[str]] = {}
    for from_lbl, from_id, cand_to_lbls, to_id, _rel_name, _props in pending_rels:
        if from_id not in nodes_by_pk.get(from_lbl, {}):
            unresolved_by_label.setdefault(from_lbl, set()).add(from_id)
        if not any(to_id in nodes_by_pk.get(tl, {}) for tl in cand_to_lbls):
            for tl in cand_to_lbls:
                unresolved_by_label.setdefault(tl, set()).add(to_id)

    db_existing_by_label: dict[str, set[str]] = {}
    if backend is not None and resolve_existing_db_targets and unresolved_by_label:
        for lbl, cands in unresolved_by_label.items():
            gnode = plan.nodes_by_label.get(lbl)
            if gnode is None:
                continue
            pk_col = "id" if (gnode.key_from == "AUTO_ID" or callable(gnode.key_from)) else str(gnode.key_from)
            db_existing_by_label[lbl] = _query_existing_db_keys(backend, lbl, pk_col, cands)

    def _label_has_pk(lbl: str, pk: str) -> bool:
        return pk in nodes_by_pk.get(lbl, {}) or pk in db_existing_by_label.get(lbl, set())

    relationships: list[RelationshipRecord] = []
    seen_rels: set[tuple[str, str, str, str, str]] = set()

    for from_lbl, from_id, cand_to_lbls, to_id, rel_name, props in pending_rels:
        if not _label_has_pk(from_lbl, from_id):
            msg = f"Dangling source reference: {from_lbl}('{from_id}') for relation {rel_name} -> {to_id}"
            if dangling_reference_policy == "error":
                raise ValueError(msg)
            if dangling_reference_policy == "warn":
                warnings_out.append(msg)
            continue

        resolved_to_lbl = next((tl for tl in cand_to_lbls if _label_has_pk(tl, to_id)), None)
        if resolved_to_lbl is None:
            msg = (
                f"Dangling target reference: {from_lbl}('{from_id}') -[:{rel_name}]-> "
                f"{'|'.join(cand_to_lbls)}('{to_id}')"
            )
            if dangling_reference_policy == "error":
                raise ValueError(msg)
            if dangling_reference_policy == "warn":
                warnings_out.append(msg)
            elif dangling_reference_policy == "create_unresolved" and "ElementNonResolu" in plan.nodes_by_label:
                unres_id = f"NON_RESOLU_DANGLING_{from_id}_{to_id}"
                now = datetime.now(UTC).isoformat()
                nodes_by_pk.setdefault("ElementNonResolu", {}).setdefault(
                    unres_id,
                    {
                        "id": unres_id,
                        "name": unres_id,
                        "type": "RENVOI_NON_RESOLU",
                        "libelles_source": [to_id],
                        "objet_ids": [from_id],
                        "alternatives": cand_to_lbls,
                        "raison": msg,
                        "statut_resolution": "NON_RESOLU",
                        "_created_at": now,
                        "_updated_at": now,
                    },
                )
                warnings_out.append(msg)
            continue

        dedup_sig = (
            from_lbl,
            from_id,
            resolved_to_lbl,
            to_id,
            f"{rel_name}:{json.dumps(props, sort_keys=True, default=str)}",
        )
        if dedup_sig in seen_rels:
            continue
        seen_rels.add(dedup_sig)

        relationships.append(
            RelationshipRecord(
                from_type=from_lbl,
                from_id=from_id,
                to_type=resolved_to_lbl,
                to_id=to_id,
                name=rel_name,
                properties=props,
            )
        )

    nodes_data = NodeDataCollection()
    for lbl, pk_map in nodes_by_pk.items():
        if pk_map:
            nodes_data.ensure_type(lbl)
            for props_dict in pk_map.values():
                nodes_data.add(lbl, props_dict)

    return nodes_data, relationships, warnings_out


def _populate_node_embeddings(
    nspec: NodeCompileSpec,
    item_data: dict[str, Any],
    embeddings_handlers: dict[str, EmbeddingsHandler],
) -> None:
    """Populate embedding vectors for `index_fields` or `kg_embed_template` when configured."""
    if not nspec.graph_node.index_fields and not nspec.embed_template:
        return

    try:
        default_embeddings_id: str | None = global_config().get_str("kg_build.embeddings.default")
    except Exception:
        default_embeddings_id = None

    for field_name, model_override in nspec.graph_node.index_field_specs:
        embeddings_id = model_override or default_embeddings_id
        if not embeddings_id:
            continue
        emb_col = f"{field_name}_embedding"
        if item_data.get(emb_col):
            continue
        val = item_data.get(field_name)
        if not val or not isinstance(val, str):
            continue
        handler = embeddings_handlers.get(embeddings_id)
        if handler is None:
            try:
                handler = EmbeddingsHandler(embeddings_id=embeddings_id)
                embeddings_handlers[embeddings_id] = handler
            except Exception as exc:
                logger.debug(f"EmbeddingsHandler unavailable for {embeddings_id}: {exc}")
                continue
        try:
            item_data[emb_col] = handler.compute_embeddings(val)
        except Exception as exc:
            logger.debug(f"Embedding computation skipped for {nspec.table_name}.{field_name}: {exc}")

    if nspec.embed_template and nspec.embed_column:
        if item_data.get(nspec.embed_column):
            return
        text = _format_name_template(nspec.embed_template, item_data, ("name",), "")
        if not text:
            return
        embeddings_id = default_embeddings_id
        if not embeddings_id:
            return
        handler = embeddings_handlers.get(embeddings_id)
        if handler is None:
            try:
                handler = EmbeddingsHandler(embeddings_id=embeddings_id)
                embeddings_handlers[embeddings_id] = handler
            except Exception:
                return
        try:
            item_data[nspec.embed_column] = handler.compute_embeddings(text)
        except Exception as exc:
            logger.debug(f"Template embedding skipped for {nspec.table_name}: {exc}")


# ---------------------------------------------------------------------------
# Next-Generation LinkMLGraphFactory
# ---------------------------------------------------------------------------


def remap_view_foreign_keys(
    plan: CompiledLinkMLPlan,
    source_dict: dict[str, Any],
    target_dict: dict[str, Any],
    root_class_name: str,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Rewrite intra-view foreign keys in *target_dict* when Stage-2a transformation remints node PKs.

    Compares aligned child node slots of *source_dict* and *target_dict* to derive
    `(table_name, old_pk) -> new_pk`, then updates every non-inlined node relation,
    reified edge endpoint (`kg_from_slot`, `kg_to_slot`, `kg_dispatch_targets`,
    `kg_aux_relations`), and view-level `*_id`/`*_ids` reference using the compiled
    `CompiledLinkMLPlan` metadata.
    """
    vr = plan.view_roots.get(root_class_name)
    if vr is None:
        return {}, {}

    table_maps: dict[str, dict[str, str]] = {}
    global_map: dict[str, str] = {}

    for s_name, (child_cls_name, _is_mv) in vr.node_slots.items():
        nspec = plan.node_specs.get(child_cls_name)
        if nspec is None:
            continue
        pk_col = "id" if (nspec.key_from == "AUTO_ID" or callable(nspec.key_from)) else str(nspec.key_from)
        src_val = source_dict.get(s_name)
        tgt_val = target_dict.get(s_name)
        if isinstance(src_val, list) and isinstance(tgt_val, list):
            pairs = list(zip(src_val, tgt_val, strict=False))
        elif isinstance(src_val, dict) and isinstance(tgt_val, dict):
            pairs = [(src_val, tgt_val)]
        else:
            pairs = []
        for s_item, t_item in pairs:
            if not isinstance(s_item, dict) or not isinstance(t_item, dict):
                continue
            old_pk = s_item.get(pk_col)
            new_pk = t_item.get(pk_col)
            if isinstance(old_pk, str) and old_pk and isinstance(new_pk, str) and new_pk:
                table_maps.setdefault(nspec.table_name, {})[old_pk] = new_pk
                global_map.setdefault(old_pk, new_pk)

    if not any(old != new for old, new in global_map.items()):
        return table_maps, global_map

    def _remap_one(val: Any, target_labels: Sequence[str] = ()) -> Any:
        if not isinstance(val, str) or not val:
            return val
        for lbl in target_labels:
            tmap = table_maps.get(lbl)
            if tmap and val in tmap:
                return tmap[val]
        return global_map.get(val, val)

    def _remap_val(val: Any, target_labels: Sequence[str] = ()) -> Any:
        if isinstance(val, list):
            return [_remap_one(x, target_labels) for x in val]
        return _remap_one(val, target_labels)

    def _remap_edge_item(espec: EdgeClassSpec, e_item: dict[str, Any]) -> None:
        if espec.from_slot and espec.from_slot in e_item:
            e_item[espec.from_slot] = _remap_val(e_item[espec.from_slot], espec.from_targets)
        if espec.to_slot and espec.to_slot in e_item:
            e_item[espec.to_slot] = _remap_val(e_item[espec.to_slot], espec.to_targets)
        for d_slot, (d_target, _rel) in espec.dispatch_targets.items():
            if d_slot in e_item:
                e_item[d_slot] = _remap_val(e_item[d_slot], [d_target])
        for aux in espec.aux_relations:
            if aux.slot_name in e_item:
                e_item[aux.slot_name] = _remap_val(e_item[aux.slot_name], aux.target_labels)

    for s_name, (child_cls_name, _is_mv) in vr.node_slots.items():
        nspec = plan.node_specs.get(child_cls_name)
        if nspec is None:
            continue
        pk_col = "id" if (nspec.key_from == "AUTO_ID" or callable(nspec.key_from)) else str(nspec.key_from)
        tgt_val = target_dict.get(s_name)
        items = tgt_val if isinstance(tgt_val, list) else ([tgt_val] if isinstance(tgt_val, dict) else [])
        handled = {sr.slot_name for sr in nspec.slot_relations}
        for item in items:
            if not isinstance(item, dict):
                continue
            for sr in nspec.slot_relations:
                if not sr.inlined and sr.slot_name in item:
                    item[sr.slot_name] = _remap_val(item[sr.slot_name], sr.target_labels)
            for edge_slot, edge_cls_name in nspec.inline_edge_slots.items():
                espec = plan.edge_specs.get(edge_cls_name)
                raw_edges = item.get(edge_slot)
                if espec and raw_edges:
                    for e_it in raw_edges if isinstance(raw_edges, list) else [raw_edges]:
                        if isinstance(e_it, dict):
                            _remap_edge_item(espec, e_it)
            for k, v in list(item.items()):
                if k not in handled and k != pk_col and k.endswith(("_id", "_ids")):
                    item[k] = _remap_val(v)

    for s_name, (edge_cls_name, _is_mv) in vr.edge_slots.items():
        espec = plan.edge_specs.get(edge_cls_name)
        tgt_val = target_dict.get(s_name)
        if espec is None or tgt_val is None:
            continue
        for e_item in tgt_val if isinstance(tgt_val, list) else [tgt_val]:
            if isinstance(e_item, dict):
                _remap_edge_item(espec, e_item)

    for k, v in list(target_dict.items()):
        if k not in vr.node_slots and k not in vr.edge_slots and k.endswith(("_id", "_ids")):
            target_dict[k] = _remap_val(v)

    return table_maps, global_map


def _compute_file_sha256(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class LinkMLGraphFactory(KgFactory):
    """Next-generation declarative Knowledge Graph factory backed by LinkML contracts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # 1. Schema authority (supports 1 or N LinkML YAML contracts / view roots)
    schema_paths: list[str | Path] = Field(default_factory=list)
    root_classes: list[str] | None = None
    generated_modules: dict[str, Any] | str | Any = ""
    external_nodes: list[GraphNode] = Field(default_factory=list)
    factory_name: str | None = None

    # 2. Optional file / catalog source (replaces JsonFileBackedFactory without directory lock-in)
    data_root: str | None = None
    include: list[str] = Field(default_factory=lambda: ["*.json", "*.yaml", "*.yml"])
    exclude: list[str] = Field(default_factory=lambda: ["manifest.json", "*_manifest.json", "*- Copy.json"])
    recursive: bool = True

    # 3. Pipeline policy flags
    project_ontology_grounding: bool = True
    resolve_existing_db_targets: bool = True
    dangling_reference_policy: Literal["warn", "error", "create_unresolved", "ignore"] = "warn"
    compute_embeddings: bool = True

    # 4. Pluggable Stage-4 reconcilers (declarative configs or ready instances)
    reconcilers: list[ReconcilerConfig | Reconciler] = Field(default_factory=list)

    # 5. Spec-driven Stage-2a transformation of legacy payloads (linkml-map):
    #    source root class name -> transformation spec YAML path
    transform_specs: dict[str, str | Path] = Field(default_factory=dict)

    _compiled_plan: CompiledLinkMLPlan | None = None
    _discovered_files: list[Path] | None = None
    _transformers: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        if self.factory_name:
            return self.factory_name
        if self.TOP_CLASS is not None:
            return self.TOP_CLASS.__name__
        plan = self.get_compiled_plan()
        if plan.schema_obj.root_model_class is not None:
            return plan.schema_obj.root_model_class.__name__
        return self.__class__.__name__

    def get_compiled_plan(self) -> CompiledLinkMLPlan:
        """Compile and cache the `CompiledLinkMLPlan` across all configured LinkML contracts."""
        if self._compiled_plan is None:
            from genai_tk.config_mgmt.file_patterns import resolve_config_path

            resolved_paths = [Path(resolve_config_path(str(p))) for p in self.schema_paths]
            compiler = LinkMLSchemaCompiler(
                schema_paths=resolved_paths,
                generated_modules=self.generated_modules,
                root_classes=self.root_classes,
                external_nodes=self.external_nodes,
                project_ontology_grounding=self.project_ontology_grounding,
            )
            self._compiled_plan = compiler.compile()
        return self._compiled_plan

    def build_schema(self) -> GraphSchema:
        """Return the compiled `GraphSchema` v2 (with `SchemaDocumentation` and ontology grounding)."""
        return self.get_compiled_plan().schema_obj

    # ------------------------------------------------------------------
    # Stage Hooks (Overridable in Domain Subclasses)
    # ------------------------------------------------------------------

    def _get_transformer_for_source(self, source_class_name: str) -> Any | None:
        """Load and cache the `ObjectTransformer` registered for *source_class_name*."""
        spec_ref = self.transform_specs.get(source_class_name)
        if spec_ref is None:
            return None

        from genai_tk.config_mgmt.file_patterns import resolve_config_path
        from genai_tk.extra.structured.linkml_map_adapter import build_object_transformer

        spec_path = Path(resolve_config_path(str(spec_ref)))
        if self._transformers is None:
            self._transformers = {}
        transformer = self._transformers.get(str(spec_path))
        if transformer is None:
            transformer = build_object_transformer(spec_path)
            self._transformers[str(spec_path)] = transformer
        return transformer

    def _match_transform_source_class(self, payload: dict[str, Any]) -> str | None:
        """Match a raw dict payload against configured `transform_specs` source schemas."""
        if not self.transform_specs:
            return None
        explicit = payload.get("_root_class") or payload.get("root_class")
        if explicit and str(explicit) in self.transform_specs:
            return str(explicit)

        payload_keys = {k for k in payload if k not in ("_root_class", "root_class")}
        if not payload_keys:
            return None

        # Never hijack payloads that already match a compiled canonical view root cleanly
        plan = self.get_compiled_plan()
        for vr in plan.view_roots.values():
            vr_fields = set(vr.pydantic_class.model_fields.keys())
            if payload_keys and payload_keys <= vr_fields:
                return None

        candidates: list[tuple[int, int, str]] = []
        for src_cls in self.transform_specs:
            try:
                transformer = self._get_transformer_for_source(src_cls)
            except Exception:
                continue
            sv = getattr(transformer, "source_schemaview", None) if transformer is not None else None
            if sv is None or src_cls not in sv.all_classes():
                continue
            src_slots = {s.name for s in sv.class_induced_slots(src_cls)}
            overlap = len(payload_keys & src_slots)
            unknown = len(payload_keys - src_slots)
            if overlap > 0 and unknown == 0:
                candidates.append((overlap, -len(src_slots), src_cls))

        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][2]

    def get_transform_functions(
        self,
        envelope: RecordEnvelope,
        raw_source: dict[str, Any],
    ) -> dict[str, Callable[..., Any]]:
        """Return safe extension functions bound into `ObjectTransformer` expressions.

        Defaults to ``{"ctx": envelope.context.get_value}``. Domain factories can
        override or extend ``ctx`` to expose scope-aware helper operations while
        preserving static ``cli linkml map-check --strict`` compatibility.
        """
        return {"ctx": envelope.context.get_value}

    def apply_transform_spec(self, envelope: RecordEnvelope, warnings: list[str]) -> RecordEnvelope | None:
        """Stage 2a Hook: transform payloads into canonical view roots via linkml-map.

        Looks up ``transform_specs`` by the envelope's root class name. Accepts both
        pre-instantiated Pydantic ``BaseModel`` instances and raw JSON/YAML ``dict``
        payloads matched against ``transform_specs`` source schemas, and automatically
        rewrites intra-view foreign keys via ``remap_view_foreign_keys`` whenever
        entity primary keys change during transformation.
        """
        if envelope.root_class_name not in self.transform_specs:
            return envelope

        try:
            transformer = self._get_transformer_for_source(envelope.root_class_name)
        except Exception as exc:
            warnings.append(
                f"[transform] {envelope.key}: failed to load spec for '{envelope.root_class_name}' ({exc}); "
                "keeping original envelope"
            )
            return envelope
        if transformer is None:
            return envelope

        raw_source = (
            envelope.instance.model_dump(mode="json")
            if isinstance(envelope.instance, BaseModel)
            else dict(envelope.instance)
        )
        raw_source.pop("_root_class", None)
        transformer.extension_functions = self.get_transform_functions(envelope, raw_source)
        try:
            target_name = self._infer_transform_target(transformer, envelope.root_class_name)
            target_dict = transformer.map_object(
                raw_source,
                source_type=envelope.root_class_name,
                target_type=target_name,
            )
        except Exception as exc:
            warnings.append(
                f"[transform] {envelope.key}: {envelope.root_class_name} transformation failed ({exc}); "
                "keeping original envelope"
            )
            return envelope

        if target_dict is None:
            warnings.append(f"[transform] {envelope.key}: record filtered out by spec filter_rows")
            return None

        plan = self.get_compiled_plan()
        view_root = plan.view_roots.get(target_name)
        if view_root is None:
            warnings.append(
                f"[transform] target '{target_name}' is not a compiled view root; keeping original envelope"
            )
            return envelope

        if isinstance(target_dict, dict):
            remap_view_foreign_keys(plan, raw_source, target_dict, target_name)

        try:
            instance = view_root.pydantic_class.model_validate(target_dict)
        except Exception as exc:
            warnings.append(
                f"[transform] {envelope.key}: '{target_name}' validation failed ({exc}); keeping original envelope"
            )
            return envelope

        return RecordEnvelope(
            key=envelope.key,
            root_class_name=target_name,
            instance=instance,
            context=envelope.context,
            content_hash=envelope.content_hash,
        )

    def _infer_transform_target(self, transformer: Any, source_type: str) -> str:
        """Pick the target class a spec derives from *source_type*."""
        derivations = list(transformer.specification.class_derivations)
        matching = [cd for cd in derivations if str(cd.populated_from or cd.name) == source_type]
        if len(matching) == 1:
            return str(matching[0].name)
        if not matching and len(derivations) == 1:
            return str(derivations[0].name)
        names = [str(cd.name) for cd in derivations]
        raise ValueError(f"cannot infer a single target class for '{source_type}' among derivations {names}")

    def normalize_envelope(self, envelope: RecordEnvelope) -> RecordEnvelope:
        """Stage 2a Hook: deterministic pre-ingest normalization (e.g. canonical identity alignment)."""
        return envelope

    def validate_envelope(self, envelope: RecordEnvelope) -> Any | None:
        """Stage 2b Hook: Tier-2 deterministic intra-view validation before DB write."""
        return None

    def reconcile_graph(self, backend: KgBackend, result: LinkMLIngestResult) -> dict[str, Any]:
        """Stage 4: run configured reconcilers, then the domain `reconcile_graph_extra` hook."""
        metrics = run_reconcilers(self.reconcilers, backend, result)
        extra = self.reconcile_graph_extra(backend, result)
        if extra:
            metrics.update(extra)
        return metrics

    def reconcile_graph_extra(self, backend: KgBackend, result: LinkMLIngestResult) -> dict[str, Any]:
        """Stage 4 Hook: domain-specific reconciliation after configured reconcilers (e.g. Tier-3 checks)."""
        return {}

    # ------------------------------------------------------------------
    # Pluggable File / Manifest / DTO Resolution (Stage 1)
    # ------------------------------------------------------------------

    def get_all_file_paths(self) -> list[Path]:
        """Discover matching JSON/YAML files under `data_root` without `<ModelName>/` lock-in."""
        if self._discovered_files is not None:
            return self._discovered_files
        if not self.data_root:
            self._discovered_files = []
            return []

        from genai_tk.config_mgmt.file_patterns import resolve_config_path, resolve_files

        root_path = Path(resolve_config_path(self.data_root))
        if not root_path.exists():
            self._discovered_files = []
            return []
        if root_path.is_file():
            self._discovered_files = [root_path]
            return self._discovered_files

        pathspecs: list[str] = []
        for pat in self.include:
            pathspecs.append(f"**/{pat}" if self.recursive else pat)
        for excl in self.exclude:
            pathspecs.append(f"!{excl}")
            if self.recursive and not excl.startswith("**/"):
                pathspecs.append(f"!**/{excl}")

        files = resolve_files(str(root_path), pathspecs=pathspecs)
        seen: set[Path] = set()
        deduped: list[Path] = []
        for f in files:
            rp = Path(f).resolve()
            if rp not in seen:
                seen.add(rp)
                deduped.append(Path(f))
        self._discovered_files = deduped
        return deduped

    def get_all_keys(self) -> list[str]:
        return [str(p) for p in self.get_all_file_paths()]

    def _resolve_root_class_for_payload(
        self,
        payload: dict[str, Any],
        file_path: Path | None = None,
    ) -> type[BaseModel]:
        """Deterministically resolve the root Pydantic model for a JSON/YAML payload (zero heuristic guessing)."""
        plan = self.get_compiled_plan()
        view_roots = plan.view_roots

        # 1. Single-root fast path
        if len(view_roots) == 1:
            return next(iter(view_roots.values())).pydantic_class

        # 2. Explicit envelope / manifest metadata
        explicit_cls = payload.get("_root_class") or payload.get("root_class")
        if explicit_cls and str(explicit_cls) in view_roots:
            return view_roots[str(explicit_cls)].pydantic_class

        if file_path is not None:
            manifest_path = file_path.parent / "extraction_manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    for entry in manifest.values():
                        if isinstance(entry, dict) and entry.get("json_file") == file_path.name:
                            rc = entry.get("root_class")
                            if rc and str(rc) in view_roots:
                                return view_roots[str(rc)].pydantic_class
                except Exception:
                    pass

        # 3. Explicit discriminator path (`kg_discriminator_path` + `kg_discriminator_values`, e.g. `source.type_source`)
        matching_by_disc: list[ViewRootSpec] = []
        for vr in view_roots.values():
            if not vr.discriminator_path or not vr.discriminator_values:
                continue
            cur: Any = payload
            for part in vr.discriminator_path.split("."):
                cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is not None and str(cur) in vr.discriminator_values:
                matching_by_disc.append(vr)

        if len(matching_by_disc) == 1:
            return matching_by_disc[0].pydantic_class
        if len(matching_by_disc) > 1:
            # Disambiguate when two views share a discriminator (e.g. CONSTITUTION_PCD in VueW8Pose vs VueDiagrammePCD)
            payload_keys = set(payload.keys())
            best_vr = max(
                matching_by_disc,
                key=lambda vr: (
                    len(payload_keys & set(vr.pydantic_class.model_fields.keys()))
                    - len(set(vr.pydantic_class.model_fields.keys()) - payload_keys)
                ),
            )
            return best_vr.pydantic_class

        # 4. Strict Pydantic validation against declared view roots
        for vr in view_roots.values():
            try:
                vr.pydantic_class.model_validate(payload)
                return vr.pydantic_class
            except Exception:
                continue

        raise ValueError(
            f"Could not match payload keys {sorted(payload.keys())} to any declared LinkML root in {list(view_roots)}"
        )

    def preprocess_raw_payload(self, payload: Any, file_path: Path | None = None) -> Any:
        """Optional hook for cleaning raw dict payloads before Pydantic validation."""
        return payload

    def load_envelope_from_file(self, file_path: Path, context: IngestContext | None = None) -> RecordEnvelope | None:
        """Load a JSON or YAML file into a `RecordEnvelope`."""
        if not file_path.exists():
            return None
        try:
            text = file_path.read_text(encoding="utf-8")
            raw = yaml.safe_load(text) if file_path.suffix.lower() in (".yaml", ".yml") else json.loads(text)
            raw = self.preprocess_raw_payload(raw, file_path=file_path)
            inst: BaseModel | dict[str, Any]
            if isinstance(raw, BaseModel):
                inst = raw
                root_cls_name = type(raw).__name__
            elif isinstance(raw, dict):
                src_cls = self._match_transform_source_class(raw)
                if src_cls is not None:
                    inst = raw
                    root_cls_name = src_cls
                else:
                    cls = self._resolve_root_class_for_payload(raw, file_path=file_path)
                    inst = cls.model_validate(raw)
                    root_cls_name = cls.__name__
            else:
                return None

            eff_ctx = (context or IngestContext()).model_copy(
                update={"source_key": (context.source_key if context and context.source_key else file_path.name)}
            )
            return RecordEnvelope(
                key=str(file_path),
                root_class_name=root_cls_name,
                instance=inst,
                context=eff_ctx,
                content_hash=_compute_file_sha256(file_path),
            )
        except Exception as exc:
            logger.error(f"Failed to load LinkML record from {file_path}: {exc}")
            return None

    def get_struct_data_by_key(self, key: str) -> BaseModel | None:
        env = self.load_envelope_from_file(Path(key))
        if env is None:
            return None
        if isinstance(env.instance, dict):
            transformed = self.apply_transform_spec(env, [])
            if transformed is not None and isinstance(transformed.instance, BaseModel):
                return transformed.instance
            return None
        return env.instance

    def wrap_models(
        self,
        models: BaseModel | dict[str, Any] | list[Any],
        context: IngestContext | None = None,
    ) -> list[RecordEnvelope]:
        """Wrap one or more in-memory Pydantic models (or dicts) into `RecordEnvelope`s."""
        items = models if isinstance(models, list) else [models]
        envelopes: list[RecordEnvelope] = []
        base_ctx = context or IngestContext()

        for idx, item in enumerate(items):
            if item is None:
                continue
            if isinstance(item, RecordEnvelope):
                envelopes.append(item)
                continue
            raw = self.preprocess_raw_payload(item)
            inst: BaseModel | dict[str, Any]
            if isinstance(raw, BaseModel):
                inst = raw
                root_cls_name = type(inst).__name__
            elif isinstance(raw, dict):
                src_cls = self._match_transform_source_class(raw)
                if src_cls is not None:
                    inst = raw
                    root_cls_name = src_cls
                else:
                    cls = self._resolve_root_class_for_payload(raw)
                    inst = cls.model_validate(raw)
                    root_cls_name = cls.__name__
            else:
                raise TypeError(f"Unsupported model item type: {type(item)}")
            envelopes.append(
                RecordEnvelope(
                    key=base_ctx.source_key or f"mem_{root_cls_name}_{idx}",
                    root_class_name=root_cls_name,
                    instance=inst,
                    context=base_ctx,
                )
            )
        return envelopes

    # ------------------------------------------------------------------
    # Full 4-Stage Pipeline Execution
    # ------------------------------------------------------------------

    def extract_envelopes(
        self,
        envelopes: list[RecordEnvelope],
        *,
        backend: KgBackend | None = None,
    ) -> LinkMLIngestResult:
        """Execute Stage 2 (Normalize + Validate) and Stage 3a (Graph + Ontology Projection)."""
        plan = self.get_compiled_plan()
        normalized_envelopes: list[RecordEnvelope] = []
        validation_reports: list[Any] = []
        warnings_out: list[str] = []

        for env in envelopes:
            transformed = self.apply_transform_spec(env, warnings_out)
            if transformed is None:
                continue
            norm_env = self.normalize_envelope(transformed)
            val_report = self.validate_envelope(norm_env)
            if val_report is not None:
                validation_reports.append(val_report)
                if hasattr(val_report, "valide") and not val_report.valide:
                    for prob in getattr(val_report, "problemes", []) or []:
                        warnings_out.append(f"[{getattr(prob, 'code', 'VALIDATION')}] {getattr(prob, 'message', '')}")
            normalized_envelopes.append(norm_env)

        nodes_data, relationships, ext_warnings = extract_graph_data_v2(
            normalized_envelopes,
            plan,
            backend=backend,
            resolve_existing_db_targets=self.resolve_existing_db_targets,
            dangling_reference_policy=self.dangling_reference_policy,
            compute_embeddings=self.compute_embeddings,
        )
        warnings_out.extend(ext_warnings)

        return LinkMLIngestResult(
            nodes_data=nodes_data,
            relationships=relationships,
            records_processed=len(normalized_envelopes),
            total_nodes=nodes_data.total_count(),
            total_relationships=len(relationships),
            node_counts={k: len(v) for k, v in nodes_data.items() if v},
            warnings=warnings_out,
            validation_reports=validation_reports,
        )

    def ingest_envelopes(
        self,
        backend: KgBackend,
        envelopes: list[RecordEnvelope],
        *,
        ensure_schema: bool = True,
        run_reconciliation: bool = True,
        manager: KgManager | None = None,
    ) -> LinkMLIngestResult:
        """Execute the full 4-stage pipeline into a connected `KgBackend`."""
        plan = self.get_compiled_plan()
        if ensure_schema:
            create_schema(backend, plan.schema_obj.nodes, plan.schema_obj.relations, manager)

        res = self.extract_envelopes(envelopes, backend=backend)

        registry = NodeTypeRegistry.from_graph_nodes(plan.schema_obj.nodes)
        merge_res = merge_nodes_batch(backend, res.nodes_data, registry, context=manager)
        created_rels = merge_relationships_batch(backend, res.relationships, registry, merge_res.id_mapping)
        res.new_relationships_created = created_rels

        if run_reconciliation:
            rec_metrics = self.reconcile_graph(backend, res)
            if rec_metrics:
                res.reconciliation_metrics = rec_metrics

        if manager is not None:
            for w in res.warnings:
                manager.add_warning(w)

        return res

    def ingest_models(
        self,
        backend: KgBackend,
        models: BaseModel | dict[str, Any] | list[Any],
        *,
        context: IngestContext | None = None,
        ensure_schema: bool = True,
        run_reconciliation: bool = True,
    ) -> LinkMLIngestResult:
        """Convenience API to ingest in-memory Pydantic model(s) + `IngestContext` directly into Ladybug."""
        envelopes = self.wrap_models(models, context=context)
        return self.ingest_envelopes(
            backend,
            envelopes,
            ensure_schema=ensure_schema,
            run_reconciliation=run_reconciliation,
        )

    def ingest_into_backend(
        self,
        backend: KgBackend,
        *,
        keys: list[str] | None = None,
        context: IngestContext | None = None,
        manager: KgManager | None = None,
    ) -> LinkMLIngestResult:
        """Ingest discovered file keys (used by `ingest_bundle_task` in Prefect flows)."""
        eff_keys = keys if keys is not None else self.get_all_keys()
        envelopes: list[RecordEnvelope] = []
        for k in eff_keys:
            env = self.load_envelope_from_file(Path(k), context=context)
            if env is not None:
                envelopes.append(env)
        if not envelopes:
            return LinkMLIngestResult()
        return self.ingest_envelopes(backend, envelopes, ensure_schema=True, run_reconciliation=True, manager=manager)

    # ------------------------------------------------------------------
    # Content-Addressed Fingerprinting & Parquet Cache
    # ------------------------------------------------------------------

    def _transform_spec_hashes(self) -> list[tuple[str, str]]:
        """Hash transform specs and their referenced source/target schemas for cache invalidation."""
        from genai_tk.config_mgmt.file_patterns import resolve_config_path

        entries: list[tuple[str, str]] = []
        for name, ref in sorted(self.transform_specs.items()):
            spec_path = Path(resolve_config_path(str(ref)))
            if not spec_path.exists():
                continue
            entries.append((f"{name}:spec", _compute_file_sha256(spec_path)))
            try:
                raw = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            for field in ("source_schema", "target_schema"):
                loc = raw.get(field)
                if isinstance(loc, dict):
                    loc = loc.get("source_file") or loc.get("name")
                if isinstance(loc, str) and "://" not in loc:
                    schema_path = spec_path.parent / loc
                    if schema_path.exists():
                        entries.append((f"{name}:{field}", _compute_file_sha256(schema_path)))
        return entries

    def config_fingerprint(self) -> str:
        plan = self.get_compiled_plan()
        file_hashes = sorted((p.name, _compute_file_sha256(p)) for p in self.get_all_file_paths())
        payload = {
            "factory_class": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
            "closure_hashes": plan.closure_hashes,
            "root_classes": self.root_classes,
            "project_ontology_grounding": self.project_ontology_grounding,
            "file_hashes": file_hashes,
            "transform_specs": self._transform_spec_hashes(),
        }
        return buffer_digest(json.dumps(payload, sort_keys=True).encode("utf-8"))

    def is_parquet_cache_valid(
        self,
        cache_dir: Path,
        source_path: Path | None = None,
        json_path: Path | None = None,
        source_paths: list[Path] | None = None,
        json_paths: list[Path] | None = None,
    ) -> bool:
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.exists():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False

        plan = self.get_compiled_plan()
        if manifest.get("closure_hashes") != plan.closure_hashes:
            return False
        if manifest.get("transform_specs", []) != [list(x) for x in self._transform_spec_hashes()]:
            return False

        all_sources = [p for p in (source_paths or ([source_path] if source_path else [])) if p and p.exists()]
        all_jsons = [p for p in (json_paths or ([json_path] if json_path else [])) if p and p.exists()]

        cached_src = manifest.get("source_hashes", {})
        for sp in all_sources:
            if cached_src.get(sp.name) != _compute_file_sha256(sp):
                return False

        cached_json = manifest.get("json_hashes", {})
        for jp in all_jsons:
            if cached_json.get(jp.name) != _compute_file_sha256(jp):
                return False

        nodes_dir = cache_dir / "nodes"
        rels_dir = cache_dir / "rels"
        if not nodes_dir.exists() or not rels_dir.exists():
            return False
        if not all((nodes_dir / f"{nt}.parquet").exists() for nt in manifest.get("node_tables", [])):
            return False
        return all((rels_dir / f"{rt}.parquet").exists() for rt in manifest.get("rel_tables", []))

    def save_parquet_cache(
        self,
        cache_dir: Path,
        nodes_data: NodeDataCollection,
        relationships: list[RelationshipRecord],
        source_path: Path | None = None,
        json_path: Path | None = None,
        source_paths: list[Path] | None = None,
        json_paths: list[Path] | None = None,
    ) -> Path:
        nodes_dir = cache_dir / "nodes"
        rels_dir = cache_dir / "rels"
        nodes_dir.mkdir(parents=True, exist_ok=True)
        rels_dir.mkdir(parents=True, exist_ok=True)

        node_tables: list[str] = []
        node_counts: dict[str, int] = {}
        total_nodes = 0

        for node_type, records in nodes_data.items():
            if not records:
                continue
            table = pa.Table.from_pylist(records)
            pq.write_table(table, nodes_dir / f"{node_type}.parquet")
            node_tables.append(node_type)
            node_counts[node_type] = len(records)
            total_nodes += len(records)

        rel_tables: list[str] = []
        rel_counts: dict[str, int] = {}
        rel_groups: dict[str, list[dict[str, Any]]] = {}
        for r in relationships:
            rel_groups.setdefault(r.name, []).append(
                {
                    "from_type": r.from_type,
                    "from_id": r.from_id,
                    "to_type": r.to_type,
                    "to_id": r.to_id,
                    **(r.properties or {}),
                }
            )
        for rel_name, rel_records in rel_groups.items():
            table = pa.Table.from_pylist(rel_records)
            pq.write_table(table, rels_dir / f"{rel_name}.parquet")
            rel_tables.append(rel_name)
            rel_counts[rel_name] = len(rel_records)

        all_sources = [p for p in (source_paths or ([source_path] if source_path else [])) if p and p.exists()]
        all_jsons = [p for p in (json_paths or ([json_path] if json_path else [])) if p and p.exists()]

        plan = self.get_compiled_plan()
        manifest = {
            "closure_hashes": plan.closure_hashes,
            "transform_specs": [list(x) for x in self._transform_spec_hashes()],
            "source_files": [p.name for p in all_sources],
            "source_hashes": {p.name: _compute_file_sha256(p) for p in all_sources},
            "json_files": [p.name for p in all_jsons],
            "json_hashes": {p.name: _compute_file_sha256(p) for p in all_jsons},
            "exported_at": datetime.now(UTC).isoformat(),
            "node_tables": node_tables,
            "rel_tables": rel_tables,
            "node_counts": node_counts,
            "rel_counts": rel_counts,
            "total_nodes": total_nodes,
            "total_relationships": len(relationships),
        }
        manifest_file = cache_dir / "manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest_file

    def load_parquet_cache(
        self, cache_dir: Path
    ) -> tuple[NodeDataCollection, list[RelationshipRecord], dict[str, Any]] | None:
        manifest_file = cache_dir / "manifest.json"
        if not manifest_file.exists():
            return None
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        nodes_dir = cache_dir / "nodes"
        rels_dir = cache_dir / "rels"

        nodes_data = NodeDataCollection()
        for nt in manifest.get("node_tables", []):
            pf = nodes_dir / f"{nt}.parquet"
            if pf.exists():
                for rec in pq.read_table(pf).to_pylist():
                    nodes_data.add(nt, rec)

        relationships: list[RelationshipRecord] = []
        for rt in manifest.get("rel_tables", []):
            pf = rels_dir / f"{rt}.parquet"
            if pf.exists():
                for rec in pq.read_table(pf).to_pylist():
                    from_type = rec.pop("from_type", "")
                    from_id = rec.pop("from_id", "")
                    to_type = rec.pop("to_type", "")
                    to_id = rec.pop("to_id", "")
                    clean_props = {k: v for k, v in rec.items() if v is not None}
                    relationships.append(
                        RelationshipRecord(
                            from_type=from_type,
                            from_id=from_id,
                            to_type=to_type,
                            to_id=to_id,
                            name=rt,
                            properties=clean_props,
                        )
                    )
        return nodes_data, relationships, manifest

    def build_ladybug_graph(
        self,
        db_path: Path,
        models: Any = None,
        *,
        context: IngestContext | None = None,
        parquet_cache_dir: Path | None = None,
        force: bool = False,
        source_path: Path | None = None,
        json_path: Path | None = None,
        source_paths: list[Path] | None = None,
        json_paths: list[Path] | None = None,
    ) -> tuple[LadybugBackend, dict[str, Any]]:
        """Create or update a file-backed Ladybug graph database with content-addressed Parquet caching."""
        cache_hit = False
        nodes_data: NodeDataCollection | None = None
        relationships: list[RelationshipRecord] | None = None
        ingest_res: LinkMLIngestResult | None = None

        if (
            parquet_cache_dir
            and not force
            and self.is_parquet_cache_valid(
                parquet_cache_dir,
                source_path=source_path,
                json_path=json_path,
                source_paths=source_paths,
                json_paths=json_paths,
            )
        ):
            cached = self.load_parquet_cache(parquet_cache_dir)
            if cached is not None:
                nodes_data, relationships, _ = cached
                cache_hit = True

        db_path.parent.mkdir(parents=True, exist_ok=True)
        if force and db_path.exists():
            if db_path.is_file():
                db_path.unlink()
            elif db_path.is_dir():
                import shutil

                shutil.rmtree(db_path)

        backend = LadybugBackend()
        backend.connect(str(db_path))
        plan = self.get_compiled_plan()
        create_schema(backend, plan.schema_obj.nodes, plan.schema_obj.relations)

        if nodes_data is not None and relationships is not None:
            registry = NodeTypeRegistry.from_graph_nodes(plan.schema_obj.nodes)
            merge_res = merge_nodes_batch(backend, nodes_data, registry)
            created_rels = merge_relationships_batch(backend, relationships, registry, merge_res.id_mapping)
            ingest_res = LinkMLIngestResult(
                nodes_data=nodes_data,
                relationships=relationships,
                total_nodes=nodes_data.total_count(),
                total_relationships=len(relationships),
                new_relationships_created=created_rels,
                node_counts={k: len(v) for k, v in nodes_data.items() if v},
                cache_hit=True,
            )
            rec_metrics = self.reconcile_graph(backend, ingest_res)
            if rec_metrics:
                ingest_res.reconciliation_metrics = rec_metrics
        else:
            if models is not None:
                envelopes = self.wrap_models(models, context=context)
            else:
                envelopes = [
                    env
                    for fp in self.get_all_file_paths()
                    if (env := self.load_envelope_from_file(fp, context=context)) is not None
                ]
            ingest_res = self.ingest_envelopes(
                backend,
                envelopes,
                ensure_schema=False,
                run_reconciliation=True,
            )
            if parquet_cache_dir:
                self.save_parquet_cache(
                    parquet_cache_dir,
                    ingest_res.nodes_data,
                    ingest_res.relationships,
                    source_path=source_path,
                    json_path=json_path,
                    source_paths=source_paths,
                    json_paths=json_paths,
                )

        stats: dict[str, Any] = {
            "cache_hit": cache_hit,
            "db_path": str(db_path),
            "total_nodes": ingest_res.total_nodes,
            "total_relationships": ingest_res.total_relationships,
            "new_relationships_created": ingest_res.new_relationships_created,
            "node_counts": ingest_res.node_counts,
            "warnings": ingest_res.warnings,
            "validation_reports": ingest_res.validation_reports,
            "reconciliation_metrics": ingest_res.reconciliation_metrics,
        }
        return backend, stats
