"""Static linter and validator for LinkML `kg_*` Knowledge Graph annotations.

Validates `kg_*` tags against `kg_annotations.yaml` and `LinkMLSchemaCompiler` semantics:
1. Pre-checks raw YAML `annotations:` blocks for nested mappings/lists that LinkML's
   `yaml_loader` rejects (`TypeError: Annotation.__init__()`), pinpointing the exact
   class or slot and suggesting `|` YAML block-scalar or flow-string syntax.
2. Detects unknown/misspelled `kg_*` annotation keys on classes and slots.
3. Validates `kg_role`, `kg_merge_policy`, `kg_storage`, `kg_json_shape`,
   `kg_relation_direction`, `kg_extra_columns`, `kg_context_links`,
   `kg_dispatch_targets`, `kg_prop_map`, and `kg_aux_relations` syntax.
4. Verifies slot cross-references (`kg_key_from`, `kg_from_slot`, `kg_to_slot`,
   `kg_anchor_slot`, `kg_dispatch_targets` keys, `kg_prop_map` keys, and templates).
5. Verifies all `kg_target`, `kg_from_target`, `kg_to_target`, `kg_dispatch_targets`,
   `kg_aux_relations`, and `kg_context_links` targets exist in `SchemaView`
   (classes or `kg_table` aliases) or `external_nodes`.
"""

from __future__ import annotations

import difflib
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from genai_graph.kg.schema.core import GraphNode

KG_ANNOTATIONS_SCHEMA_PATH = Path(__file__).parent / "kg_annotations.yaml"

VALID_CLASS_KG_ANNOTATIONS: frozenset[str] = frozenset(
    {
        "kg_role",
        "kg_node",
        "kg_edge",
        "kg_embedded",
        "kg_external",
        "kg_ignore",
        "kg_table",
        "kg_key_from",
        "kg_key_template",
        "kg_name_from",
        "kg_name_template",
        "kg_merge_policy",
        "kg_project_grounding",
        "kg_extra_columns",
        "kg_context_links",
        "kg_index_fields",
        "kg_embed_template",
        "kg_embed_column",
        "kg_from_parent",
        "kg_from_slot",
        "kg_from_target",
        "kg_to_slot",
        "kg_to_target",
        "kg_target",
        "kg_relation",
        "kg_relation_from_slot",
        "kg_dispatch_targets",
        "kg_prop_map",
        "kg_aux_relations",
        "kg_anchor_slot",
        "kg_discriminator_path",
        "kg_discriminator_values",
    }
)

VALID_SLOT_KG_ANNOTATIONS: frozenset[str] = frozenset(
    {
        "kg_ignore",
        "kg_storage",
        "kg_json_shape",
        "kg_relation",
        "kg_relation_inverse",
        "kg_relation_direction",
        "kg_target",
        "kg_from_target",
        "kg_to_target",
        "kg_endpoint",
        "kg_from",
        "kg_to",
        "kg_context_from",
        "kg_anchor_relation",
    }
)

VALID_KG_ROLES: frozenset[str] = frozenset({"node", "edge", "view_root", "embedded", "json", "external", "ignore"})
VALID_MERGE_POLICIES: frozenset[str] = frozenset({"default", "prefer_specific_enum"})
VALID_STORAGE_MODES: frozenset[str] = frozenset({"json", "struct", "exclude"})
VALID_JSON_SHAPES: frozenset[str] = frozenset({"list", "kv_dict"})
VALID_DIRECTIONS: frozenset[str] = frozenset({"in", "out"})
VALID_ENDPOINTS: frozenset[str] = frozenset({"from", "to"})
VALID_CONTEXT_LINK_KEYS: frozenset[str] = frozenset(
    {"context_key", "column", "target", "from_external_node", "relation", "direction"}
)
VALID_AUX_REL_KEYS: frozenset[str] = frozenset(
    {"slot", "relation", "target", "from_endpoint", "prop_slots", "description"}
)

_SCALAR_LADYBUG_TYPES: frozenset[str] = frozenset(
    {
        "STRING",
        "INT64",
        "INT32",
        "INT16",
        "DOUBLE",
        "FLOAT",
        "BOOL",
        "STRING[]",
        "FLOAT[]",
        "INT64[]",
        "DOUBLE[]",
    }
)


class KgLintSeverity(StrEnum):
    """Severity level of a `kg_*` static lint finding."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class KgAnnotationIssue(BaseModel):
    """Single static validation issue on a LinkML `kg_*` annotation."""

    code: str
    severity: KgLintSeverity
    schema_path: str
    element: str
    message: str
    suggestion: str | None = None


class KgAnnotationsLintReport(BaseModel):
    """Aggregated result of validating `kg_*` annotations across 1..N LinkML schemas."""

    schema_paths: list[str] = Field(default_factory=list)
    checked_classes: int = 0
    checked_kg_annotations: int = 0
    known_targets: list[str] = Field(default_factory=list)
    issues: list[KgAnnotationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[KgAnnotationIssue]:
        return [i for i in self.issues if i.severity == KgLintSeverity.ERROR]

    @property
    def warnings(self) -> list[KgAnnotationIssue]:
        return [i for i in self.issues if i.severity == KgLintSeverity.WARNING]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    @property
    def is_strict_valid(self) -> bool:
        return len(self.errors) == 0 and len(self.warnings) == 0

    def format_text(self) -> str:
        paths_label = ", ".join(Path(p).name for p in self.schema_paths)
        lines = [
            f"KG Annotations Lint: {paths_label}",
            f"Checked {self.checked_classes} class(es), {self.checked_kg_annotations} kg_* tag(s) — "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)",
        ]
        for issue in self.issues:
            tag = issue.severity.value.upper()
            lines.append(f"  [{tag}] {issue.code} ({issue.element}): {issue.message}")
            if issue.suggestion:
                lines.append(f"    -> Suggestion: {issue.suggestion}")
        return "\n".join(lines)


def _is_valid_ladybug_ddl_type(raw_type: str) -> bool:
    t = raw_type.strip().upper()
    if t in _SCALAR_LADYBUG_TYPES:
        return True
    if re.match(r"^FLOAT\[\d+\]$", t):
        return True
    return bool(t.startswith(("STRUCT(", "MAP(")) and t.endswith(")"))


def _parse_structured_yaml(raw: Any) -> tuple[Any, str | None]:
    """Parse a structured YAML/JSON string annotation, returning (parsed, error_msg)."""
    if raw is None:
        return None, None
    if hasattr(raw, "_as_dict"):
        raw = raw._as_dict
    if isinstance(raw, (dict, list)):
        return raw, None
    if not isinstance(raw, str):
        return raw, None
    stripped = raw.strip()
    if not stripped:
        return None, "Annotation value is empty."
    try:
        parsed = yaml.safe_load(stripped)
        return parsed, None
    except Exception as exc:
        return None, f"Invalid YAML/JSON syntax inside annotation string: {exc}"


def _parse_target_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    parsed, err = _parse_structured_yaml(raw)
    if err is None and isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    s = str(raw).strip()
    if not s:
        return []
    if "," in s:
        return [p.strip() for p in s.split(",") if p.strip()]
    if "|" in s:
        return [p.strip() for p in s.split("|") if p.strip()]
    return [s]


def _get_ann_val(anns: Any, key: str) -> Any:
    """Extract a scalar annotation value without requiring `linkml` at module import time."""
    if not anns:
        return None
    item = None
    if hasattr(anns, "get"):
        item = anns.get(key)
    elif hasattr(anns, "_as_dict"):
        item = anns._as_dict.get(key)
    if item is None:
        return None
    if hasattr(item, "value"):
        return item.value
    if isinstance(item, dict) and "value" in item:
        return item["value"]
    if hasattr(item, "_as_dict") and "value" in item._as_dict:
        return item._as_dict["value"]
    return item


def _extract_annotation_keys(anns: Any) -> dict[str, Any]:
    """Extract `{tag: scalar_value}` from a LinkML `annotations` container."""
    out: dict[str, Any] = {}
    if not anns:
        return out
    keys = (
        list(anns.keys())
        if hasattr(anns, "keys")
        else (list(anns._as_dict.keys()) if hasattr(anns, "_as_dict") else [])
    )
    for k in keys:
        tag = str(k)
        out[tag] = _get_ann_val(anns, tag)
    return out


def _suggest_tag(bad_tag: str, allowed: frozenset[str]) -> str | None:
    matches = difflib.get_close_matches(bad_tag, sorted(allowed), n=1, cutoff=0.6)
    if matches:
        return f"Did you mean '{matches[0]}'?"
    return f"Allowed kg_* tags here: {', '.join(sorted(allowed))}"


def _suggest_target(bad_target: str, known_targets: set[str]) -> str:
    matches = difflib.get_close_matches(bad_target, sorted(known_targets), n=2, cutoff=0.55)
    hint = f" Did you mean {', '.join(repr(m) for m in matches)}?" if matches else ""
    return (
        f"Define class/kg_table '{bad_target}' in the LinkML schema or pass it via external_nodes / "
        f"--external-node.{hint}"
    )


def _camel_to_upper_snake(name: str) -> str:
    """Convert CamelCase string to UPPER_SNAKE_CASE."""
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.upper()


def infer_edge_endpoints(
    cls_name: str,
    induced_slots: dict[str, Any],
    class_to_table: dict[str, str],
    *,
    known_targets: set[str] | None = None,
    from_parent: bool = False,
    explicit_from_slot: str | None = None,
    explicit_from_targets: list[str] | None = None,
    explicit_to_slot: str | None = None,
    explicit_to_targets: list[str] | None = None,
    explicit_relation: str | None = None,
    explicit_relation_from_slot: str | None = None,
) -> tuple[str | None, list[str], str | None, list[str], str | None]:
    """Infer missing endpoints and relationship name for an edge class using conventions.

    Convention-over-configuration rules:
    1. Relation name: defaults to UPPER_SNAKE_CASE of class name (stripping Edge/Relation/Rel/Requirement suffix).
    2. Endpoints on inline edge (from_parent=True): from endpoint is parent; to endpoint inferred from
       conventions (target_id, to_id, etc.) or slot matching the target label.
    3. Endpoints on standalone edge:
       - Slots annotated with kg_endpoint ('from'/'to') or kg_from/kg_to booleans.
       - Conventional slot names: source_id, from_id, src_id / target_id, to_id, dst_id.
       - Slot name stem matching target class or table: e.g. 'itineraire_id' -> 'Itineraire'.
       - Slot LinkML range pointing to a known node class/table.

    Returns:
        tuple: (from_slot, from_targets, to_slot, to_targets, relation_name)
    """
    all_targets = set(class_to_table.values()) | set(class_to_table.keys())
    if known_targets:
        all_targets.update(known_targets)

    # 1. Infer relation_name
    rel_name = explicit_relation
    if not rel_name and not explicit_relation_from_slot:
        base = cls_name
        for suffix in ("Edge", "Relation", "Rel", "Requirement"):
            if base.endswith(suffix) and len(base) > len(suffix):
                base = base[: -len(suffix)]
                break
        rel_name = _camel_to_upper_snake(base)

    # Helper: resolve target label from slot range or annotation or slot name
    def _resolve_slot_target(slot_name: str, slot_def: Any) -> str | None:
        s_anns = getattr(slot_def, "annotations", None)
        ann_tgt = (
            _get_ann_val(s_anns, "kg_target")
            or _get_ann_val(s_anns, "kg_to_target")
            or _get_ann_val(s_anns, "kg_from_target")
        )
        if ann_tgt:
            t_str = str(ann_tgt).strip()
            return class_to_table.get(t_str, t_str)
        s_range = str(slot_def.range) if getattr(slot_def, "range", None) else ""
        if s_range in class_to_table:
            return class_to_table[s_range]
        if s_range in all_targets:
            return s_range
        stem = slot_name.removesuffix("_id").removesuffix("_ids").lower()
        for c_name, t_name in class_to_table.items():
            if c_name.lower() == stem or t_name.lower() == stem:
                return t_name
        if known_targets:
            for kt in known_targets:
                if kt.lower() == stem:
                    return kt
        if len(stem) >= 4:
            for c_name, t_name in class_to_table.items():
                if c_name.lower().startswith(stem) or stem.startswith(c_name.lower()):
                    return t_name
                if t_name.lower().startswith(stem) or stem.startswith(t_name.lower()):
                    return t_name
            if known_targets:
                for kt in known_targets:
                    if kt.lower().startswith(stem) or stem.startswith(kt.lower()):
                        return kt
        return None

    # Helper: check whether slot matches target label
    def _slot_matches_target(s_name: str, s_def: Any, target_label: str) -> bool:
        resolved = _resolve_slot_target(s_name, s_def)
        if resolved and (resolved == target_label or resolved.lower() == target_label.lower()):
            return True
        stem = s_name.removesuffix("_id").removesuffix("_ids").lower()
        t_low = target_label.lower()
        if stem == t_low or (len(stem) >= 4 and (t_low.startswith(stem) or stem.startswith(t_low))):
            return True
        s_range = str(s_def.range).lower() if getattr(s_def, "range", None) else ""
        return s_range == t_low

    from_slot = explicit_from_slot
    from_targets = list(explicit_from_targets or [])
    to_slot = explicit_to_slot
    to_targets = list(explicit_to_targets or [])

    # If from_parent is True (Flavor 2: parent-scoped inline edge)
    if from_parent:
        from_slot = None
        from_targets = []
        if not to_slot:
            for cand in ("target_id", "to_id", "target", "dst_id", "dst", "dest_id", "section_id"):
                if cand in induced_slots:
                    to_slot = cand
                    break
            if not to_slot and to_targets:
                for s_name, s_def in induced_slots.items():
                    if s_name != "id" and _slot_matches_target(s_name, s_def, to_targets[0]):
                        to_slot = s_name
                        break
            if not to_slot:
                for s_name, s_def in induced_slots.items():
                    if s_name != "id" and _resolve_slot_target(s_name, s_def):
                        to_slot = s_name
                        break
        if to_slot and not to_targets and to_slot in induced_slots:
            tgt = _resolve_slot_target(to_slot, induced_slots[to_slot])
            if tgt:
                to_targets = [tgt]
        return from_slot, from_targets, to_slot, to_targets, rel_name

    # Standalone edge (Flavor 1 / 4)
    # Step A: infer from_slot if missing
    if not from_slot:
        for s_name, s_def in induced_slots.items():
            if s_name == "id":
                continue
            s_anns = getattr(s_def, "annotations", None)
            if (
                _get_ann_val(s_anns, "kg_from") in (True, "true", "True", 1)
                or _get_ann_val(s_anns, "kg_endpoint") == "from"
            ):
                from_slot = s_name
                break
        if not from_slot:
            for cand in ("source_id", "from_id", "source", "src_id", "src"):
                if cand in induced_slots:
                    from_slot = cand
                    break
        if not from_slot and from_targets:
            for s_name, s_def in induced_slots.items():
                if s_name in ("id", to_slot):
                    continue
                if _slot_matches_target(s_name, s_def, from_targets[0]):
                    from_slot = s_name
                    break

    # Step B: infer from_targets if missing
    if from_slot and not from_targets and from_slot in induced_slots:
        tgt = _resolve_slot_target(from_slot, induced_slots[from_slot])
        if tgt:
            from_targets = [tgt]

    # Step C: infer to_slot if missing
    if not to_slot:
        for s_name, s_def in induced_slots.items():
            if s_name in ("id", from_slot):
                continue
            s_anns = getattr(s_def, "annotations", None)
            if (
                _get_ann_val(s_anns, "kg_to") in (True, "true", "True", 1)
                or _get_ann_val(s_anns, "kg_endpoint") == "to"
            ):
                to_slot = s_name
                break
        if not to_slot:
            for cand in ("target_id", "to_id", "target", "dst_id", "dst", "dest_id"):
                if cand in induced_slots and cand != from_slot:
                    to_slot = cand
                    break
        if not to_slot and to_targets:
            for s_name, s_def in induced_slots.items():
                if s_name in ("id", from_slot):
                    continue
                if _slot_matches_target(s_name, s_def, to_targets[0]):
                    to_slot = s_name
                    break

    # Step D: infer to_targets if missing
    if to_slot and not to_targets and to_slot in induced_slots:
        tgt = _resolve_slot_target(to_slot, induced_slots[to_slot])
        if tgt:
            to_targets = [tgt]

    # Step E: If endpoints not yet resolved, search for candidate foreign keys
    if not from_slot or not to_slot:
        fk_candidates: list[tuple[str, str | None]] = []
        for s_name, s_def in induced_slots.items():
            if s_name in ("id", from_slot, to_slot):
                continue
            tgt = _resolve_slot_target(s_name, s_def)
            if tgt or s_name.endswith(("_id", "_ids")):
                fk_candidates.append((s_name, tgt))
        if not from_slot and fk_candidates:
            cand_name, cand_tgt = fk_candidates.pop(0)
            from_slot = cand_name
            if not from_targets and cand_tgt:
                from_targets = [cand_tgt]
        if not to_slot and fk_candidates:
            cand_name, cand_tgt = fk_candidates.pop(0)
            to_slot = cand_name
            if not to_targets and cand_tgt:
                to_targets = [cand_tgt]

    return from_slot, from_targets, to_slot, to_targets, rel_name


def _check_raw_yaml_annotations_block(
    anns_obj: Any,
    element: str,
    schema_str: str,
    issues: list[KgAnnotationIssue],
) -> int:
    """Inspect raw YAML `annotations:` mapping before SchemaView loads it."""
    if not isinstance(anns_obj, dict):
        return 0
    kg_count = 0
    for k, v in anns_obj.items():
        tag = str(k)
        if tag.startswith("kg_"):
            kg_count += 1
        # LinkML allows `{tag: ..., value: scalar}` expanded form OR direct scalar value;
        # a direct nested dict (without 'value' scalar) or list crashes LinkML's Annotation.__init__!
        if isinstance(v, list):
            issues.append(
                KgAnnotationIssue(
                    code="KG_NON_SCALAR_ANNOTATION",
                    severity=KgLintSeverity.ERROR,
                    schema_path=schema_str,
                    element=f"{element}.{tag}",
                    message=(
                        f"Annotation '{tag}' is a raw YAML list; LinkML's yaml_loader rejects non-scalar "
                        "annotations with TypeError: Annotation.__init__()."
                    ),
                    suggestion=(
                        f"Format '{tag}' as a YAML `|` block scalar or quoted flow string (e.g. `{tag}: |\\n  - ...`)."
                    ),
                )
            )
        elif isinstance(v, dict):
            if set(v.keys()) <= {"tag", "value"} and not isinstance(v.get("value"), (dict, list)):
                continue
            issues.append(
                KgAnnotationIssue(
                    code="KG_NON_SCALAR_ANNOTATION",
                    severity=KgLintSeverity.ERROR,
                    schema_path=schema_str,
                    element=f"{element}.{tag}",
                    message=(
                        f"Annotation '{tag}' is a nested YAML mapping; LinkML's yaml_loader rejects non-scalar "
                        "annotations with TypeError: Annotation.__init__()."
                    ),
                    suggestion=(
                        f"Format '{tag}' as a quoted flow mapping string or `|` YAML block scalar "
                        f'(e.g. `{tag}: "{{key: val}}"`).'
                    ),
                )
            )
    return kg_count


def schema_has_kg_annotations(schema_path: str | Path) -> bool:
    """Return True if raw YAML schema contains any `kg_*` annotation key."""
    path = Path(schema_path)
    if not path.exists():
        return False
    try:
        text = path.read_text(encoding="utf-8")
        return bool(re.search(r"\bkg_[a-zA-Z0-9_]+\s*:", text))
    except Exception:
        return False


def validate_kg_annotations(
    schema_paths: list[str | Path] | str | Path,
    *,
    external_nodes: list[str | GraphNode] | None = None,
    verify_targets: bool = True,
) -> KgAnnotationsLintReport:
    """Statically validate `kg_*` annotations across 1..N LinkML YAML schemas.

    Args:
        schema_paths: One or more LinkML YAML file paths compiled together.
        external_nodes: Externally managed node labels or `GraphNode` singletons
            (e.g. `["Opportunity", "MarkdownSection"]` or `[OpportunityNode, SectionNode]`).
        verify_targets: Verify every `kg_target` / `kg_from_target` / `kg_to_target`
            against `SchemaView` classes, `kg_table` aliases, and `external_nodes`.

    Returns:
        `KgAnnotationsLintReport` detailing all errors and warnings.
    """
    paths = [Path(schema_paths)] if isinstance(schema_paths, (str, Path)) else [Path(p) for p in schema_paths]
    resolved_paths = [p.resolve() for p in paths]
    issues: list[KgAnnotationIssue] = []
    raw_kg_count = 0

    # ── Pass 0: Raw YAML pre-check (catches nested dict/list before SchemaView crashes) ──
    valid_paths_for_sv: list[Path] = []
    for rp in resolved_paths:
        sp_str = str(rp)
        if not rp.exists():
            issues.append(
                KgAnnotationIssue(
                    code="KG_SCHEMA_NOT_FOUND",
                    severity=KgLintSeverity.ERROR,
                    schema_path=sp_str,
                    element=rp.name,
                    message=f"Schema file not found: {rp}",
                )
            )
            continue
        try:
            raw_doc = yaml.safe_load(rp.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(
                KgAnnotationIssue(
                    code="KG_YAML_PARSE_ERROR",
                    severity=KgLintSeverity.ERROR,
                    schema_path=sp_str,
                    element=rp.name,
                    message=f"Failed to parse YAML: {exc}",
                )
            )
            continue

        before_errs = len(issues)
        if isinstance(raw_doc, dict):
            raw_kg_count += _check_raw_yaml_annotations_block(raw_doc.get("annotations"), "schema", sp_str, issues)
            for s_name, s_body in (raw_doc.get("slots") or {}).items():
                if isinstance(s_body, dict):
                    raw_kg_count += _check_raw_yaml_annotations_block(
                        s_body.get("annotations"), f"slot:{s_name}", sp_str, issues
                    )
            for cls_name, cls_body in (raw_doc.get("classes") or {}).items():
                if not isinstance(cls_body, dict):
                    continue
                raw_kg_count += _check_raw_yaml_annotations_block(cls_body.get("annotations"), cls_name, sp_str, issues)
                for attr_name, attr_body in (cls_body.get("attributes") or {}).items():
                    if isinstance(attr_body, dict):
                        raw_kg_count += _check_raw_yaml_annotations_block(
                            attr_body.get("annotations"), f"{cls_name}.{attr_name}", sp_str, issues
                        )
                for su_name, su_body in (cls_body.get("slot_usage") or {}).items():
                    if isinstance(su_body, dict):
                        raw_kg_count += _check_raw_yaml_annotations_block(
                            su_body.get("annotations"), f"{cls_name}.{su_name}", sp_str, issues
                        )
        if len(issues) == before_errs:
            valid_paths_for_sv.append(rp)

    # Load SchemaViews for all structurally loadable files
    from genai_tk.config_mgmt.features import require_feature

    require_feature("linkml", context="genai_graph.kg.schema.kg_annotations_lint")
    from linkml_runtime.utils.schemaview import SchemaView  # ty: ignore[import-not-found]  # guarded by require_feature above

    views: list[tuple[Path, SchemaView]] = []
    for rp in valid_paths_for_sv:
        try:
            views.append((rp, SchemaView(str(rp))))
        except Exception as exc:
            issues.append(
                KgAnnotationIssue(
                    code="KG_SCHEMAVIEW_LOAD_ERROR",
                    severity=KgLintSeverity.ERROR,
                    schema_path=str(rp),
                    element=rp.name,
                    message=f"SchemaView failed to load schema: {exc}",
                )
            )

    # Collect all known target class names, kg_table names, and external_nodes
    known_targets: set[str] = set()
    for ext in external_nodes or []:
        if isinstance(ext, GraphNode):
            known_targets.add(ext.label)
            known_targets.add(ext.node_class.__name__)
        else:
            s_ext = str(ext).strip()
            if s_ext:
                known_targets.add(s_ext)

    checked_classes = 0
    checked_kg_tags = 0

    # First pass across all views to register all class names and kg_table aliases
    class_roles_by_view: list[tuple[Path, SchemaView, dict[str, str]]] = []
    class_to_table: dict[str, str] = {}
    for rp, sv in views:
        roles_map: dict[str, str] = {}
        for cls_name, cls_def in sv.all_classes().items():
            checked_classes += 1
            anns = getattr(cls_def, "annotations", None)
            explicit_role = _get_ann_val(anns, "kg_role")
            role_str = str(explicit_role).strip().lower() if explicit_role else ""
            roles_map[cls_name] = role_str
            tbl = _get_ann_val(anns, "kg_table")
            tbl_str = str(tbl).strip() if tbl else cls_name
            class_to_table[cls_name] = tbl_str
            if role_str not in ("ignore", "edge", "json"):
                known_targets.add(cls_name)
                if tbl:
                    known_targets.add(tbl_str)
        class_roles_by_view.append((rp, sv, roles_map))

    def _verify_target(target_name: str, element: str, sp_str: str, tag_name: str) -> None:
        if not verify_targets or not target_name:
            return
        if target_name not in known_targets:
            issues.append(
                KgAnnotationIssue(
                    code="KG_UNKNOWN_TARGET",
                    severity=KgLintSeverity.ERROR,
                    schema_path=sp_str,
                    element=element,
                    message=(
                        f"{tag_name} references target '{target_name}', which does not exist in "
                        "SchemaView classes/kg_table aliases or external_nodes."
                    ),
                    suggestion=_suggest_target(target_name, known_targets),
                )
            )

    # Second pass: validate class and slot annotations in detail
    for rp, sv, _roles_map in class_roles_by_view:
        sp_str = str(rp)
        for cls_name, cls_def in sv.all_classes().items():
            cls_anns = _extract_annotation_keys(getattr(cls_def, "annotations", None))
            kg_cls_anns = {k: v for k, v in cls_anns.items() if k.startswith("kg_")}
            checked_kg_tags += len(kg_cls_anns)

            induced_slots = {s.name: s for s in sv.class_induced_slots(cls_name)}

            # 1. Unknown class-level kg_* keys
            for tag in kg_cls_anns:
                if tag not in VALID_CLASS_KG_ANNOTATIONS:
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_UNKNOWN_ANNOTATION",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.{tag}",
                            message=f"Unknown class-level annotation '{tag}'.",
                            suggestion=_suggest_tag(tag, VALID_CLASS_KG_ANNOTATIONS),
                        )
                    )

            # 2. Validate kg_role
            role_val = str(kg_cls_anns["kg_role"]).strip().lower() if "kg_role" in kg_cls_anns else None
            if role_val is not None and role_val not in VALID_KG_ROLES:
                issues.append(
                    KgAnnotationIssue(
                        code="KG_INVALID_ROLE",
                        severity=KgLintSeverity.ERROR,
                        schema_path=sp_str,
                        element=f"{cls_name}.kg_role",
                        message=f"Invalid kg_role '{kg_cls_anns['kg_role']}'.",
                        suggestion=f"Use one of: {', '.join(sorted(VALID_KG_ROLES))}.",
                    )
                )

            # 3. Validate kg_merge_policy
            if "kg_merge_policy" in kg_cls_anns:
                mp_val = str(kg_cls_anns["kg_merge_policy"]).strip()
                if mp_val not in VALID_MERGE_POLICIES:
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_INVALID_MERGE_POLICY",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.kg_merge_policy",
                            message=f"Invalid kg_merge_policy '{mp_val}'.",
                            suggestion=f"Use one of: {', '.join(sorted(VALID_MERGE_POLICIES))}.",
                        )
                    )

            # 4. Validate kg_extra_columns
            extra_col_names: set[str] = set()
            if "kg_extra_columns" in kg_cls_anns:
                parsed_ec, err_ec = _parse_structured_yaml(kg_cls_anns["kg_extra_columns"])
                if err_ec or not isinstance(parsed_ec, dict):
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_INVALID_EXTRA_COLUMNS",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.kg_extra_columns",
                            message=err_ec or "kg_extra_columns must parse to a YAML/JSON mapping `{col: TYPE}`.",
                            suggestion='Example: `kg_extra_columns: "{opportunity_id: STRING, extracted_at: STRING}"`.',
                        )
                    )
                else:
                    for col_k, col_t in parsed_ec.items():
                        extra_col_names.add(str(col_k))
                        if not _is_valid_ladybug_ddl_type(str(col_t)):
                            issues.append(
                                KgAnnotationIssue(
                                    code="KG_INVALID_EXTRA_COLUMNS",
                                    severity=KgLintSeverity.ERROR,
                                    schema_path=sp_str,
                                    element=f"{cls_name}.kg_extra_columns.{col_k}",
                                    message=f"Unrecognized Ladybug DDL column type '{col_t}' for column '{col_k}'.",
                                    suggestion="Use STRING, INT64, DOUBLE, BOOL, STRING[], FLOAT[], FLOAT[dim], STRUCT(...), or MAP(...).",
                                )
                            )

            # 5. Validate kg_context_links
            context_col_names: set[str] = set()
            if "kg_context_links" in kg_cls_anns:
                parsed_cl, err_cl = _parse_structured_yaml(kg_cls_anns["kg_context_links"])
                if err_cl or not isinstance(parsed_cl, list):
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_INVALID_CONTEXT_LINKS",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.kg_context_links",
                            message=err_cl or "kg_context_links must parse to a list of mapping items.",
                            suggestion="Format kg_context_links with `|` block scalar containing `- context_key: ...` items.",
                        )
                    )
                else:
                    for idx, item in enumerate(parsed_cl):
                        el_path = f"{cls_name}.kg_context_links[{idx}]"
                        if not isinstance(item, dict):
                            issues.append(
                                KgAnnotationIssue(
                                    code="KG_INVALID_CONTEXT_LINKS",
                                    severity=KgLintSeverity.ERROR,
                                    schema_path=sp_str,
                                    element=el_path,
                                    message="Each kg_context_links entry must be a mapping.",
                                )
                            )
                            continue
                        unknown_cl_keys = set(item.keys()) - VALID_CONTEXT_LINK_KEYS
                        if unknown_cl_keys:
                            issues.append(
                                KgAnnotationIssue(
                                    code="KG_INVALID_CONTEXT_LINKS",
                                    severity=KgLintSeverity.ERROR,
                                    schema_path=sp_str,
                                    element=el_path,
                                    message=f"Unknown key(s) in kg_context_links entry: {sorted(unknown_cl_keys)}.",
                                    suggestion=f"Allowed keys: {', '.join(sorted(VALID_CONTEXT_LINK_KEYS))}.",
                                )
                            )
                        if not item.get("context_key"):
                            issues.append(
                                KgAnnotationIssue(
                                    code="KG_INVALID_CONTEXT_LINKS",
                                    severity=KgLintSeverity.ERROR,
                                    schema_path=sp_str,
                                    element=el_path,
                                    message="Missing required 'context_key' in kg_context_links entry.",
                                )
                            )
                        if item.get("column"):
                            context_col_names.add(str(item["column"]))
                        if item.get("direction") and str(item["direction"]) not in VALID_DIRECTIONS:
                            issues.append(
                                KgAnnotationIssue(
                                    code="KG_INVALID_CONTEXT_LINKS",
                                    severity=KgLintSeverity.ERROR,
                                    schema_path=sp_str,
                                    element=f"{el_path}.direction",
                                    message=f"Invalid direction '{item['direction']}' (expected 'in' or 'out').",
                                )
                            )
                        tgt = item.get("from_external_node") or item.get("target")
                        if item.get("relation") and not tgt:
                            issues.append(
                                KgAnnotationIssue(
                                    code="KG_INVALID_CONTEXT_LINKS",
                                    severity=KgLintSeverity.ERROR,
                                    schema_path=sp_str,
                                    element=el_path,
                                    message="kg_context_links specifies 'relation' without 'target' or 'from_external_node'.",
                                )
                            )
                        if tgt:
                            _verify_target(str(tgt).strip(), el_path, sp_str, "kg_context_links")

            # 6. Validate node key/name references & templates
            known_node_fields = set(induced_slots.keys()) | extra_col_names | context_col_names
            if "kg_key_from" in kg_cls_anns:
                kf = str(kg_cls_anns["kg_key_from"]).strip()
                has_tmpl = "kg_key_template" in kg_cls_anns
                if kf not in ("AUTO_ID", "id") and not has_tmpl and kf not in known_node_fields:
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_MISSING_SLOT_REF",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.kg_key_from",
                            message=(
                                f"kg_key_from '{kf}' is not an induced slot on '{cls_name}' and no "
                                "kg_key_template is provided to synthesize it."
                            ),
                            suggestion=f"Use an existing slot ({', '.join(sorted(induced_slots)[:6])}) or add kg_key_template.",
                        )
                    )

            if "kg_name_from" in kg_cls_anns:
                nf = str(kg_cls_anns["kg_name_from"]).strip()
                kf_cur = str(kg_cls_anns.get("kg_key_from", "")).strip()
                if nf not in known_node_fields and nf != kf_cur and nf != "id":
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_MISSING_SLOT_REF",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.kg_name_from",
                            message=f"kg_name_from '{nf}' is not a slot or extra column on '{cls_name}'.",
                        )
                    )

            if "kg_key_template" in kg_cls_anns:
                tmpl = str(kg_cls_anns["kg_key_template"])
                for expr in re.findall(r"\{([^}]+)\}", tmpl):
                    token = expr.strip()
                    if token == "sha256_8" or token.startswith(("context.", "slug:context.")):
                        continue
                    slot_ref = token.split(":", 1)[1] if token.startswith("slug:") else token
                    if slot_ref not in known_node_fields:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_UNKNOWN_TEMPLATE_FIELD",
                                severity=KgLintSeverity.WARNING,
                                schema_path=sp_str,
                                element=f"{cls_name}.kg_key_template",
                                message=f"Template placeholder '{{{expr}}}' is not an induced slot on '{cls_name}' (will fall back to IngestContext).",
                                suggestion=f"Prefix context keys explicitly as '{{context.{slot_ref}}}' if sourced from IngestContext.",
                            )
                        )

            # 7. Validate edge class semantics (`kg_role: edge` or `kg_edge: true`)
            is_edge = role_val == "edge" or str(kg_cls_anns.get("kg_edge", "")).lower() in ("true", "1")
            if is_edge:
                from_parent = str(kg_cls_anns.get("kg_from_parent", "")).lower() in ("true", "1")
                explicit_from_slot = str(kg_cls_anns.get("kg_from_slot", "")).strip() or None
                explicit_to_slot = str(kg_cls_anns.get("kg_to_slot", "")).strip() or None
                explicit_from_targets = _parse_target_list(kg_cls_anns.get("kg_from_target"))
                explicit_to_targets = _parse_target_list(
                    kg_cls_anns.get("kg_to_target") or kg_cls_anns.get("kg_target")
                )
                rel_name_ann = kg_cls_anns.get("kg_relation")
                rel_from_slot = str(kg_cls_anns.get("kg_relation_from_slot", "")).strip()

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
                    known_targets=known_targets,
                    from_parent=from_parent,
                    explicit_from_slot=explicit_from_slot,
                    explicit_from_targets=explicit_from_targets or None,
                    explicit_to_slot=explicit_to_slot,
                    explicit_to_targets=explicit_to_targets or None,
                    explicit_relation=rel_name_ann,
                    explicit_relation_from_slot=rel_from_slot or None,
                )

                for ft in from_targets:
                    _verify_target(ft, f"{cls_name}.kg_from_target", sp_str, "kg_from_target")
                for tt in to_targets:
                    _verify_target(tt, f"{cls_name}.kg_target", sp_str, "kg_target")

                if explicit_from_slot and explicit_from_slot not in induced_slots:
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_MISSING_SLOT_REF",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.kg_from_slot",
                            message=f"kg_from_slot '{explicit_from_slot}' does not exist on edge class '{cls_name}'.",
                        )
                    )

                if not from_parent and (not from_slot or not from_targets):
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_EDGE_INCOMPLETE",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=cls_name,
                            message=(
                                f"Edge class '{cls_name}' must specify or allow inferring source endpoint "
                                "(via `kg_from_parent: true`, `kg_from_slot`, `kg_from_target`, `source_id`, "
                                "or matching slot/target name)."
                            ),
                        )
                    )

                has_dispatch = "kg_dispatch_targets" in kg_cls_anns
                if has_dispatch:
                    parsed_dt, err_dt = _parse_structured_yaml(kg_cls_anns["kg_dispatch_targets"])
                    if err_dt or not isinstance(parsed_dt, dict) or not parsed_dt:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_INVALID_DISPATCH_TARGETS",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.kg_dispatch_targets",
                                message=err_dt
                                or "kg_dispatch_targets must parse to a non-empty `{slot: [Target, REL_NAME]}` mapping.",
                            )
                        )
                    else:
                        for d_slot, d_val in parsed_dt.items():
                            if str(d_slot) not in induced_slots:
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_DISPATCH_TARGETS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=f"{cls_name}.kg_dispatch_targets.{d_slot}",
                                        message=f"Dispatch slot '{d_slot}' is not an induced slot on '{cls_name}'.",
                                    )
                                )
                            if (
                                not isinstance(d_val, (list, tuple))
                                or len(d_val) != 2
                                or not str(d_val[0]).strip()
                                or not str(d_val[1]).strip()
                            ):
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_DISPATCH_TARGETS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=f"{cls_name}.kg_dispatch_targets.{d_slot}",
                                        message=(
                                            f"Dispatch value for '{d_slot}' must be a 2-element "
                                            "`[TargetClassOrTable, RELATION_NAME]` list."
                                        ),
                                    )
                                )
                            else:
                                _verify_target(
                                    str(d_val[0]).strip(),
                                    f"{cls_name}.kg_dispatch_targets.{d_slot}",
                                    sp_str,
                                    "kg_dispatch_targets",
                                )
                else:
                    if explicit_to_slot and explicit_to_slot not in induced_slots:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_MISSING_SLOT_REF",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.kg_to_slot",
                                message=f"kg_to_slot '{explicit_to_slot}' does not exist on edge class '{cls_name}'.",
                            )
                        )
                    if not to_slot or not to_targets or (not rel_name and not rel_from_slot):
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_EDGE_INCOMPLETE",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=cls_name,
                                message=(
                                    f"Edge class '{cls_name}' must specify or allow inferring target endpoint and relation name "
                                    "(via `kg_to_slot`, `kg_target`/`kg_to_target`, and `kg_relation`/`kg_relation_from_slot`, "
                                    "or conventional target slot/range)."
                                ),
                            )
                        )
                    if rel_from_slot and rel_from_slot not in induced_slots:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_MISSING_SLOT_REF",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.kg_relation_from_slot",
                                message=f"kg_relation_from_slot '{rel_from_slot}' does not exist on '{cls_name}'.",
                            )
                        )

                if "kg_prop_map" in kg_cls_anns:
                    parsed_pm, err_pm = _parse_structured_yaml(kg_cls_anns["kg_prop_map"])
                    if err_pm or not isinstance(parsed_pm, dict):
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_INVALID_PROP_MAP",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.kg_prop_map",
                                message=err_pm or "kg_prop_map must parse to a `{source_slot: edge_prop}` mapping.",
                            )
                        )
                    else:
                        for src_slot in parsed_pm:
                            if str(src_slot) not in induced_slots:
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_PROP_MAP",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=f"{cls_name}.kg_prop_map.{src_slot}",
                                        message=f"kg_prop_map source slot '{src_slot}' does not exist on '{cls_name}'.",
                                    )
                                )

                if "kg_aux_relations" in kg_cls_anns:
                    parsed_ax, err_ax = _parse_structured_yaml(kg_cls_anns["kg_aux_relations"])
                    if err_ax or not isinstance(parsed_ax, list):
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_INVALID_AUX_RELATIONS",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.kg_aux_relations",
                                message=err_ax or "kg_aux_relations must parse to a list of mappings.",
                            )
                        )
                    else:
                        for idx, ax in enumerate(parsed_ax):
                            ax_el = f"{cls_name}.kg_aux_relations[{idx}]"
                            if not isinstance(ax, dict):
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_AUX_RELATIONS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=ax_el,
                                        message="Each kg_aux_relations entry must be a mapping.",
                                    )
                                )
                                continue
                            unknown_ax = set(ax.keys()) - VALID_AUX_REL_KEYS
                            if unknown_ax:
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_AUX_RELATIONS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=ax_el,
                                        message=f"Unknown key(s) in kg_aux_relations: {sorted(unknown_ax)}.",
                                    )
                                )
                            ax_slot = str(ax.get("slot", "")).strip()
                            if not ax_slot or ax_slot not in induced_slots:
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_AUX_RELATIONS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=ax_el,
                                        message=f"kg_aux_relations 'slot' ('{ax_slot}') must exist on '{cls_name}'.",
                                    )
                                )
                            if not ax.get("relation"):
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_AUX_RELATIONS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=ax_el,
                                        message="kg_aux_relations entry requires 'relation'.",
                                    )
                                )
                            if ax.get("from_endpoint") and str(ax["from_endpoint"]) not in ("source", "target"):
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_AUX_RELATIONS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=f"{ax_el}.from_endpoint",
                                        message="from_endpoint must be 'source' or 'target'.",
                                    )
                                )
                            for ps in ax.get("prop_slots") or []:
                                if str(ps) not in induced_slots:
                                    issues.append(
                                        KgAnnotationIssue(
                                            code="KG_INVALID_AUX_RELATIONS",
                                            severity=KgLintSeverity.ERROR,
                                            schema_path=sp_str,
                                            element=f"{ax_el}.prop_slots",
                                            message=f"prop_slots entry '{ps}' does not exist on '{cls_name}'.",
                                        )
                                    )
                            ax_targets = _parse_target_list(ax.get("target"))
                            if not ax_targets:
                                issues.append(
                                    KgAnnotationIssue(
                                        code="KG_INVALID_AUX_RELATIONS",
                                        severity=KgLintSeverity.ERROR,
                                        schema_path=sp_str,
                                        element=ax_el,
                                        message="kg_aux_relations entry requires 'target'.",
                                    )
                                )
                            for at in ax_targets:
                                _verify_target(at, ax_el, sp_str, "kg_aux_relations.target")

            elif "kg_target" in kg_cls_anns:
                for ct in _parse_target_list(kg_cls_anns["kg_target"]):
                    _verify_target(ct, f"{cls_name}.kg_target", sp_str, "kg_target")

            # 8. Validate view_root anchor slot
            if "kg_anchor_slot" in kg_cls_anns:
                anc = str(kg_cls_anns["kg_anchor_slot"]).strip()
                if anc not in induced_slots:
                    issues.append(
                        KgAnnotationIssue(
                            code="KG_MISSING_ANCHOR_SLOT",
                            severity=KgLintSeverity.ERROR,
                            schema_path=sp_str,
                            element=f"{cls_name}.kg_anchor_slot",
                            message=f"kg_anchor_slot '{anc}' is not an induced slot on '{cls_name}'.",
                        )
                    )

            # 9. Validate slot-level kg_* annotations
            for s_name, slot in induced_slots.items():
                s_anns = _extract_annotation_keys(getattr(slot, "annotations", None))
                kg_s_anns = {k: v for k, v in s_anns.items() if k.startswith("kg_")}
                checked_kg_tags += len(kg_s_anns)

                for stag in kg_s_anns:
                    if stag not in VALID_SLOT_KG_ANNOTATIONS:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_UNKNOWN_ANNOTATION",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.{s_name}.{stag}",
                                message=f"Unknown slot-level annotation '{stag}'.",
                                suggestion=_suggest_tag(stag, VALID_SLOT_KG_ANNOTATIONS),
                            )
                        )

                if "kg_storage" in kg_s_anns:
                    st_mode = str(kg_s_anns["kg_storage"]).strip().lower()
                    if st_mode not in VALID_STORAGE_MODES:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_INVALID_STORAGE",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.{s_name}.kg_storage",
                                message=f"Invalid kg_storage '{st_mode}'.",
                                suggestion=f"Use one of: {', '.join(sorted(VALID_STORAGE_MODES))}.",
                            )
                        )

                if "kg_json_shape" in kg_s_anns:
                    jshape = str(kg_s_anns["kg_json_shape"]).strip().lower()
                    if jshape not in VALID_JSON_SHAPES:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_INVALID_JSON_SHAPE",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.{s_name}.kg_json_shape",
                                message=f"Invalid kg_json_shape '{jshape}'.",
                                suggestion=f"Use one of: {', '.join(sorted(VALID_JSON_SHAPES))}.",
                            )
                        )

                if "kg_relation_direction" in kg_s_anns:
                    rdir = str(kg_s_anns["kg_relation_direction"]).strip().lower()
                    if rdir not in VALID_DIRECTIONS:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_INVALID_DIRECTION",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.{s_name}.kg_relation_direction",
                                message=f"Invalid kg_relation_direction '{rdir}' (expected 'in' or 'out').",
                            )
                        )

                if "kg_endpoint" in kg_s_anns:
                    ep_val = str(kg_s_anns["kg_endpoint"]).strip().lower()
                    if ep_val not in VALID_ENDPOINTS:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_INVALID_ENDPOINT",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.{s_name}.kg_endpoint",
                                message=f"Invalid kg_endpoint '{ep_val}' (expected 'from' or 'to').",
                            )
                        )

                if "kg_from_target" in kg_s_anns:
                    for s_ft in _parse_target_list(kg_s_anns["kg_from_target"]):
                        _verify_target(s_ft, f"{cls_name}.{s_name}.kg_from_target", sp_str, "kg_from_target")
                if "kg_to_target" in kg_s_anns:
                    for s_tt in _parse_target_list(kg_s_anns["kg_to_target"]):
                        _verify_target(s_tt, f"{cls_name}.{s_name}.kg_to_target", sp_str, "kg_to_target")

                if "kg_target" in kg_s_anns:
                    s_targets = _parse_target_list(kg_s_anns["kg_target"])
                    if not s_targets:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_UNKNOWN_TARGET",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.{s_name}.kg_target",
                                message="kg_target is empty.",
                            )
                        )
                    for st_tgt in s_targets:
                        _verify_target(st_tgt, f"{cls_name}.{s_name}.kg_target", sp_str, "kg_target")
                elif ("kg_relation" in kg_s_anns or "kg_relation_inverse" in kg_s_anns) and verify_targets:
                    s_range = str(slot.range) if slot.range else ""
                    if s_range not in known_targets:
                        issues.append(
                            KgAnnotationIssue(
                                code="KG_UNKNOWN_TARGET",
                                severity=KgLintSeverity.ERROR,
                                schema_path=sp_str,
                                element=f"{cls_name}.{s_name}",
                                message=(
                                    f"Slot '{cls_name}.{s_name}' declares kg_relation without kg_target, "
                                    f"and slot range '{s_range}' is not a known node class/table."
                                ),
                                suggestion="Add `kg_target: <TargetClassOrTable>` to the slot annotations.",
                            )
                        )

    return KgAnnotationsLintReport(
        schema_paths=[str(p) for p in resolved_paths],
        checked_classes=checked_classes,
        checked_kg_annotations=max(checked_kg_tags, raw_kg_count),
        known_targets=sorted(known_targets),
        issues=issues,
    )
