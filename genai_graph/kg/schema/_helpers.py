"""KG-schema helper functions.

Generic Pydantic and type-annotation utilities live in
``genai_tk.utils.pydantic_utils.common``; generic BAML text-parsing utilities
live in ``genai_tk.extra.structured.baml_util``.

This module contains only knowledge-graph-domain helpers:

- Optional BAML description loading (injectable via ``baml_file_map`` parameter)
- Node / field / relation description extraction (uses GraphNode API)
- Enum collection from a GraphSchema
- Ladybug type mapping
"""

from __future__ import annotations

from enum import Enum
from typing import Any, get_args, get_origin

from genai_tk.utils.pydantic_utils.common import get_class_description, get_field_description, humanize_type

# Re-export so existing callers in this package don't need updating.
_get_class_description = get_class_description
_humanize_type_compact = humanize_type


# ---------------------------------------------------------------------------
# Description loading (fallback empty dict when BAML is not present)
# ---------------------------------------------------------------------------


def _parse_baml_descriptions(baml_file_map: dict[str, str] | None = None) -> dict[str, Any]:
    """Return description mapping (empty dict for LinkML/Pydantic schemas)."""
    return {"classes": {}, "fields": {}, "enums": {}}


# ---------------------------------------------------------------------------
# Node / field / relation description extraction
# ---------------------------------------------------------------------------


def _get_field_description(node_class: type, field_name: str, field_info: Any, baml_docs: dict[str, Any]) -> str:
    """Return field description: Pydantic ``Field(description=...)`` then BAML fallback."""
    pydantic_desc = get_field_description(field_info)
    if pydantic_desc:
        return pydantic_desc
    return baml_docs["fields"].get(node_class.__name__, {}).get(field_name, "")


def _get_node_description(node: Any, baml_docs: dict[str, Any]) -> str:
    """Return node description: GraphNode.description → docstring → BAML."""
    if node.description:
        return node.description
    desc = get_class_description(node.node_class)
    if desc:
        return desc
    return baml_docs["classes"].get(node.node_class.__name__, "")


def _get_relation_properties(node_class: Any, baml_docs: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Extract ``p_*_`` relationship properties from *node_class*.

    Returns list of ``(display_name, humanized_type, description)`` tuples.
    """
    properties: list[tuple[str, str, str]] = []
    if not hasattr(node_class, "model_fields"):
        return properties
    for field_name, field_info in node_class.model_fields.items():
        if field_name.startswith("p_") and field_name.endswith("_"):
            display_name = field_name[2:-1]
            properties.append(
                (
                    display_name,
                    humanize_type(field_info.annotation),
                    _get_field_description(node_class, field_name, field_info, baml_docs),
                )
            )
    return properties


# ---------------------------------------------------------------------------
# Enum collection
# ---------------------------------------------------------------------------


def _collect_used_enums(schema: Any) -> set[type[Enum]]:
    """Collect all Enum types referenced by node classes in *schema*."""
    import types
    import typing

    used_enums: set[type[Enum]] = set()

    def _from_annotation(annotation: Any) -> None:
        if annotation is None or annotation is type(None):
            return
        if isinstance(annotation, type) and issubclass(annotation, Enum):
            used_enums.add(annotation)
            return
        origin = get_origin(annotation)
        if origin is typing.Union or (hasattr(types, "UnionType") and origin is types.UnionType):
            for arg in get_args(annotation):
                _from_annotation(arg)
            return
        if origin in (list, set, tuple, dict):
            for arg in get_args(annotation):
                _from_annotation(arg)

    for node in schema.nodes:
        for fi in getattr(node.node_class, "model_fields", {}).values():
            _from_annotation(fi.annotation)
        for emb_cls in getattr(node, "embedded_struct_classes", []) or []:
            for fi in getattr(emb_cls, "model_fields", {}).values():
                _from_annotation(fi.annotation)

    return used_enums


# ---------------------------------------------------------------------------
# Ladybug type mapping
# ---------------------------------------------------------------------------


def _get_ladybug_type_for_field(annotation: Any) -> str:
    """Map a Python type annotation to a Ladybug type string."""
    import types
    import typing

    if annotation is None or annotation is type(None):
        return "STRING"

    origin = get_origin(annotation)
    actual = annotation

    if origin is typing.Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if non_none:
            actual = non_none[0]
            origin = get_origin(actual)

    if origin is list:
        inner_args = get_args(actual)
        if inner_args:
            if inner_args[0] is float:
                return "FLOAT[]"
            return f"{_get_ladybug_type_for_field(inner_args[0]).rstrip('[]')}[]"
        return "STRING[]"

    if origin is dict:
        return "MAP(STRING, STRING)"

    if actual is int:
        return "INT64"
    if actual is float:
        return "DOUBLE"
    if actual is bool:
        return "BOOL"
    if actual is str:
        return "STRING"
    if isinstance(actual, type) and issubclass(actual, Enum):
        return "STRING"
    if hasattr(actual, "__name__"):
        return f"STRUCT:{actual.__name__}"
    return "STRING"


# Backward compatibility alias
_get_kuzu_type_for_field = _get_ladybug_type_for_field


# ---------------------------------------------------------------------------
# BAML description parsing
# ---------------------------------------------------------------------------
