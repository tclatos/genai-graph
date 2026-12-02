"""Schema definitions for Knowledge Graph construction.

This package provides:
- GraphNode: Node configuration for graph extraction
- GraphRelation: Relationship configuration
- GraphSchema: Complete schema definition
- GraphRegistry: Registry for graph factories
- generate_schema_description: LLM-friendly schema documentation
- ResolvedSchema: Canonical enriched schema with all render methods
- compiler: Standalone compilation functions (build_model_field_map, etc.)
"""

from genai_graph.kg.schema._helpers import _get_kuzu_type_for_field, _get_ladybug_type_for_field
from genai_graph.kg.schema.compiler import (
    build_model_field_map,
    compile_schema,
    compute_excluded_fields,
    deduce_node_field_paths,
    deduce_relation_field_paths,
    validate_schema_coherence,
)
from genai_graph.kg.schema.core import (
    GraphNode,
    GraphRelation,
    GraphSchema,
    _find_embedded_field_for_class,
    find_embedded_field_for_class,
)
from genai_graph.kg.schema.doc_generator import (
    generate_schema_description,
)
from genai_graph.kg.schema.epistemic import (
    EPISTEMIC_SCHEMA_PATH,
    GroundedConcept,
    create_candidate_concept_relation,
    create_grounded_concept_node,
    epistemic_schema_path,
)
from genai_graph.kg.schema.kg_annotations_lint import (
    KG_ANNOTATIONS_SCHEMA_PATH,
    KgAnnotationIssue,
    KgAnnotationsLintReport,
    KgLintSeverity,
    schema_has_kg_annotations,
    validate_kg_annotations,
)
from genai_graph.kg.schema.registry import (
    GraphRegistry,
    get_graph,
    get_graph_registry,
    register_graph,
)
from genai_graph.kg.schema.resolved import (
    ResolvedSchema,
    VectorIndexInfo,
)

__all__ = [
    "EPISTEMIC_SCHEMA_PATH",
    "KG_ANNOTATIONS_SCHEMA_PATH",
    "GraphNode",
    "GraphRegistry",
    "GraphRelation",
    "GraphSchema",
    "GroundedConcept",
    "KgAnnotationIssue",
    "KgAnnotationsLintReport",
    "KgLintSeverity",
    "ResolvedSchema",
    "VectorIndexInfo",
    "_find_embedded_field_for_class",
    "_get_kuzu_type_for_field",
    "_get_ladybug_type_for_field",
    # Compiler
    "build_model_field_map",
    "compile_schema",
    "compute_excluded_fields",
    "create_candidate_concept_relation",
    "create_grounded_concept_node",
    "deduce_node_field_paths",
    "deduce_relation_field_paths",
    "epistemic_schema_path",
    "find_embedded_field_for_class",
    "generate_schema_description",
    "get_graph",
    "get_graph_registry",
    "register_graph",
    "schema_has_kg_annotations",
    "validate_kg_annotations",
    "validate_schema_coherence",
]
