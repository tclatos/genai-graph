"""Location helpers and node/relation factories for the bundled epistemic mixin LinkML schema."""

from pathlib import Path

from pydantic import BaseModel, Field

from genai_graph.kg.schema.core import GraphNode, GraphRelation

EPISTEMIC_SCHEMA_PATH = Path(__file__).parent / "epistemic.yaml"


def epistemic_schema_path() -> Path:
    """Return the absolute path to the bundled epistemic mixin LinkML schema.

    Projects import the mixin from their own LinkML schemas or pass the path to
    `LinkMLSchemaCompiler` / `LinkMLGraphFactory`:

    ```yaml
    imports:
      - /abs/path/to/genai_graph/kg/schema/epistemic.yaml
    ```
    """
    return EPISTEMIC_SCHEMA_PATH


class GroundedConcept(BaseModel):
    """Reference taxonomy concept node created by Stage-4 concept grounding."""

    id: str = Field(description="Concept CURIE from reference taxonomy")
    label: str = Field(default="", description="Human-readable concept title")
    description: str = Field(default="", description="Concept description")


def create_grounded_concept_node(label: str = "GroundedConcept") -> GraphNode:
    """Return a GraphNode configuration for GroundedConcept."""
    return GraphNode(node_class=GroundedConcept, table_name=label, name_from="label", key_from="id")


def create_candidate_concept_relation(
    from_node: GraphNode,
    to_node: GraphNode | None = None,
    name: str = "CANDIDATE_CONCEPT",
) -> GraphRelation:
    """Return a GraphRelation configuration for CANDIDATE_CONCEPT edges."""
    target_node = to_node or create_grounded_concept_node()
    return GraphRelation(
        from_node=from_node,
        to_node=target_node,
        name=name,
        properties={"label": str, "matched_on": str, "method": str, "score": float},
        description="Sub-threshold grounding proposal awaiting review",
    )
