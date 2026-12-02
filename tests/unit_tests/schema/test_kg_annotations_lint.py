"""Unit tests for `kg_annotations.yaml`, `kg_annotations_lint.py`, and `cli linkml validate`."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("linkml")  # guards the import below when linkml is not installed
from linkml_runtime.utils.schemaview import SchemaView  # ty: ignore[import-not-found]

from genai_graph.kg.schema.kg_annotations_lint import (
    KG_ANNOTATIONS_SCHEMA_PATH,
    validate_kg_annotations,
)


def test_kg_annotations_vocabulary_yaml_loads_cleanly() -> None:
    assert KG_ANNOTATIONS_SCHEMA_PATH.exists()
    sv = SchemaView(str(KG_ANNOTATIONS_SCHEMA_PATH))
    assert "kg_role" in sv.all_slots()
    assert "kg_context_links" in sv.all_slots()
    assert "kg_dispatch_targets" in sv.all_slots()
    assert "KgRoleEnum" in sv.all_enums()


def test_catches_non_scalar_nested_yaml_annotation_before_schemaview_crash(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "nested_ann.yaml"
    bad_yaml.write_text(
        """id: https://example.org/bad
name: bad_schema
imports:
  - linkml:types
prefixes:
  linkml: https://w3id.org/linkml/
default_range: string

classes:
  RequirementItem:
    tree_root: true
    annotations:
      kg_role: node
      kg_context_links:
        - context_key: opportunity_id
          from_external_node: Opportunity
          relation: HAS_REQUIREMENT
    attributes:
      id:
        identifier: true
""",
        encoding="utf-8",
    )

    report = validate_kg_annotations(bad_yaml, external_nodes=["Opportunity"])
    assert not report.is_valid
    codes = {i.code for i in report.errors}
    assert "KG_NON_SCALAR_ANNOTATION" in codes
    assert any("RequirementItem.kg_context_links" in i.element for i in report.errors)


def test_detects_unknown_role_target_dispatch_and_context_link_errors(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "semantic_errors.yaml"
    bad_yaml.write_text(
        """id: https://example.org/sem
name: sem_schema
imports:
  - linkml:types
prefixes:
  linkml: https://w3id.org/linkml/
default_range: string

classes:
  GoodNode:
    annotations:
      kg_role: node
      kg_table: CanonicalGood
    attributes:
      id:
        identifier: true

  BadNode:
    annotations:
      kg_role: invalid_role
      kg_targets: GoodNode
      kg_context_links: |
        - bad_key: foo
          relation: HAS_NODE
    attributes:
      id:
        identifier: true
      missing_fk:
        annotations:
          kg_relation: LINKS_TO
          kg_target: NonExistentClass

  BadDispatchEdge:
    annotations:
      kg_role: edge
      kg_from_slot: src_id
      kg_from_target: CanonicalGood
      kg_dispatch_targets: "{no_such_slot: [GhostTarget, REL_A]}"
    attributes:
      src_id:
        required: true

  RootBatch:
    tree_root: true
    annotations:
      kg_role: view_root
      kg_anchor_slot: missing_anchor
    attributes:
      items:
        range: GoodNode
        multivalued: true
        inlined_as_list: true
""",
        encoding="utf-8",
    )

    report = validate_kg_annotations(bad_yaml)
    assert not report.is_valid
    codes = {i.code for i in report.errors}
    assert "KG_INVALID_ROLE" in codes
    assert "KG_UNKNOWN_ANNOTATION" in codes
    assert "KG_INVALID_CONTEXT_LINKS" in codes
    assert "KG_UNKNOWN_TARGET" in codes
    assert "KG_INVALID_DISPATCH_TARGETS" in codes
    assert "KG_MISSING_ANCHOR_SLOT" in codes


def test_valid_schema_with_external_nodes_and_cli_validate_passes(tmp_path: Path) -> None:
    import typer
    from genai_tk.extra.structured.commands_linkml import LinkMLCommands

    good_yaml = tmp_path / "good_kg.yaml"
    good_yaml.write_text(
        """id: https://example.org/good
name: good_kg
imports:
  - linkml:types
prefixes:
  linkml: https://w3id.org/linkml/
default_range: string

classes:
  CiteEdge:
    description: Inline citation edge.
    annotations:
      kg_role: edge
      kg_from_parent: true
      kg_to_slot: section_id
      kg_target: MarkdownSection
      kg_relation: EVIDENCED_BY
      kg_prop_map: "{verbatim_quote: quote}"
    attributes:
      section_id:
        required: true
        description: Section ID.
      verbatim_quote:
        required: true
        description: Quote text.

  ItemNode:
    description: Domain item node.
    annotations:
      kg_role: node
      kg_table: Item
      kg_key_from: item_id
      kg_key_template: "{context.opportunity_id}_{slug:slug}"
      kg_name_from: title
      kg_extra_columns: "{opportunity_id: STRING}"
      kg_context_links: |
        - context_key: opportunity_id
          column: opportunity_id
          from_external_node: Opportunity
          relation: HAS_ITEM
    attributes:
      slug:
        required: true
        description: Slug.
      title:
        required: true
        description: Title.
      citations:
        range: CiteEdge
        multivalued: true
        inlined_as_list: true
        description: Citations.

  ItemBatch:
    tree_root: true
    description: Batch root.
    annotations:
      kg_role: view_root
    attributes:
      items:
        range: ItemNode
        multivalued: true
        inlined_as_list: true
        required: true
        description: Items.
""",
        encoding="utf-8",
    )

    # Without external_nodes, Opportunity & MarkdownSection fail target check
    fail_rep = validate_kg_annotations(good_yaml)
    assert not fail_rep.is_valid
    assert {i.code for i in fail_rep.errors} == {"KG_UNKNOWN_TARGET"}

    # With external_nodes, passes with 0 errors and 0 warnings
    ok_rep = validate_kg_annotations(good_yaml, external_nodes=["Opportunity", "MarkdownSection"])
    assert ok_rep.is_strict_valid

    # CLI `linkml validate` integration check
    app = typer.Typer()
    LinkMLCommands().register_sub_commands(app)
    runner = CliRunner()

    res_fail = runner.invoke(app, ["validate", str(good_yaml), "--strict"])
    assert res_fail.exit_code == 1

    res_ok = runner.invoke(
        app,
        ["validate", str(good_yaml), "-e", "Opportunity", "-e", "MarkdownSection", "--strict"],
    )
    assert res_ok.exit_code == 0


def test_simplified_edge_classes_pass_lint_validation(tmp_path: Path) -> None:
    """Verify simplified edge classes pass linting without explicit kg_from_slot / kg_to_slot."""
    yaml_file = tmp_path / "simplified_edges.yaml"
    yaml_file.write_text(
        """id: https://example.org/simplified
name: simplified_schema
imports:
  - linkml:types
prefixes:
  linkml: https://w3id.org/linkml/
default_range: string

classes:
  Route:
    annotations:
      kg_role: node
    attributes:
      id:
        identifier: true

  Equipment:
    annotations:
      kg_role: node
    attributes:
      id:
        identifier: true

  # Case 1: Inferred from slot name stems matching target classes (zero from_slot/to_slot!)
  RouteEquipmentRequirement:
    annotations:
      kg_role: edge
      kg_relation: REQUIRES_EQUIPMENT
      kg_from_target: Route
      kg_target: Equipment
    attributes:
      route_id:
        required: true
      equipment_id:
        required: true
      mode:
        required: true

  # Case 2: Conventional slot names (source_id, target_id) and inferred relation name
  ConnectsRelation:
    annotations:
      kg_role: edge
      kg_from_target: Route
      kg_target: Equipment
    attributes:
      source_id:
        required: true
      target_id:
        required: true

  # Case 3: Slot-level kg_endpoint annotations
  ExplicitEndpointEdge:
    annotations:
      kg_role: edge
    attributes:
      src:
        annotations:
          kg_endpoint: from
          kg_target: Route
      dst:
        annotations:
          kg_endpoint: to
          kg_target: Equipment
""",
        encoding="utf-8",
    )

    report = validate_kg_annotations(yaml_file)
    assert report.is_valid
    assert len(report.errors) == 0


def test_invalid_slot_endpoint_caught_by_linter(tmp_path: Path) -> None:
    """Verify invalid kg_endpoint values are caught by linter."""
    yaml_file = tmp_path / "bad_endpoint.yaml"
    yaml_file.write_text(
        """id: https://example.org/bad_ep
name: bad_ep
imports:
  - linkml:types
prefixes:
  linkml: https://w3id.org/linkml/
default_range: string

classes:
  BadEdge:
    annotations:
      kg_role: edge
    attributes:
      s:
        annotations:
          kg_endpoint: sideways
""",
        encoding="utf-8",
    )

    report = validate_kg_annotations(yaml_file)
    assert not report.is_valid
    assert any(i.code == "KG_INVALID_ENDPOINT" for i in report.errors)
