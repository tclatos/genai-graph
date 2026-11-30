"""Tests for multi-endpoint DDL, JSON columns, SchemaDocumentation, and LinkMLGraphFactory."""

from __future__ import annotations

import json
import types
from enum import StrEnum
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from genai_graph.kg.backend import create_in_memory_backend
from genai_graph.kg.ingest.extract import RelationshipRecord, create_graph, create_schema
from genai_graph.kg.ingest.merge import (
    NodeDataCollection,
    NodeTypeRegistry,
    merge_nodes_batch,
    merge_relationships_batch,
)
from genai_graph.kg.schema import GraphNode, GraphRelation, GraphSchema, ResolvedSchema

# ---------------------------------------------------------------------------
# 1. Multi-Endpoint CREATE REL TABLE & Incremental Upgrade Tests
# ---------------------------------------------------------------------------


class TestMultiEndpointRelDDL:
    def test_multi_endpoint_rel_table_supports_both_pairs_with_properties(self) -> None:
        class MarkdownSection(BaseModel):
            section_id: str
            title: str

        class Requirement(BaseModel):
            requirement_id: str
            title_en: str

        class LineItem(BaseModel):
            line_item_id: str
            description: str

        sec_node = GraphNode(node_class=MarkdownSection, name_from="title", key_from="section_id", external=True)
        req_node = GraphNode(node_class=Requirement, name_from="title_en", key_from="requirement_id")
        li_node = GraphNode(node_class=LineItem, name_from="description", key_from="line_item_id")

        rel1 = GraphRelation(
            from_node=req_node,
            to_node=sec_node,
            name="EVIDENCED_BY",
            properties={"quote": str},
        )
        rel2 = GraphRelation(
            from_node=li_node,
            to_node=sec_node,
            name="EVIDENCED_BY",
            properties={"quote": str},
        )

        backend = create_in_memory_backend()
        create_schema(backend, [sec_node, req_node, li_node], [rel1, rel2])

        nodes = NodeDataCollection()
        nodes.add("MarkdownSection", {"section_id": "sec::1", "name": "Scope", "title": "Scope"})
        nodes.add("Requirement", {"requirement_id": "req_1", "name": "SPOC", "title_en": "SPOC"})
        nodes.add("LineItem", {"line_item_id": "li_1", "name": "Desk", "description": "Desk"})

        reg = NodeTypeRegistry.from_graph_nodes([sec_node, req_node, li_node])
        mres = merge_nodes_batch(backend, nodes, reg)

        rels = [
            RelationshipRecord("Requirement", "req_1", "MarkdownSection", "sec::1", "EVIDENCED_BY", {"quote": "q1"}),
            RelationshipRecord("LineItem", "li_1", "MarkdownSection", "sec::1", "EVIDENCED_BY", {"quote": "q2"}),
        ]
        created = merge_relationships_batch(backend, rels, reg, mres.id_mapping)
        assert created == 2

        df = backend.execute_get_as_df(
            "MATCH (src)-[e:EVIDENCED_BY]->(ms:MarkdownSection) RETURN labels(src) AS lbl, e.quote AS quote",
            union=False,
        )
        assert len(df) == 2
        assert set(df["quote"].tolist()) == {"q1", "q2"}

    def test_conflicting_rel_property_types_raise_value_error(self) -> None:
        class NodeA(BaseModel):
            id: str

        class NodeB(BaseModel):
            id: str

        class NodeC(BaseModel):
            id: str

        na = GraphNode(node_class=NodeA, name_from="id", key_from="id")
        nb = GraphNode(node_class=NodeB, name_from="id", key_from="id")
        nc = GraphNode(node_class=NodeC, name_from="id", key_from="id")

        r1 = GraphRelation(from_node=na, to_node=nb, name="SHARED_REL", properties={"weight": float})
        r2 = GraphRelation(from_node=nc, to_node=nb, name="SHARED_REL", properties={"weight": int})

        backend = create_in_memory_backend()
        with pytest.raises(ValueError, match="Conflicting property type"):
            create_schema(backend, [na, nb, nc], [r1, r2])

    def test_incremental_single_pair_to_multi_pair_upgrade_preserves_edges(self) -> None:
        class Opportunity(BaseModel):
            opportunity_id: str
            name: str

        class Folder(BaseModel):
            folder_id: str
            name: str

        class RfqAnalysis(BaseModel):
            analysis_id: str
            report_type: str

        opp_n = GraphNode(node_class=Opportunity, name_from="name", key_from="opportunity_id")
        fol_n = GraphNode(node_class=Folder, name_from="name", key_from="folder_id")
        ana_n = GraphNode(node_class=RfqAnalysis, name_from="analysis_id", key_from="analysis_id")

        backend = create_in_memory_backend()
        # Step 1: legacy single-pair table (Folder -> RfqAnalysis)
        r_folder = GraphRelation(from_node=fol_n, to_node=ana_n, name="HAS_ANALYSIS")
        create_schema(backend, [opp_n, fol_n, ana_n], [r_folder])
        backend.execute(
            "CREATE (:Folder {folder_id: 'f1', name: 'f1'}), "
            "(:Opportunity {opportunity_id: 'alko', name: 'Alko'}), "
            "(:RfqAnalysis {analysis_id: 'a1', name: 'a1', report_type: 'rfq'})"
        )
        backend.execute("MATCH (f:Folder {folder_id: 'f1'}), (a:RfqAnalysis {analysis_id: 'a1'}) CREATE (f)-[:HAS_ANALYSIS]->(a)")

        # Step 2: upgrade schema to add (Opportunity -> RfqAnalysis)
        r_opp = GraphRelation(from_node=opp_n, to_node=ana_n, name="HAS_ANALYSIS")
        create_schema(backend, [opp_n, fol_n, ana_n], [r_folder, r_opp])
        backend.execute(
            "MATCH (o:Opportunity {opportunity_id: 'alko'}), (a:RfqAnalysis {analysis_id: 'a1'}) CREATE (o)-[:HAS_ANALYSIS]->(a)"
        )

        df = backend.execute_get_as_df("MATCH ()-[r:HAS_ANALYSIS]->() RETURN count(r) AS c", union=False)
        assert int(df.iloc[0]["c"]) == 2


# ---------------------------------------------------------------------------
# 2. JSON Columns, Extra Columns, Table Alias & ResolvedSchema Grounding
# ---------------------------------------------------------------------------


class TestJsonColumnsAndResolvedSchema:
    def test_json_fields_and_table_alias_roundtrip_in_ladybug(self) -> None:
        class DomainFact(BaseModel):
            name: str
            value: str

        class RequirementDTO(BaseModel):
            service_area_slug: str
            title_en: str
            facts: list[DomainFact] = Field(default_factory=list)

        req_node = GraphNode(
            node_class=RequirementDTO,
            table_name="Requirement",
            name_from="title_en",
            key_from="requirement_id",
            json_fields={"facts"},
            extra_columns={"opportunity_id": "STRING"},
            explicitly_defined=True,
        )
        schema = GraphSchema(nodes=[req_node], relations=[])
        backend = create_in_memory_backend()
        create_schema(backend, schema.nodes, schema.relations)

        nodes = NodeDataCollection()
        nodes.add(
            "Requirement",
            {
                "requirement_id": "alko_req_spoc",
                "opportunity_id": "alko",
                "service_area_slug": "spoc",
                "title_en": "Service Desk SPOC",
                "name": "Service Desk SPOC",
                "facts": [{"name": "sla", "value": "4h"}],
            },
        )
        reg = NodeTypeRegistry.from_graph_nodes(schema.nodes)
        merge_nodes_batch(backend, nodes, reg)

        df = backend.execute_get_as_df(
            "MATCH (r:Requirement {requirement_id: 'alko_req_spoc'}) RETURN r.facts AS facts, r.opportunity_id AS opp",
            union=False,
        )
        assert len(df) == 1
        assert df.iloc[0]["opp"] == "alko"
        parsed = json.loads(df.iloc[0]["facts"])
        assert parsed == [{"name": "sla", "value": "4h"}]

    def test_resolved_schema_preserves_ontology_and_enum_meanings(self, tmp_path: Path) -> None:
        class EquipType(StrEnum):
            SIGNAL = "SIGNAL"
            AIGUILLE = "AIGUILLE"

        class Equipement(BaseModel):
            id: str
            identifiant: str
            type: EquipType

        eq_node = GraphNode(node_class=Equipement, name_from="identifiant", key_from="id", explicitly_defined=True)

        class FakeEnumDoc:
            description = "Railway equipment subtype"
            values = {"SIGNAL": "Optical signal", "AIGUILLE": "Turnout switch"}
            meanings = {"SIGNAL": "railml:SignalIS", "AIGUILLE": "railml:SwitchIS"}
            aliases = {"AIGUILLE": ["Appareil de voie"]}

        class FakeSchemaDoc:
            classes = {"Equipement": "Trackside or interlocking asset"}
            fields = {"Equipement": {"identifiant": "Exact SNCF designator"}}
            enums = {"EquipType": FakeEnumDoc()}

        schema = GraphSchema(
            nodes=[eq_node],
            relations=[],
            documentation=FakeSchemaDoc(),
            ontology_grounding={
                "Equipement": {
                    "primary_curie": "railml:FunctionalInfrastructureEntity",
                    "subschema": "IS+IL",
                }
            },
        )
        resolved = ResolvedSchema.from_graph_schema(schema)
        md = resolved.to_markdown()
        assert "railml:FunctionalInfrastructureEntity" in md
        assert "subschema=IS+IL" in md
        assert "railml:SignalIS" in md
        assert "railml:SwitchIS" in md

        # JSON serialization round-trip preserves enums (with meanings) and ontology
        out_file = tmp_path / "resolved_schema.json"
        out_file.write_text(resolved.to_json_str(), encoding="utf-8")
        reloaded = ResolvedSchema.from_json_file(str(out_file))
        assert reloaded.nodes[0].ontology["primary_curie"] == "railml:FunctionalInfrastructureEntity"
        assert len(reloaded.enums) == 1
        sig_val = next(v for v in reloaded.enums[0].values if v.name == "SIGNAL")
        assert sig_val.meaning == "railml:SignalIS"

    def test_ekg_atos_legacy_p_edge_property_parity(self) -> None:
        """Verify legacy ekg-atos `p_*_` target fields still compile and merge onto edges."""

        class Partner(BaseModel):
            name: str
            p_role_: str | None = None

        class ReviewedDeal(BaseModel):
            id: str
            title: str
            partners: list[Partner] = Field(default_factory=list)

        deal_n = GraphNode(node_class=ReviewedDeal, name_from="title", key_from="id")
        partner_n = GraphNode(node_class=Partner, name_from="name", key_from="name")
        rel = GraphRelation(from_node=deal_n, to_node=partner_n, name="HAS_PARTNER")
        schema = GraphSchema(root_model_class=ReviewedDeal, nodes=[deal_n, partner_n], relations=[rel])

        backend = create_in_memory_backend()
        instance = ReviewedDeal(
            id="deal_1",
            title="Cloud Modernization",
            partners=[Partner(name="Microsoft", p_role_="Cloud Hyperscaler")],
        )
        create_graph(backend, instance, schema)

        df = backend.execute_get_as_df(
            "MATCH (d:ReviewedDeal)-[r:HAS_PARTNER]->(p:Partner) RETURN p.name AS pname, r.role AS role",
            union=False,
        )
        assert len(df) == 1
        assert df.iloc[0]["pname"] == "Microsoft"
        assert df.iloc[0]["role"] == "Cloud Hyperscaler"


# ---------------------------------------------------------------------------
# 3. Full LinkMLSchemaCompiler & LinkMLGraphFactory Tests (requires linkml)
# ---------------------------------------------------------------------------


def test_linkml_graph_factory_multi_view_edges_context_and_fusion(tmp_path: Path) -> None:
    pytest.importorskip("linkml")
    from genai_tk.extra.structured.linkml_contract import LinkMLContract

    from genai_graph.kg.factories.linkml_factory import IngestContext, LinkMLGraphFactory

    schema_yaml = tmp_path / "mini_kg.yaml"
    schema_yaml.write_text(
        """
id: https://example.org/mini_kg
name: mini_kg
imports:
  - linkml:types
default_prefix: ex
default_range: string
prefixes:
  ex: https://example.org/mini_kg/
  railml: http://ontology.railml.org/railml3#
  linkml: https://w3id.org/linkml/

enums:
  AssetKind:
    permissible_values:
      SIGNAL:
        meaning: railml:SignalIS
        annotations:
          railml_il_counterpart: railml:SignalIL
      SWITCH:
        meaning: railml:SwitchIS
      INCONNU:
        description: Unknown subtype

classes:
  CitationEdge:
    annotations:
      kg_role: edge
      kg_relation: EVIDENCED_BY
      kg_from_parent: true
      kg_to_slot: section_id
      kg_target: MarkdownSection
      kg_prop_map: "{verbatim_quote: quote}"
    attributes:
      section_id:
        required: true
      verbatim_quote:
        required: true

  FactKV:
    annotations:
      kg_role: json
    attributes:
      name:
        required: true
      value:
        required: true

  Asset:
    close_mappings:
      - railml:FunctionalInfrastructureEntity
    annotations:
      railml_subschema: IS+IL
      kg_merge_policy: prefer_specific_enum
      kg_name_template: "{type} {identifiant}"
      kg_context_links: |
        - context_key: opportunity_id
          column: opportunity_id
          from_external_node: Opportunity
          relation: HAS_ASSET
    attributes:
      id:
        identifier: true
        required: true
      identifiant:
        required: true
      type:
        range: AssetKind
        required: true
      track_ids:
        multivalued: true
        required: true
      facts:
        range: FactKV
        multivalued: true
        inlined_as_list: true
        required: false
        annotations:
          kg_storage: json
          kg_json_shape: kv_dict
      citations:
        range: CitationEdge
        multivalued: true
        inlined_as_list: true
        required: false

  SwitchPositionEdge:
    annotations:
      kg_role: edge
      kg_relation: REQUIRES_POS
      kg_from_slot: route_id
      kg_from_target: RouteItem
      kg_to_slot: asset_id
      kg_to_target: Asset
    attributes:
      id:
        required: true
      route_id:
        required: true
      asset_id:
        required: true
      position:
        required: true

  RouteItem:
    close_mappings:
      - railml:Route
    annotations:
      railml_subschema: IL
    attributes:
      id:
        identifier: true
        required: true
      identifiant:
        required: true
      entry_signal_id:
        annotations:
          kg_relation: ENTRY_SIGNAL
          kg_target: Asset

  ViewTopology:
    tree_root: true
    attributes:
      assets:
        range: Asset
        multivalued: true
        inlined_as_list: true

  ViewInterlocking:
    tree_root: true
    attributes:
      routes:
        range: RouteItem
        multivalued: true
        inlined_as_list: true
      assets:
        range: Asset
        multivalued: true
        inlined_as_list: true
      positions:
        range: SwitchPositionEdge
        multivalued: true
        inlined_as_list: true
""",
        encoding="utf-8",
    )

    contract = LinkMLContract(schema_yaml)
    code = contract.generate_pydantic_code()
    gen_mod = types.ModuleType("_test_mini_kg_gen")
    exec(compile(code, "<mini_kg_gen>", "exec"), gen_mod.__dict__)

    class Opportunity(BaseModel):
        opportunity_id: str
        name: str

    class MarkdownSection(BaseModel):
        section_id: str
        title: str

    opp_node = GraphNode(node_class=Opportunity, name_from="name", key_from="opportunity_id", external=True)
    sec_node = GraphNode(node_class=MarkdownSection, name_from="title", key_from="section_id", external=True)

    backend = create_in_memory_backend()
    create_schema(backend, [opp_node, sec_node], [])
    backend.execute("CREATE (:Opportunity {opportunity_id: 'alko', name: 'Alko Oy'})")
    backend.execute("CREATE (:MarkdownSection {section_id: 'sec::42', name: 'Signals', title: 'Signals'})")

    factory = LinkMLGraphFactory(
        schema_paths=[schema_yaml],
        generated_modules={"mini_kg": gen_mod},  # type: ignore[arg-type]
        external_nodes=[opp_node, sec_node],
        compute_embeddings=False,
    )

    v_topo = gen_mod.ViewTopology(
        assets=[
            gen_mod.Asset(
                id="ASSET_6807",
                identifiant="6807",
                type=gen_mod.AssetKind.INCONNU,
                track_ids=["VOIE_1"],
                facts=[gen_mod.FactKV(name="km", value="81.2")],
                citations=[gen_mod.CitationEdge(section_id="sec::42", verbatim_quote="Signal 6807 on track 1")],
            )
        ]
    )
    v_il = gen_mod.ViewInterlocking(
        routes=[gen_mod.RouteItem(id="ROUTE_1", identifiant="6807-6815", entry_signal_id="ASSET_6807")],
        assets=[
            gen_mod.Asset(id="ASSET_6807", identifiant="6807", type=gen_mod.AssetKind.SIGNAL, track_ids=[]),
            gen_mod.Asset(id="ASSET_6804a", identifiant="6804a", type=gen_mod.AssetKind.SWITCH, track_ids=[]),
        ],
        positions=[
            gen_mod.SwitchPositionEdge(id="P1", route_id="ROUTE_1", asset_id="ASSET_6804a", position="DROITE")
        ],
    )

    res = factory.ingest_models(
        backend,
        [v_topo, v_il],
        context=IngestContext(opportunity_id="alko"),
    )
    assert res.warnings == []

    # Check prefer_specific_enum + track_ids list union + railml ontology projection!
    df_asset = backend.execute_get_as_df(
        "MATCH (a:Asset {id: 'ASSET_6807'}) "
        "RETURN a.type AS t, a.track_ids AS tracks, a._ontology_curie AS curie, "
        "a._ontology_counterpart AS cp, a.facts AS facts",
        union=False,
    )
    assert len(df_asset) == 1
    assert df_asset.iloc[0]["t"] == "SIGNAL"
    assert list(df_asset.iloc[0]["tracks"]) == ["VOIE_1"]
    assert df_asset.iloc[0]["curie"] == "railml:SignalIS"
    assert df_asset.iloc[0]["cp"] == "railml:SignalIL"
    assert json.loads(df_asset.iloc[0]["facts"]) == {"km": "81.2"}

    # Check external context link + inline citation edge + reified binary edge + FK edge
    df_edges = backend.execute_get_as_df(
        "MATCH (o:Opportunity {opportunity_id: 'alko'})-[:HAS_ASSET]->(a:Asset {id: 'ASSET_6807'})"
        "-[e:EVIDENCED_BY]->(s:MarkdownSection {section_id: 'sec::42'}) RETURN e.quote AS quote",
        union=False,
    )
    assert len(df_edges) == 1
    assert df_edges.iloc[0]["quote"] == "Signal 6807 on track 1"

    df_pos = backend.execute_get_as_df(
        "MATCH (r:RouteItem {id: 'ROUTE_1'})-[p:REQUIRES_POS]->(sw:Asset {id: 'ASSET_6804a'}) "
        "RETURN p.position AS pos",
        union=False,
    )
    assert len(df_pos) == 1
    assert df_pos.iloc[0]["pos"] == "DROITE"
