"""Tests for the declarative RegistryReconciler and factory reconciler composition."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from genai_graph.kg.backend import KgBackend, create_in_memory_backend
from genai_graph.kg.reconcile import (
    MatchField,
    RegistryPair,
    RegistryReconciler,
    RegistryReconcilerConfig,
    normalize_match_value,
)

pytest.importorskip("linkml")

from genai_graph.kg.factories.linkml_factory import LinkMLGraphFactory, LinkMLIngestResult


def _make_db() -> KgBackend:
    """Two-table registry DB with four observations covering all reconciliation outcomes."""
    backend = create_in_memory_backend()
    backend.execute("CREATE NODE TABLE Observation(id STRING, label STRING, status STRING, PRIMARY KEY(id))")
    backend.execute("CREATE NODE TABLE RegistryItem(id STRING, identifiant STRING, PRIMARY KEY(id))")
    backend.execute("CREATE NODE TABLE RegistryOther(id STRING, identifiant STRING, PRIMARY KEY(id))")
    backend.execute("CREATE (:Observation {id: 'obs1', label: 'SIGNAL_6807', status: 'PENDING'})")
    backend.execute("CREATE (:Observation {id: 'obs2', label: 'BV DREUX', status: 'PENDING'})")
    backend.execute("CREATE (:Observation {id: 'obs3', label: 'Inconnu 999', status: 'PENDING'})")
    backend.execute("CREATE (:Observation {id: 'obs4', label: 'pôle  AIGUILLE!', status: 'PENDING'})")
    backend.execute("CREATE (:RegistryItem {id: 'r1', identifiant: 'Signal 6807'})")
    backend.execute("CREATE (:RegistryItem {id: 'r2', identifiant: 'Bv-Dreux'})")
    backend.execute("CREATE (:RegistryItem {id: 'r4', identifiant: 'Pole Aiguille'})")
    backend.execute("CREATE (:RegistryOther {id: 'r3', identifiant: 'BV DREUX'})")
    return backend


def _make_pair(**overrides: object) -> RegistryPair:
    defaults: dict = {
        "observation_label": "Observation",
        "registry_labels": ["RegistryItem", "RegistryOther"],
        "match_fields": [MatchField(observation_field="label", registry_field="identifiant")],
        "status_field": "status",
    }
    defaults.update(overrides)
    return RegistryPair(**defaults)


def _reconciler(*pairs: RegistryPair) -> RegistryReconciler:
    return RegistryReconciler(config=RegistryReconcilerConfig(pairs=list(pairs)))


def test_epistemic_mixin_loads_lints_and_compiles() -> None:
    from genai_tk.extra.structured.linkml_contract import LinkMLContract
    from linkml_runtime.utils.schemaview import SchemaView

    from genai_graph.kg.factories.linkml_factory import LinkMLSchemaCompiler
    from genai_graph.kg.schema import epistemic_schema_path, validate_kg_annotations

    schema_path = epistemic_schema_path()
    sv = SchemaView(str(schema_path))
    assert {"SourceArtifact", "UnresolvedObservation", "ResolvedAs", "CandidateResolution"} <= set(sv.all_classes())

    lint_report = validate_kg_annotations(schema_path)
    assert lint_report.is_valid, lint_report.format_text()

    gen_mod = types.ModuleType("_test_epistemic_gen")
    exec(compile(LinkMLContract(schema_path).generate_pydantic_code(), "<epistemic_gen>", "exec"), gen_mod.__dict__)
    plan = LinkMLSchemaCompiler(schema_paths=[schema_path], generated_modules={"epistemic": gen_mod}).compile()
    labels = set(plan.nodes_by_label)
    assert {"SourceArtifact", "UnresolvedObservation"} <= labels
    # Resolution edge classes are runtime-materialized, never compiled to tables
    assert "ResolvedAs" not in labels
    assert "CandidateResolution" not in labels


def test_normalize_match_value_folds_case_accents_punctuation() -> None:
    assert normalize_match_value("SIGNAL_6807") == "signal 6807"
    assert normalize_match_value("pôle  AIGUILLE!") == "pole aiguille"
    assert normalize_match_value("Bv-Dreux") == normalize_match_value("BV DREUX")
    assert normalize_match_value(None) == ""


def test_unique_match_writes_resolved_edge_and_status() -> None:
    backend = _make_db()
    metrics = _reconciler(_make_pair()).reconcile(backend, LinkMLIngestResult())["registry"]

    assert metrics["checked"] == 4
    assert metrics["resolved"] == 2
    assert metrics["ambiguous"] == 1
    assert metrics["unmatched"] == 1
    assert metrics["resolved_edges"] == 2
    assert metrics["candidate_edges"] == 2

    df = backend.execute_get_as_df(
        "MATCH (o:Observation {id: 'obs1'})-[r:RESOLVED_AS]->(t:RegistryItem) "
        "RETURN t.id AS pk, r.label AS label, r.matched_on AS matched_on, r.method AS method, r.score AS score",
        union=False,
    )
    assert len(df) == 1
    assert df.iloc[0]["pk"] == "r1"
    assert df.iloc[0]["label"] == "SIGNAL_6807"
    assert df.iloc[0]["matched_on"] == "identifiant"
    assert df.iloc[0]["method"] == "REGISTRY_EXACT"
    assert float(df.iloc[0]["score"]) == pytest.approx(1.0)

    df_status = backend.execute_get_as_df(
        "MATCH (o:Observation) RETURN o.id AS id, o.status AS status ORDER BY o.id", union=False
    )
    statuses = dict(zip(df_status["id"].tolist(), df_status["status"].tolist(), strict=True))
    assert statuses == {"obs1": "RESOLVED", "obs2": "AMBIGUOUS", "obs3": "UNMATCHED", "obs4": "RESOLVED"}


def test_ambiguous_match_writes_candidate_edges_across_tables() -> None:
    backend = _make_db()
    _reconciler(_make_pair()).reconcile(backend, LinkMLIngestResult())

    df = backend.execute_get_as_df(
        "MATCH (o:Observation {id: 'obs2'})-[r:CANDIDATE_RESOLUTION]->(t) "
        "RETURN t.id AS pk, r.method AS method ORDER BY t.id",
        union=False,
    )
    assert df["pk"].tolist() == ["r2", "r3"]
    assert set(df["method"].tolist()) == {"REGISTRY_CANDIDATE"}

    df_none = backend.execute_get_as_df(
        "MATCH (o:Observation {id: 'obs2'})-[r:RESOLVED_AS]->(t) RETURN count(r) AS c", union=False
    )
    assert int(df_none.iloc[0]["c"]) == 0


def test_rerun_is_idempotent_via_merge() -> None:
    backend = _make_db()
    reconciler = _reconciler(_make_pair())
    first = reconciler.reconcile(backend, LinkMLIngestResult())["registry"]
    second = reconciler.reconcile(backend, LinkMLIngestResult())["registry"]
    assert first == second

    df = backend.execute_get_as_df("MATCH ()-[r:RESOLVED_AS]->() RETURN count(r) AS c", union=False)
    assert int(df.iloc[0]["c"]) == 2
    df_cand = backend.execute_get_as_df("MATCH ()-[r:CANDIDATE_RESOLUTION]->() RETURN count(r) AS c", union=False)
    assert int(df_cand.iloc[0]["c"]) == 2


def test_missing_tables_report_pair_error_without_crashing() -> None:
    backend = _make_db()
    metrics = _reconciler(_make_pair(observation_label="Ghost")).reconcile(backend, LinkMLIngestResult())["registry"]
    pair_metrics = metrics["pairs"]["Ghost->RegistryItem+RegistryOther"]
    assert pair_metrics["error"] == "observation_load_failed"
    assert metrics["checked"] == 0


def test_status_field_is_optional() -> None:
    backend = _make_db()
    metrics = _reconciler(_make_pair(status_field=None)).reconcile(backend, LinkMLIngestResult())["registry"]
    assert metrics["resolved"] == 2
    df = backend.execute_get_as_df("MATCH (o:Observation {id: 'obs1'}) RETURN o.status AS status", union=False)
    assert df.iloc[0]["status"] == "PENDING"


def test_factory_composes_configured_reconcilers_and_extra_hook(tmp_path: Path) -> None:
    from genai_tk.extra.structured.linkml_contract import LinkMLContract

    schema_yaml = tmp_path / "reg_test.yaml"
    schema_yaml.write_text(
        """
id: https://example.org/reg_test
name: reg_test
imports:
  - linkml:types
default_prefix: ex
default_range: string
prefixes:
  ex: https://example.org/reg_test/

classes:
  RegistryItem:
    annotations:
      kg_key_from: id
      kg_name_from: identifiant
    attributes:
      id:
        identifier: true
        required: true
      identifiant:
        required: true

  RegistryView:
    tree_root: true
    attributes:
      items:
        range: RegistryItem
        multivalued: true
        inlined_as_list: true
""",
        encoding="utf-8",
    )
    contract = LinkMLContract(schema_yaml)
    code = contract.generate_pydantic_code()
    gen_mod = types.ModuleType("_test_reg_gen")
    exec(compile(code, "<reg_gen>", "exec"), gen_mod.__dict__)

    class _ExtraFactory(LinkMLGraphFactory):
        def reconcile_graph_extra(self, backend: KgBackend, result: LinkMLIngestResult) -> dict:
            return {"extra_probe": f"nodes={result.total_nodes}"}

    backend = create_in_memory_backend()
    backend.execute("CREATE NODE TABLE Observation(id STRING, label STRING, status STRING, PRIMARY KEY(id))")
    backend.execute("CREATE (:Observation {id: 'obs1', label: 'signal-6807', status: 'PENDING'})")

    factory = _ExtraFactory(
        schema_paths=[schema_yaml],
        generated_modules={"reg_test": gen_mod},  # type: ignore[arg-type]
        compute_embeddings=False,
        reconcilers=[
            {
                "kind": "registry",
                "pairs": [
                    {
                        "observation_label": "Observation",
                        "registry_labels": ["RegistryItem"],
                        "match_fields": [{"observation_field": "label", "registry_field": "identifiant"}],
                        "status_field": "status",
                    }
                ],
            }
        ],
    )

    view = gen_mod.RegistryView(items=[gen_mod.RegistryItem(id="r1", identifiant="Signal 6807")])
    res = factory.ingest_models(backend, [view])

    assert res.reconciliation_metrics["registry"]["resolved"] == 1
    assert res.reconciliation_metrics["extra_probe"] == "nodes=1"

    df = backend.execute_get_as_df(
        "MATCH (o:Observation {id: 'obs1'})-[r:RESOLVED_AS]->(t:RegistryItem {id: 'r1'}) RETURN r.score AS s",
        union=False,
    )
    assert len(df) == 1


def test_null_nan_fields_do_not_falsely_match_and_list_fields_resolve() -> None:
    assert normalize_match_value(float("nan")) == ""

    backend = create_in_memory_backend()
    backend.execute(
        "CREATE NODE TABLE MultiObs(id STRING, kind STRING, raw_labels STRING[], alias STRING, PRIMARY KEY(id))"
    )
    backend.execute(
        "CREATE NODE TABLE MultiReg(id STRING, state STRING, codes STRING[], alias STRING, PRIMARY KEY(id))"
    )
    # Both obs_null and reg_null have alias = NULL -> pandas yields NaN -> must NOT match as 'nan'!
    backend.execute("CREATE (:MultiObs {id: 'obs_null', kind: 'OBJ', raw_labels: [], alias: NULL})")
    backend.execute("CREATE (:MultiObs {id: 'obs_list', kind: 'OBJ', raw_labels: ['unknown', 'ZEP-2805'], alias: NULL})")
    backend.execute("CREATE (:MultiObs {id: 'obs_skip', kind: 'OTHER', raw_labels: ['ZEP-2805'], alias: NULL})")
    backend.execute("CREATE (:MultiReg {id: 'reg_null', state: 'ACTIVE', codes: ['9999'], alias: NULL})")
    backend.execute("CREATE (:MultiReg {id: 'reg_ok', state: 'ACTIVE', codes: ['zep 2805', '2805'], alias: NULL})")
    backend.execute("CREATE (:MultiReg {id: 'reg_ignored', state: 'DRAFT', codes: ['zep 2805'], alias: NULL})")

    pair = RegistryPair(
        observation_label="MultiObs",
        registry_labels=["MultiReg"],
        observation_where="o.kind = 'OBJ'",
        registry_where="r.state = 'ACTIVE'",
        match_fields=[
            MatchField(observation_field="raw_labels", registry_field="codes"),
            MatchField(observation_field="alias", registry_field="alias"),
        ],
    )
    metrics = _reconciler(pair).reconcile(backend, LinkMLIngestResult())["registry"]
    assert metrics["checked"] == 2  # obs_skip excluded by observation_where
    assert metrics["resolved"] == 1  # obs_list -> reg_ok (reg_ignored excluded by registry_where)
    assert metrics["unmatched"] == 1  # obs_null stays unmatched (no NaN=='nan' false positive)

    df = backend.execute_get_as_df(
        "MATCH (o:MultiObs {id: 'obs_list'})-[r:RESOLVED_AS]->(t:MultiReg) RETURN t.id AS tid, r.label AS lbl",
        union=False,
    )
    assert len(df) == 1
    assert df.iloc[0]["tid"] == "reg_ok"
    assert df.iloc[0]["lbl"] == "ZEP-2805"

