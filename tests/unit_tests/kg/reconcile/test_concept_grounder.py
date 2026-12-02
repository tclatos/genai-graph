"""Tests for the retrieval-grounded ConceptGrounder reconciler."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from genai_graph.kg.backend import KgBackend, create_in_memory_backend
from genai_graph.kg.reconcile import (
    ConceptGrounder,
    ConceptGrounderConfig,
    ConceptGroundingPair,
    build_reconciler,
    normalize_match_value,
)

pytest.importorskip("linkml_runtime")

REFERENCE_YAML = """
id: https://example.org/taxo
name: taxo
default_prefix: taxo
default_range: string
prefixes:
  taxo: http://example.org/taxo#
  rtm: http://ontology.railml.org/railml3#
imports:
  - linkml:types

enums:
  TrackKind:
    permissible_values:
      VOIE_PRINCIPALE:
        meaning: rtm:MainTrack
        title: Voie principale
        aliases:
          - voie principale
          - VP
      VOIE_DE_SERVICE:
        meaning: rtm:SidingTrack
        title: Voie de service
        aliases:
          - voie service
      VOIE_UNIQUE:
        meaning: rtm:SingleTrack
        title: Voie unique

classes:
  SignalIS:
    class_uri: rtm:SignalIS
    description: Railway signal infrastructure element
    aliases:
      - signal
      - semafor
"""

AMBIGUOUS_YAML = REFERENCE_YAML.replace(
    """      VOIE_DE_SERVICE:
        meaning: rtm:SidingTrack
        title: Voie de service
        aliases:
          - voie service""",
    """      VOIE_DE_SERVICE:
        meaning: rtm:SidingTrack
        title: Voie de service
        aliases:
          - voie service
          - voie""",
).replace(
    """      VOIE_UNIQUE:
        meaning: rtm:SingleTrack
        title: Voie unique""",
    """      VOIE_UNIQUE:
        meaning: rtm:SingleTrack
        title: Voie unique
        aliases:
          - voie""",
)


class _StubEmbedder:
    """Deterministic token-bag embedder; the vocabulary is fixed on the first call."""

    def __init__(self) -> None:
        self.vocab: list[str] | None = None

    def __call__(self, texts: list[str]) -> list[list[float]]:
        token_sets = [set(normalize_match_value(t).split()) for t in texts]
        if self.vocab is None:
            self.vocab = sorted({tok for toks in token_sets for tok in toks})
        return [[1.0 if tok in toks else 0.0 for tok in self.vocab] for toks in token_sets]


def _write_schema(tmp_path: Path, content: str, name: str = "taxo.yaml") -> Path:
    p = tmp_path / name
    p.write_text(content.strip() + "\n", encoding="utf-8")
    return p


def _grounder(schema: Path, *, embedder: _StubEmbedder | None = None, **overrides: object) -> ConceptGrounder:
    config_params: dict = {
        "reference_schema": schema,
        "pairs": [
            ConceptGroundingPair(
                node_label="UnresolvedObservation",
                mention_field="label",
                status_field="resolution_status",
            )
        ],
        "ground_threshold": 0.55,
        "candidate_threshold": 0.25,
    }
    config_params.update(overrides)
    return ConceptGrounder(config=ConceptGrounderConfig(**config_params), embedder=embedder)


def _make_db() -> KgBackend:
    backend = create_in_memory_backend()
    backend.execute("CREATE NODE TABLE UnresolvedObservation(id STRING, label STRING, PRIMARY KEY(id))")
    backend.execute("CREATE (:UnresolvedObservation {id: 'obs1', label: 'Voie principale'})")
    backend.execute("CREATE (:UnresolvedObservation {id: 'obs2', label: 'principale voie'})")
    backend.execute("CREATE (:UnresolvedObservation {id: 'obs3', label: 'signal lumineux'})")
    backend.execute("CREATE (:UnresolvedObservation {id: 'obs4', label: 'zzz inconnu xyz'})")
    return backend


class TestGroundTiers:
    def test_exact_alias_grounding(self, tmp_path: Path) -> None:
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML))
        decision = grounder.ground("VP")
        assert decision.status == "GROUNDED"
        assert decision.grounded is not None
        assert decision.grounded.curie == "rtm:MainTrack"
        assert decision.grounded.score == 1.0
        assert decision.grounded.method == "ALIAS_EXACT"

    def test_class_alias_grounding(self, tmp_path: Path) -> None:
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML))
        decision = grounder.ground("signal")
        assert decision.status == "GROUNDED"
        assert decision.grounded is not None
        assert decision.grounded.curie == "rtm:SignalIS"

    def test_ambiguous_alias_yields_candidates(self, tmp_path: Path) -> None:
        grounder = _grounder(_write_schema(tmp_path, AMBIGUOUS_YAML, name="ambiguous.yaml"))
        decision = grounder.ground("voie")
        assert decision.status == "AMBIGUOUS"
        assert decision.grounded is None
        assert {c.curie for c in decision.candidates} == {"rtm:SidingTrack", "rtm:SingleTrack"}
        assert all(c.score == 1.0 and c.method == "ALIAS_EXACT" for c in decision.candidates)

    def test_vector_retrieval_grounding(self, tmp_path: Path) -> None:
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML), embedder=_StubEmbedder())
        decision = grounder.ground("principale voie")
        assert decision.status == "GROUNDED"
        assert decision.grounded is not None
        assert decision.grounded.curie == "rtm:MainTrack"
        assert decision.grounded.method == "RETRIEVAL_GROUNDING"
        assert decision.grounded.matched_on == "vector"
        assert 0.55 <= decision.grounded.score <= 1.0

    def test_vector_candidates_below_ground_threshold(self, tmp_path: Path) -> None:
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML), embedder=_StubEmbedder())
        decision = grounder.ground("signal lumineux")
        assert decision.status == "CANDIDATES"
        assert [c.curie for c in decision.candidates] == ["rtm:SignalIS"]
        assert decision.candidates[0].method == "RETRIEVAL_CANDIDATE"
        assert decision.candidates[0].matched_on == "vector"

    def test_lexical_fallback_without_embedder(self, tmp_path: Path) -> None:
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML), ground_threshold=0.85, candidate_threshold=0.6)
        decision = grounder.ground("Voie principal")
        assert decision.status == "GROUNDED"
        assert decision.grounded is not None
        assert decision.grounded.curie == "rtm:MainTrack"
        assert decision.grounded.matched_on.startswith("lexical:")

        near = grounder.ground("signall")
        assert near.status in {"GROUNDED", "CANDIDATES"}
        involved = near.grounded.curie if near.status == "GROUNDED" else near.candidates[0].curie
        assert involved == "rtm:SignalIS"

    def test_ungrounded_below_all_thresholds(self, tmp_path: Path) -> None:
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML), ground_threshold=0.85, candidate_threshold=0.6)
        assert grounder.ground("zzz qqq").status == "UNGROUNDED"
        assert grounder.ground("!!!").status == "UNGROUNDED"

    def test_threshold_order_is_validated(self, tmp_path: Path) -> None:
        schema = _write_schema(tmp_path, REFERENCE_YAML)
        with pytest.raises(ValueError, match="candidate_threshold"):
            ConceptGrounderConfig(reference_schema=schema, ground_threshold=0.5, candidate_threshold=0.9)


class TestReconcile:
    def test_writes_curie_columns_and_candidate_edges(self, tmp_path: Path) -> None:
        from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

        backend = _make_db()
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML), embedder=_StubEmbedder())
        metrics = grounder.reconcile(backend, LinkMLIngestResult())["concept"]

        assert metrics["checked"] == 4
        assert metrics["grounded"] == 2
        assert metrics["candidates"] == 1
        assert metrics["ungrounded"] == 1
        assert metrics["ambiguous"] == 0
        assert metrics["candidate_edges"] == 1
        assert metrics["concepts"] == 4

        df = backend.execute_get_as_df(
            "MATCH (o:UnresolvedObservation) RETURN o.id AS id, o._ontology_curie AS curie, "
            "o.grounding_score AS score, o.resolution_status AS status ORDER BY o.id",
            union=False,
        )
        rows = {row["id"]: row for _, row in df.iterrows()}
        assert rows["obs1"]["curie"] == "rtm:MainTrack"
        assert rows["obs1"]["status"] == "GROUNDED"
        assert float(rows["obs1"]["score"]) == pytest.approx(1.0)
        assert rows["obs2"]["curie"] == "rtm:MainTrack"
        assert rows["obs2"]["status"] == "GROUNDED"
        assert pd.isna(rows["obs3"]["curie"]) or rows["obs3"]["curie"] == ""
        assert rows["obs3"]["status"] == "CANDIDATES"
        assert rows["obs4"]["status"] == "UNGROUNDED"

        df_edges = backend.execute_get_as_df(
            "MATCH (o:UnresolvedObservation)-[r:CANDIDATE_CONCEPT]->(c:GroundedConcept) "
            "RETURN o.id AS obs, c.id AS curie, r.method AS method, r.matched_on AS matched_on, r.label AS label",
            union=False,
        )
        assert len(df_edges) == 1
        assert df_edges.iloc[0]["obs"] == "obs3"
        assert df_edges.iloc[0]["curie"] == "rtm:SignalIS"
        assert df_edges.iloc[0]["method"] == "RETRIEVAL_CANDIDATE"
        assert df_edges.iloc[0]["label"] == "signal lumineux"

        df_concepts = backend.execute_get_as_df(
            "MATCH (c:GroundedConcept) RETURN c.id AS curie ORDER BY c.id", union=False
        )
        assert df_concepts["curie"].tolist() == ["rtm:MainTrack", "rtm:SignalIS"]

    def test_rerun_is_idempotent(self, tmp_path: Path) -> None:
        from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

        backend = _make_db()
        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML), embedder=_StubEmbedder())
        first = grounder.reconcile(backend, LinkMLIngestResult())["concept"]
        second = grounder.reconcile(backend, LinkMLIngestResult())["concept"]
        assert first == second

        df = backend.execute_get_as_df("MATCH ()-[r:CANDIDATE_CONCEPT]->() RETURN count(r) AS c", union=False)
        assert int(df.iloc[0]["c"]) == 1

    def test_missing_reference_schema_reports_error(self) -> None:
        from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

        grounder = ConceptGrounder(
            config=ConceptGrounderConfig(reference_schema="/nonexistent/taxo.yaml"),
        )
        metrics = grounder.reconcile(create_in_memory_backend(), LinkMLIngestResult())
        assert metrics["concept"] == {"error": "reference_index_empty"}
        with pytest.raises(ValueError, match="reference schema"):
            grounder.ground("anything")

    def test_missing_mention_table_reports_pair_error(self, tmp_path: Path) -> None:
        from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

        grounder = _grounder(_write_schema(tmp_path, REFERENCE_YAML))
        metrics = grounder.reconcile(create_in_memory_backend(), LinkMLIngestResult())["concept"]
        assert metrics["pairs"]["UnresolvedObservation.label"]["error"] == "mention_load_failed"
        assert metrics["checked"] == 0


class TestRegistration:
    def test_build_reconciler_materializes_config(self, tmp_path: Path) -> None:
        config = ConceptGrounderConfig(reference_schema=_write_schema(tmp_path, REFERENCE_YAML))
        reconciler = build_reconciler(config)
        assert isinstance(reconciler, ConceptGrounder)

    def test_factory_accepts_concept_dict_config(self, tmp_path: Path) -> None:
        from genai_graph.kg.factories.linkml_factory import LinkMLGraphFactory

        factory = LinkMLGraphFactory(
            reconcilers=[
                {
                    "kind": "concept",
                    "reference_schema": str(_write_schema(tmp_path, REFERENCE_YAML)),
                    "pairs": [{"node_label": "UnresolvedObservation", "mention_field": "label"}],
                }
            ]
        )
        assert isinstance(factory.reconcilers[0], ConceptGrounderConfig)
        assert factory.reconcilers[0].pairs[0].curie_field == "_ontology_curie"

    def test_null_mentions_skipped_and_top_candidates_supports_dynamic_literal(self, tmp_path: Path) -> None:
        from typing import Literal

        from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

        schema = _write_schema(tmp_path, REFERENCE_YAML)
        grounder = _grounder(schema, embedder=_StubEmbedder())

        cands = grounder.top_candidates("voie", k=2)
        assert 1 <= len(cands) <= 2
        dyn_literal = Literal[tuple(c.curie for c in cands)]  # type: ignore[valid-type]
        assert dyn_literal is not None

        backend = create_in_memory_backend()
        backend.execute("CREATE NODE TABLE UnresolvedObservation(id STRING, label STRING, PRIMARY KEY(id))")
        backend.execute("CREATE (:UnresolvedObservation {id: 'null1', label: NULL})")
        backend.execute("CREATE (:UnresolvedObservation {id: 'null2', label: NULL})")
        metrics = grounder.reconcile(backend, LinkMLIngestResult())["concept"]
        # NULL columns become NaN in pandas; must be skipped rather than grounded as 'nan'
        assert metrics["checked"] == 0
        assert metrics["grounded"] == 0

    def test_langchain_embeddings_instance_and_epistemic_schema_delegation(self, tmp_path: Path) -> None:
        """Verify LangChain Embeddings instance works directly and epistemic schema nodes pre-create tables cleanly."""
        from langchain_core.embeddings import Embeddings
        from pydantic import BaseModel

        from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult
        from genai_graph.kg.ingest.extract import create_schema
        from genai_graph.kg.schema import (
            GraphNode,
            create_candidate_concept_relation,
            create_grounded_concept_node,
        )

        class CustomEmbeddings(Embeddings):
            def __init__(self) -> None:
                self.stub = _StubEmbedder()

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return self.stub(texts)

            def embed_query(self, text: str) -> list[float]:
                return self.stub([text])[0]

        schema_file = _write_schema(tmp_path, REFERENCE_YAML)
        lc_embeddings = CustomEmbeddings()

        # Build grounder with LangChain Embeddings
        grounder = _grounder(schema_file, embedder=lc_embeddings)

        # Pre-create tables using GraphSchema delegation (create_grounded_concept_node + create_candidate_concept_relation)
        class Observation(BaseModel):
            id: str
            label: str
            _ontology_curie: str | None = None
            grounding_score: float | None = None
            resolution_status: str | None = None

        obs_node = GraphNode(
            node_class=Observation, table_name="UnresolvedObservation", key_from="id", name_from="label"
        )
        concept_node = create_grounded_concept_node("GroundedConcept")
        cand_rel = create_candidate_concept_relation(from_node=obs_node, to_node=concept_node)

        backend = create_in_memory_backend()
        create_schema(backend, [obs_node, concept_node], [cand_rel])

        # Insert test data
        backend.execute("CREATE (:UnresolvedObservation {id: 'o1', label: 'Voie principale'})")
        backend.execute("CREATE (:UnresolvedObservation {id: 'o2', label: 'signal lumineux'})")

        metrics = grounder.reconcile(backend, LinkMLIngestResult())["concept"]
        assert metrics["checked"] == 2
        assert metrics["grounded"] == 1
        assert metrics["candidates"] == 1

        df_concepts = backend.execute_get_as_df("MATCH (c:GroundedConcept) RETURN c.id AS id ORDER BY c.id")
        assert df_concepts["id"].tolist() == ["rtm:MainTrack", "rtm:SignalIS"]
