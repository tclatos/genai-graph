"""Retrieval-grounded concept grounding reconciler.

Grounds free-text mentions stored on graph nodes against a reference LinkML
taxonomy (enum permissible values with ``meaning`` CURIEs plus, optionally,
classes). Grounding runs in deterministic tiers:

1. normalized exact lookup over labels/titles/aliases (score 1.0),
2. vector top-K retrieval when an embedder is available (injected directly or
   resolved from ``embeddings_id``),
3. bounded lexical fuzzy top-K retrieval (rapidfuzz WRatio) otherwise.

Mentions grounding at or above ``ground_threshold`` get ``_ontology_curie``
and ``grounding_score`` written on the node (columns are ensured via guarded
``ALTER TABLE ... ADD``); mentions below it emit scored ``CANDIDATE_CONCEPT``
edges toward the runtime ``GroundedConcept`` table for human review.

Example:
    ```python
    from genai_graph.kg.reconcile import ConceptGrounder, ConceptGrounderConfig

    grounder = ConceptGrounder(
        config=ConceptGrounderConfig(
            reference_schema="ontology/railml.enriched.yaml",
            pairs=[{"node_label": "UnresolvedObservation", "mention_field": "label"}],
        )
    )
    metrics = grounder.reconcile(backend, result)
    ```
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger
from pydantic import BaseModel, Field, PrivateAttr, model_validator

from genai_graph.kg.reconcile.registry import (
    RESOLUTION_EDGE_COLUMNS,
    extract_string_values,
    normalize_match_value,
)

if TYPE_CHECKING:
    from genai_graph.kg.backend import KgBackend
    from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

GroundingStatus = Literal["GROUNDED", "AMBIGUOUS", "CANDIDATES", "UNGROUNDED"]

_METRIC_KEYS = ("checked", "grounded", "ambiguous", "candidates", "ungrounded", "candidate_edges")


@dataclass
class ConceptEntry:
    """One groundable concept from the reference taxonomy."""

    curie: str
    label: str
    description: str
    texts: list[str]


@dataclass
class ConceptIndex:
    """Lookup structures built once from the reference schema."""

    entries: list[ConceptEntry] = field(default_factory=list)
    exact_map: dict[str, set[str]] = field(default_factory=dict)
    curie_to_entry: dict[str, ConceptEntry] = field(default_factory=dict)
    lexical_choices: list[str] = field(default_factory=list)
    lexical_owner: list[int] = field(default_factory=list)
    vectors: list[list[float]] | None = None


class ConceptGroundingPair(BaseModel):
    """Declarative (node label, mention field) grounding rule."""

    node_label: str
    mention_field: str
    node_pk: str = "id"
    curie_field: str = "_ontology_curie"
    score_field: str | None = "grounding_score"
    status_field: str | None = None


class ConceptGrounderConfig(BaseModel):
    """Declarative configuration for retrieval-based concept grounding."""

    kind: Literal["concept"] = "concept"
    name: str = "concept"
    reference_schema: str | Path
    pairs: list[ConceptGroundingPair] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=15)
    ground_threshold: float = 0.85
    candidate_threshold: float = 0.6
    include_classes: bool = True
    concept_label: str = "GroundedConcept"
    candidate_rel: str = "CANDIDATE_CONCEPT"
    embeddings_id: str | None = None

    @model_validator(mode="after")
    def _check_thresholds(self) -> ConceptGrounderConfig:
        if self.candidate_threshold > self.ground_threshold:
            raise ValueError("candidate_threshold must not exceed ground_threshold")
        return self


class GroundingCandidate(BaseModel):
    """A single concept proposal with its retrieval score and provenance."""

    curie: str
    label: str
    description: str = ""
    score: float
    method: str
    matched_on: str


class GroundingDecision(BaseModel):
    """Outcome of grounding one mention."""

    status: GroundingStatus
    grounded: GroundingCandidate | None = None
    candidates: list[GroundingCandidate] = Field(default_factory=list)


def _compact_to_curie(raw: str, sv: Any) -> str:
    """Compress a full URI to a CURIE when its base matches a declared schema prefix."""
    raw = raw.strip()
    if "://" not in raw:
        return raw
    prefix_pairs: list[tuple[str, str]] = []
    try:
        ns = sv.namespaces()
        for pfx in ns:
            val = str(ns[pfx] or "")
            if val:
                prefix_pairs.append((str(pfx), val))
    except Exception:
        pass
    default_pfx = str(sv.schema.default_prefix or "")
    schema_id = str(sv.schema.id or "")
    if default_pfx and schema_id and all(p != default_pfx for p, _ in prefix_pairs):
        prefix_pairs.append((default_pfx, schema_id))
    for pfx, base in sorted(prefix_pairs, key=lambda kv: -len(kv[1])):
        if raw.startswith(base) and len(raw) > len(base):
            return f"{pfx}:{raw[len(base) :]}"
    return raw


class ConceptGrounder(BaseModel):
    """Reconciler grounding mention columns onto a reference LinkML taxonomy."""

    config: ConceptGrounderConfig
    embedder: Callable[[list[str]], list[list[float]]] | None = None

    _index: ConceptIndex | None = PrivateAttr(default=None)
    _index_failed: bool = PrivateAttr(default=False)
    _resolved_embedder: Callable[[list[str]], list[list[float]]] | None = PrivateAttr(default=None)

    @property
    def name(self) -> str:
        return self.config.name

    def reconcile(self, backend: KgBackend, result: LinkMLIngestResult) -> dict[str, Any]:
        """Ground every configured mention column and write CURIEs and candidate edges.

        Args:
            backend: Connected graph backend holding the mention node tables.
            result: Ingest result of the current pipeline run (unused; the grounder
                operates on the persisted graph).

        Returns:
            Metrics namespaced under the grounder name, with per-pair breakdowns,
            aggregated counters, and the concept index size.
        """
        index = self._get_index()
        if index is None or not index.entries:
            return {self.name: {"error": "reference_index_empty"}}

        self._ensure_tables(backend)
        pair_metrics: dict[str, Any] = {}
        totals: dict[str, int] = dict.fromkeys(_METRIC_KEYS, 0)
        for pair in self.config.pairs:
            metrics = self._reconcile_pair(backend, pair)
            pair_metrics[f"{pair.node_label}.{pair.mention_field}"] = metrics
            for k in _METRIC_KEYS:
                totals[k] += int(metrics.get(k, 0))
        return {self.name: {"pairs": pair_metrics, "concepts": len(index.entries), **totals}}

    def ground(self, mention: str) -> GroundingDecision:
        """Ground a single mention text against the reference taxonomy."""
        index = self._get_index()
        if index is None:
            raise ValueError(f"reference schema could not be loaded: {self.config.reference_schema}")
        key = normalize_match_value(mention)
        if not key:
            return GroundingDecision(status="UNGROUNDED")

        exact = index.exact_map.get(key)
        if exact:
            hits = [index.curie_to_entry[c] for c in sorted(exact) if c in index.curie_to_entry]
            candidates = [
                GroundingCandidate(
                    curie=e.curie,
                    label=e.label,
                    description=e.description,
                    score=1.0,
                    method="ALIAS_EXACT",
                    matched_on="alias",
                )
                for e in hits
            ]
            if len(candidates) == 1:
                return GroundingDecision(status="GROUNDED", grounded=candidates[0])
            return GroundingDecision(status="AMBIGUOUS", candidates=candidates)

        scored = self._retrieve(mention, index)
        if scored and scored[0][1] >= self.config.ground_threshold:
            entry, score, matched_on = scored[0]
            return GroundingDecision(
                status="GROUNDED",
                grounded=GroundingCandidate(
                    curie=entry.curie,
                    label=entry.label,
                    description=entry.description,
                    score=score,
                    method="RETRIEVAL_GROUNDING",
                    matched_on=matched_on,
                ),
            )
        candidates = [
            GroundingCandidate(
                curie=entry.curie,
                label=entry.label,
                description=entry.description,
                score=score,
                method="RETRIEVAL_CANDIDATE",
                matched_on=matched_on,
            )
            for entry, score, matched_on in scored
            if score >= self.config.candidate_threshold
        ]
        if candidates:
            return GroundingDecision(status="CANDIDATES", candidates=candidates)
        return GroundingDecision(status="UNGROUNDED")

    def top_candidates(self, mention: str, k: int | None = None) -> list[GroundingCandidate]:
        """Return up to *k* ranked standard-concept candidates for *mention*.

        Suitable for two-stage extraction-time dynamic enum narrowing
        (e.g. synthesizing ``Literal[tuple(c.curie for c in cands)]``).
        """
        index = self._get_index()
        if index is None:
            raise ValueError(f"reference schema could not be loaded: {self.config.reference_schema}")
        limit = min(k, self.config.top_k) if k is not None else self.config.top_k
        key = normalize_match_value(mention)
        if not key or limit <= 0:
            return []
        exact = index.exact_map.get(key)
        if exact:
            hits = [index.curie_to_entry[c] for c in sorted(exact) if c in index.curie_to_entry]
            return [
                GroundingCandidate(
                    curie=e.curie,
                    label=e.label,
                    description=e.description,
                    score=1.0,
                    method="ALIAS_EXACT",
                    matched_on="alias",
                )
                for e in hits[:limit]
            ]
        scored = self._retrieve(mention, index)
        return [
            GroundingCandidate(
                curie=entry.curie,
                label=entry.label,
                description=entry.description,
                score=score,
                method=(
                    "RETRIEVAL_GROUNDING" if score >= self.config.ground_threshold else "RETRIEVAL_CANDIDATE"
                ),
                matched_on=matched_on,
            )
            for entry, score, matched_on in scored[:limit]
        ]

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _get_index(self) -> ConceptIndex | None:
        if self._index is None and not self._index_failed:
            self._index = self._build_index()
            self._index_failed = self._index is None
        return self._index

    def _build_index(self) -> ConceptIndex | None:
        try:
            from linkml_runtime.utils.schemaview import SchemaView

            sv = SchemaView(str(self.config.reference_schema))
        except Exception as exc:
            logger.warning(f"ConceptGrounder: reference schema load failed for {self.config.reference_schema}: {exc}")
            return None

        prefix = str(sv.schema.default_prefix or sv.schema.name or "ref")
        index = ConceptIndex()
        seen: set[str] = set()

        def _add(curie: str, label: str, description: str, texts: list[str]) -> None:
            curie = _compact_to_curie(curie, sv)
            if not curie or curie in seen:
                return
            seen.add(curie)
            entry = ConceptEntry(
                curie=curie,
                label=label or curie,
                description=description,
                texts=[t for t in texts if t and t.strip()],
            )
            index.entries.append(entry)
            index.curie_to_entry[curie] = entry

        for enum_name, enum_def in sv.all_enums().items():
            for pv_text, pv in (enum_def.permissible_values or {}).items():
                meaning = getattr(pv, "meaning", None)
                curie = str(meaning) if meaning else f"{prefix}:{enum_name}.{pv_text}"
                title = str(getattr(pv, "title", None) or "")
                description = str(getattr(pv, "description", None) or "")
                aliases = [str(a) for a in (getattr(pv, "aliases", None) or [])]
                _add(curie, title or str(pv_text), description, [str(pv_text), title, *aliases])

        if self.config.include_classes:
            for cls_name, cls_def in sv.all_classes().items():
                if cls_def.abstract or cls_def.mixin:
                    continue
                curie = str(cls_def.class_uri) if cls_def.class_uri else f"{prefix}:{cls_name}"
                title = str(cls_def.title or "")
                description = str(cls_def.description or "")
                aliases = [str(a) for a in (cls_def.aliases or [])]
                _add(curie, title or cls_name, description, [cls_name, title, *aliases])

        for idx, entry in enumerate(index.entries):
            for text in entry.texts:
                key = normalize_match_value(text)
                if key:
                    index.exact_map.setdefault(key, set()).add(entry.curie)
                index.lexical_choices.append(text)
                index.lexical_owner.append(idx)
            if entry.description:
                index.lexical_choices.append(entry.description)
                index.lexical_owner.append(idx)
        return index

    # ------------------------------------------------------------------
    # Retrieval tiers
    # ------------------------------------------------------------------

    def _get_embedder(self) -> Callable[[list[str]], list[list[float]]] | None:
        if self.embedder is not None:
            return self.embedder
        if self._resolved_embedder is None and self.config.embeddings_id:
            try:
                from genai_graph.kg.embeddings_handler import EmbeddingsHandler

                handler = EmbeddingsHandler(embeddings_id=self.config.embeddings_id)
                self._resolved_embedder = handler.compute_embeddings_batch
            except Exception as exc:
                logger.warning(f"ConceptGrounder: embedder init failed ({exc}); using lexical retrieval")
        return self._resolved_embedder

    def _retrieve(self, mention: str, index: ConceptIndex) -> list[tuple[ConceptEntry, float, str]]:
        embedder = self._get_embedder()
        if embedder is not None:
            try:
                return self._vector_retrieve(mention, index, embedder)
            except Exception as exc:
                logger.warning(f"ConceptGrounder: vector retrieval failed ({exc}); falling back to lexical")
        return self._lexical_retrieve(mention, index)

    def _vector_retrieve(
        self,
        mention: str,
        index: ConceptIndex,
        embedder: Callable[[list[str]], list[list[float]]],
    ) -> list[tuple[ConceptEntry, float, str]]:
        import numpy as np

        if index.vectors is None:
            index.vectors = embedder(["; ".join([*e.texts, e.description]).strip("; ") for e in index.entries])
        mat = np.asarray(index.vectors, dtype=float)
        query = np.asarray(embedder([mention])[0], dtype=float)
        query_norm = float(np.linalg.norm(query))
        if mat.size == 0 or query_norm == 0.0:
            return []
        mat_norms = np.linalg.norm(mat, axis=1)
        sims = (mat @ query) / np.where(mat_norms == 0.0, 1.0, mat_norms * query_norm)
        order = np.argsort(-sims)[: self.config.top_k]
        return [(index.entries[int(i)], float(sims[int(i)]), "vector") for i in order if float(sims[int(i)]) > 0.0]

    def _lexical_retrieve(self, mention: str, index: ConceptIndex) -> list[tuple[ConceptEntry, float, str]]:
        from rapidfuzz import fuzz, process

        hits = process.extract(mention, index.lexical_choices, scorer=fuzz.WRatio, limit=self.config.top_k * 3)
        best: dict[int, tuple[float, str]] = {}
        for choice, score, choice_idx in hits:
            owner = index.lexical_owner[int(choice_idx)]
            normalized = float(score) / 100.0
            previous = best.get(owner)
            if previous is None or normalized > previous[0]:
                best[owner] = (normalized, str(choice))
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[: self.config.top_k]
        return [(index.entries[owner], score, f"lexical:{matched}") for owner, (score, matched) in ranked]

    # ------------------------------------------------------------------
    # Graph writes
    # ------------------------------------------------------------------

    def _ensure_tables(self, backend: KgBackend) -> None:
        try:
            backend.execute(
                f"CREATE NODE TABLE IF NOT EXISTS {self.config.concept_label}"
                "(id STRING, label STRING, description STRING, PRIMARY KEY(id))"
            )
        except Exception as exc:
            logger.debug(f"ConceptGrounder: node DDL skipped for {self.config.concept_label}: {exc}")
        from_labels = sorted({pair.node_label for pair in self.config.pairs})
        from_to = ", ".join(f"FROM {label} TO {self.config.concept_label}" for label in from_labels)
        try:
            backend.execute(
                f"CREATE REL TABLE IF NOT EXISTS {self.config.candidate_rel}({from_to}, {RESOLUTION_EDGE_COLUMNS})"
            )
        except Exception as exc:
            logger.debug(f"ConceptGrounder: rel DDL skipped for {self.config.candidate_rel}: {exc}")

    def _ensure_columns(self, backend: KgBackend, pair: ConceptGroundingPair) -> None:
        declarations = [(pair.curie_field, "STRING")]
        if pair.score_field:
            declarations.append((pair.score_field, "DOUBLE"))
        if pair.status_field:
            declarations.append((pair.status_field, "STRING"))
        for column, column_type in declarations:
            try:
                backend.execute(f"ALTER TABLE {pair.node_label} ADD {column} {column_type}")
            except Exception:
                logger.debug(f"ConceptGrounder: column {pair.node_label}.{column} already present or not addable")

    def _reconcile_pair(self, backend: KgBackend, pair: ConceptGroundingPair) -> dict[str, Any]:
        metrics: dict[str, Any] = dict.fromkeys(_METRIC_KEYS, 0)
        query = (
            f"MATCH (o:{pair.node_label}) RETURN o.{pair.node_pk} AS pk, o.{pair.mention_field} AS mention "
            f"ORDER BY o.{pair.node_pk}"
        )
        try:
            df = backend.execute_get_as_df(query, union=False)
        except Exception as exc:
            logger.warning(f"ConceptGrounder: mention load failed for {pair.node_label}: {exc}")
            metrics["error"] = "mention_load_failed"
            return metrics
        if df is None or df.empty:
            return metrics

        self._ensure_columns(backend, pair)
        for row in df.to_dict("records"):
            pks = extract_string_values(row.get("pk"))
            mentions = extract_string_values(row.get("mention"))
            if not pks or not mentions:
                continue
            pk = pks[0]
            metrics["checked"] += 1
            decisions = [(m, self.ground(m)) for m in mentions]
            grounded_hits = {
                d.grounded.curie: d.grounded
                for _, d in decisions
                if d.status == "GROUNDED" and d.grounded is not None
            }
            has_ambiguous = any(d.status == "AMBIGUOUS" for _, d in decisions)
            if len(grounded_hits) == 1 and not has_ambiguous and all(d.status == "GROUNDED" for _, d in decisions):
                hit = next(iter(grounded_hits.values()))
                metrics["grounded"] += 1
                self._upsert_concept(backend, hit)
                self._write_node_fields(backend, pair, pk, curie=hit.curie, score=hit.score, status="GROUNDED")
            elif has_ambiguous or len(grounded_hits) > 1:
                metrics["ambiguous"] += 1
                edges = 0
                for m, d in decisions:
                    if d.status == "GROUNDED" and d.grounded is not None:
                        edges += self._write_candidates(backend, pair, pk, m, [d.grounded])
                    elif d.candidates:
                        edges += self._write_candidates(backend, pair, pk, m, d.candidates)
                metrics["candidate_edges"] += edges
                self._write_node_fields(backend, pair, pk, status="AMBIGUOUS")
            elif any(d.status == "CANDIDATES" or d.status == "GROUNDED" for _, d in decisions):
                metrics["candidates"] += 1
                edges = 0
                for m, d in decisions:
                    if d.status == "GROUNDED" and d.grounded is not None:
                        edges += self._write_candidates(backend, pair, pk, m, [d.grounded])
                    elif d.candidates:
                        edges += self._write_candidates(backend, pair, pk, m, d.candidates)
                metrics["candidate_edges"] += edges
                self._write_node_fields(backend, pair, pk, status="CANDIDATES")
            else:
                metrics["ungrounded"] += 1
                self._write_node_fields(backend, pair, pk, status="UNGROUNDED")
        return metrics

    def _upsert_concept(self, backend: KgBackend, candidate: GroundingCandidate) -> None:
        query = (
            f"MERGE (c:{self.config.concept_label} {{id: $curie}}) SET c.label = $label, c.description = $description"
        )
        try:
            backend.execute(
                query,
                {"curie": candidate.curie, "label": candidate.label, "description": candidate.description},
            )
        except Exception as exc:
            logger.debug(f"ConceptGrounder: concept upsert failed for {candidate.curie}: {exc}")

    def _write_candidates(
        self,
        backend: KgBackend,
        pair: ConceptGroundingPair,
        pk: str,
        mention: str,
        candidates: list[GroundingCandidate],
    ) -> int:
        written = 0
        for candidate in candidates:
            self._upsert_concept(backend, candidate)
            query = (
                f"MATCH (o:{pair.node_label} {{{pair.node_pk}: $opk}}), "
                f"(c:{self.config.concept_label} {{id: $curie}}) "
                f"MERGE (o)-[r:{self.config.candidate_rel}]->(c) "
                "SET r.label = $label, r.matched_on = $matched_on, r.method = $method, r.score = $score"
            )
            try:
                backend.execute(
                    query,
                    {
                        "opk": pk,
                        "curie": candidate.curie,
                        "label": mention,
                        "matched_on": candidate.matched_on,
                        "method": candidate.method,
                        "score": float(candidate.score),
                    },
                )
                written += 1
            except Exception as exc:
                logger.debug(f"ConceptGrounder: candidate edge write failed {pk}->{candidate.curie}: {exc}")
        return written

    def _write_node_fields(
        self,
        backend: KgBackend,
        pair: ConceptGroundingPair,
        pk: str,
        curie: str | None = None,
        score: float | None = None,
        status: str | None = None,
    ) -> None:
        sets: list[str] = []
        params: dict[str, Any] = {"opk": pk}
        if curie is not None and pair.curie_field:
            sets.append(f"o.{pair.curie_field} = $curie")
            params["curie"] = curie
        if score is not None and pair.score_field:
            sets.append(f"o.{pair.score_field} = $score")
            params["score"] = float(score)
        if status is not None and pair.status_field:
            sets.append(f"o.{pair.status_field} = $status")
            params["status"] = status
        if not sets:
            return
        query = f"MATCH (o:{pair.node_label} {{{pair.node_pk}: $opk}}) SET " + ", ".join(sets)
        try:
            backend.execute(query, params)
        except Exception as exc:
            logger.debug(f"ConceptGrounder: node field write failed for {pk}: {exc}")
