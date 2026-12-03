"""Retrieval-grounded concept grounding reconciler.

Grounds free-text mentions stored on graph nodes against a reference LinkML
taxonomy (enum permissible values with ``meaning`` CURIEs plus, optionally,
classes). Grounding runs in deterministic tiers:

1. normalized exact lookup over labels/titles/aliases (score 1.0),
2. vector top-K retrieval when an embedder is available (injected directly or
   resolved from ``embeddings_id``),
3. bounded lexical fuzzy top-K retrieval (rapidfuzz WRatio) otherwise,
2.5. fast System 1 Decision Model arbitration (Choice primitive) using structured
   node/graph context to resolve ambiguous homonyms and promote sub-threshold
   retrieval candidates (>= decision_threshold, default 0.85).

Mentions grounding at or above ``ground_threshold`` (or promoted by Decision Model)
get ``_ontology_curie`` and ``grounding_score`` written on the node (columns are
ensured via guarded ``ALTER TABLE ... ADD``); mentions below it emit scored
``CANDIDATE_CONCEPT`` edges toward the runtime ``GroundedConcept`` table for human
review, retaining calibrated decision probabilities.

Example:
    ```python
    from genai_graph.kg.reconcile import ConceptGrounder, ConceptGrounderConfig

    grounder = ConceptGrounder(
        config=ConceptGrounderConfig(
            reference_schema="ontology/railml.enriched.yaml",
            pairs=[{"node_label": "UnresolvedObservation", "mention_field": "label"}],
            decision_model_id="default",
        )
    )
    metrics = grounder.reconcile(backend, result)
    ```
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from genai_graph.kg.reconcile.registry import (
    RESOLUTION_EDGE_COLUMNS,
    extract_string_values,
    normalize_match_value,
)

if TYPE_CHECKING:
    from genai_graph.kg.backend import KgBackend
    from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

GroundingStatus = Literal["GROUNDED", "AMBIGUOUS", "CANDIDATES", "UNGROUNDED"]

_METRIC_KEYS = (
    "checked",
    "grounded",
    "ambiguous",
    "candidates",
    "ungrounded",
    "candidate_edges",
    "decision_model_invocations",
    "decision_model_grounded",
)


class CallableEmbeddingsAdapter(Embeddings):
    """Adapter wrapping a Callable[[list[str]], list[list[float]]] into a LangChain Embeddings instance."""

    def __init__(self, embed_fn: Callable[[list[str]], list[list[float]]]) -> None:
        self._embed_fn = embed_fn

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_fn(texts)

    def embed_query(self, text: str) -> list[float]:
        res = self._embed_fn([text])
        return res[0] if res else []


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
    vector_store: InMemoryVectorStore | None = None


class ConceptGroundingPair(BaseModel):
    """Declarative (node label, mention field) grounding rule."""

    node_label: str
    mention_field: str
    node_pk: str = "id"
    curie_field: str = "_ontology_curie"
    score_field: str | None = "grounding_score"
    status_field: str | None = None
    context_fields: list[str] = Field(default_factory=list)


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
    decision_model_id: str | None = None
    decision_threshold: float = 0.85
    decision_top_k: int = Field(default=5, ge=1, le=15)
    decision_instructions: str | None = None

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

    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: ConceptGrounderConfig
    embedder: Callable[[list[str]], list[list[float]]] | Embeddings | None = None
    decision_model: Any | None = None

    _index: ConceptIndex | None = PrivateAttr(default=None)
    _index_failed: bool = PrivateAttr(default=False)
    _resolved_embeddings: Embeddings | None = PrivateAttr(default=None)
    _resolved_decision_model: Any | None = PrivateAttr(default=None)
    _decision_invocations: int = PrivateAttr(default=0)
    _decision_grounded: int = PrivateAttr(default=0)

    @property
    def _resolved_embedder(self) -> Callable[[list[str]], list[list[float]]] | None:
        embs = self._get_embeddings()
        return embs.embed_documents if embs is not None else None

    @property
    def name(self) -> str:
        return self.config.name

    def _get_decision_model(self) -> Any | None:
        """Resolve a BaseDecisionModel from injected decision_model or config.decision_model_id."""
        if self._resolved_decision_model is not None:
            return self._resolved_decision_model
        if self.decision_model is not None:
            if isinstance(self.decision_model, str):
                try:
                    from genai_tk.core.factories.decision_model_factory import get_decision_model

                    self._resolved_decision_model = get_decision_model(self.decision_model)
                except Exception as exc:
                    logger.warning(f"ConceptGrounder: decision model init failed for '{self.decision_model}': {exc}")
            else:
                self._resolved_decision_model = self.decision_model
            return self._resolved_decision_model
        if self.config.decision_model_id:
            try:
                from genai_tk.core.factories.decision_model_factory import get_decision_model

                self._resolved_decision_model = get_decision_model(self.config.decision_model_id)
            except Exception as exc:
                logger.warning(
                    f"ConceptGrounder: decision model init failed for '{self.config.decision_model_id}': {exc}"
                )
        return self._resolved_decision_model

    def _arbitrate_with_decision_model(
        self,
        mention: str,
        candidates: list[GroundingCandidate],
        context: Any,
        dm: Any,
        original_status: GroundingStatus = "CANDIDATES",
    ) -> GroundingDecision | None:
        """Arbitrate between candidate concepts using a System 1 Decision Model with the Choice primitive."""
        if not candidates or dm is None:
            return None

        try:
            from genai_tk.core.decision_models.types import Choice, ChoiceAnswer, ClassifierRequest
        except ImportError as exc:
            logger.warning(f"ConceptGrounder: decision model types unavailable ({exc})")
            return None

        seen_curies: set[str] = set()
        cands_subset: list[GroundingCandidate] = []
        for c in candidates:
            if c.curie not in seen_curies:
                seen_curies.add(c.curie)
                cands_subset.append(c)
            if len(cands_subset) >= self.config.decision_top_k:
                break

        if not cands_subset:
            return None

        criteria: dict[str, Any] = {}
        for cand in cands_subset:
            desc = (cand.description or "").strip()
            lbl = (cand.label or "").strip()
            if desc and desc != lbl:
                criteria[cand.curie] = f"{lbl}: {desc}"
            elif cand.curie and "." in cand.curie:
                criteria[cand.curie] = f"{lbl} ({cand.curie})"
            else:
                criteria[cand.curie] = lbl or cand.curie

        instructions = (
            self.config.decision_instructions
            or f"Given the domain and engineering context, which standard ontology concept best classifies the mention '{mention}'?"
        )

        state: dict[str, Any] = {"mention": mention}
        if context is not None:
            if isinstance(context, dict):
                state["context"] = {k: v for k, v in context.items() if v is not None}
            else:
                state["context"] = str(context)

        request = ClassifierRequest(
            state=state,
            questions={
                "concept_arbitration": Choice(
                    instructions=instructions,
                    criteria=criteria,
                )
            },
        )

        try:
            response = dm.invoke(request)
            self._decision_invocations += 1
        except Exception as exc:
            logger.warning(f"ConceptGrounder: decision model invocation failed for '{mention}': {exc}")
            return None

        ans = response.answers.get("concept_arbitration")
        if not isinstance(ans, ChoiceAnswer):
            return None

        selected_curie = str(ans.choice)
        confidence = float(ans.confidence)
        probabilities = {str(k): float(v) for k, v in (ans.probabilities or {}).items()}
        prob = probabilities.get(selected_curie, confidence)

        cand_map = {c.curie: c for c in cands_subset}
        chosen = cand_map.get(selected_curie)

        if prob >= self.config.decision_threshold and chosen is not None:
            self._decision_grounded += 1
            grounded = GroundingCandidate(
                curie=chosen.curie,
                label=chosen.label,
                description=chosen.description,
                score=prob,
                method="DECISION_MODEL_CHOICE",
                matched_on=f"decision_model:{selected_curie}",
            )
            return GroundingDecision(status="GROUNDED", grounded=grounded)

        # Below threshold: retain candidates with calibrated decision probabilities for human curation
        updated_cands: list[GroundingCandidate] = []
        for c in candidates:
            p = probabilities.get(c.curie)
            updated_cands.append(
                GroundingCandidate(
                    curie=c.curie,
                    label=c.label,
                    description=c.description,
                    score=float(p) if p is not None else c.score,
                    method="DECISION_MODEL_CANDIDATE" if p is not None else c.method,
                    matched_on=c.matched_on,
                )
            )
        updated_cands.sort(key=lambda c: -c.score)
        target_status: GroundingStatus = "AMBIGUOUS" if original_status == "AMBIGUOUS" else "CANDIDATES"
        return GroundingDecision(status=target_status, candidates=updated_cands)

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

    def ground(self, mention: str, context: dict[str, Any] | str | None = None) -> GroundingDecision:
        """Ground a single mention text against the reference taxonomy.

        Args:
            mention: Raw string to ground (e.g. from an entity label or text slot).
            context: Optional structured dictionary or string providing engineering
                context (e.g. neighboring node attributes, document name, etc.)
                to condition System 1 Decision Model arbitration.

        Returns:
            GroundingDecision with status, grounded candidate (if resolved), or candidates.
        """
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

            # Ambiguous exact alias matches: let Tier 2.5 Decision Model arbitrate if available
            dm = self._get_decision_model()
            if dm is not None:
                dm_decision = self._arbitrate_with_decision_model(
                    mention, candidates, context, dm, original_status="AMBIGUOUS"
                )
                if dm_decision is not None:
                    return dm_decision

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
            # Sub-threshold retrieval candidates: let Tier 2.5 Decision Model arbitrate if available
            dm = self._get_decision_model()
            if dm is not None:
                dm_decision = self._arbitrate_with_decision_model(
                    mention, candidates, context, dm, original_status="CANDIDATES"
                )
                if dm_decision is not None:
                    return dm_decision

            return GroundingDecision(status="CANDIDATES", candidates=candidates)
        return GroundingDecision(status="UNGROUNDED")

    def top_candidates(
        self,
        mention: str,
        k: int | None = None,
        context: dict[str, Any] | str | None = None,
    ) -> list[GroundingCandidate]:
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
            cands = [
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
            if len(cands) > 1 and context is not None:
                dm = self._get_decision_model()
                if dm is not None:
                    dm_decision = self._arbitrate_with_decision_model(
                        mention, cands, context, dm, original_status="AMBIGUOUS"
                    )
                    if dm_decision is not None:
                        if dm_decision.grounded is not None:
                            return [dm_decision.grounded]
                        return dm_decision.candidates[:limit]
            return cands[:limit]
        scored = self._retrieve(mention, index)
        retrieval_cands = [
            GroundingCandidate(
                curie=entry.curie,
                label=entry.label,
                description=entry.description,
                score=score,
                method=("RETRIEVAL_GROUNDING" if score >= self.config.ground_threshold else "RETRIEVAL_CANDIDATE"),
                matched_on=matched_on,
            )
            for entry, score, matched_on in scored
        ]
        if retrieval_cands and context is not None:
            dm = self._get_decision_model()
            if dm is not None:
                dm_decision = self._arbitrate_with_decision_model(
                    mention, retrieval_cands, context, dm, original_status="CANDIDATES"
                )
                if dm_decision is not None:
                    if dm_decision.grounded is not None:
                        other_cands = [c for c in dm_decision.candidates if c.curie != dm_decision.grounded.curie]
                        return [dm_decision.grounded, *other_cands][:limit]
                    return dm_decision.candidates[:limit]
        return retrieval_cands[:limit]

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

    def _get_embeddings(self) -> Embeddings | None:
        """Resolve a LangChain Embeddings instance from injected embedder or genai-tk embeddings factory."""
        if self._resolved_embeddings is not None:
            return self._resolved_embeddings
        if self.embedder is not None:
            if isinstance(self.embedder, Embeddings):
                self._resolved_embeddings = self.embedder
            else:
                self._resolved_embeddings = CallableEmbeddingsAdapter(self.embedder)
            return self._resolved_embeddings
        if self.config.embeddings_id:
            try:
                from genai_tk.core.factories.embeddings_factory import get_embeddings

                self._resolved_embeddings = get_embeddings(
                    embeddings=self.config.embeddings_id,
                    cache_embeddings=True,
                )
            except Exception as exc:
                logger.warning(f"ConceptGrounder: embeddings init failed ({exc}); using lexical retrieval")
        return self._resolved_embeddings

    def _get_embedder(self) -> Callable[[list[str]], list[list[float]]] | None:
        """Backward-compatible callable embedder getter."""
        embs = self._get_embeddings()
        return embs.embed_documents if embs is not None else None

    def _retrieve(self, mention: str, index: ConceptIndex) -> list[tuple[ConceptEntry, float, str]]:
        embeddings = self._get_embeddings()
        if embeddings is not None:
            try:
                return self._vector_retrieve(mention, index, embeddings)
            except Exception as exc:
                logger.warning(f"ConceptGrounder: vector retrieval failed ({exc}); falling back to lexical")
        return self._lexical_retrieve(mention, index)

    def _vector_retrieve(
        self,
        mention: str,
        index: ConceptIndex,
        embeddings: Embeddings,
    ) -> list[tuple[ConceptEntry, float, str]]:
        """Top-K semantic retrieval using LangChain InMemoryVectorStore."""
        if not index.entries:
            return []

        if index.vector_store is None:
            docs = [
                Document(
                    id=e.curie,
                    page_content="; ".join([*e.texts, e.description]).strip("; "),
                    metadata={"curie": e.curie},
                )
                for e in index.entries
            ]
            index.vector_store = InMemoryVectorStore.from_documents(docs, embedding=embeddings)

        # Check for zero / empty vector to prevent cosine similarity zero-division NaN in InMemoryVectorStore
        query_vec = embeddings.embed_query(mention)
        if not query_vec or not any(query_vec):
            return []

        try:
            hits = index.vector_store.similarity_search_with_score_by_vector(query_vec, k=self.config.top_k)
        except Exception as exc:
            logger.debug(f"ConceptGrounder: vector search failed ({exc})")
            return []

        out: list[tuple[ConceptEntry, float, str]] = []
        for doc, score in hits:
            curie = str(doc.metadata.get("curie", doc.id))
            if score > 0.0 and curie in index.curie_to_entry:
                out.append((index.curie_to_entry[curie], float(score), "vector"))
        return out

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
    # Graph writes & Batch Delegation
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
        extra_fields = [f for f in pair.context_fields if f not in (pair.node_pk, pair.mention_field)]
        extra_select = "".join(f", o.{f} AS {f}" for f in extra_fields)
        query = (
            f"MATCH (o:{pair.node_label}) RETURN o.{pair.node_pk} AS pk, o.{pair.mention_field} AS mention{extra_select} "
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

        concepts_to_upsert: dict[str, GroundingCandidate] = {}
        candidate_edges: list[dict[str, Any]] = []
        node_updates: list[dict[str, Any]] = []
        start_invocations = self._decision_invocations
        start_grounded = self._decision_grounded

        for row in df.to_dict("records"):
            pks = extract_string_values(row.get("pk"))
            mentions = extract_string_values(row.get("mention"))
            if not pks or not mentions:
                continue
            pk = pks[0]
            context: dict[str, Any] = {}
            for f in extra_fields:
                val = row.get(f)
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    context[f] = val

            metrics["checked"] += 1
            decisions = [(m, self.ground(m, context=context)) for m in mentions]
            grounded_hits = {
                d.grounded.curie: d.grounded for _, d in decisions if d.status == "GROUNDED" and d.grounded is not None
            }
            has_ambiguous = any(d.status == "AMBIGUOUS" for _, d in decisions)
            if len(grounded_hits) == 1 and not has_ambiguous and all(d.status == "GROUNDED" for _, d in decisions):
                hit = next(iter(grounded_hits.values()))
                metrics["grounded"] += 1
                concepts_to_upsert[hit.curie] = hit
                node_updates.append({"opk": pk, "curie": hit.curie, "score": hit.score, "status": "GROUNDED"})
            elif has_ambiguous or len(grounded_hits) > 1:
                metrics["ambiguous"] += 1
                edges = 0
                for m, d in decisions:
                    cands = [d.grounded] if (d.status == "GROUNDED" and d.grounded is not None) else d.candidates
                    for cand in cands:
                        concepts_to_upsert[cand.curie] = cand
                        candidate_edges.append(
                            {
                                "opk": pk,
                                "curie": cand.curie,
                                "label": m,
                                "matched_on": cand.matched_on,
                                "method": cand.method,
                                "score": float(cand.score),
                            }
                        )
                        edges += 1
                metrics["candidate_edges"] += edges
                node_updates.append({"opk": pk, "status": "AMBIGUOUS"})
            elif any(d.status == "CANDIDATES" or d.status == "GROUNDED" for _, d in decisions):
                metrics["candidates"] += 1
                edges = 0
                for m, d in decisions:
                    cands = [d.grounded] if (d.status == "GROUNDED" and d.grounded is not None) else d.candidates
                    for cand in cands:
                        concepts_to_upsert[cand.curie] = cand
                        candidate_edges.append(
                            {
                                "opk": pk,
                                "curie": cand.curie,
                                "label": m,
                                "matched_on": cand.matched_on,
                                "method": cand.method,
                                "score": float(cand.score),
                            }
                        )
                        edges += 1
                metrics["candidate_edges"] += edges
                node_updates.append({"opk": pk, "status": "CANDIDATES"})
            else:
                metrics["ungrounded"] += 1
                node_updates.append({"opk": pk, "status": "UNGROUNDED"})

        metrics["decision_model_invocations"] = self._decision_invocations - start_invocations
        metrics["decision_model_grounded"] = self._decision_grounded - start_grounded

        # Flush batched operations
        self._batch_upsert_concepts(backend, list(concepts_to_upsert.values()))
        self._batch_write_candidates(backend, pair, candidate_edges)
        self._batch_write_node_fields(backend, pair, node_updates)

        return metrics

    def _batch_upsert_concepts(self, backend: KgBackend, candidates: list[GroundingCandidate]) -> None:
        """Upsert GroundedConcept nodes in a single batched query."""
        if not candidates:
            return
        batch = [{"curie": c.curie, "label": c.label, "description": c.description} for c in candidates]
        query = (
            f"UNWIND $batch AS item MERGE (c:{self.config.concept_label} {{id: item.curie}}) "
            "SET c.label = item.label, c.description = item.description"
        )
        try:
            backend.execute(query, {"batch": batch})
        except Exception as exc:
            logger.debug(f"ConceptGrounder: batch concept upsert failed ({exc}); falling back to sequential")
            for item in batch:
                try:
                    backend.execute(
                        f"MERGE (c:{self.config.concept_label} {{id: $curie}}) SET c.label = $label, c.description = $description",
                        item,
                    )
                except Exception as indiv_exc:
                    logger.debug(f"ConceptGrounder: individual concept upsert failed for {item['curie']}: {indiv_exc}")

    def _batch_write_candidates(
        self,
        backend: KgBackend,
        pair: ConceptGroundingPair,
        edges: list[dict[str, Any]],
    ) -> int:
        """Write candidate edges in a single batched query."""
        if not edges:
            return 0
        query = (
            f"UNWIND $batch AS item MATCH (o:{pair.node_label} {{{pair.node_pk}: item.opk}}), "
            f"(c:{self.config.concept_label} {{id: item.curie}}) "
            f"MERGE (o)-[r:{self.config.candidate_rel}]->(c) "
            "SET r.label = item.label, r.matched_on = item.matched_on, r.method = item.method, r.score = item.score"
        )
        try:
            backend.execute(query, {"batch": edges})
            return len(edges)
        except Exception as exc:
            logger.debug(f"ConceptGrounder: batch candidate edge write failed ({exc}); falling back to sequential")
            written = 0
            for item in edges:
                try:
                    backend.execute(
                        f"MATCH (o:{pair.node_label} {{{pair.node_pk}: $opk}}), (c:{self.config.concept_label} {{id: $curie}}) "
                        f"MERGE (o)-[r:{self.config.candidate_rel}]->(c) "
                        "SET r.label = $label, r.matched_on = $matched_on, r.method = $method, r.score = $score",
                        item,
                    )
                    written += 1
                except Exception as indiv_exc:
                    logger.debug(
                        f"ConceptGrounder: individual candidate edge write failed {item.get('opk')}->{item.get('curie')}: {indiv_exc}"
                    )
            return written

    def _batch_write_node_fields(
        self,
        backend: KgBackend,
        pair: ConceptGroundingPair,
        updates: list[dict[str, Any]],
    ) -> None:
        """Write resolution / status fields to observation nodes in batches grouped by updated column keys."""
        if not updates:
            return

        resolved_updates: list[dict[str, Any]] = []
        for u in updates:
            entry: dict[str, Any] = {"opk": u["opk"]}
            if "curie" in u and pair.curie_field:
                entry[pair.curie_field] = u["curie"]
            if "score" in u and pair.score_field:
                entry[pair.score_field] = float(u["score"])
            if "status" in u and pair.status_field:
                entry[pair.status_field] = u["status"]
            resolved_updates.append(entry)

        by_cols: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for ru in resolved_updates:
            cols = tuple(sorted(k for k in ru if k != "opk"))
            if cols:
                by_cols.setdefault(cols, []).append(ru)

        for cols, batch in by_cols.items():
            set_clauses = [f"o.{col} = item.{col}" for col in cols]
            query = (
                f"UNWIND $batch AS item MATCH (o:{pair.node_label} {{{pair.node_pk}: item.opk}}) "
                f"SET {', '.join(set_clauses)}"
            )
            try:
                backend.execute(query, {"batch": batch})
            except Exception as exc:
                logger.debug(f"ConceptGrounder: batch node field write failed ({exc}); falling back to sequential")
                indiv_sets = [f"o.{col} = ${col}" for col in cols]
                indiv_query = f"MATCH (o:{pair.node_label} {{{pair.node_pk}: $opk}}) SET {', '.join(indiv_sets)}"
                for item in batch:
                    try:
                        backend.execute(indiv_query, item)
                    except Exception as indiv_exc:
                        logger.debug(
                            f"ConceptGrounder: individual node field write failed for {item.get('opk')}: {indiv_exc}"
                        )

    def _upsert_concept(self, backend: KgBackend, candidate: GroundingCandidate) -> None:
        """Upsert a single GroundedConcept node (maintained for compatibility)."""
        self._batch_upsert_concepts(backend, [candidate])

    def _write_candidates(
        self,
        backend: KgBackend,
        pair: ConceptGroundingPair,
        pk: str,
        mention: str,
        candidates: list[GroundingCandidate],
    ) -> int:
        """Write candidate edges for a single mention (maintained for compatibility)."""
        self._batch_upsert_concepts(backend, candidates)
        edges = [
            {
                "opk": pk,
                "curie": c.curie,
                "label": mention,
                "matched_on": c.matched_on,
                "method": c.method,
                "score": float(c.score),
            }
            for c in candidates
        ]
        return self._batch_write_candidates(backend, pair, edges)

    def _write_node_fields(
        self,
        backend: KgBackend,
        pair: ConceptGroundingPair,
        pk: str,
        curie: str | None = None,
        score: float | None = None,
        status: str | None = None,
    ) -> None:
        """Write node fields for a single node (maintained for compatibility)."""
        update: dict[str, Any] = {"opk": pk}
        if curie is not None:
            update["curie"] = curie
        if score is not None:
            update["score"] = score
        if status is not None:
            update["status"] = status
        self._batch_write_node_fields(backend, pair, [update])
