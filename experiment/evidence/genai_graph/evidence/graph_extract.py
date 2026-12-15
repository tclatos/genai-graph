"""Profile-guided graph evidence extraction and current-run projection."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path

from genai_tk.core.factories.llm_factory import LlmFactory
from genai_tk.extra.structured.linkml_contract import LinkMLContract
from genai_tk.extra.structured.linkml_processor import LinkMLProcessor
from genai_tk.utils.hashing import buffer_digest
from loguru import logger
from pydantic import BaseModel, Field

from genai_graph.evidence.graph_corpus import GraphCorpus, load_graph_corpus
from genai_graph.evidence.graph_models import (
    DocumentContext,
    EvidenceProjection,
    ExtractedFact,
    ExtractionRun,
    GraphEvidence,
    ProcessedChunk,
    ProposedFact,
    ProposedFactBatch,
    RejectedProposal,
)
from genai_graph.evidence.models import DocumentRole, ExtractionStats, RecordStatus
from genai_graph.evidence.profile import FactProfile
from genai_graph.evidence.settings import ExtractionSettings
from genai_graph.kg.access.context import UserContext
from genai_graph.kg.backend import KgBackend
from genai_graph.kg.factories.linkml_factory import LinkMLGraphFactory
from genai_graph.kg.nodes.document_section import MarkdownSection, SectionChunk, SectionChunkNode, SectionNode
from genai_graph.kg.query.document_graph_tools import _query_rows

EVIDENCE_SCHEMA = Path(__file__).parent / "profiles" / "graph_evidence.yaml"
PROMPT_VERSION = "graph-facts-v1"
_PROMPT = """Extract atomic source facts using the allowed attributes below.
Use only statements present in SOURCE. CONTEXT is for interpretation, not a quotation.
For each fact copy a short verbatim quote from SOURCE and provide its chunk_id.
Preserve units, periods, alternative values and attribution. Do not invent facts.

{guidance}

Allowed attributes:
{attributes}

{{{{ document }}}}
"""
_TOKEN = re.compile(r"\w+", re.UNICODE)
_FRAGMENTS = re.compile(r"\s*(?:\||\.\.\.|…)\s*")


class _RejectedList(BaseModel):
    items: list[RejectedProposal] = Field(default_factory=list)


class _Plan(BaseModel):
    content_hash: str
    chunks: list[SectionChunk]
    included: list[SectionChunk]
    context: DocumentContext
    fingerprint: str
    profile_fingerprint: str
    model_fingerprint: str
    prompt_fingerprint: str
    schema_fingerprint: str
    chunker_fingerprint: str
    metadata_fingerprint: str


def _digest(text: str) -> str:
    return buffer_digest(text.encode("utf-8"))


def _document_contexts(corpus: GraphCorpus, overrides: dict[str, DocumentContext] | None) -> dict[str, DocumentContext]:
    contexts: dict[str, DocumentContext] = {}
    for doc in corpus.documents:
        metadata = dict(doc.metadata)
        role = DocumentRole(metadata.pop("evidence_role", DocumentRole.OTHER.value))
        as_of = metadata.pop("evidence_as_of", None)
        contexts[doc.content_hash] = DocumentContext(role=role, as_of=as_of, metadata=metadata)
    contexts.update(overrides or {})
    return contexts


def _factory() -> LinkMLGraphFactory:
    return LinkMLGraphFactory(
        schema_paths=[EVIDENCE_SCHEMA],
        generated_modules="genai_graph.evidence.graph_models",
        root_classes=["EvidenceProjection"],
        external_nodes=[SectionChunkNode, SectionNode],
        compute_embeddings=False,
        dangling_reference_policy="error",
    )


def _quote_span(quote: str, source: str) -> tuple[int, int] | None:
    """Map normalized ordered quote fragments back to a real source span."""
    tokens = list(_TOKEN.finditer(source))
    values = [m.group().casefold() for m in tokens]
    fragments = [list(_TOKEN.findall(fragment.casefold())) for fragment in _FRAGMENTS.split(quote)]
    fragments = [fragment for fragment in fragments if fragment]
    if not fragments:
        return None
    position = 0
    first: int | None = None
    last = 0
    for fragment in fragments:
        found = next(
            (i for i in range(position, len(values) - len(fragment) + 1) if values[i : i + len(fragment)] == fragment),
            None,
        )
        if found is None:
            return None
        if first is None:
            first = tokens[found].start()
        last = tokens[found + len(fragment) - 1].end()
        position = found + len(fragment)
    return (first, last) if first is not None else None


def _render_batch(chunks: list[SectionChunk], filename: str, context: DocumentContext) -> str:
    header = f"Document: {filename}\nDocument context: {context.model_dump_json()}"
    return (
        header
        + "\n\n"
        + "\n\n".join(
            f"CHUNK {c.chunk_id}\nCONTEXT (not a quote):\n{c.contextual_text}\nSOURCE:\n{c.chunk_text}" for c in chunks
        )
    )


def _batches(chunks: list[SectionChunk], budget: int) -> list[list[SectionChunk]]:
    batches: list[list[SectionChunk]] = []
    current: list[SectionChunk] = []
    size = 0
    for chunk in chunks:
        length = len(chunk.chunk_text) + len(chunk.contextual_text)
        if current and size + length > budget:
            batches.append(current)
            current, size = [], 0
        current.append(chunk)
        size += length
    if current:
        batches.append(current)
    return batches


def _plans(
    corpus: GraphCorpus,
    profile: FactProfile,
    llm_id: str,
    settings: ExtractionSettings,
    document_context: dict[str, DocumentContext] | None,
) -> list[_Plan]:
    context = document_context or {}
    docs = {doc.content_hash: doc for doc in corpus.documents}
    by_document: dict[str, list[SectionChunk]] = {}
    for chunk in corpus.chunks:
        if chunk.content_hash in docs:
            by_document.setdefault(chunk.content_hash, []).append(chunk)
    priority = {role: index for index, role in enumerate(settings.role_priority)}
    ordered = sorted(
        by_document,
        key=lambda doc_id: (
            priority.get(context.get(doc_id, DocumentContext()).role, len(priority)),
            sum(len(c.chunk_text) for c in by_document[doc_id]),
            doc_id,
        ),
    )
    remaining = settings.max_corpus_chars
    profile_hash = _digest(profile.model_dump_json())
    model = LlmFactory(llm=llm_id)
    model_hash = _digest(
        model.info.model_dump_json()
        + model.model_dump_json(exclude={"llm", "llm_id", "info", "cache", "routing", "provider_routing"})
        + json.dumps(
            {"reasoning": model.reasoning_payload, "routing": model.routing_strategy}, sort_keys=True, default=str
        )
    )
    prompt_hash = _digest(_PROMPT + PROMPT_VERSION)
    schema_hash = LinkMLContract(EVIDENCE_SCHEMA).closure_hash
    plans: list[_Plan] = []
    for doc_id in ordered:
        chunks = by_document[doc_id]
        selected: list[SectionChunk] = []
        for chunk in chunks:
            if remaining is None or len(chunk.chunk_text) <= remaining:
                selected.append(chunk)
                if remaining is not None:
                    remaining -= len(chunk.chunk_text)
        doc_context = context.get(doc_id, DocumentContext())
        metadata_hash = _digest(docs[doc_id].model_dump_json() + doc_context.model_dump_json())
        chunk_hash = _digest("".join(c.model_dump_json() for c in chunks))
        fingerprint = _digest(
            "|".join(
                [
                    profile_hash,
                    model_hash,
                    prompt_hash,
                    schema_hash,
                    chunk_hash,
                    metadata_hash,
                    settings.model_dump_json(),
                    ",".join(c.chunk_id for c in selected),
                ]
            )
        )
        plans.append(
            _Plan(
                content_hash=doc_id,
                chunks=chunks,
                included=selected,
                context=doc_context,
                fingerprint=fingerprint,
                profile_fingerprint=profile_hash,
                model_fingerprint=model_hash,
                prompt_fingerprint=prompt_hash,
                schema_fingerprint=schema_hash,
                chunker_fingerprint=_digest("|".join(c.chunker_fingerprint for c in chunks)),
                metadata_fingerprint=metadata_hash,
            )
        )
    return plans


def _read_runs(backend: KgBackend, profile: str, hashes: list[str]) -> list[dict]:
    if not hashes:
        return []
    try:
        rows, _ = _query_rows(
            backend,
            "MATCH (r:ExtractionRun) WHERE r.content_hash IN $hashes AND r.profile_key = $profile_key AND r.current = true "
            "RETURN r.run_id AS run_id, r.content_hash AS content_hash, r.fingerprint AS fingerprint, "
            "r.state AS state, r.rejected_json AS rejected_json, r.stats_json AS stats_json",
            {"hashes": hashes, "profile_key": profile},
        )
        return rows
    except Exception as exc:
        if "does not exist" in str(exc).lower():
            return []
        raise


def load_graph_evidence(
    backend: KgBackend,
    corpus: GraphCorpus,
    profile: FactProfile,
    llm_id: str,
    *,
    settings: ExtractionSettings | None = None,
    document_context: dict[str, DocumentContext] | None = None,
    user_context: UserContext | None = None,
    max_chars: int = 2500,
) -> GraphEvidence:
    """Project current compatible graph runs; never return stale or unauthorized facts."""
    document_context = _document_contexts(corpus, document_context)
    corpus = load_graph_corpus(
        backend,
        document_ids=[doc.content_hash for doc in corpus.documents],
        user_context=user_context,
        max_chars=max_chars,
    )
    plans = _plans(corpus, profile, llm_id, settings or ExtractionSettings(), document_context)
    by_doc = {p.content_hash: p for p in plans}
    rows = _read_runs(backend, profile.name, list(by_doc))
    compatible = [r for r in rows if r["fingerprint"] == by_doc[r["content_hash"]].fingerprint]
    evidence = GraphEvidence(corpus=corpus, profile=profile.name, llm=llm_id)
    evidence.statuses = {chunk.chunk_id: RecordStatus.PENDING for chunk in corpus.chunks}
    if not compatible:
        if evidence.statuses:
            evidence.stats.records_by_status[RecordStatus.PENDING.value] = len(evidence.statuses)
        return evidence
    run_ids = [r["run_id"] for r in compatible if r["state"] in ("complete", "failed")]
    statuses, _ = _query_rows(
        backend,
        "MATCH (r:ExtractionRun)-[p:PROCESSED]->(c:SectionChunk) WHERE r.run_id IN $ids "
        "RETURN c.chunk_id AS chunk_id, p.status AS status, r.state AS state",
        {"ids": run_ids},
    )
    valid_chunks = set(evidence.statuses)
    for row in statuses:
        if row["chunk_id"] in valid_chunks:
            status = RecordStatus(row["status"])
            evidence.statuses[row["chunk_id"]] = (
                RecordStatus.PENDING if row["state"] == "failed" and status == RecordStatus.FACTS else status
            )
    complete_ids = [r["run_id"] for r in compatible if r["state"] == "complete"]
    if complete_ids:
        facts, _ = _query_rows(
            backend,
            "MATCH (r:ExtractionRun)-[:PRODUCED]->(f:ExtractedFact) "
            "WHERE r.run_id IN $ids AND f.run_id = r.run_id "
            "RETURN f.fact_id AS fact_id, f.chunk_id AS chunk_id, "
            "f.section_id AS section_id, f.content_hash AS content_hash, f.run_id AS run_id, "
            "f.profile_key AS profile_key, "
            "f.attribute AS attribute, f.subject AS subject, f.value AS value, f.unit AS unit, "
            "f.statement AS statement, f.quote AS quote, f.quote_start AS quote_start, f.quote_end AS quote_end, "
            "f.modality AS modality, f.speaker AS speaker ORDER BY f.fact_id",
            {"ids": complete_ids},
        )
        chunks = {chunk.chunk_id: chunk for chunk in corpus.chunks}
        sections = {section.section_id: section for section in corpus.sections}
        for row in facts:
            if row["chunk_id"] not in valid_chunks:
                continue
            fact = ExtractedFact.model_validate(row)
            chunk = chunks[fact.chunk_id]
            section = sections.get(fact.section_id)
            if (
                section is not None
                and fact.section_id == chunk.section_id
                and fact.content_hash == chunk.content_hash
                and chunk.source_start is not None
                and chunk.source_end is not None
                and chunk.source_start <= fact.quote_start < fact.quote_end <= chunk.source_end
                and section.text[fact.quote_start : fact.quote_end] == fact.quote
            ):
                evidence.facts.append(fact)
    for row in compatible:
        if row["state"] not in ("complete", "failed"):
            continue
        evidence.rejected.extend(_RejectedList.model_validate_json(row["rejected_json"]).items)
        stats = ExtractionStats.model_validate_json(row["stats_json"])
        evidence.stats.batches += stats.batches
        evidence.stats.failed_batches += stats.failed_batches
        evidence.stats.skipped_chars += stats.skipped_chars
    evidence.stats.facts = len(evidence.facts)
    evidence.stats.rejected = len(evidence.rejected)
    for status in evidence.statuses.values():
        evidence.stats.records_by_status[status.value] = evidence.stats.records_by_status.get(status.value, 0) + 1
    return evidence


class FactExtractor:
    """Extract and persist validated facts from an existing graph corpus."""

    def __init__(self, profile: FactProfile, llm_id: str, *, settings: ExtractionSettings | None = None) -> None:
        self.profile = profile
        self.llm_id = llm_id
        self.settings = settings or ExtractionSettings()
        self.processor = LinkMLProcessor(
            ProposedFactBatch,
            prompt=_PROMPT.format(guidance=profile.guidance, attributes=profile.describe()),
            llm=llm_id,
            contract=LinkMLContract(EVIDENCE_SCHEMA),
            use_configured_llm_cache=True,
        )

    def load(
        self,
        backend: KgBackend,
        corpus: GraphCorpus,
        *,
        document_context: dict[str, DocumentContext] | None = None,
        user_context: UserContext | None = None,
        max_chars: int = 2500,
    ) -> GraphEvidence:
        """Read current compatible graph evidence without invoking a model."""
        return load_graph_evidence(
            backend,
            corpus,
            self.profile,
            self.llm_id,
            settings=self.settings,
            document_context=document_context,
            user_context=user_context,
            max_chars=max_chars,
        )

    def repair_citations(
        self,
        backend: KgBackend,
        corpus: GraphCorpus,
        *,
        document_context: dict[str, DocumentContext] | None = None,
        user_context: UserContext | None = None,
        max_chars: int = 2500,
    ) -> int:
        """Restore source edges for current validated and authorized facts."""
        snapshot = self.load(
            backend, corpus, document_context=document_context, user_context=user_context, max_chars=max_chars
        )
        fact_ids = [fact.fact_id for fact in snapshot.facts]
        if not fact_ids:
            return 0
        _factory().ingest_models(backend, EvidenceProjection())
        backend.execute(
            "MATCH (f:ExtractedFact), (c:SectionChunk) "
            "WHERE f.fact_id IN $ids AND c.chunk_id = f.chunk_id "
            "MERGE (f)-[:EVIDENCED_BY]->(c)",
            {"ids": fact_ids},
        )
        backend.execute(
            "MATCH (f:ExtractedFact), (s:MarkdownSection) "
            "WHERE f.fact_id IN $ids AND s.section_id = f.section_id "
            "MERGE (f)-[:EVIDENCED_BY]->(s)",
            {"ids": fact_ids},
        )
        return len(fact_ids)

    async def extract(
        self,
        backend: KgBackend,
        corpus: GraphCorpus,
        *,
        force: bool = False,
        document_context: dict[str, DocumentContext] | None = None,
        user_context: UserContext | None = None,
        max_chars: int = 2500,
    ) -> GraphEvidence:
        """Enrich graph documents; graph writes never span an LLM await."""
        document_context = _document_contexts(corpus, document_context)
        corpus = load_graph_corpus(
            backend,
            document_ids=[doc.content_hash for doc in corpus.documents],
            user_context=user_context,
            max_chars=max_chars,
        )
        plans = _plans(corpus, self.profile, self.llm_id, self.settings, document_context)
        factory = _factory()
        factory.ingest_models(backend, EvidenceProjection())
        previous = {
            row["content_hash"]: row for row in _read_runs(backend, self.profile.name, [p.content_hash for p in plans])
        }
        documents = {doc.content_hash: doc for doc in corpus.documents}
        sections = {section.section_id: section for section in corpus.sections}
        for plan in plans:
            old = previous.get(plan.content_hash)
            if not force and old and old["state"] == "complete" and old["fingerprint"] == plan.fingerprint:
                continue
            backend.execute(
                "MATCH (r:ExtractionRun) WHERE r.content_hash = $doc AND r.profile_key = $profile_key AND r.current = true "
                "SET r.current = false",
                {"doc": plan.content_hash, "profile_key": self.profile.name},
            )
            run = ExtractionRun(
                run_id=f"run_{_digest(plan.fingerprint + uuid.uuid4().hex)}",
                content_hash=plan.content_hash,
                profile_key=self.profile.name,
                llm=self.llm_id,
                fingerprint=plan.fingerprint,
                profile_fingerprint=plan.profile_fingerprint,
                model_fingerprint=plan.model_fingerprint,
                prompt_fingerprint=plan.prompt_fingerprint,
                schema_fingerprint=plan.schema_fingerprint,
                chunker_fingerprint=plan.chunker_fingerprint,
                metadata_fingerprint=plan.metadata_fingerprint,
                state="running",
                current=True,
            )
            factory.ingest_models(backend, EvidenceProjection(runs=[run]))
            included_ids = {c.chunk_id for c in plan.included}
            status = {
                c.chunk_id: RecordStatus.PENDING if c.chunk_id in included_ids else RecordStatus.SKIPPED_BUDGET
                for c in plan.chunks
            }
            facts: list[ExtractedFact] = []
            rejected: list[RejectedProposal] = []
            stats = ExtractionStats(
                skipped_chars=sum(len(c.chunk_text) for c in plan.chunks if c.chunk_id not in included_ids)
            )
            semaphore = asyncio.Semaphore(max(1, self.settings.concurrency))
            batches = _batches(plan.included, self.settings.batch_chars)
            stats.batches = len(batches)
            filename = documents[plan.content_hash].filename
            results = await asyncio.gather(*(self._call(batch, plan, filename, semaphore) for batch in batches))
            outcomes: list[tuple[list[SectionChunk], ProposedFactBatch | None]] = []
            for batch, result in zip(batches, results, strict=True):
                if result is None and len(batch) > 1:
                    singles = await asyncio.gather(*(self._call([chunk], plan, filename, semaphore) for chunk in batch))
                    outcomes.extend(([chunk], single) for chunk, single in zip(batch, singles, strict=True))
                else:
                    outcomes.append((batch, result))
            for batch, result in outcomes:
                if result is None:
                    stats.failed_batches += 1
                    for chunk in batch:
                        status[chunk.chunk_id] = RecordStatus.FAILED
                    continue
                for chunk in batch:
                    status[chunk.chunk_id] = RecordStatus.NO_FACT
                self._accept(batch, result.facts, run, sections, status, facts, rejected)
            final_state = "failed" if stats.failed_batches else "complete"
            run.processed = [ProcessedChunk(chunk_id=key, status=value) for key, value in status.items()]
            run.rejected_json = _RejectedList(items=rejected).model_dump_json()
            stats.facts = len(facts)
            stats.rejected = len(rejected)
            run.stats_json = stats.model_dump_json()
            factory.ingest_models(backend, EvidenceProjection(runs=[run], facts=facts))
            backend.execute(
                "MATCH (r:ExtractionRun {run_id: $run_id}) SET r.state = $state",
                {"run_id": run.run_id, "state": final_state},
            )
        return load_graph_evidence(
            backend,
            corpus,
            self.profile,
            self.llm_id,
            settings=self.settings,
            document_context=document_context,
            user_context=user_context,
            max_chars=max_chars,
        )

    async def _call(
        self, batch: list[SectionChunk], plan: _Plan, filename: str, semaphore: asyncio.Semaphore
    ) -> ProposedFactBatch | None:
        try:
            async with semaphore:
                return await self.processor.aextract(
                    document_id=plan.content_hash,
                    content=_render_batch(batch, filename, plan.context),
                )
        except Exception as exc:
            logger.warning("Evidence extraction failed for {}: {}", plan.content_hash, exc)
            return None

    def _accept(
        self,
        batch: list[SectionChunk],
        proposals: list[ProposedFact],
        run: ExtractionRun,
        sections: dict[str, MarkdownSection],
        statuses: dict[str, RecordStatus],
        facts: list[ExtractedFact],
        rejected: list[RejectedProposal],
    ) -> None:
        by_id = {chunk.chunk_id: chunk for chunk in batch}
        for proposal in proposals:
            chunk = by_id.get(proposal.chunk_id)
            span = _quote_span(proposal.quote, chunk.chunk_text) if chunk else None
            if span is None:
                matches = [(candidate, _quote_span(proposal.quote, candidate.chunk_text)) for candidate in batch]
                matches = [(candidate, candidate_span) for candidate, candidate_span in matches if candidate_span]
                if len(matches) == 1:
                    chunk, span = matches[0]
            reason = ""
            if proposal.attribute not in self.profile.attributes:
                reason = "unknown attribute"
            elif len(proposal.quote) > self.settings.max_quote_chars:
                reason = "quote too long"
            elif chunk is None or span is None or chunk.source_start is None or chunk.source_end is None:
                reason = "quote not found in source chunk"
            elif chunk.section_id not in sections:
                reason = "source section missing"
            else:
                section = sections[chunk.section_id]
                if section.text[chunk.source_start : chunk.source_end] != chunk.chunk_text:
                    reason = "source span does not match section"
            if reason:
                rejected.append(
                    RejectedProposal(
                        chunk_id=proposal.chunk_id,
                        attribute=proposal.attribute,
                        value=proposal.value,
                        quote=proposal.quote,
                        reason=reason,
                    )
                )
                continue
            assert chunk is not None and span is not None and chunk.source_start is not None
            start, end = span
            facts.append(
                ExtractedFact(
                    fact_id=f"fact_{_digest(run.run_id + proposal.model_dump_json() + str(len(facts)))}",
                    chunk_id=chunk.chunk_id,
                    section_id=chunk.section_id,
                    content_hash=chunk.content_hash,
                    run_id=run.run_id,
                    profile_key=run.profile_key,
                    attribute=proposal.attribute,
                    subject=proposal.subject,
                    value=proposal.value,
                    unit=proposal.unit,
                    statement=proposal.statement,
                    quote=chunk.chunk_text[start:end],
                    quote_start=chunk.source_start + start,
                    quote_end=chunk.source_start + end,
                    modality=proposal.modality,
                    speaker=proposal.speaker,
                )
            )
            statuses[chunk.chunk_id] = RecordStatus.FACTS
