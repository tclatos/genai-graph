"""Canonical graph evidence nodes and their read projections."""

from __future__ import annotations

from pydantic import BaseModel, Field

from genai_graph.evidence.graph_corpus import GraphCorpus
from genai_graph.evidence.models import DocumentRole, ExtractionStats, FactModality, FactSpeaker, RecordStatus


class DocumentContext(BaseModel):
    """Caller-supplied document context used for extraction, not a document authority."""

    role: DocumentRole = DocumentRole.OTHER
    as_of: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class ProposedFact(BaseModel):
    """An unvalidated structured model proposal."""

    chunk_id: str
    attribute: str
    subject: str = ""
    value: str
    unit: str = ""
    statement: str
    quote: str
    modality: FactModality = FactModality.INFO
    speaker: FactSpeaker = FactSpeaker.UNKNOWN


class ProposedFactBatch(BaseModel):
    """Structured model output for one batch of source chunks."""

    facts: list[ProposedFact] = Field(default_factory=list)


class ExtractedFact(BaseModel):
    """A validated attributed source statement stored in the graph."""

    fact_id: str
    chunk_id: str
    section_id: str
    content_hash: str
    run_id: str
    profile_key: str
    attribute: str
    subject: str = ""
    value: str
    unit: str = ""
    statement: str
    quote: str
    quote_start: int
    quote_end: int
    modality: FactModality = FactModality.INFO
    speaker: FactSpeaker = FactSpeaker.UNKNOWN

    @property
    def profile(self) -> str:
        """Return the extraction profile key."""
        return self.profile_key


class RejectedProposal(BaseModel):
    """A proposed fact not accepted as source-grounded evidence."""

    chunk_id: str
    attribute: str
    value: str
    quote: str
    reason: str


class ProcessedChunk(BaseModel):
    """A per-run processing outcome for a chunk."""

    chunk_id: str
    status: RecordStatus
    reason: str = ""


class ExtractionRun(BaseModel):
    """Document-scoped extraction provenance."""

    run_id: str
    content_hash: str
    profile_key: str
    llm: str
    fingerprint: str
    profile_fingerprint: str
    model_fingerprint: str
    prompt_fingerprint: str
    schema_fingerprint: str
    chunker_fingerprint: str
    metadata_fingerprint: str
    state: str
    current: bool
    rejected_json: str = '{"items":[]}'
    stats_json: str = "{}"
    processed: list[ProcessedChunk] = Field(default_factory=list)


class EvidenceProjection(BaseModel):
    """LinkML graph factory root for facts and extraction runs."""

    runs: list[ExtractionRun] = Field(default_factory=list)
    facts: list[ExtractedFact] = Field(default_factory=list)


class GraphEvidence(BaseModel):
    """A graph-scoped source, fact and processing-status projection."""

    corpus: GraphCorpus
    profile: str
    llm: str
    facts: list[ExtractedFact] = Field(default_factory=list)
    statuses: dict[str, RecordStatus] = Field(default_factory=dict)
    rejected: list[RejectedProposal] = Field(default_factory=list)
    stats: ExtractionStats = Field(default_factory=ExtractionStats)
