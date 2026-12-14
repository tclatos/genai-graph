"""Typed models for evidence-complete corpus analysis.

A corpus is a folder of Markdown documents. Each document is split into small
*records* (one table row with its headers, or one paragraph with its heading
path); records are the unit of search, extraction and citation. Facts extracted
from records always keep the record they come from, so every fact can be traced
back to an exact row or paragraph, and every record carries an explicit
extraction status, so "not found" means "read and found nothing", never
"skipped silently".
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr, computed_field


class DocumentRole(StrEnum):
    """Authority role of a document in a corpus, used for ordering and precedence."""

    CLARIFICATION = "clarification"
    PRIMARY = "primary"
    APPENDIX = "appendix"
    INTERNAL_NOTE = "internal_note"
    OTHER = "other"


class RecordStatus(StrEnum):
    """Outcome of fact extraction for one record."""

    FACTS = "facts"
    NO_FACT = "no_fact"
    FAILED = "failed"
    SKIPPED_BUDGET = "skipped_budget"
    SKIPPED_DUPLICATE = "skipped_duplicate"
    PENDING = "pending"


class FactModality(StrEnum):
    """How binding a statement is."""

    MUST = "must"
    SHOULD = "should"
    INFO = "info"
    ASSUMPTION = "assumption"


class FactSpeaker(StrEnum):
    """Who makes the statement."""

    CUSTOMER = "customer"
    SUPPLIER = "supplier"
    INTERNAL = "internal"
    UNKNOWN = "unknown"


class CorpusDocument(BaseModel):
    """One Markdown document of a corpus, with its role and duplicate status."""

    doc_id: str
    filename: str
    path: str
    role: DocumentRole = DocumentRole.OTHER
    as_of: date | None = None
    text_hash: str
    chars: int
    duplicate_of: str | None = None
    record_count: int = 0


class EvidenceRecord(BaseModel):
    """Smallest citable unit of a document: one table row or one paragraph."""

    record_id: str
    doc_id: str
    kind: Literal["table_row", "paragraph"]
    heading_path: list[str] = Field(default_factory=list)
    locator: str
    text: str
    line_start: int = 0


class ExtractedFact(BaseModel):
    """An atomic fact with its verbatim quote and the record it comes from."""

    fact_id: str
    record_id: str
    doc_id: str
    attribute: str
    subject: str = ""
    value: str
    unit: str = ""
    modality: FactModality = FactModality.INFO
    speaker: FactSpeaker = FactSpeaker.UNKNOWN
    statement: str
    quote: str
    locator: str = ""
    as_of: date | None = None
    role: DocumentRole = DocumentRole.OTHER


class RejectedFact(BaseModel):
    """A model-proposed fact that failed validation, kept for audit."""

    record_id: str
    attribute: str
    value: str
    quote: str
    reason: str


class ExtractionStats(BaseModel):
    """Counters describing one extraction run."""

    batches: int = 0
    failed_batches: int = 0
    cached_batches: int = 0
    records_by_status: dict[str, int] = Field(default_factory=dict)
    facts: int = 0
    rejected: int = 0
    skipped_chars: int = 0


class CorpusEvidence(BaseModel):
    """Documents, records, facts and per-record statuses of one corpus."""

    corpus: str
    profile: str
    llm: str = ""
    documents: list[CorpusDocument] = Field(default_factory=list)
    records: list[EvidenceRecord] = Field(default_factory=list)
    statuses: dict[str, RecordStatus] = Field(default_factory=dict)
    facts: list[ExtractedFact] = Field(default_factory=list)
    rejected: list[RejectedFact] = Field(default_factory=list)
    stats: ExtractionStats = Field(default_factory=ExtractionStats)

    _records_by_id: dict[str, EvidenceRecord] | None = PrivateAttr(default=None)
    _documents_by_id: dict[str, CorpusDocument] | None = PrivateAttr(default=None)

    def record(self, record_id: str) -> EvidenceRecord | None:
        """Return the record with *record_id*, if any."""
        if self._records_by_id is None or len(self._records_by_id) != len(self.records):
            self._records_by_id = {r.record_id: r for r in self.records}
        return self._records_by_id.get(record_id)

    def document(self, doc_id: str) -> CorpusDocument | None:
        """Return the document with *doc_id*, if any."""
        if self._documents_by_id is None or len(self._documents_by_id) != len(self.documents):
            self._documents_by_id = {d.doc_id: d for d in self.documents}
        return self._documents_by_id.get(doc_id)

    def uncovered_records(self) -> list[str]:
        """Return record IDs without a terminal extraction status (empty after a complete run)."""
        return [
            r.record_id
            for r in self.records
            if self.statuses.get(r.record_id, RecordStatus.PENDING) == RecordStatus.PENDING
        ]


class PackItem(BaseModel):
    """One candidate item for an evidence pack (a fact or a record)."""

    item_id: str
    text: str
    citation: str


class EvidencePack(BaseModel):
    """Budgeted evidence: included items plus explicit citations of what did not fit."""

    budget_chars: int
    included: list[PackItem] = Field(default_factory=list)
    overflow: list[PackItem] = Field(default_factory=list)

    @computed_field
    @property
    def used_chars(self) -> int:
        return sum(len(i.text) for i in self.included)

    def render(self) -> str:
        """Render included items, then one line per overflow citation (never dropped silently)."""
        lines = [f"[{i.item_id}] {i.text}  (source: {i.citation})" for i in self.included]
        if self.overflow:
            lines.append(f"-- {len(self.overflow)} more item(s) over the {self.budget_chars}-char budget:")
            lines.extend(f"   [{i.item_id}] {i.citation}" for i in self.overflow)
        return "\n".join(lines)


def pack_evidence(items: list[PackItem], budget_chars: int) -> EvidencePack:
    """Fill a pack in priority order; items that do not fit are listed, never truncated or dropped.

    Args:
        items: Candidate items, highest priority first.
        budget_chars: Character budget for included item text.

    Returns:
        Pack with included items and overflow citations.
    """
    pack = EvidencePack(budget_chars=budget_chars)
    remaining = budget_chars
    for item in items:
        if len(item.text) <= remaining:
            pack.included.append(item)
            remaining -= len(item.text)
        else:
            pack.overflow.append(item)
    return pack
