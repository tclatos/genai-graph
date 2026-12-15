"""Shared vocabulary and lightweight evidence export models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, computed_field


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


class ExtractionStats(BaseModel):
    """Counters describing one extraction run."""

    batches: int = 0
    failed_batches: int = 0
    cached_batches: int = 0
    records_by_status: dict[str, int] = Field(default_factory=dict)
    facts: int = 0
    rejected: int = 0
    skipped_chars: int = 0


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
