"""Extraction budget and concurrency settings."""

from pydantic import BaseModel, Field

from genai_graph.evidence.models import DocumentRole

DEFAULT_ROLE_PRIORITY = [
    DocumentRole.CLARIFICATION,
    DocumentRole.PRIMARY,
    DocumentRole.INTERNAL_NOTE,
    DocumentRole.APPENDIX,
    DocumentRole.OTHER,
]


class ExtractionSettings(BaseModel):
    """Batching, budget and concurrency settings for an extraction run."""

    batch_chars: int = Field(default=7000, gt=0)
    max_corpus_chars: int | None = Field(default=600_000, ge=0)
    role_priority: list[DocumentRole] = Field(default_factory=lambda: list(DEFAULT_ROLE_PRIORITY))
    concurrency: int = Field(default=4, ge=1)
    max_quote_chars: int = Field(default=400, ge=1)
