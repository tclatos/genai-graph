"""Evidence-complete corpus analysis: records, hybrid search and profile-guided fact extraction.

See `docs/evidence.md` for the design and usage.
"""

from genai_graph.evidence.corpus import LoadedCorpus, RoleRule, load_corpus, parse_filename_date
from genai_graph.evidence.extract import ExtractionSettings, FactExtractor, extract_facts, quote_in_record
from genai_graph.evidence.models import (
    CorpusDocument,
    CorpusEvidence,
    DocumentRole,
    EvidencePack,
    EvidenceRecord,
    ExtractedFact,
    PackItem,
    RecordStatus,
    pack_evidence,
)
from genai_graph.evidence.profile import GENERIC_PROFILE_PATH, FactProfile
from genai_graph.evidence.records import split_markdown_records
from genai_graph.evidence.search import RecordIndex, SearchHit, rrf_fuse

__all__ = [
    "GENERIC_PROFILE_PATH",
    "CorpusDocument",
    "CorpusEvidence",
    "DocumentRole",
    "EvidencePack",
    "EvidenceRecord",
    "ExtractedFact",
    "ExtractionSettings",
    "FactExtractor",
    "FactProfile",
    "LoadedCorpus",
    "PackItem",
    "RecordIndex",
    "RecordStatus",
    "RoleRule",
    "SearchHit",
    "extract_facts",
    "load_corpus",
    "pack_evidence",
    "parse_filename_date",
    "quote_in_record",
    "rrf_fuse",
    "split_markdown_records",
]
