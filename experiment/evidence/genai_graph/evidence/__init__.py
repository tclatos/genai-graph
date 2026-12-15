"""Graph-backed evidence extraction, retrieval and packing."""

from genai_graph.evidence.document_metadata import RoleRule, parse_filename_date
from genai_graph.evidence.extract import normalize_for_match, quote_in_record
from genai_graph.evidence.graph_corpus import GraphCorpus, load_graph_corpus
from genai_graph.evidence.graph_extract import FactExtractor, load_graph_evidence
from genai_graph.evidence.graph_models import ExtractedFact, GraphEvidence
from genai_graph.evidence.graph_models import GraphEvidence as CorpusEvidence
from genai_graph.evidence.models import (
    DocumentRole,
    EvidencePack,
    FactModality,
    FactSpeaker,
    PackItem,
    RecordStatus,
    pack_evidence,
)
from genai_graph.evidence.profile import GENERIC_PROFILE_PATH, FactProfile
from genai_graph.evidence.settings import ExtractionSettings

__all__ = [
    "GENERIC_PROFILE_PATH",
    "CorpusEvidence",
    "DocumentRole",
    "EvidencePack",
    "ExtractedFact",
    "ExtractionSettings",
    "FactExtractor",
    "FactModality",
    "FactProfile",
    "FactSpeaker",
    "GraphCorpus",
    "GraphEvidence",
    "PackItem",
    "RecordStatus",
    "RoleRule",
    "load_graph_corpus",
    "load_graph_evidence",
    "normalize_for_match",
    "pack_evidence",
    "parse_filename_date",
    "quote_in_record",
]
