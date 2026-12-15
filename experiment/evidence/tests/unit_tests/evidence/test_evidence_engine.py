"""Unit tests for reusable graph evidence vocabulary and matching."""

from datetime import date

import pytest

from genai_graph.evidence import (
    GENERIC_PROFILE_PATH,
    CorpusEvidence,
    ExtractedFact,
    FactExtractor,
    FactProfile,
    PackItem,
    pack_evidence,
    parse_filename_date,
    quote_in_record,
)
from genai_graph.evidence.graph_extract import FactExtractor as GraphFactExtractor
from genai_graph.evidence.graph_models import ExtractedFact as GraphExtractedFact
from genai_graph.evidence.graph_models import GraphEvidence
from genai_graph.kg.query.rank import rrf_fuse


@pytest.mark.unit
def test_public_evidence_types_are_graph_backed() -> None:
    assert FactExtractor is GraphFactExtractor
    assert ExtractedFact is GraphExtractedFact
    assert CorpusEvidence is GraphEvidence


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Q&A summary 20-6-2024_xlsx.md", date(2024, 6, 20)),
        ("Answers 08.08.2024_xlsx.md", date(2024, 8, 8)),
        ("6. Questions 31-May-2024_xlsx.md", date(2024, 5, 31)),
        ("questions_20240620_xlsx.md", date(2024, 6, 20)),
        ("Questions EUS 12082024_xlsx.md", date(2024, 8, 12)),
        ("RFP main document_pdf.md", None),
    ],
)
def test_parse_filename_date(name: str, expected: date | None) -> None:
    assert parse_filename_date(name) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("Role: Network L1 | MP Headcount Estimate: 0.15", True),
        ("Role: Network L1 … Headcount Estimate: 0.15", True),
        ("MP Headcount Estimate: 0.15 | Role: Network L1", False),
        ("Role: Network L1 | MP Headcount Estimate: 0.25", False),
    ],
)
def test_quote_validation_accepts_ordered_row_fragments(quote: str, expected: bool) -> None:
    text = "Role: Network L1 | % time on Service: <30% | Comment: Shared Pool | MP Headcount Estimate: 0.15"
    assert quote_in_record(quote, text) is expected


@pytest.mark.unit
def test_rrf_rewards_items_ranked_by_both_lists() -> None:
    assert rrf_fuse([["a", "b"], ["c", "b"]])[0][0] == "b"


@pytest.mark.unit
def test_pack_lists_overflow_instead_of_dropping() -> None:
    items = [PackItem(item_id=f"i{n}", text="x" * 40, citation=f"doc · row {n}") for n in range(3)]
    pack = pack_evidence(items, budget_chars=100)
    assert [i.item_id for i in pack.included] == ["i0", "i1"]
    assert "[i2] doc · row 2" in pack.render()


@pytest.mark.unit
def test_profile_reads_linkml_attributes() -> None:
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    assert "quantity" in profile.attributes
    assert profile.schema_fingerprint
