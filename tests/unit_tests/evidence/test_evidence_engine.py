"""Unit tests for the evidence engine: records, corpus loading, search, profiles, packing and extraction."""

import asyncio
import json
from datetime import date
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from genai_graph.evidence import (
    GENERIC_PROFILE_PATH,
    CorpusDocument,
    DocumentRole,
    EvidenceRecord,
    FactProfile,
    PackItem,
    RecordIndex,
    RecordStatus,
    RoleRule,
    extract_facts,
    load_corpus,
    pack_evidence,
    parse_filename_date,
    quote_in_record,
    rrf_fuse,
    split_markdown_records,
)
from genai_graph.evidence.corpus import LoadedCorpus
from genai_graph.evidence.extract import ExtractionSettings

QA_TABLE = """## Sheet: Sheet1

| Area | Question | Customer answer |
|---|---|---|
| Support | How many onsite tickets? | Approx 30/month |
| Network | Who owns the DC contract? | We want that new service provider owns the contract with DC provider. |
"""


@pytest.mark.unit
def test_table_rows_keep_question_with_answer() -> None:
    records = split_markdown_records(QA_TABLE, "qa")

    assert records[0].text == (
        "[Sheet: Sheet1] Area: Support | Question: How many onsite tickets? | Customer answer: Approx 30/month"
    )
    assert records[0].locator == "Sheet: Sheet1 · row 1"


@pytest.mark.unit
def test_long_row_is_split_with_repeated_context() -> None:
    answer = " ".join(f"Sentence number {i} explains a detail." for i in range(80))
    markdown = f"| Question | Answer |\n|---|---|\n| What is the scope? | {answer} |\n"

    records = split_markdown_records(markdown, "long", max_chars=500)

    assert len(records) > 1
    assert all(len(r.text) <= 500 for r in records)
    assert all("What is the scope?" in r.text for r in records)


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
def test_load_corpus_deduplicates_and_assigns_roles(tmp_path: Path) -> None:
    folder = tmp_path / "markdown"
    folder.mkdir()
    (folder / "Answers 08.08.2024_xlsx.md").write_text(QA_TABLE)
    (folder / "Answers 08.08.2024-COPY_xlsx.md").write_text(QA_TABLE)
    (folder / "Contract_pdf.md").write_text("Short pdf conversion.")
    (folder / "Contract_docx.md").write_text("A longer docx conversion of the same contract.")
    rules = [RoleRule(pattern=r"(?i)answers", role=DocumentRole.CLARIFICATION)]

    corpus = load_corpus(folder, role_rules=rules)

    kept = {d.filename: d for d in corpus.documents if not d.duplicate_of}
    assert set(kept) == {"Answers 08.08.2024_xlsx.md", "Contract_docx.md"}
    assert kept["Answers 08.08.2024_xlsx.md"].role == DocumentRole.CLARIFICATION
    assert {r.doc_id for r in corpus.records} == {d.doc_id for d in kept.values()}


@pytest.mark.unit
def test_quote_validation_ignores_case_punctuation_and_cell_separators() -> None:
    record_text = "Question: How many onsite tickets? | Customer answer: Approx 30/month"

    assert quote_in_record("approx 30 / month", record_text)
    assert not quote_in_record("approx 40 per month", record_text)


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
    record_text = "Role: Network L1 | % time on Service: <30% | Comment: Shared Pool | MP Headcount Estimate: 0.15"

    assert quote_in_record(quote, record_text) is expected


@pytest.mark.unit
def test_rrf_rewards_items_ranked_by_both_lists() -> None:
    fused = rrf_fuse([["a", "b"], ["c", "b"]])

    assert fused[0][0] == "b"


@pytest.mark.unit
def test_bm25_finds_exact_figure_row() -> None:
    index = RecordIndex(split_markdown_records(QA_TABLE, "qa"))

    hits = index.search("onsite tickets per month", k=1, mode="hybrid")

    assert hits[0].record_id == "qa#0001"


@pytest.mark.unit
def test_pack_lists_overflow_instead_of_dropping() -> None:
    items = [PackItem(item_id=f"i{n}", text="x" * 40, citation=f"doc · row {n}") for n in range(3)]

    pack = pack_evidence(items, budget_chars=100)

    assert [i.item_id for i in pack.included] == ["i0", "i1"]
    assert "[i2] doc · row 2" in pack.render()


@pytest.mark.unit
def test_profile_batch_model_rejects_unknown_attribute() -> None:
    model = FactProfile.from_linkml(GENERIC_PROFILE_PATH).batch_model()
    fact = {"record_id": "d#0001", "attribute": "quantity", "value": "3", "statement": "s", "quote": "q"}

    model.model_validate({"facts": [fact]})
    with pytest.raises(ValueError):
        model.model_validate({"facts": [{**fact, "attribute": "not_in_profile"}]})


@pytest.mark.unit
def test_extraction_validates_quotes_and_sets_every_record_status() -> None:
    records = split_markdown_records(QA_TABLE, "qa")
    doc = CorpusDocument(doc_id="qa", filename="qa.md", path="qa.md", text_hash="h", chars=len(QA_TABLE))
    corpus = LoadedCorpus(name="t", documents=[doc], records=records)
    proposed = {
        "facts": [
            {
                "record_id": "qa#0001",
                "attribute": "quantity",
                "value": "30",
                "statement": "s",
                "quote": "Approx 30/month",
            },
            {"record_id": "qa#0002", "attribute": "quantity", "value": "9", "statement": "s", "quote": "invented"},
        ]
    }
    llm = FakeListChatModel(responses=[json.dumps(proposed)])

    evidence = asyncio.run(extract_facts(corpus, FactProfile.from_linkml(GENERIC_PROFILE_PATH), llm, "fake"))

    assert [f.value for f in evidence.facts] == ["30"]
    assert len(evidence.rejected) == 1
    assert evidence.statuses == {"qa#0001": RecordStatus.FACTS, "qa#0002": RecordStatus.NO_FACT}


@pytest.mark.unit
def test_extraction_accepts_quote_spanning_a_split_paragraph() -> None:
    records = [
        EvidenceRecord(
            record_id="d#0001", doc_id="d", kind="paragraph", locator="p1", text="[Term] Initial period: three years."
        ),
        EvidenceRecord(
            record_id="d#0002", doc_id="d", kind="paragraph", locator="p2", text="[Term] Extension: two options."
        ),
    ]
    doc = CorpusDocument(doc_id="d", filename="d.md", path="d.md", text_hash="h", chars=60)
    corpus = LoadedCorpus(name="t", documents=[doc], records=records)
    quote = "Initial period: three years. Extension: two options."
    proposed = {
        "facts": [{"record_id": "d#0001", "attribute": "quantity", "value": "3", "statement": "s", "quote": quote}]
    }
    llm = FakeListChatModel(responses=[json.dumps(proposed)])

    evidence = asyncio.run(extract_facts(corpus, FactProfile.from_linkml(GENERIC_PROFILE_PATH), llm, "fake"))

    assert [f.record_id for f in evidence.facts] == ["d#0001"]


@pytest.mark.unit
def test_budget_guard_marks_skipped_records() -> None:
    records = split_markdown_records(QA_TABLE, "qa")
    doc = CorpusDocument(doc_id="qa", filename="qa.md", path="qa.md", text_hash="h", chars=len(QA_TABLE))
    corpus = LoadedCorpus(name="t", documents=[doc], records=records)
    llm = FakeListChatModel(responses=['{"facts": []}'])
    settings = ExtractionSettings(max_corpus_chars=len(records[0].text))

    evidence = asyncio.run(
        extract_facts(corpus, FactProfile.from_linkml(GENERIC_PROFILE_PATH), llm, "fake", settings=settings)
    )

    assert evidence.statuses["qa#0002"] == RecordStatus.SKIPPED_BUDGET
    assert evidence.uncovered_records() == []
