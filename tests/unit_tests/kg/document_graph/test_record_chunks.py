"""Tests for exact spans on record-aware chunks."""

import pytest

from genai_graph.kg.document_graph.chunker import record_chunks
from genai_graph.kg.nodes.document_section import MarkdownSection


@pytest.mark.unit
def test_long_table_row_keeps_verbatim_spans_and_repeated_context() -> None:
    text = "# Scope\n\n| Question | Answer |\n|---|---|\n| Which service? | " + "extended service " * 40 + "|\n"
    section = MarkdownSection(
        section_id="doc::0",
        content_hash="doc",
        title="Scope",
        level=1,
        line_start=1,
        line_end=5,
        text=text,
        token_count=0,
        sequence=0,
    )
    chunks = record_chunks(section, max_chars=120)
    assert len(chunks) > 1
    assert all(c.source_start is not None and c.source_end is not None for c in chunks)
    assert "".join(c.chunk_text for c in chunks) == text[chunks[0].source_start : chunks[-1].source_end]
    assert all("Which service?" in c.contextual_text for c in chunks)
    assert all(len(c.chunk_text) <= 120 for c in chunks)


@pytest.mark.unit
def test_chunk_ids_change_when_section_text_changes() -> None:
    section = MarkdownSection(
        section_id="doc::0",
        content_hash="doc",
        title="Scope",
        level=1,
        line_start=1,
        line_end=2,
        text="# Scope\nOriginal.",
        token_count=0,
        sequence=0,
    )
    updated = section.model_copy(update={"text": "# Scope\nRevised."})
    assert record_chunks(section)[0].chunk_id != record_chunks(updated)[0].chunk_id
