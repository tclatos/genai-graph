"""Unit tests for outline extraction (LLM boundary monkeypatched, no database)."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from genai_graph.kg.document_graph.outline_extract import (
    BranchOutline,
    DocumentOutline,
    OutlineConfig,
    OutlineEntry,
    SummaryPart,
    _cache_path,
    _resolve_llm_id,
    extract_outline,
)


def _outline() -> DocumentOutline:
    """A minimal content-free outline returned by the fake LLM."""
    return DocumentOutline(
        document_description="A doc.",
        document_summary="A doc summary.",
        sections=[
            OutlineEntry(title="Title", level=1, description="Company overview and fiscal-year basis."),
            OutlineEntry(
                title="Section A", level=2, description="Product lines and target markets.", summary="A summary."
            ),
        ],
    )


def _config(tmp_path: Path) -> OutlineConfig:
    return OutlineConfig(llm="fake@fake", cache_root=str(tmp_path))


@pytest.mark.unit
def test_source_ranges_are_cached_but_not_requested_from_model() -> None:
    outline = _outline()
    outline.sections[0].parts = [SummaryPart(line_start=1, line_end=10, summary="Source overview.")]
    restored = DocumentOutline.model_validate_json(outline.model_dump_json())
    assert restored.sections[0].parts == outline.sections[0].parts
    schema = DocumentOutline.model_json_schema()
    assert "root_parts" not in schema["properties"]
    assert "parts" not in schema["$defs"]["OutlineEntry"]["properties"]


@pytest.mark.unit
@pytest.mark.parametrize("html", [False, True])
def test_text_tables_retain_middle_answers(html: bool) -> None:
    from genai_graph.kg.document_graph.outline_extract import _clean_markdown_for_prompt

    rows = [f"| Question {i}? | Answer: responsibility remains with customer {i}. |" for i in range(20)]
    raw = "| Question | Answer |\n|---|---|\n" + "\n".join(rows) + "\n"
    if html:
        raw = (
            "<table>\n"
            + "\n".join(
                f"<tr><td>Question {i}?</td><td>Answer: responsibility remains with customer {i}.</td></tr>"
                for i in range(40)
            )
            + "\n</table>"
        )
    assert "responsibility remains with customer 10" in _clean_markdown_for_prompt(raw)


@pytest.mark.unit
def test_large_numeric_table_still_has_bounded_sample() -> None:
    from genai_graph.kg.document_graph.outline_extract import _clean_markdown_for_prompt

    raw = "| Year | Count | Cost |\n|---|---|---|\n" + "".join(f"| {2000 + i} | {i} | {i * 10} |\n" for i in range(40))
    assert "table rows omitted" in _clean_markdown_for_prompt(raw)


@pytest.mark.unit
def test_long_text_has_exact_range_summaries_and_source_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from genai_graph.kg.document_graph.outline_merge import merge_outline
    from genai_graph.kg.document_graph.tree_parser import detect_headings, slice_sections

    raw = "# Questions\n\n**NOT THE CORRECT FILE**\n\n" + "".join(
        f"Topic {i}: supplier obligations and concrete source conditions.\n\n" for i in range(150)
    )
    captured: list[str] = []

    def branch(**kwargs) -> BranchOutline:
        captured.append(kwargs["branch_raw"])
        title, level, _ = kwargs["branch_headings"][0]
        return BranchOutline(sections=[OutlineEntry(title=title, level=level, summary="Supplier obligations.")])

    monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda _: None)
    monkeypatch.setattr(
        "genai_graph.kg.document_graph.outline_extract._call_llm",
        lambda **_: DocumentOutline(
            document_description="Questions and answers.",
            document_summary="Customer responses.",
            sections=[OutlineEntry(title="Questions", level=1)],
        ),
    )
    monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_branch_llm", branch)
    result = extract_outline(raw, "ranges", "qa.md", _config(tmp_path), warnings=[])
    assert result.outline is not None
    parts = result.outline.sections[0].parts
    assert parts[0].line_start == 1
    source_lines = slice_sections(raw, detect_headings(raw))[0].text.splitlines()
    assert parts[-1].line_end == len(source_lines)
    assert all(a.line_end + 1 == b.line_start for a, b in pairwise(parts))
    assert "\n".join(captured).splitlines() == source_lines
    assert "NOT THE CORRECT FILE" in result.outline.document_description
    merged = merge_outline(raw, result.outline, detect_headings(raw))
    assert f"Lines {parts[-1].line_start}-{parts[-1].line_end}" in (merged[0].summary or "")


@pytest.mark.unit
class TestExtractOutline:
    def test_success_extracts_and_caches(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", lambda **kwargs: _outline())
        config = _config(tmp_path)
        warnings: list[str] = []

        # Heading-bearing markdown: the LLM outline (Title, Section A) is aligned
        # back onto the detected headings (verbatim title + algorithmic level).
        md_text = "# Title\n\n## Section A\n\nbody\n"
        result = extract_outline(md_text, "deadbeef", "doc.md", config, warnings=warnings)

        assert result.outline is not None
        assert result.degraded is False
        assert result.llm_calls == 1
        assert len(result.outline.sections) == 2
        assert result.outline.sections[0].title == "Title"
        assert result.outline.sections[0].level == 1  # algorithmic level is authoritative
        assert result.outline.sections[0].description == "Company overview and fiscal-year basis."
        assert list(tmp_path.rglob("*.json"))  # cache file written

    def test_prompt_uses_template_variables_not_baked_text(self, tmp_path: Path) -> None:
        # The user message must reference {raw}/{headings}/{filename} as template
        # variables (filled at invoke time), not bake the source text into the
        # template string — otherwise Markdown braces like LaTeX `^{(1)}` would be
        # parsed as prompt-template variables and crash rendering.
        from genai_graph.kg.document_graph.outline_extract import _build_prompt

        _system, user = _build_prompt(filename="doc.md", raw="SHOULD_NOT_APPEAR", config=_config(tmp_path))

        assert "{filename}" in user
        assert "{raw}" in user
        assert "{headings}" in user
        assert "SHOULD_NOT_APPEAR" not in user

    def test_cache_hit_avoids_llm_call(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[dict] = []

        def fake_call_llm(**kwargs) -> DocumentOutline:
            calls.append(kwargs)
            return _outline()

        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", fake_call_llm)
        config = _config(tmp_path)
        warnings: list[str] = []

        first = extract_outline("body", "deadbeef", "doc.md", config, warnings=warnings)
        second = extract_outline("body", "deadbeef", "doc.md", config, warnings=warnings)

        assert first.llm_calls == 1
        assert second.llm_calls == 0  # cache hit resets the per-invocation count
        assert len(calls) == 1  # the LLM was called only once

    def test_over_context_window_degrades_without_llm_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: list[dict] = []

        def fake_call_llm(**kwargs) -> DocumentOutline:
            called.append(kwargs)
            return _outline()

        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract.count_tokens", lambda text: 100_000)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: 1000)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", fake_call_llm)
        config = _config(tmp_path)
        config.context_safety_ratio = 0.9
        warnings: list[str] = []

        result = extract_outline("body", "deadbeef", "doc.md", config, warnings=warnings)

        assert result.degraded is True
        assert result.outline is None
        assert result.reason == "context_window_overflow"
        assert warnings  # surfaced a human-readable degrade reason
        assert called == []  # no LLM call made

    def test_llm_failure_degrades(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_call_llm(**kwargs) -> DocumentOutline:
            raise ValueError("boom")

        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", fake_call_llm)
        config = _config(tmp_path)
        warnings: list[str] = []

        result = extract_outline("body", "deadbeef", "doc.md", config, warnings=warnings)

        assert result.degraded is True
        assert result.reason == "llm_call_failed"
        assert any("LLM call failed" in w for w in warnings)

    def test_corrupt_cache_is_re_extracted(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", lambda **kwargs: _outline())
        config = _config(tmp_path)
        warnings: list[str] = []

        # Poison the cache with garbage so _load_cached returns None.
        cache_path = _cache_path(config, _resolve_llm_id(config), "deadbeef")
        assert cache_path is not None
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("{ not valid json", encoding="utf-8")

        result = extract_outline("body", "deadbeef", "doc.md", config, warnings=warnings)

        assert result.outline is not None
        assert result.llm_calls == 1  # re-extracted despite a present-but-corrupt cache

    def test_preamble_toc_extraction_and_anchoring(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_graph.kg.document_graph.outline_extract import (
            DocumentTocPreamble,
            TocPreambleEntry,
            extract_toc_from_preamble,
        )

        doc_text = """
Table of Contents

1. Overview ................. 1
2. Financials ............... 5

Page 1

# Overview
This is the overview body.

Page 5

# Financials
These are the financials.
"""
        fake_toc = DocumentTocPreamble(
            document_title="Test Document",
            entries=[
                TocPreambleEntry(title="Overview", level=1, page="1"),
                TocPreambleEntry(title="Financials", level=1, page="5"),
            ],
        )
        monkeypatch.setattr(
            "genai_graph.kg.document_graph.outline_extract._call_toc_preamble_llm",
            lambda **kwargs: fake_toc,
        )
        config = _config(tmp_path)
        config.structure_strategy = "toc_preamble"
        warnings: list[str] = []

        anchored, toc = extract_toc_from_preamble(doc_text, "doc.md", config, warnings=warnings)
        assert toc is not None
        assert len(anchored) == 2
        assert anchored[0][0] == "Overview"
        assert anchored[1][0] == "Financials"

    def test_structure_strategy_algo_no_summaries(self, tmp_path: Path) -> None:
        doc_text = """
# Section One
Text 1

## Section Two
Text 2
"""
        config = _config(tmp_path)
        config.structure_strategy = "algo"
        config.generate_summaries = False
        warnings: list[str] = []

        res = extract_outline(doc_text, "algo_hash", "doc.md", config, warnings=warnings)
        assert res.outline is not None
        assert len(res.outline.sections) == 2
        assert res.llm_calls == 0


@pytest.mark.unit
class TestSmartTableCondensation:
    def test_condenses_table_with_head_and_tail(self) -> None:
        from genai_graph.kg.document_graph.outline_extract import _condense_table_smart

        table = (
            "| Month | Receipts | Outlays | Balance |\n"
            "|---|---|---|---|\n"
            "| Jan 1940 | 10 | 20 | -10 |\n"
            "| Feb 1940 | 12 | 22 | -10 |\n"
            "| Mar 1940 | 15 | 25 | -10 |\n"
            "| Apr 1940 | 18 | 28 | -10 |\n"
            "| May 1940 | 20 | 30 | -10 |\n"
            "| Jun 1940 | 22 | 32 | -10 |\n"
            "| Jul 1940 | 25 | 35 | -10 |\n"
            "| Aug 1940 | 28 | 38 | -10 |\n"
            "| Sep 1940 | 30 | 40 | -10 |\n"
            "| Total 1940 | 180 | 270 | -90 |\n"
        )
        condensed = _condense_table_smart(table, head_rows=3, tail_rows=2)
        assert "Jan 1940" in condensed
        assert "Mar 1940" in condensed
        assert "Total 1940" in condensed
        assert "Sep 1940" in condensed
        assert "table rows omitted" in condensed
        # Should not contain middle row Apr 1940
        assert "Apr 1940" not in condensed


@pytest.mark.unit
class TestRestatementFilter:
    def test_restatement_descriptions_are_dropped(self) -> None:
        from genai_graph.kg.document_graph.outline_extract import _is_title_restatement

        assert _is_title_restatement("PART I", "Begins Part I of the annual report.")
        assert _is_title_restatement("Gaming Segment", "Introduces the Gaming segment.")
        assert _is_title_restatement("Our Strategy", "Outlines our strategy.")
        assert not _is_title_restatement("Data Center Products", "Lists server CPUs, GPUs and DPUs.")
        assert not _is_title_restatement(
            "Non-custom products", "Off-the-shelf CPUs/GPUs recognized on delivery (ASC 606)."
        )


@pytest.mark.unit
class TestSectionBranching:
    def test_splits_into_l1_branches(self) -> None:
        from genai_graph.kg.document_graph.outline_extract import _split_into_section_branches

        raw = (
            "# PART I\nText I\n"
            "## Item 1. Business\nDetails on business\n"
            "## Item 1A. Risk Factors\nDetails on risks\n"
            "# PART II\nText II\n"
            "## Item 7. MD&A\nAnalysis\n"
            "## Item 8. Financial Statements\nTables\n"
        )
        headings = [
            ("PART I", 1, 1),
            ("Item 1. Business", 2, 3),
            ("Item 1A. Risk Factors", 2, 5),
            ("PART II", 1, 7),
            ("Item 7. MD&A", 2, 9),
            ("Item 8. Financial Statements", 2, 11),
        ]
        branches = _split_into_section_branches(raw, headings)
        assert len(branches) == 2
        assert branches[0].branch_title == "PART I"
        assert len(branches[0].sections) == 3
        assert branches[1].branch_title == "PART II"
        assert len(branches[1].sections) == 3

    def test_parallel_branch_summarization(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_graph.kg.document_graph.outline_extract import (
            BranchOutline,
            OutlineEntry,
            extract_outline,
        )

        doc_text = (
            "# PART I\nText I\n"
            "## Item 1. Business\nDetails on business\n"
            "# PART II\nText II\n"
            "## Item 7. MD&A\nAnalysis\n"
            "# PART III\nText III\n"
            "## Item 10. Directors\nDirectors list\n"
        )

        def fake_call_branch_llm(**kwargs) -> BranchOutline:
            branch_headings = kwargs["branch_headings"]
            entries = [
                OutlineEntry(
                    title=h[0],
                    level=h[1],
                    description=f"Concrete description for {h[0]}",
                )
                for h in branch_headings
            ]
            return BranchOutline(sections=entries)

        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_branch_llm", fake_call_branch_llm)
        monkeypatch.setattr(
            "genai_graph.kg.document_graph.outline_extract._synthesize_document_summary",
            lambda **kwargs: ("Overall doc description", "Overall doc summary"),
        )

        config = _config(tmp_path)
        config.workers = 3
        warnings: list[str] = []

        result = extract_outline(doc_text, "multi_branch_hash", "doc.md", config, warnings=warnings)
        assert result.outline is not None
        assert len(result.outline.sections) == 6
        assert result.outline.document_description == "Overall doc description"
        assert result.llm_calls == 4  # 3 branches + 1 document synthesis

    def test_branch_outline_coerces_bare_list(self) -> None:
        # Some models return the section entries as a bare JSON array instead of
        # the {"sections": [...]} wrapper — validation must still succeed.
        from genai_graph.kg.document_graph.outline_extract import BranchOutline

        raw_list = [
            {
                "title": "Table PDO-2.--Offerings of Bills",
                "level": 3,
                "description": "Offerings of bills.",
                "summary": None,
            }
        ]
        coerced = BranchOutline.model_validate(raw_list)
        assert len(coerced.sections) == 1
        assert coerced.sections[0].title == "Table PDO-2.--Offerings of Bills"
        wrapper = BranchOutline.model_validate({"sections": raw_list})
        assert len(wrapper.sections) == 1

    def test_clean_outline_drops_restatements_keeps_substantive(self, tmp_path: Path) -> None:
        from genai_graph.kg.document_graph.outline_extract import _clean_outline

        outline = DocumentOutline(
            document_description="A doc.",
            document_summary="A doc summary.",
            sections=[
                OutlineEntry(title="PART I", level=1, description="Begins Part I of the annual report."),
                OutlineEntry(title="Data Center Products", level=2, description="Server CPUs, GPUs and DPUs."),
                OutlineEntry(title="Index", level=1, description=None),
            ],
        )
        cleaned = _clean_outline(outline, _config(tmp_path))
        descs = [s.description for s in cleaned.sections]
        assert descs[0] is None  # restatement dropped
        assert descs[1] == "Server CPUs, GPUs and DPUs."  # substantive kept


@pytest.mark.unit
class TestLinkMLContractAndExtraction:
    def test_linkml_contract_loads(self) -> None:
        from genai_graph.kg.document_graph.outline_extract import _get_outline_contract

        contract = _get_outline_contract()
        assert contract is not None
        classes = contract.schemaview.all_classes()
        assert "DocumentOutline" in classes
        assert "BranchOutline" in classes
        assert "DocumentTocPreamble" in classes
        assert "OutlineEntry" in classes
        assert "TocPreambleEntry" in classes
        assert "DocumentSummarySynthesis" in classes

    def test_no_baml_dependency_imported(self) -> None:
        import sys

        assert "baml_py" not in sys.modules
        assert "baml_lib" not in sys.modules
        assert "genai_graph.baml_client" not in sys.modules

    def test_branch_summarization_matches_tolerantly_across_whitespace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from genai_graph.kg.document_graph.outline_extract import (
            BranchOutline,
            OutlineEntry,
            SectionBranch,
            _summarize_branch_one,
        )
        from genai_graph.kg.document_graph.tree_parser import FlatSection

        branch = SectionBranch(
            branch_title="Signatures",
            sections=[
                FlatSection(
                    title="ALKO OY\t\t\t\t\t[SUPPLIER’S NAME]",
                    level=2,
                    line_start=1,
                    line_end=5,
                    text="ALKO OY\t\t\t\t\t[SUPPLIER’S NAME]\n\nSignatures block",
                    token_count=10,
                )
            ],
        )

        # The LLM returns the title with clean whitespace (spaces instead of tabs)
        fake_llm_out = BranchOutline(
            sections=[
                OutlineEntry(
                    title="ALKO OY [SUPPLIER’S NAME]",
                    level=2,
                    description="Execution and signature blocks of the contracting parties.",
                )
            ]
        )
        monkeypatch.setattr(
            "genai_graph.kg.document_graph.outline_extract._call_branch_llm_with_retry",
            lambda **kwargs: fake_llm_out,
        )

        entries = _summarize_branch_one(
            branch=branch,
            filename="doc.md",
            config=_config(tmp_path),
            llm_id="fake@fake",
            warnings=[],
        )
        assert len(entries) == 1
        assert entries[0].title == "ALKO OY\t\t\t\t\t[SUPPLIER’S NAME]"
        assert entries[0].description == "Execution and signature blocks of the contracting parties."

    @pytest.mark.anyio
    async def test_aextract_outline_async(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_graph.kg.document_graph.outline_extract import aextract_outline

        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", lambda **kwargs: _outline())
        config = _config(tmp_path)
        warnings: list[str] = []

        md_text = "# Title\n\n## Section A\n\nbody\n"
        result = await aextract_outline(md_text, "async_deadbeef", "doc.md", config, warnings=warnings)

        assert result.outline is not None
        assert result.degraded is False
        assert result.llm_calls == 1
        assert len(result.outline.sections) == 2

    @pytest.mark.anyio
    async def test_aextract_outlines_batch_concurrent(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_graph.kg.document_graph.outline_extract import aextract_outlines_batch

        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", lambda **kwargs: _outline())
        config = _config(tmp_path)

        docs = [
            ("# Doc 1\n\n## S1\nText\n", "digest1", "doc1.md"),
            ("# Doc 2\n\n## S2\nText\n", "digest2", "doc2.md"),
            ("# Doc 3\n\n## S3\nText\n", "digest3", "doc3.md"),
        ]
        results = await aextract_outlines_batch(docs, config, concurrency=2)

        assert len(results) == 3
        for res, _warns in results:
            assert res.outline is not None
            assert len(res.outline.sections) == 2

    @pytest.mark.anyio
    async def test_document_graph_factory_aextract_outlines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from genai_graph.kg.factories.document_graph_factory import DocumentGraphFactory

        doc1 = tmp_path / "doc1.md"
        doc1.write_text("# Doc 1\n\n## S1\nText\n", encoding="utf-8")
        doc2 = tmp_path / "doc2.md"
        doc2.write_text("# Doc 2\n\n## S2\nText\n", encoding="utf-8")

        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._context_window_for", lambda llm_id: None)
        monkeypatch.setattr("genai_graph.kg.document_graph.outline_extract._call_llm", lambda **kwargs: _outline())

        factory = DocumentGraphFactory(sources=[str(tmp_path)], outline_config=_config(tmp_path / "cache"))
        stats = await factory.aextract_outlines(concurrency=2)

        assert stats.total_files == 2
        assert stats.degraded_count == 0
        assert stats.llm_calls == 2
