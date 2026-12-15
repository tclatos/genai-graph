# Document Decomposition & Enrichment Guide

This document describes the multi-tier architecture used in **genai-graph** and **genai-tk** to decompose documents into structured section hierarchies (`Folder → Document → MarkdownSection`) and enrich them with LLM-generated routing descriptions and summaries.

---

## 1. Overview & Problem Statement

Large documents (SEC 10-K/10-Q filings, Treasury Bulletins, legal contracts, reports) vary dramatically in their source structure:
1. **Clean Markdown**: Documents with explicit `#`..`######` heading hierarchies.
2. **Printed Preamble Table of Contents (TOC)**: Documents (like OCR-converted PDFs or EDGAR filings) that have no markdown `#` markers in the body, but possess a rich printed Table of Contents at the beginning (e.g. pages 1–5 / lines 1–350).
3. **Unstructured / Domain Pattern Text**: Documents lacking both markdown markers and a formal printed TOC, but containing domain structural markers (`PART I`, `ITEM 1A`, `NOTE 3`, `TABLE FFO-1`, financial statement titles).
4. **Short / Freeform Documents**: Plain prose requiring an LLM to discover implicit sections.

Previously, using a single full-document LLM call was both token-expensive on 100k+ token documents and prone to hitting context-window safety thresholds (causing silent degradation to unsummarized algorithmic parsing).

---

## 2. The Multi-Tier Decomposition Strategy

The decomposition pipeline uses a multi-tier fallback cascade:

```mermaid
flowchart TD

    Doc[Document Source] --> Strat{structure strategy}

    Strat -->|algo| T1["Tier 1: Markdown-it + Heuristics"]
    Strat -->|toc preamble| T2["Tier 2: Preamble TOC LLM Extraction"]
    Strat -->|llm full| T4["Tier 4: Full Document LLM Call"]

    Strat -->|auto default| AutoCheck{Analyze Preamble and Headings}

    AutoCheck -->|many headings| T1
    AutoCheck -->|toc detected| T2
    AutoCheck -->|small document| T4
    AutoCheck -->|fallback| T3["Tier 3: Domain Heuristics and Regexp"]

    T1 --> HeadingAnchors["Heading Anchors"]
    T2 --> HeadingAnchors
    T3 --> HeadingAnchors
    T4 --> HeadingAnchors

    HeadingAnchors --> Slicing["slice sections"]

    Slicing --> SumCheck{"generate summaries"}

    SumCheck -->|false| DoneNoSum["DocumentGraph"]
    SumCheck -->|true| Enrich["Enrich Sections"]

    Enrich --> Graph["Ladybug Graph DB"]
```

---

### Tier 1: Native CommonMark (`markdown-it-py`)
- **When used**: Hand-crafted Markdown or converters that emit consistent `#`..`######` headings.
- **Mechanism**: Parses AST tokens with `markdown-it-py` to ignore headings inside code blocks, blockquotes, or tables.
- **Cost**: 0 LLM calls, instantaneous.

---

### Tier 2: Preamble TOC Extraction (`toc_preamble`)
- **When used**: Documents containing a Table of Contents near the top (detected by `_TOC_HEADER_RE` in the first 500 lines) but lacking rich `#` headings in the body.
- **Mechanism**:
  1. `_extract_toc_excerpt(raw)` extracts candidate TOC lines (first ~250–350 lines).
  2. A lightweight/flash model extracts a structured `DocumentTocPreamble` containing document overview (`document_description`, `document_summary`) and ordered `TocPreambleEntry(title, level, page)`.
  3. `anchor_toc_preamble` scans the document body following the TOC block to anchor each title to its exact line number.
- **Cost**: ~1,000–2,000 input tokens total, even for 100,000+ token documents.

---

### Tier 3: Domain Pattern Heuristics & Preamble Filtering
- **When used**: Filings without markdown `#` markers or printed TOC blocks.
- **Mechanism**: Uses `_HEURISTIC_HEADING_RE` in `tree_parser.py` to recognize:
  - Document structural prefixes: `PART`, `ITEM`, `SECTION`, `CHAPTER`, `NOTE`, `EXHIBIT`, `APPENDIX`.
  - Tabular listings & charts: `TABLE FFO-1`, `CHART A`, `SCHEDULE 14A`.
  - Financial statements: `CONSOLIDATED STATEMENTS OF OPERATIONS`, `BALANCE SHEETS`, `BILAN`.
  - Standalone multi-word uppercase titles surrounded by blank lines, while filtering spurious cover boilerplate, publisher headers, and standalone date lines.

---

### Smart Table Condensation & Hierarchical Parallel Summarization

To achieve fast, high-quality summarization without blowing up prompt budgets or losing critical aggregate metrics:
1. **Content-aware table handling**: Small tables and prose/Q&A tables retain their contents in summarizer input. Only large, predominantly numeric tables are sampled (headers, first 3 and last 2 rows, explicit omission notice). Classification is a best-effort cell heuristic, not a document-domain switch; raw graph text is never sampled.
2. **Hierarchical L1 Branch Grouping**: Sections are grouped by top-level Level 1 headings with their nested Level 2–6 descendant subsections.
3. **Parallel LLM Worker Pool**: Each branch is summarized concurrently across worker threads, instructing the LLM to inspect table headers and sampled rows to produce specific routing descriptions (e.g. resolving `Table 1` to *"Monthly receipts from individual income tax, corporation tax, and customs"*).

Long narrative sections (over 120 lines or 3,000 estimated tokens), including
text presented as a table, also receive summaries of contiguous parts. Each
part is bounded at a paragraph/row boundary near 1,500 estimated tokens or
120 lines. The parser, not the LLM, assigns inclusive section-relative ranges:
`Lines 1-54: ...`, `Lines 55-120: ...`. They are stored in the existing section
summary; no fact/run graph nodes or evidence-extraction stage are involved.
An indivisible source line can exceed the target token size. Failed parts are
marked `UNSUMMARIZED`, reported as build warnings, and not cached as complete.

Explicit source cautions such as “NOT THE CORRECT FILE” are retained prominently
in section and document routing text. They do not automatically exclude a file.
Summaries route reads; answers still require inspecting the original source.

For degenerate flat headings, a leading uppercase document title parents the
following numbered/title-case sections. Standalone uppercase headings and bold
subheads provide conservative fallback anchors. Real mixed-level Markdown stays
authoritative; code, quoted text and table cells are not heading candidates.

---

### Tier 4: Full-Document LLM Extraction (`llm_full`)
- **When used**: For short-to-medium documents ($< 35\text{k}$ tokens) when full structural discovery is explicitly requested.
- **Mechanism**: Condenses tables and runs full prompt through the LLM.

---

## 3. Decoupling Structure Discovery from Summarization

The configuration cleanly separates **how sections are discovered** from **whether they receive LLM descriptions and summaries**:

### In `config/docgraph.yaml`:

```yaml
docgraph_profiles:
  default:
    llms:
      summary: deepseek-v4-flash-0731@openrouter  # Model used for outline structure and summaries
      image: null                                # Optional VLM for image analysis

    build:
      structure_strategy: auto                    # auto | algo | toc_preamble | llm_full
      generate_summaries: true                    # true = generate descriptions & summaries; false = structure only
      summary_min_tokens: 800                     # threshold for generating detailed paragraph summaries
      context_safety_ratio: 0.9
      fts: true                                   # BM25 full-text search index over MarkdownSection
      chunk_size_tokens: 1500
      workers: 4
      skip_ocr: false
      force: false
```

### In Python / Workflows:

```python
from genai_graph.orchestration.document_graph_flow import document_graph_flow

result = document_graph_flow(
    sources=["./data/markdown_multi"],
    db_path="./data/kg/officeqa.db",
    llm="deepseek-v4-flash-0731@openrouter",
    structure_strategy="auto",  # or "toc_preamble", "algo", "llm_full"
    generate_summaries=True,
    summary_min_tokens=800,
    workers=4,
)
```

---

## 4. Summary & Description Roles in Agent Navigation

When `summaries: true` is enabled:
1. **`description` (One Sentence, $\le 20$ words)**:
   - Generated for **every section**.
   - Acts as the primary **routing signal** when an agent inspects the document TOC via `get_document_toc`.
   - Strips redundant restatements (e.g. if the title is "Executive Officers", a description repeating "Lists executive officers" is dropped to null).
2. **`summary` (Short Paragraph, $\le 60$ words)**:
   - Generated only for substantial sections ($\ge 800$ tokens).
   - Acts as the **triage signal** for an agent deciding whether to load the full section content with `get_section_content`.
3. **`keywords` (3–7 Terms/Phrases)**:
   - Extracted per section during BAML outline extraction (`document_outline.baml`).
   - Captures key domain entities, metrics, table/figure titles, and abbreviations.
   - Indexed in the BM25 full-text search index and embedded in SectionChunk header context.

---

## 5. Table Truncation & Multimodal Handling in Outline Generation

To prevent prompt token blowups and maintain high extraction reliability on complex enterprise documents:

1. **Large Table Truncation**: Tables longer than 30 lines are automatically truncated with head/tail sampling when constructing LLM prompts (`_clean_markdown_for_prompt` / `_truncate_html_table_for_outline`). Column headers and edge rows are preserved while middle rows are collapsed with an informative comment `<!-- ... N lines of table omitted for outline summary ... -->`.
2. **Lossless HTML Table Normalization**: Simple HTML tables without `rowspan`/`colspan` are converted to standard Markdown tables, reducing token consumption. Complex tables are kept as HTML with structural dimensions annotated.
3. **Embedded Image Descriptions**: Uncaptioned images ($>10\text{ KB}$) are described using VLM models and cached in the KV-store. Section markdown retains these descriptions, allowing text-based search to surface sections with visual charts and diagrams. Visual inspection is delegated to `query_image` with a strict per-task call budget.
