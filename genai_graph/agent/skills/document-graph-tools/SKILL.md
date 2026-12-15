---
name: document-graph-tools
description: Reference for the Document Graph navigation tools (get_folder_toc, get_document_toc, get_section_content, search_sections, list_documents) and the Ladybug schema they traverse. Use to look up exact tool arguments, return shapes, and the Folder/Document/MarkdownSection node model when navigating a document corpus.
---

# Document Graph Tools Reference

## Schema

```
Folder ──CONTAINS──▶ Document ──HAS_SECTION──▶ MarkdownSection ──HAS_SUBSECTION──▶ MarkdownSection ──…
                                                      │
                                                      └──HAS_CHUNK──▶ SectionChunk (vector index)
```

- **Folder** — a source location (directory, zip, or dataset bucket). Key `folder_id`.
- **Document** — a source file, keyed by `content_hash` (xxHash of bytes); carries `filename`,
  `token_count`, `section_count`, routing `description`, and `summary`.
- **MarkdownSection** — one heading-delimited section, keyed by `section_id = "{content_hash}::{sequence}"`.
  Carries `title`, `level`, `text` (raw markdown of the section excluding subsections), `token_count`,
  `sequence`, `description`, `summary`, `keywords`, and `parent_section_id`.
- **SectionChunk** — text chunk for long sections, keyed by `chunk_id = "{section_id}::{chunk_index}"`.
  Indexed by HNSW vector embeddings for semantic search.

---

## Tools Reference

### `get_folder_toc(folder_id: str | None = None) -> str`
List documents in a folder as YAML:
- Returns each document's `id` (`content_hash`), `name` (filename), `sections` count, and one-line `description`.
- When `folder_id` is omitted, lists all documents in the corpus.
- Does not list individual sections — call `get_document_toc` on selected documents.

### `get_document_toc(document_id: str, include_summaries: bool = False, max_level: int | None = None) -> str`
Returns the hierarchical section outline of a single document as YAML:
- `document_id`: accepts content hash (full or prefix), filename, or path.
- `max_level`: restricts depth (e.g. `max_level=2` for top-level headers only).
- `include_summaries`: when `True`, includes section summaries and `Lines A-B` routing summaries for long text.
- Output contains each section's `id` (`{content_hash}::{sequence}`), `title`, and `description`; nested `sections` encode hierarchy.

### `get_section_content(section_ids: str, start_line: int = 1, start_column: int = 1, max_lines: int = 120, max_chars: int = 12000, include_children: bool = True) -> str`
Reads numbered original Markdown with explicit continuation:
- `section_ids`: comma-separated string of 1–10 section IDs.
- Coordinates are 1-based and section-relative, not document line numbers.
- `max_lines` (1–240) and `max_chars` (1000–16000) are shared across every returned section.
- Jump to a TOC summary's `Lines A-B` range with `start_line=A`.
- `PARTIAL` gives exact next `start_line` / `start_column`; follow these when more evidence is needed. A column continuation retains the remainder of an oversized single-line row.
- Short H1 introductions can include direct children within the same budget, each with its own ID. Disable this with `include_children=False`.
- `END` means the section's end was reached, not that every requested or child section was read. Check unread-section indicators.

### `search_sections(query: str, limit: int = 20, folder_id: str | None = None, document_id: str | None = None, mode: str = "hybrid") -> str`
Performs ranked search across section titles, chunk embeddings, keywords, and markdown text:
- `query`: natural language phrase or keyword search query.
- `document_id`: restrict search to a single document (eliminates cross-document noise).
- `folder_id`: restrict search to a specific folder.
- `limit`: maximum number of matching sections to return (default 20).
- `mode`: `"hybrid"` (fuses vector similarity + BM25 keyword search via RRF), `"vector"`, `"bm25"`, or `"cypher"`.
- Returns matching sections ranked best-first with `section_id`, `title`, `score`, `level`, and matching snippet.

### `query_image(image: str, question: str, model: str | None = None) -> str`
Analyze an image using a Vision-Language Model (VLM) to answer visual questions:
- `image`: Image filename (e.g. `'7a8b9c0d.png'`), image hash/name, or local file path found in section markdown comments (e.g. `<!-- Image: {hash}.png -->`).
- `question`: specific question about the image (e.g. `'What is the percentage shown for 2015 in Figure 1?'`).
- `model`: optional VLM model ID (defaults to `'glm_5.3_flash@openrouter'`).
- Note: Max 3 visual image queries are allowed per question. Returns the VLM's visual analysis and answer based on the actual image pixels.

### `list_documents() -> str`
Lists all documents in the corpus with their content hash, filename, section count, and routing description. Equivalent to calling `get_folder_toc()` with no folder.

---

## Idempotence & Schema Tolerance

Tools tolerate partially-ingested or older databases: they omit fields absent in the schema and return clean "No ... found" indicators rather than raising exceptions.
