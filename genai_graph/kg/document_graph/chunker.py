"""Token-budget chunking for Document Graph sections.

A ``MarkdownSection`` whose ``text`` exceeds the chunk budget is split into
consecutive ~budget-token pieces at paragraph (blank-line) boundaries, so a
chunk never cuts a paragraph in half. When a paragraph contains a large Markdown
pipe table exceeding the budget, it is split row-by-row with repeated column
headers and unit annotations so sub-tables preserve full tabular context.
Non-table paragraphs larger than the budget are split by words. Short sections
yield a single chunk equal to the whole section text. Chunks are the unit of
semantic embedding (see :mod:`genai_graph.kg.document_graph.retrieval`); the
section hierarchy itself is unchanged.
"""

from __future__ import annotations

import re

from genai_tk.utils.hashing import buffer_digest
from genai_tk.utils.tokens import count_tokens
from genai_tk.workflow.rag.chonkie_splitter import is_markdown_table, split_markdown_table

from genai_graph.kg.nodes.document_section import MarkdownSection, SectionChunk

_PARA_SPLIT = re.compile(r"\n\s*\n")
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")


def record_chunks(section: MarkdownSection, *, max_chars: int = 2500) -> list[SectionChunk]:
    """Split a stored section into citable rows and paragraphs with exact source offsets.

    Offsets are relative to ``section.text`` and the end is exclusive. Table headers
    and the heading are retrieval context only; they are not part of a row's quote.
    """
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    fingerprint = buffer_digest(f"record-v1:{max_chars}".encode())
    text = section.text
    revision = buffer_digest(f"{section.title}\0{text}".encode())
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    offset = 0
    for line in lines:
        offsets.append(offset)
        offset += len(line)

    chunks: list[SectionChunk] = []

    def add(start: int, end: int, kind: str, context: str, locator: str) -> None:
        while start < end:
            part_end = min(start + max_chars, end)
            if part_end < end:
                # Prefer a word boundary, but never lose characters from the source span.
                boundary = text.rfind(" ", start + max_chars // 2, part_end)
                if boundary > start:
                    part_end = boundary + 1
            source = text[start:part_end]
            if source.strip():
                index = len(chunks)
                line_start = section.line_start + text.count("\n", 0, start)
                line_end = section.line_start + text.count("\n", 0, max(start, part_end - 1))
                chunks.append(
                    SectionChunk(
                        chunk_id=f"{section.section_id}::r{fingerprint}::{revision}::{index}",
                        section_id=section.section_id,
                        content_hash=section.content_hash,
                        chunk_index=index,
                        chunk_text=source,
                        token_count=count_tokens(source),
                        kind=kind,
                        locator=locator,
                        source_start=start,
                        source_end=part_end,
                        line_start=line_start,
                        line_end=line_end,
                        contextual_text=f"{context}\n{source}" if context else source,
                        chunker_fingerprint=fingerprint,
                    )
                )
            start = part_end

    i = 0
    paragraph_start: int | None = None
    paragraph_number = 0
    table_number = 0

    def flush(end: int) -> None:
        nonlocal paragraph_start, paragraph_number
        if paragraph_start is not None:
            paragraph_number += 1
            add(
                paragraph_start,
                end,
                "paragraph",
                section.title,
                f"{section.title} · paragraph {paragraph_number}",
            )
            paragraph_start = None

    while i < len(lines):
        line = lines[i]
        if re.match(r"^#{1,6}\s+", line) and paragraph_start is None:
            i += 1
            continue
        if line.lstrip().startswith("|") and i + 1 < len(lines) and _TABLE_SEPARATOR.match(lines[i + 1].strip()):
            flush(offsets[i])
            table_number += 1
            header = line.strip()
            i += 2
            row = 0
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                row += 1
                start = offsets[i]
                end = start + len(lines[i])
                cells = lines[i].strip().strip("|").split("|")
                lead_count = max(1, min(2, len(cells) - 1))
                lead = " | ".join(cell.strip() for cell in cells[:lead_count])[: max_chars // 3]
                context = f"{section.title}\n{header}\n{lead}"
                add(start, end, "table_row", context, f"{section.title} · table {table_number} · row {row}")
                i += 1
            continue
        if not line.strip():
            flush(offsets[i])
        elif paragraph_start is None:
            paragraph_start = offsets[i]
        i += 1
    flush(len(text))
    return chunks


def split_paragraphs(text: str) -> list[str]:
    """Return the non-empty paragraph blocks of *text* (split on blank lines)."""
    return [p for p in _PARA_SPLIT.split(text) if p.strip()]


def _hard_split(text: str, *, size_tokens: int) -> list[str]:
    """Split a non-table paragraph with no usable paragraph breaks that exceeds the budget, by words."""
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    cur = ""
    for w in words:
        candidate = (cur + " " + w) if cur else w
        if cur and count_tokens(candidate) > size_tokens:
            chunks.append(cur)
            cur = w
        else:
            cur = candidate
    if cur:
        chunks.append(cur)
    return chunks


def chunk_section_text(text: str, *, size_tokens: int) -> list[tuple[str, int]]:
    """Split *text* into chunks of at most ~*size_tokens* tokens.

    Preserves Markdown tables by splitting large tables row-wise with repeated
    headers on continuation chunks.

    Args:
        text: A section's own Markdown text (heading line + body).
        size_tokens: Target chunk size; sections longer than this are split into
            consecutive ~*size_tokens*-token pieces at paragraph boundaries.

    Returns:
        A list of ``(chunk_text, token_count)`` pairs in document order. Short
        or empty text yields a single chunk (or none for blank text).
    """
    if not text or not text.strip():
        return []
    if count_tokens(text) <= size_tokens:
        return [(text, count_tokens(text))]

    chunks: list[str] = []
    buf = ""
    buf_tokens = 0
    for para in split_paragraphs(text):
        para_tokens = count_tokens(para)
        if para_tokens > size_tokens:
            if buf:
                chunks.append(buf)
                buf, buf_tokens = "", 0
            if is_markdown_table(para):
                table_chunks = split_markdown_table(para, max_tokens=size_tokens)
                chunks.extend(table_chunks)
            else:
                chunks.extend(_hard_split(para, size_tokens=size_tokens))
            continue
        if buf and buf_tokens + para_tokens > size_tokens:
            chunks.append(buf)
            buf, buf_tokens = "", 0
        buf = (buf + "\n\n" + para) if buf else para
        buf_tokens += para_tokens
    if buf:
        chunks.append(buf)
    return [(c, count_tokens(c)) for c in chunks]
