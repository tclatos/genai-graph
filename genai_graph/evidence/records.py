"""Split Markdown documents into small citable records.

A *record* is the unit that search ranks, extraction reads and citations point
to. Two kinds exist:

- **table rows**: each data row of a Markdown table, rendered as
  ``header: value`` pairs, so a Q&A row keeps its question next to its answer;
- **paragraphs**: prose between blank lines, merged while short and split while
  long, each prefixed with its heading path.

Records never exceed ``max_chars``: an oversized row or paragraph is split at
paragraph or sentence boundaries and every part repeats the row's leading
context (typically the question), so a long answer is never cut silently.

Example:
    ```python
    records = split_markdown_records(markdown_text, doc_id="answers_08_08")
    print(records[0].locator, records[0].text[:80])
    ```
"""

from __future__ import annotations

import re

from genai_graph.evidence.models import EvidenceRecord

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_IMAGE_RE = re.compile(r"^\s*!\[[^\]]*\]\([^)]*\)\s*$")
_GENERIC_COL_RE = re.compile(r"^(col(umn)?\s*\d+|unnamed:?\s*\d+)$", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")
_WS_RE = re.compile(r"[ \t]+")


def strip_markdown_noise(text: str) -> str:
    """Remove HTML comments (converter provenance) and normalize line endings."""
    return _COMMENT_RE.sub("", text).replace("\r\n", "\n")


def _split_cells(line: str) -> list[str]:
    stripped = line.strip()
    stripped = stripped.removeprefix("|")
    stripped = stripped.removesuffix("|")
    cells = re.split(r"(?<!\\)\|", stripped)
    return [_WS_RE.sub(" ", _BR_RE.sub(" / ", c)).strip() for c in cells]


def _render_row(headers: list[str], cells: list[str]) -> tuple[str, str]:
    """Render a row as ``header: value`` pairs; return (full text, leading context)."""
    parts: list[str] = []
    seen_values: set[str] = set()
    for idx, value in enumerate(cells):
        if not value or value in seen_values:
            continue
        seen_values.add(value)
        header = headers[idx] if idx < len(headers) else ""
        if header and not _GENERIC_COL_RE.match(header) and header != value:
            parts.append(f"{header}: {value}")
        else:
            parts.append(value)
    text = " | ".join(parts)
    context = " | ".join(parts[: max(1, min(3, len(parts) - 1))])
    return text, context


def _split_long(body: str, context: str, max_chars: int) -> list[str]:
    """Split *body* into parts of at most *max_chars*, each prefixed by *context*."""
    if len(body) <= max_chars:
        return [body]
    prefix = (context[: max_chars // 3] + " … ") if context else ""
    room = max(200, max_chars - len(prefix))
    pieces: list[str] = []
    for chunk in re.split(r"\n\s*\n| / ", body):
        chunk = chunk.strip()
        if not chunk:
            continue
        if len(chunk) <= room:
            pieces.append(chunk)
            continue
        current = ""
        for sentence in _SENTENCE_SPLIT_RE.split(chunk):
            while len(sentence) > room:
                pieces.append(sentence[:room])
                sentence = sentence[room:]
            if current and len(current) + 1 + len(sentence) > room:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)
    parts: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > room:
            parts.append(current)
            current = piece
        else:
            current = f"{current}\n{piece}".strip()
    if current:
        parts.append(current)
    return [parts[0], *(prefix + p for p in parts[1:])] if parts else [body[:max_chars]]


def split_markdown_records(
    markdown: str,
    doc_id: str,
    *,
    max_chars: int = 2500,
    min_paragraph_chars: int = 250,
) -> list[EvidenceRecord]:
    """Split one Markdown document into table-row and paragraph records.

    Args:
        markdown: Document text.
        doc_id: Stable document identifier used as record-ID prefix.
        max_chars: Upper bound for a record's body; longer content is split with repeated context.
        min_paragraph_chars: Consecutive short paragraphs under one heading are merged up to this size.

    Returns:
        Records in document order.
    """
    lines = strip_markdown_noise(markdown).split("\n")
    records: list[EvidenceRecord] = []
    headings: list[tuple[int, str]] = []
    table_counter: dict[tuple[str, ...], int] = {}
    paragraph_counter: dict[tuple[str, ...], int] = {}
    buffer: list[str] = []
    buffer_start = 0

    def heading_path() -> list[str]:
        return [h for _, h in headings]

    def add(kind: str, body: str, locator: str, line_no: int, context: str = "") -> None:
        path = heading_path()
        for part_idx, part in enumerate(_split_long(body, context, max_chars)):
            suffix = f" (part {part_idx + 1})" if len(part) != len(body) else ""
            prefix = " > ".join(path)
            records.append(
                EvidenceRecord(
                    record_id=f"{doc_id}#{len(records) + 1:04d}",
                    doc_id=doc_id,
                    kind="table_row" if kind == "table_row" else "paragraph",
                    heading_path=path,
                    locator=locator + suffix,
                    text=f"[{prefix}] {part}" if prefix else part,
                    line_start=line_no,
                )
            )

    def flush_paragraphs() -> None:
        nonlocal buffer, buffer_start
        paragraphs: list[tuple[int, str]] = []
        current: list[str] = []
        start = buffer_start
        for offset, raw in enumerate(buffer):
            if raw.strip():
                if not current:
                    start = buffer_start + offset
                current.append(raw.strip())
            elif current:
                paragraphs.append((start, " ".join(current)))
                current = []
        if current:
            paragraphs.append((start, " ".join(current)))
        buffer = []
        merged: list[tuple[int, str]] = []
        for start_line, text in paragraphs:
            if merged and len(merged[-1][1]) < min_paragraph_chars and len(merged[-1][1]) + len(text) <= max_chars:
                merged[-1] = (merged[-1][0], f"{merged[-1][1]}\n{text}")
            else:
                merged.append((start_line, text))
        key = tuple(heading_path())
        for start_line, text in merged:
            paragraph_counter[key] = paragraph_counter.get(key, 0) + 1
            where = key[-1] if key else "document start"
            add("paragraph", text, f"{where} · paragraph {paragraph_counter[key]}", start_line + 1)

    i = 0
    while i < len(lines):
        line = lines[i]
        heading = _HEADING_RE.match(line)
        if heading:
            flush_paragraphs()
            level = len(heading.group(1))
            title = re.sub(r"[*_`]+", "", heading.group(2)).strip()
            while headings and headings[-1][0] >= level:
                headings.pop()
            if title:
                headings.append((level, title))
            i += 1
            buffer_start = i
            continue
        if line.lstrip().startswith("|") and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1].strip()):
            flush_paragraphs()
            headers = _split_cells(line)
            key = tuple(heading_path())
            table_counter[key] = table_counter.get(key, 0) + 1
            table_no = table_counter[key]
            where = key[-1] if key else "document"
            table_label = f"{where} · table {table_no}" if table_no > 1 else where
            row_no = 0
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = _split_cells(lines[i])
                if any(cells):
                    row_no += 1
                    text, context = _render_row(headers, cells)
                    if text:
                        add("table_row", text, f"{table_label} · row {row_no}", i + 1, context)
                i += 1
            buffer_start = i
            continue
        if _IMAGE_RE.match(line):
            i += 1
            continue
        if not buffer:
            buffer_start = i
        buffer.append(line)
        i += 1
    flush_paragraphs()
    return records
