"""Load a folder of Markdown documents as an evidence corpus.

Loading does three cheap, deterministic things before any LLM is involved:

- **deduplication**: identical documents (same normalized text) and converter
  twins (``x_pdf.md`` next to ``x_docx.md``) are kept once; the other copy is
  marked ``duplicate_of`` so its records are reported as skipped, not lost;
- **roles**: a configurable list of filename regex rules assigns each document
  an authority role (clarification, primary, appendix, internal note);
- **dates**: an ``as_of`` date is parsed from the filename when present
  (``20-6-2024``, ``08.08.2024``, ``31-May-2024``, ``20240620``, ``12082024``),
  so later clarifications can take precedence over earlier ones.

Example:
    ```python
    rules = [RoleRule(pattern=r"(?i)answers|q&a|questions", role=DocumentRole.CLARIFICATION)]
    corpus = load_corpus(Path("customer/markdown"), role_rules=rules)
    ```
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from genai_graph.evidence.models import CorpusDocument, DocumentRole, EvidenceRecord
from genai_graph.evidence.records import split_markdown_records, strip_markdown_noise

_CONVERTER_SUFFIX_RE = re.compile(r"_(pdf|docx?|pptx?|xlsx?|html?|md|txt)$", re.IGNORECASE)
_MONTHS = {
    m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)
}
_DATE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\d)(\d{1,2})[-.](\d{1,2})[-.](20\d{2})(?!\d)"), "dmy"),
    (re.compile(r"(?<!\d)(\d{1,2})-([A-Za-z]{3})[a-z]*-(20\d{2})(?!\d)"), "dMy"),
    (re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)"), "ymd"),
    (re.compile(r"(?<!\d)(\d{2})(\d{2})(20\d{2})(?!\d)"), "dmy"),
]


class RoleRule(BaseModel):
    """Assign *role* to documents whose filename matches *pattern* (first matching rule wins)."""

    pattern: str
    role: DocumentRole


class LoadedCorpus(BaseModel):
    """Documents and records of a corpus before extraction."""

    name: str
    documents: list[CorpusDocument]
    records: list[EvidenceRecord]


def parse_filename_date(name: str) -> date | None:
    """Return the first plausible date found in a filename, or None."""
    for pattern, order in _DATE_PATTERNS:
        for match in pattern.finditer(name):
            a, b, c = match.groups()
            try:
                if order == "ymd":
                    return date(int(a), int(b), int(c))
                if order == "dMy":
                    month = _MONTHS.get(b[:3].lower())
                    if month:
                        return date(int(c), month, int(a))
                    continue
                return date(int(c), int(b), int(a))
            except ValueError:
                continue
    return None


def _normalized_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", strip_markdown_noise(text)).strip().lower()
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def _doc_id(filename: str) -> str:
    stem = Path(filename).stem
    slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    return slug[:60] or "doc"


def _assign_role(filename: str, rules: list[RoleRule]) -> DocumentRole:
    for rule in rules:
        if re.search(rule.pattern, filename):
            return rule.role
    return DocumentRole.OTHER


def load_corpus(
    folder: Path,
    name: str = "",
    role_rules: list[RoleRule] | None = None,
    extra_files: dict[Path, DocumentRole] | None = None,
    max_record_chars: int = 2500,
) -> LoadedCorpus:
    """Load Markdown files, deduplicate them, assign roles and dates, and split them into records.

    Args:
        folder: Directory containing ``*.md`` files (not recursive).
        name: Corpus name; defaults to the folder's parent name.
        role_rules: Ordered filename rules; unmatched files get role ``other``.
        extra_files: Additional files with a fixed role (e.g. an internal note outside the folder).
        max_record_chars: Upper bound for one record's text.

    Returns:
        Loaded corpus. Duplicate documents are listed but contribute no records.
    """
    rules = role_rules or []
    sources: list[tuple[Path, DocumentRole | None]] = [
        (p, role) for p, role in (extra_files or {}).items() if p.exists()
    ]
    sources += [(p, None) for p in sorted(folder.glob("*.md"))]

    documents: list[CorpusDocument] = []
    texts: dict[str, str] = {}
    used_ids: set[str] = set()
    for path, fixed_role in sources:
        text = path.read_text(encoding="utf-8", errors="replace")
        doc_id = _doc_id(path.name)
        suffix = 2
        while doc_id in used_ids:
            doc_id = f"{_doc_id(path.name)}_{suffix}"
            suffix += 1
        used_ids.add(doc_id)
        documents.append(
            CorpusDocument(
                doc_id=doc_id,
                filename=path.name,
                path=str(path),
                role=fixed_role or _assign_role(path.name, rules),
                as_of=parse_filename_date(path.name),
                text_hash=_normalized_hash(text),
                chars=len(text),
            )
        )
        texts[doc_id] = text

    _mark_duplicates(documents)

    records: list[EvidenceRecord] = []
    for doc in documents:
        if doc.duplicate_of:
            continue
        doc_records = split_markdown_records(texts[doc.doc_id], doc.doc_id, max_chars=max_record_chars)
        doc.record_count = len(doc_records)
        records.extend(doc_records)
    return LoadedCorpus(name=name or folder.parent.name, documents=documents, records=records)


def _mark_duplicates(documents: list[CorpusDocument]) -> None:
    """Mark exact-content duplicates and converter twins (same stem, different source format)."""
    by_hash: dict[str, list[CorpusDocument]] = {}
    for doc in documents:
        by_hash.setdefault(doc.text_hash, []).append(doc)
    for copies in by_hash.values():
        # Prefer a copy with an explicit role, then the shortest (cleanest) filename.
        keep = min(copies, key=lambda d: (d.role == DocumentRole.OTHER, len(d.filename), d.filename))
        for doc in copies:
            if doc is not keep:
                doc.duplicate_of = keep.doc_id

    by_stem: dict[str, list[CorpusDocument]] = {}
    for doc in documents:
        if doc.duplicate_of:
            continue
        stem = _CONVERTER_SUFFIX_RE.sub("", Path(doc.filename).stem).strip().lower()
        by_stem.setdefault(stem, []).append(doc)
    for twins in by_stem.values():
        if len(twins) < 2:
            continue
        keep = max(twins, key=lambda d: ("_docx" in d.filename.lower(), d.chars))
        for doc in twins:
            if doc is not keep:
                doc.duplicate_of = keep.doc_id
