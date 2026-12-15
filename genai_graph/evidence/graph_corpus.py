"""Authorized projections of stored document graph source units."""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

from genai_tk.utils.hashing import buffer_digest
from pydantic import BaseModel, Field

from genai_graph.evidence.document_metadata import RoleRule as RoleRule
from genai_graph.evidence.document_metadata import parse_filename_date as parse_filename_date
from genai_graph.kg.document_graph.evidence_schema import ensure_record_chunk_columns
from genai_graph.kg.nodes.document import Document
from genai_graph.kg.nodes.document_section import MarkdownSection, SectionChunk
from genai_graph.kg.query.document_graph_tools import _query_rows, _return_fields, _scope_content_hashes

if TYPE_CHECKING:
    from genai_graph.kg.access.context import UserContext
    from genai_graph.kg.backend import KgBackend


class GraphCorpus(BaseModel):
    """A read-only projection of existing graph documents, sections and record chunks."""

    documents: list[Document] = Field(default_factory=list)
    sections: list[MarkdownSection] = Field(default_factory=list)
    chunks: list[SectionChunk] = Field(default_factory=list)


def _node_from_row[T: BaseModel](node_type: type[T], row: dict[str, object]) -> T:
    """Apply model defaults to NULL non-nullable optional properties of stored nodes."""
    data = {
        key: value
        for key, value in row.items()
        if value is not None
        or key not in node_type.model_fields
        or node_type.model_fields[key].is_required()
        or type(None) in get_args(node_type.model_fields[key].annotation)
    }
    return node_type.model_validate(data)


def scoped_document_hashes(
    backend: KgBackend,
    *,
    folder_id: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    user_context: UserContext | None = None,
) -> set[str] | None:
    """Resolve a folder/document scope plus additional document IDs, applying ACLs."""
    if folder_id is None and document_id is None and document_ids is None:
        return _scope_content_hashes(backend, user_context=user_context)
    allowed: set[str] = set()
    if folder_id is not None or document_id is not None:
        allowed.update(
            _scope_content_hashes(backend, folder_id=folder_id, document_id=document_id, user_context=user_context)
            or set()
        )
    for extra_id in document_ids or []:
        allowed.update(_scope_content_hashes(backend, document_id=extra_id, user_context=user_context) or set())
    return allowed


def load_graph_corpus(
    backend: KgBackend,
    *,
    folder_id: str | None = None,
    document_ids: list[str] | None = None,
    user_context: UserContext | None = None,
    max_chars: int = 2500,
) -> GraphCorpus:
    """Load a folder subtree and optional extra documents, filtered by document ACLs.

    With no scope, all authorized documents are included. Backfill record chunks
    before loading; ``max_chars`` selects the matching chunking policy.
    """
    allowed = scoped_document_hashes(backend, folder_id=folder_id, document_ids=document_ids, user_context=user_context)
    if allowed is not None and not allowed:
        return GraphCorpus()
    ensure_record_chunk_columns(backend)
    where = " WHERE n.content_hash IN $allowed" if allowed is not None else ""
    params: dict[str, object] = {"allowed": sorted(allowed)} if allowed is not None else {}
    document_fields = (
        "content_hash",
        "filename",
        "folder_id",
        "relative_path",
        "path",
        "token_count",
        "section_count",
        "language",
        "description",
        "summary",
        "allowed_principals",
        "metadata",
    )
    docs, _ = _query_rows(
        backend,
        "MATCH (n:Document)"
        + where
        + " RETURN "
        + _return_fields(backend, "Document", "n", document_fields)
        + " ORDER BY n.filename",
        params,
    )
    sections, _ = _query_rows(
        backend,
        "MATCH (n:MarkdownSection)" + where + " RETURN n.section_id AS section_id, n.content_hash AS content_hash, "
        "n.parent_section_id AS parent_section_id, n.title AS title, n.level AS level, "
        "n.line_start AS line_start, n.line_end AS line_end, n.text AS text, "
        "n.token_count AS token_count, n.sequence AS sequence ORDER BY n.content_hash, n.sequence",
        params,
    )
    chunk_where = where + (" AND" if where else " WHERE") + " n.chunker_fingerprint = $fingerprint"
    chunks, _ = _query_rows(
        backend,
        "MATCH (n:SectionChunk)"
        + chunk_where
        + " RETURN n.chunk_id AS chunk_id, n.section_id AS section_id, n.content_hash AS content_hash, "
        "n.chunk_index AS chunk_index, n.chunk_text AS chunk_text, n.token_count AS token_count, "
        "n.kind AS kind, n.locator AS locator, n.source_start AS source_start, n.source_end AS source_end, "
        "n.line_start AS line_start, n.line_end AS line_end, n.contextual_text AS contextual_text, "
        "n.chunker_fingerprint AS chunker_fingerprint ORDER BY n.content_hash, n.section_id, n.chunk_index",
        {**params, "fingerprint": buffer_digest(f"record-v1:{max_chars}".encode())},
    )
    return GraphCorpus(
        documents=[_node_from_row(Document, row) for row in docs],
        sections=[_node_from_row(MarkdownSection, row) for row in sections],
        chunks=[_node_from_row(SectionChunk, row) for row in chunks],
    )
