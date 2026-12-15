"""Backfill record-aware source chunks from already-ingested graph sections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from genai_graph.evidence.graph_corpus import scoped_document_hashes
from genai_graph.kg.document_graph.chunker import record_chunks
from genai_graph.kg.document_graph.evidence_schema import ensure_record_chunk_columns
from genai_graph.kg.factories.document_graph_factory import DocumentGraphFactory
from genai_graph.kg.ingest.extract import RelationshipRecord, create_schema
from genai_graph.kg.ingest.merge import (
    NodeDataCollection,
    NodeTypeRegistry,
    merge_nodes_batch,
    merge_relationships_batch,
)
from genai_graph.kg.nodes.document_section import HAS_CHUNK, MarkdownSection
from genai_graph.kg.query.document_graph_tools import _query_rows

if TYPE_CHECKING:
    from genai_graph.kg.access.context import UserContext
    from genai_graph.kg.backend import KgBackend


def backfill_record_chunks(
    backend: KgBackend,
    *,
    folder_id: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    user_context: UserContext | None = None,
    max_chars: int = 2500,
) -> int:
    """Create record-aware chunks for authorized graph sections without rereading files.

    Existing chunks are retained; record chunk IDs include the policy fingerprint,
    so this operation is idempotent and cannot retarget older citations.
    Returns the number of source chunks merged.
    """
    allowed = scoped_document_hashes(
        backend, folder_id=folder_id, document_id=document_id, document_ids=document_ids, user_context=user_context
    )
    if allowed is not None and not allowed:
        return 0
    schema = DocumentGraphFactory(sources=[]).build_schema()
    create_schema(backend, schema.nodes, schema.relations)
    ensure_record_chunk_columns(backend)
    registry = NodeTypeRegistry.from_graph_nodes(schema.nodes)
    query = (
        "MATCH (s:MarkdownSection) "
        + ("WHERE s.content_hash IN $allowed " if allowed is not None else "")
        + "RETURN s.section_id AS section_id, s.content_hash AS content_hash, "
        "s.parent_section_id AS parent_section_id, s.title AS title, s.level AS level, "
        "s.line_start AS line_start, s.line_end AS line_end, s.text AS text, "
        "s.token_count AS token_count, s.sequence AS sequence "
        "ORDER BY s.content_hash, s.sequence"
    )
    rows, _ = _query_rows(backend, query, {"allowed": sorted(allowed)} if allowed is not None else None)
    nodes = NodeDataCollection()
    relationships: list[RelationshipRecord] = []
    count = 0
    for row in rows:
        section = MarkdownSection.model_validate(row)
        for chunk in record_chunks(section, max_chars=max_chars):
            data = chunk.model_dump()
            data["name"] = chunk.chunk_id
            nodes.add("SectionChunk", data)
            relationships.append(
                RelationshipRecord(
                    "MarkdownSection", section.section_id, "SectionChunk", chunk.chunk_id, HAS_CHUNK.name, {}
                )
            )
            count += 1
    if count:
        result = merge_nodes_batch(backend, nodes, registry)
        merge_relationships_batch(backend, relationships, registry, result.id_mapping)
    return count
