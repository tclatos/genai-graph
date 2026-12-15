"""Native full-text search over record-aware Document Graph chunks."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from genai_tk.utils.hashing import buffer_digest
from pydantic import BaseModel

from genai_graph.evidence.graph_corpus import scoped_document_hashes
from genai_graph.kg.backend import LadybugBackend
from genai_graph.kg.document_graph.evidence_schema import ensure_record_chunk_columns
from genai_graph.kg.query.document_graph_tools import (
    _has_table,
    _native_index_queries_disabled,
    _query_rows,
)
from genai_graph.kg.query.rank import rrf_fuse

if TYPE_CHECKING:
    from genai_graph.kg.access.context import UserContext
    from genai_graph.kg.backend import KgBackend

CHUNK_FTS_INDEX = "evidence_chunk_fts"
CHUNK_VECTOR_INDEX = "evidence_chunk_vector"
_VECTOR_METADATA = "EvidenceVectorMetadata"


class ChunkSearchHit(BaseModel):
    """A ranked graph chunk with its retrieval method and citation context."""

    chunk_id: str
    section_id: str
    content_hash: str
    chunk_text: str
    contextual_text: str
    locator: str
    score: float
    rank: int
    mode: str


def build_chunk_fts_index(backend: LadybugBackend, *, rebuild: bool = False) -> None:
    """Build the native chunk BM25 index, optionally rebuilding after chunk changes."""
    ensure_record_chunk_columns(backend)
    if not backend.ensure_fts_extension():
        raise RuntimeError("Ladybug FTS extension is unavailable")
    if rebuild:
        try:
            backend.execute(f"CALL DROP_FTS_INDEX('SectionChunk', '{CHUNK_FTS_INDEX}')")
        except Exception as exc:
            message = str(exc).lower()
            if "does not exist" not in message and "doesn't have an index" not in message:
                raise
    try:
        backend.execute(
            f"CALL CREATE_FTS_INDEX('SectionChunk', '{CHUNK_FTS_INDEX}', ['contextual_text'], stemmer := 'english')"
        )
    except Exception as exc:
        if "already exists" not in str(exc).lower():
            raise


def build_chunk_vector_index(
    backend: LadybugBackend,
    embeddings_id: str,
    *,
    folder_id: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    user_context: UserContext | None = None,
    max_chars: int = 2500,
) -> int:
    """Embed scoped record chunks and rebuild the shared native HNSW index.

    The index records its model and dimension. A different model is rejected,
    even if it has the same dimension, rather than silently mixing vectors.
    """
    from genai_graph.kg.document_graph.retrieval import RetrievalError, _column_type, resolve_embedding_dimension
    from genai_graph.kg.embeddings_handler import EmbeddingsHandler

    allowed = scoped_document_hashes(
        backend, folder_id=folder_id, document_id=document_id, document_ids=document_ids, user_context=user_context
    )
    if allowed is not None and not allowed:
        return 0
    ensure_record_chunk_columns(backend)
    dimension = resolve_embedding_dimension(embeddings_id)
    backend.execute(
        f"CREATE NODE TABLE IF NOT EXISTS {_VECTOR_METADATA}"
        "(name STRING, model_id STRING, dimension INT64, PRIMARY KEY(name))"
    )
    getattr(backend, "_docgraph_col_cache", {}).pop(_VECTOR_METADATA, None)
    metadata, _ = _query_rows(
        backend, f"MATCH (m:{_VECTOR_METADATA} {{name: 'chunks'}}) RETURN m.model_id AS model_id, m.dimension AS dim"
    )
    if metadata and (metadata[0]["model_id"] != embeddings_id or metadata[0]["dim"] != dimension):
        raise RetrievalError("Evidence vector index model or dimension does not match the requested embeddings model")
    column = _column_type(backend, "SectionChunk", "evidence_embedding")
    if column is None:
        backend.execute(f"ALTER TABLE SectionChunk ADD evidence_embedding FLOAT[{dimension}]")
    elif column.replace(" ", "") != f"FLOAT[{dimension}]":
        raise RetrievalError(f"Evidence vector column has incompatible dimension: {column}")
    elif not metadata:
        existing, _ = _query_rows(
            backend, "MATCH (c:SectionChunk) WHERE c.evidence_embedding IS NOT NULL RETURN count(c) AS count"
        )
        if int(existing[0]["count"]):
            raise RetrievalError("Evidence vectors exist without model metadata; rebuild them before indexing")
    where = " AND c.content_hash IN $allowed" if allowed is not None else ""
    params: dict[str, object] = {"fingerprint": buffer_digest(f"record-v1:{max_chars}".encode())}
    if allowed is not None:
        params["allowed"] = sorted(allowed)
    rows, _ = _query_rows(
        backend,
        "MATCH (c:SectionChunk) WHERE c.chunker_fingerprint = $fingerprint"
        + where
        + " AND c.evidence_embedding IS NULL RETURN c.chunk_id AS id, c.contextual_text AS text",
        params,
    )
    if not metadata:
        backend.execute(
            f"MERGE (m:{_VECTOR_METADATA} {{name: 'chunks'}}) SET m.model_id = $model, m.dimension = $dim",
            {"model": embeddings_id, "dim": dimension},
        )
    if rows:
        vectors = EmbeddingsHandler(embeddings_id=embeddings_id).compute_embeddings_batch([r["text"] for r in rows])
        if any(len(vector) != dimension for vector in vectors):
            raise RetrievalError("Embedding provider returned vectors with an unexpected dimension")
        backend.drop_vector_index("SectionChunk", CHUNK_VECTOR_INDEX)
        for row, vector in zip(rows, vectors, strict=True):
            backend.execute(
                "MATCH (c:SectionChunk {chunk_id: $id}) SET c.evidence_embedding = $vector",
                {"id": row["id"], "vector": vector},
            )
    backend.create_vector_index("SectionChunk", "evidence_embedding", CHUNK_VECTOR_INDEX, metric="cosine")
    return len(rows)


def search_chunks(
    backend: KgBackend,
    query: str,
    *,
    folder_id: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    user_context: UserContext | None = None,
    limit: int = 10,
    candidates: int = 50,
    max_chars: int = 2500,
    mode: Literal["bm25", "vector", "hybrid"] = "bm25",
    embeddings_id: str | None = None,
) -> list[ChunkSearchHit]:
    """Search chunks using a fixed candidate depth per ranking, independent of output limit."""
    if _native_index_queries_disabled:
        raise RuntimeError("Native index queries are disabled")
    if not isinstance(backend, LadybugBackend):
        raise TypeError("Native chunk search requires LadybugBackend")
    allowed = scoped_document_hashes(
        backend, folder_id=folder_id, document_id=document_id, document_ids=document_ids, user_context=user_context
    )
    if allowed is not None and not allowed:
        return []
    if limit <= 0:
        return []
    if candidates < 1:
        raise ValueError("candidates must be positive")
    ensure_record_chunk_columns(backend)
    clean = re.sub(r"[^\w\s\-/\.]", " ", query).strip()
    if not clean:
        return []
    if mode not in ("bm25", "vector", "hybrid"):
        raise ValueError(f"Unknown search mode: {mode}")
    where = "WHERE node.chunker_fingerprint = $fingerprint " + (
        "AND node.content_hash IN $allowed " if allowed is not None else ""
    )
    fields = (
        "node.chunk_id AS chunk_id, node.section_id AS section_id, node.content_hash AS content_hash, "
        "node.chunk_text AS chunk_text, node.contextual_text AS contextual_text, node.locator AS locator"
    )
    parameters: dict[str, object] = {
        "query": clean,
        "limit": candidates,
        "fingerprint": buffer_digest(f"record-v1:{max_chars}".encode()),
    }
    if allowed is not None:
        parameters["allowed"] = sorted(allowed)
    lexical: list[dict] = []
    if mode != "vector":
        backend.ensure_fts_extension()
        lexical, _ = _query_rows(
            backend,
            f"CALL QUERY_FTS_INDEX('SectionChunk', '{CHUNK_FTS_INDEX}', $query) "
            + where
            + f" RETURN {fields}, score AS score ORDER BY score DESC, chunk_id LIMIT $limit",
            parameters,
        )
    semantic: list[dict] = []
    if mode != "bm25" and _has_table(backend, _VECTOR_METADATA):
        metadata, _ = _query_rows(
            backend,
            f"MATCH (m:{_VECTOR_METADATA} {{name: 'chunks'}}) RETURN m.model_id AS model_id, m.dimension AS dim",
        )
        if metadata:
            from genai_graph.kg.document_graph.retrieval import RetrievalError
            from genai_graph.kg.embeddings_handler import EmbeddingsHandler

            model = str(metadata[0]["model_id"])
            if embeddings_id is not None and embeddings_id != model:
                raise RetrievalError("Query embeddings model does not match the evidence vector index")
            vector = EmbeddingsHandler(embeddings_id=model).compute_embeddings(query)
            if len(vector) != metadata[0]["dim"]:
                raise RetrievalError("Query embedding dimension does not match the evidence vector index")
            counts, _ = _query_rows(
                backend, "MATCH (c:SectionChunk) WHERE c.evidence_embedding IS NOT NULL RETURN count(c) AS count"
            )
            size = int(counts[0]["count"])
            if size:
                vector_params = {k: v for k, v in parameters.items() if k != "query"}
                vector_params["vector"] = vector
                semantic, _ = _query_rows(
                    backend,
                    f"CALL QUERY_VECTOR_INDEX('SectionChunk', '{CHUNK_VECTOR_INDEX}', $vector, {size}) "
                    + where
                    + f" RETURN {fields}, distance AS distance ORDER BY distance, chunk_id LIMIT $limit",
                    vector_params,
                )
    if mode == "vector" and not _has_table(backend, _VECTOR_METADATA):
        raise RuntimeError("Evidence vector index has not been built")
    if mode == "bm25" or (mode == "hybrid" and not semantic):
        return [
            ChunkSearchHit.model_validate({**row, "rank": rank, "mode": "bm25"})
            for rank, row in enumerate(lexical[:limit], 1)
        ]
    if mode == "vector":
        return [
            ChunkSearchHit.model_validate({**row, "score": 1.0 / (1 + row["distance"]), "rank": rank, "mode": "vector"})
            for rank, row in enumerate(semantic[:limit], 1)
        ]
    by_id = {row["chunk_id"]: row for row in lexical + semantic}
    ranking = rrf_fuse([[row["chunk_id"] for row in lexical], [row["chunk_id"] for row in semantic]])
    return [
        ChunkSearchHit.model_validate({**by_id[chunk_id], "score": score, "rank": rank, "mode": "hybrid"})
        for rank, (chunk_id, score) in enumerate(ranking[:limit], 1)
    ]
