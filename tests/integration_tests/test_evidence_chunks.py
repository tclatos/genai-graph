"""Graph-backed evidence source-unit tests."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from genai_graph.evidence.graph_corpus import load_graph_corpus
from genai_graph.kg.access.context import UserContext
from genai_graph.kg.backend import LadybugBackend
from genai_graph.kg.document_graph.evidence_chunks import backfill_record_chunks
from genai_graph.kg.document_graph.evidence_search import (
    build_chunk_fts_index,
    build_chunk_vector_index,
    search_chunks,
)
from genai_graph.kg.document_graph.ingest import ingest_document_graph
from genai_graph.kg.document_graph.retrieval import RetrievalConfig
from genai_graph.kg.embeddings_handler import EmbeddingsHandler
from genai_graph.kg.factories.document_graph_factory import DocumentGraphFactory


@pytest.mark.integration
def test_backfill_uses_stored_sections_and_scopes_documents(
    graph_backend: LadybugBackend, tmp_path: Path, temp_db_path: str
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    source = first / "qa.md"
    source.write_text("# Questions\n\n| Question | Answer |\n|---|---|\n| Onsite tickets? | 30/month |\n")
    (second / "other.md").write_text("# Other\n\nOnsite tickets, but unrelated.\n")
    ingest_document_graph(graph_backend, DocumentGraphFactory(sources=[str(first), str(second)]))
    folders = graph_backend.execute_get_as_df(
        "MATCH (f:Folder)-[:CONTAINS]->(d:Document) WHERE d.filename = 'qa.md' RETURN f.folder_id AS id",
        union=False,
    )
    folder_id = str(folders.iloc[0]["id"])
    source.unlink()

    count = backfill_record_chunks(graph_backend, folder_id=folder_id)
    assert count == backfill_record_chunks(graph_backend, folder_id=folder_id)
    backfill_record_chunks(graph_backend, folder_id=folder_id, document_ids=["other.md"])
    graph_corpus = load_graph_corpus(graph_backend, folder_id=folder_id, document_ids=["other.md"])
    assert {doc.filename for doc in graph_corpus.documents} == {"qa.md", "other.md"}
    assert {chunk.kind for chunk in graph_corpus.chunks} == {"table_row", "paragraph"}
    assert load_graph_corpus(graph_backend, document_ids=[]).documents == []
    rows = graph_backend.execute_get_as_df(
        "MATCH (s:MarkdownSection)-[:HAS_CHUNK]->(c:SectionChunk) "
        "WHERE c.kind = 'table_row' "
        "RETURN s.text AS text, c.chunk_text AS source, c.source_start AS start_offset, "
        "c.source_end AS end_offset, c.contextual_text AS context",
        union=False,
    )
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row["text"][int(row["start_offset"]) : int(row["end_offset"])] == row["source"]
    assert "Question | Answer" in row["context"]
    assert "30/month" in row["source"]
    build_chunk_fts_index(graph_backend, rebuild=True)
    hits = search_chunks(graph_backend, "onsite tickets", folder_id=folder_id)
    assert len(hits) == 1
    assert hits[0].chunk_text == row["source"]
    assert hits[0].mode == "bm25"
    union_hits = search_chunks(graph_backend, "onsite tickets", folder_id=folder_id, document_ids=["other.md"])
    assert len(union_hits) == 2
    build_chunk_fts_index(graph_backend, rebuild=True)
    assert len(search_chunks(graph_backend, "onsite tickets", folder_id=folder_id)) == 1
    graph_backend.execute("MATCH (d:Document {filename: 'qa.md'}) SET d.allowed_principals = ['user:alice']")
    assert search_chunks(graph_backend, "onsite tickets", folder_id=folder_id) == []
    assert load_graph_corpus(graph_backend, folder_id=folder_id).documents == []
    assert (
        len(
            search_chunks(
                graph_backend, "onsite tickets", folder_id=folder_id, user_context=UserContext.create("alice")
            )
        )
        == 1
    )
    graph_backend.close()
    graph_backend.connect(temp_db_path)
    assert (
        len(
            search_chunks(
                graph_backend, "onsite tickets", folder_id=folder_id, user_context=UserContext.create("alice")
            )
        )
        == 1
    )


@pytest.mark.integration
def test_plain_ingest_creates_chunks_without_embeddings(graph_backend: LadybugBackend, tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("# Heading\n\nSome source text.\n")
    result = ingest_document_graph(graph_backend, DocumentGraphFactory(sources=[str(tmp_path)]))
    assert result.chunks_created > 0


@pytest.mark.integration
def test_distinct_converter_variants_remain_available(graph_backend: LadybugBackend, tmp_path: Path) -> None:
    (tmp_path / "source_pdf.md").write_text("# Contract\n\nService has 30 tickets.")
    (tmp_path / "source_docx.md").write_text("# Contract\n\nService has  30 tickets.")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    assert {doc.filename for doc in corpus.documents} == {"source_pdf.md", "source_docx.md"}
    assert len({chunk.content_hash for chunk in corpus.chunks}) == 2


@pytest.mark.integration
def test_sparse_legacy_document_uses_defaults_without_hiding_required_fields(
    graph_backend: LadybugBackend, tmp_path: Path
) -> None:
    (tmp_path / "legacy.md").write_text("# Heading\n\nLegacy evidence.\n")
    ingest_document_graph(graph_backend, DocumentGraphFactory(sources=[str(tmp_path)]))
    graph_backend.execute(
        "MATCH (d:Document) SET d.token_count = NULL, d.section_count = NULL, "
        "d.allowed_principals = NULL, d.metadata = NULL, d.language = NULL"
    )
    document = load_graph_corpus(graph_backend).documents[0]
    assert document.token_count == 0
    assert document.section_count == 0
    assert document.allowed_principals == ["public"]
    assert document.metadata == {}
    assert document.language is None
    graph_backend.execute("ALTER TABLE Document DROP metadata")
    getattr(graph_backend, "_docgraph_col_cache", {}).pop("Document", None)
    assert load_graph_corpus(graph_backend).documents[0].metadata == {}
    graph_backend.execute("MATCH (d:Document) SET d.filename = NULL")
    with pytest.raises(ValidationError):
        load_graph_corpus(graph_backend)


@pytest.mark.integration
def test_legacy_chunk_schema_is_migrated_before_snapshot_and_backfill(
    graph_backend: LadybugBackend, tmp_path: Path, temp_db_path: str
) -> None:
    (tmp_path / "legacy.md").write_text("# Heading\n\nLegacy evidence text.\n")
    ingest_document_graph(graph_backend, DocumentGraphFactory(sources=[str(tmp_path)]))
    for column in (
        "kind",
        "locator",
        "source_start",
        "source_end",
        "line_start",
        "line_end",
        "contextual_text",
        "chunker_fingerprint",
    ):
        graph_backend.execute(f"ALTER TABLE SectionChunk DROP {column}")
    graph_backend.close()
    graph_backend.connect(temp_db_path)
    corpus = load_graph_corpus(graph_backend)
    assert len(corpus.documents) == 1
    assert corpus.chunks == []
    assert backfill_record_chunks(graph_backend) == 1
    assert load_graph_corpus(graph_backend).chunks[0].chunk_text.strip() == "Legacy evidence text."
    old_chunks = graph_backend.execute_get_as_df(
        "MATCH (c:SectionChunk) WHERE c.chunker_fingerprint IS NULL RETURN count(c) AS count", union=False
    )
    assert int(old_chunks.iloc[0]["count"]) > 0


@pytest.mark.integration
def test_ingest_record_policy_without_embeddings(graph_backend: LadybugBackend, tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("# Heading\n\n| Question | Answer |\n|---|---|\n| Count | 12 |\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    chunks = load_graph_corpus(graph_backend).chunks
    assert len(chunks) == 1
    assert chunks[0].kind == "table_row"


@pytest.mark.integration
def test_record_vector_index_tracks_model(graph_backend: LadybugBackend, tmp_path: Path, temp_db_path: str) -> None:
    from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory

    from genai_graph.kg.document_graph.retrieval import RetrievalError

    fake_embeddings_id = next(info.id for info in EmbeddingsFactory.known_list() if info.id.endswith("@fake"))
    (tmp_path / "doc.md").write_text("# Heading\n\nSome source text.\n")
    ingest_document_graph(graph_backend, DocumentGraphFactory(sources=[str(tmp_path)]))
    backfill_record_chunks(graph_backend)
    assert build_chunk_vector_index(graph_backend, fake_embeddings_id) == 1
    assert build_chunk_vector_index(graph_backend, fake_embeddings_id) == 0
    build_chunk_fts_index(graph_backend)
    assert search_chunks(graph_backend, "source text", mode="hybrid")[0].mode == "hybrid"
    assert search_chunks(graph_backend, "source text", mode="vector")[0].mode == "vector"
    metadata = graph_backend.execute_get_as_df(
        "MATCH (m:EvidenceVectorMetadata) RETURN m.model_id AS model_id, m.dimension AS dimension", union=False
    )
    assert metadata.iloc[0]["model_id"] == fake_embeddings_id
    assert int(metadata.iloc[0]["dimension"]) > 0
    with pytest.raises(RetrievalError, match="model"):
        search_chunks(graph_backend, "source text", mode="vector", embeddings_id="different@provider")
    graph_backend.close()
    graph_backend.connect(temp_db_path)
    assert search_chunks(graph_backend, "source text", mode="hybrid")[0].mode == "hybrid"


@pytest.mark.integration
def test_scoped_vector_order_matches_exact_cosine(graph_backend: LadybugBackend, tmp_path: Path) -> None:
    from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory

    embeddings_id = next(info.id for info in EmbeddingsFactory.known_list() if info.id.endswith("@fake"))
    for index in range(5):
        (tmp_path / f"doc{index}.md").write_text(f"# Heading\n\nDocument {index} has {index + 10} tickets.\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    build_chunk_vector_index(graph_backend, embeddings_id)
    allowed = [document.content_hash for document in corpus.documents[:3]]
    query = "Document tickets"
    q = np.asarray(EmbeddingsHandler(embeddings_id=embeddings_id).compute_embeddings(query))
    rows = graph_backend.execute_get_as_df(
        "MATCH (c:SectionChunk) WHERE c.content_hash IN $ids AND c.evidence_embedding IS NOT NULL "
        "RETURN c.chunk_id AS id, c.evidence_embedding AS embedding",
        {"ids": allowed},
        union=False,
    )
    expected = sorted(
        (
            (
                str(row["id"]),
                float(np.dot(q, row["embedding"]) / (np.linalg.norm(q) * np.linalg.norm(row["embedding"]))),
            )
            for _, row in rows.iterrows()
        ),
        key=lambda item: (-item[1], item[0]),
    )
    actual = search_chunks(graph_backend, query, document_ids=allowed, limit=3, mode="vector")
    assert [hit.chunk_id for hit in actual] == [chunk_id for chunk_id, _ in expected]


@pytest.mark.integration
def test_hybrid_top_five_is_independent_of_requested_output_depth(
    graph_backend: LadybugBackend, tmp_path: Path
) -> None:
    from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory

    embeddings_id = next(info.id for info in EmbeddingsFactory.known_list() if info.id.endswith("@fake"))
    text = "# Service\n\n" + "\n\n".join(f"Onsite monthly support ticket category {i}." for i in range(120))
    (tmp_path / "doc.md").write_text(text)
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    build_chunk_fts_index(graph_backend)
    build_chunk_vector_index(graph_backend, embeddings_id)
    short = search_chunks(graph_backend, "onsite monthly support", mode="hybrid", limit=5, candidates=50)
    deep = search_chunks(graph_backend, "onsite monthly support", mode="hybrid", limit=50, candidates=50)
    assert len(short) == 5
    assert len(deep) == 50
    assert [hit.chunk_id for hit in short] == [hit.chunk_id for hit in deep[:5]]
    default_short = search_chunks(graph_backend, "onsite monthly support", mode="hybrid", limit=5)
    default_deep = search_chunks(graph_backend, "onsite monthly support", mode="hybrid", limit=50)
    assert [hit.chunk_id for hit in default_short] == [hit.chunk_id for hit in default_deep[:5]]
    assert [hit.chunk_id for hit in short] == [hit.chunk_id for hit in default_short]
