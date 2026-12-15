"""Graph fact extraction lifecycle with a synthetic structured provider."""

import asyncio
from pathlib import Path

import pytest
from genai_tk.core.factories.llm_factory import LlmFactory
from genai_tk.extra.structured.linkml_processor import LinkMLProcessor

from genai_graph.evidence.extract import ExtractionSettings
from genai_graph.evidence.graph_corpus import load_graph_corpus
from genai_graph.evidence.graph_extract import FactExtractor, load_graph_evidence
from genai_graph.evidence.graph_models import ProposedFact, ProposedFactBatch
from genai_graph.evidence.models import RecordStatus
from genai_graph.evidence.profile import GENERIC_PROFILE_PATH, FactProfile
from genai_graph.kg.access.context import UserContext
from genai_graph.kg.backend import LadybugBackend
from genai_graph.kg.document_graph.ingest import drop_document_graph, ingest_document_graph
from genai_graph.kg.document_graph.retrieval import RetrievalConfig
from genai_graph.kg.factories.document_graph_factory import DocumentGraphFactory


@pytest.mark.integration
def test_facts_are_persisted_reused_and_cited(
    graph_backend: LadybugBackend, tmp_path: Path, temp_db_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "doc.md").write_text("# Services\n\nWe provide 30 tickets per month.\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    chunk = corpus.chunks[0]
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    llm_id = next(info.id for info in LlmFactory.known_list() if info.id.endswith("@fake"))
    calls = 0
    failing = False

    async def fake_extract(*args: object, **kwargs: object) -> ProposedFactBatch:
        nonlocal calls
        calls += 1
        if failing:
            raise RuntimeError("synthetic provider failure")
        return ProposedFactBatch(
            facts=[
                ProposedFact(
                    chunk_id=chunk.chunk_id,
                    attribute="quantity",
                    value="30",
                    statement="30 tickets per month are provided.",
                    quote="30 tickets per month",
                ),
                ProposedFact(
                    chunk_id=chunk.chunk_id,
                    attribute="quantity",
                    value="99",
                    statement="99 tickets.",
                    quote="99 tickets",
                ),
            ]
        )

    monkeypatch.setattr(LinkMLProcessor, "aextract", fake_extract)
    extractor = FactExtractor(profile, llm_id)
    result = asyncio.run(extractor.extract(graph_backend, corpus))
    assert result.statuses == {chunk.chunk_id: RecordStatus.FACTS}
    assert len(result.facts) == 1
    assert len(result.rejected) == 1
    fact = result.facts[0]
    section = corpus.sections[0]
    assert section.text[fact.quote_start : fact.quote_end] == fact.quote
    assert len(load_graph_evidence(graph_backend, corpus, profile, llm_id).facts) == 1
    graph_backend.close()
    graph_backend.connect(temp_db_path)
    assert len(extractor.load(graph_backend, corpus).facts) == 1
    asyncio.run(extractor.extract(graph_backend, corpus))
    assert calls == 1
    edges = graph_backend.execute_get_as_df(
        "MATCH (r:ExtractionRun)-[:PRODUCED]->(f:ExtractedFact)-[:EVIDENCED_BY]->(c:SectionChunk) "
        "RETURN count(f) AS count",
        union=False,
    )
    assert int(edges.iloc[0]["count"]) == 1
    graph_backend.execute("MATCH (f:ExtractedFact)-[e:EVIDENCED_BY]->(c:SectionChunk) DELETE e")
    assert len(extractor.load(graph_backend, corpus).facts) == 1
    assert extractor.repair_citations(graph_backend, corpus) == 1
    assert extractor.repair_citations(graph_backend, corpus) == 1
    repaired = graph_backend.execute_get_as_df(
        "MATCH (f:ExtractedFact)-[:EVIDENCED_BY]->(c:SectionChunk) RETURN count(f) AS count", union=False
    )
    assert int(repaired.iloc[0]["count"]) == 1
    failing = True
    failed = asyncio.run(extractor.extract(graph_backend, corpus, force=True))
    assert failed.facts == []
    assert failed.statuses[chunk.chunk_id] == RecordStatus.FAILED
    failing = False
    restored = asyncio.run(extractor.extract(graph_backend, corpus))
    assert len(restored.facts) == 1
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        force=True,
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    remaining = graph_backend.execute_get_as_df("MATCH (f:ExtractedFact) RETURN count(f) AS count", union=False)
    assert int(remaining.iloc[0]["count"]) == 0


@pytest.mark.integration
def test_context_metadata_changes_invalidate_compatible_run(
    graph_backend: LadybugBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "doc.md").write_text("# Services\n\nWe provide 30 tickets per month.\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    llm_id = next(info.id for info in LlmFactory.known_list() if info.id.endswith("@fake"))
    inputs: list[str] = []

    async def fake_extract(*args: object, **kwargs: object) -> ProposedFactBatch:
        inputs.append(str(kwargs["content"]))
        return ProposedFactBatch()

    monkeypatch.setattr(LinkMLProcessor, "aextract", fake_extract)
    extractor = FactExtractor(profile, llm_id)
    corpus.documents[0].metadata["evidence_role"] = "primary"
    asyncio.run(extractor.extract(graph_backend, corpus))
    assert '"role":"primary"' in inputs[0]
    corpus.documents[0].metadata["evidence_as_of"] = "2024-08-08"
    assert extractor.load(graph_backend, corpus).statuses[corpus.chunks[0].chunk_id] == RecordStatus.PENDING
    asyncio.run(extractor.extract(graph_backend, corpus))
    assert '"as_of":"2024-08-08"' in inputs[1]
    corpus.documents[0].metadata["evidence_role"] = "clarification"
    assert extractor.load(graph_backend, corpus).statuses[corpus.chunks[0].chunk_id] == RecordStatus.PENDING
    asyncio.run(extractor.extract(graph_backend, corpus))
    assert '"role":"clarification"' in inputs[2]


@pytest.mark.integration
def test_drop_document_graph_clears_evidence_and_allows_reingestion(
    graph_backend: LadybugBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "doc.md").write_text("# Heading\n\nEvidence text.\n")
    factory = DocumentGraphFactory(sources=[str(tmp_path)])
    config = RetrievalConfig(chunk_policy="record", fts=False)
    ingest_document_graph(graph_backend, factory, retrieval_config=config)
    corpus = load_graph_corpus(graph_backend)
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    llm_id = next(info.id for info in LlmFactory.known_list() if info.id.endswith("@fake"))

    async def fake_extract(*args: object, **kwargs: object) -> ProposedFactBatch:
        return ProposedFactBatch()

    monkeypatch.setattr(LinkMLProcessor, "aextract", fake_extract)
    extractor = FactExtractor(profile, llm_id)
    asyncio.run(extractor.extract(graph_backend, corpus))
    drop_document_graph(graph_backend)
    for node in ("ExtractionRun", "ExtractedFact", "SectionChunk", "MarkdownSection"):
        rows = graph_backend.execute_get_as_df(f"MATCH (n:{node}) RETURN count(n) AS count", union=False)
        assert int(rows.iloc[0]["count"]) == 0
    ingest_document_graph(graph_backend, factory, force=True, retrieval_config=config)
    assert len(load_graph_corpus(graph_backend).chunks) == 1


@pytest.mark.integration
def test_snapshot_rejects_stale_profile_model_budget_and_revoked_access(
    graph_backend: LadybugBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "doc.md").write_text("# Heading\n\nWe provide 30 tickets.\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    chunk = corpus.chunks[0]
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    models = LlmFactory.known_list()
    llm_id = next(info.id for info in models if info.id.endswith("@fake"))

    async def fake_extract(*args: object, **kwargs: object) -> ProposedFactBatch:
        return ProposedFactBatch(
            facts=[
                ProposedFact(
                    chunk_id=chunk.chunk_id,
                    attribute="quantity",
                    value="30",
                    statement="30 tickets.",
                    quote="30 tickets",
                )
            ]
        )

    monkeypatch.setattr(LinkMLProcessor, "aextract", fake_extract)
    extractor = FactExtractor(profile, llm_id)
    assert len(asyncio.run(extractor.extract(graph_backend, corpus)).facts) == 1
    changed_profile = profile.model_copy(update={"guidance": profile.guidance + "\nchanged guidance"})
    assert load_graph_evidence(graph_backend, corpus, changed_profile, llm_id).facts == []
    other_model = next(info.id for info in models if info.id != llm_id)
    assert load_graph_evidence(graph_backend, corpus, profile, other_model).facts == []
    assert (
        load_graph_evidence(
            graph_backend, corpus, profile, llm_id, settings=ExtractionSettings(max_corpus_chars=0)
        ).facts
        == []
    )
    graph_backend.execute("MATCH (r:ExtractionRun) WHERE r.current = true SET r.state = 'running'")
    interrupted = extractor.load(graph_backend, corpus)
    assert interrupted.facts == []
    assert interrupted.statuses[chunk.chunk_id] == RecordStatus.PENDING
    assert len(asyncio.run(extractor.extract(graph_backend, corpus)).facts) == 1
    another_profile = profile.model_copy(update={"name": profile.name + "-alternative"})
    assert len(asyncio.run(FactExtractor(another_profile, llm_id).extract(graph_backend, corpus)).facts) == 1
    assert len(extractor.load(graph_backend, corpus).facts) == 1
    graph_backend.execute("MATCH (d:Document) SET d.allowed_principals = ['user:bob']")
    unauthorized = extractor.load(graph_backend, corpus, user_context=UserContext.create("alice"))
    assert unauthorized.corpus.documents == []
    assert unauthorized.facts == []


@pytest.mark.integration
def test_inline_model_settings_invalidate_current_run(
    graph_backend: LadybugBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "doc.md").write_text("# Heading\n\nThirty tickets.\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    base = next(info.id for info in LlmFactory.known_list() if info.id.endswith("@fake"))
    name, provider = base.rsplit("@", 1)
    low, high = f"{name}(low)@{provider}", f"{name}(high)@{provider}"
    assert LlmFactory(llm=low).info == LlmFactory(llm=high).info

    async def fake_extract(*args: object, **kwargs: object) -> ProposedFactBatch:
        return ProposedFactBatch()

    monkeypatch.setattr(LinkMLProcessor, "aextract", fake_extract)
    asyncio.run(FactExtractor(profile, low).extract(graph_backend, corpus))
    changed = load_graph_evidence(graph_backend, corpus, profile, high)
    assert changed.statuses[corpus.chunks[0].chunk_id] == RecordStatus.PENDING
    monkeypatch.setitem(LlmFactory(llm=low).info.llm_args, "temperature", 0.3)
    assert load_graph_evidence(graph_backend, corpus, profile, low).statuses[corpus.chunks[0].chunk_id] == (
        RecordStatus.PENDING
    )


@pytest.mark.integration
def test_budget_skip_is_persisted_without_calling_provider(
    graph_backend: LadybugBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "doc.md").write_text("# Services\n\nWe provide 30 tickets per month.\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    llm_id = next(info.id for info in LlmFactory.known_list() if info.id.endswith("@fake"))

    async def unexpected_call(*args: object, **kwargs: object) -> ProposedFactBatch:
        raise AssertionError("budget-skipped chunks must not invoke provider")

    monkeypatch.setattr(LinkMLProcessor, "aextract", unexpected_call)
    extractor = FactExtractor(profile, llm_id, settings=ExtractionSettings(max_corpus_chars=0))
    result = asyncio.run(extractor.extract(graph_backend, corpus))
    assert result.statuses == {corpus.chunks[0].chunk_id: RecordStatus.SKIPPED_BUDGET}
    assert extractor.load(graph_backend, corpus).statuses == result.statuses


@pytest.mark.integration
def test_document_role_controls_budget_priority(
    graph_backend: LadybugBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "other.md").write_text("# Heading\n\nA small fact.\n")
    (tmp_path / "primary.md").write_text("# Heading\n\nA longer important fact.\n")
    ingest_document_graph(
        graph_backend,
        DocumentGraphFactory(sources=[str(tmp_path)]),
        retrieval_config=RetrievalConfig(chunk_policy="record", fts=False),
    )
    corpus = load_graph_corpus(graph_backend)
    primary = next(document for document in corpus.documents if document.filename == "primary.md")
    primary.metadata["evidence_role"] = "primary"
    primary_chunk = next(chunk for chunk in corpus.chunks if chunk.content_hash == primary.content_hash)
    profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
    llm_id = next(info.id for info in LlmFactory.known_list() if info.id.endswith("@fake"))

    async def fake_extract(*args: object, **kwargs: object) -> ProposedFactBatch:
        return ProposedFactBatch()

    monkeypatch.setattr(LinkMLProcessor, "aextract", fake_extract)
    extractor = FactExtractor(
        profile, llm_id, settings=ExtractionSettings(max_corpus_chars=len(primary_chunk.chunk_text))
    )
    evidence = asyncio.run(extractor.extract(graph_backend, corpus))
    assert evidence.statuses[primary_chunk.chunk_id] == RecordStatus.NO_FACT
    assert all(
        status == RecordStatus.SKIPPED_BUDGET
        for chunk_id, status in evidence.statuses.items()
        if chunk_id != primary_chunk.chunk_id
    )
