# Graph-backed evidence extraction and retrieval

The evidence engine extracts source-grounded facts from the existing Document Graph.
`Document`, `MarkdownSection` and `SectionChunk` are the source of truth; facts,
extraction runs and per-chunk statuses are stored in the same graph.
Domain applications supply a LinkML fact profile and use the graph snapshot to
build their own checklists or exports.

## Source units and search

Existing sections can be backfilled into record-aware chunks without re-reading
or converting files. New ingestion can instead pass `chunk_policy="record"` and
`record_max_chars=2500` to `build_document_graph` or `document_graph_flow`.
Unchanged previously ingested documents still need backfill. Legacy SectionChunk
tables are migrated automatically when these graph evidence APIs first access them.

```python
from genai_graph.evidence.graph_corpus import load_graph_corpus
from genai_graph.kg.document_graph.evidence_chunks import backfill_record_chunks
from genai_graph.kg.document_graph.evidence_search import (
    build_chunk_fts_index, build_chunk_vector_index, search_chunks,
)

backfill_record_chunks(backend, folder_id=folder_id, document_ids=[extra_document_id])
corpus = load_graph_corpus(backend, folder_id=folder_id, document_ids=[extra_document_id])
build_chunk_fts_index(backend, rebuild=True)
build_chunk_vector_index(backend, embeddings_id, folder_id=folder_id, document_ids=[extra_document_id])
hits = search_chunks(
    backend, "onsite tickets", folder_id=folder_id, document_ids=[extra_document_id], mode="hybrid"
)
```

Folder scopes include descendants; `document_ids` adds explicitly listed sources.
Source reads and results are filtered by document ACLs. An explicit empty list
without another scope selects no documents. `chunk_text` is an exact substring
of the parent section, with zero-based half-open `source_start`/`source_end`
offsets; `contextual_text` includes headings and table context and is **not**
a source quote. Chunk IDs include the policy and section-content fingerprints.
Native vector index metadata prevents mixing embedding models even with equal
dimensions. Rebuild FTS after adding chunks. Hits report their actual retrieval
mode, including BM25-only degradation.
`search_chunks(..., candidates=50)` uses a fixed per-ranking candidate depth
independent of `limit`; a deeper output request therefore preserves the same
top results. Increase `candidates` explicitly for a wider search pool.

## Extraction and graph snapshots

```python
from genai_graph.evidence.graph_extract import FactExtractor
from genai_graph.evidence.profile import FactProfile, GENERIC_PROFILE_PATH
from genai_graph.evidence.settings import ExtractionSettings

profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH)
extractor = FactExtractor(profile, llm_id, settings=ExtractionSettings())
evidence = await extractor.extract(backend, corpus)
snapshot = extractor.load(backend, corpus)  # no model call
# If an older schema upgrade removed source edges, restore them without a model call:
extractor.repair_citations(backend, corpus)
```

`GraphEvidence` contains the authorized `corpus`, `facts`, `statuses` keyed by
chunk ID, `rejected` proposals, `stats`, `profile` and `llm`. Each `ExtractedFact`
links to the producing run, its source chunk and section, and includes a verbatim
quote with zero-based, half-open section offsets. Quotes must ground in a source
chunk; an unambiguous wrong chunk ID within a batch can be corrected, but quotes
spanning chunks are rejected. Contextual text is never accepted as a quote.
Loading also validates source spans when recovering facts from older graphs whose
citation relationships were removed; `repair_citations` restores both source edges
for compatible, authorized facts. Relationship schema upgrades add endpoint pairs
without dropping edges owned by other factories.

Runs are per-document and per-profile. Statuses distinguish pending, facts,
no-fact, failed and budget-skipped chunks. A failed or interrupted run never
publishes its facts as complete. Compatible complete runs are reused, while
profile/schema, prompt, resolved model configuration, inline reasoning/routing
settings, source chunking, metadata or budget changes invalidate them.
`force=True` reprocesses without bypassing the
configured raw LLM cache. Structured output uses `LinkMLProcessor` and the
configured LLM cache; there is no separate parsed-object cache. Forced document
rebuilds remove old runs and facts.

Applications can annotate snapshot `Document.metadata` with `evidence_role`
and optional ISO date `evidence_as_of` before extraction; these values enter
the prompt and fingerprint and role affects budget ordering. They are contextual
projections, not new authoritative document entities. Pass the same annotations
to `load` when loading a compatible snapshot.

## Fact profiles and migration

`FactProfile.from_linkml` reads one or more schemas whose
`fact_profile_attribute_enum` annotation names an enum; permissible-value
descriptions, examples and the schema-level `extraction_guidance` inform the
extractor. The profile fingerprint includes imported schema contents.

The filesystem corpus, bespoke BM25/NPZ index and filesystem extraction APIs
have been removed. The root exports `FactExtractor`, `ExtractedFact` and
`CorpusEvidence` now refer to the graph-backed classes (`CorpusEvidence` is an
alias of `GraphEvidence`). Migrate record/document IDs to chunk/content hashes,
and read source documents and chunks from `evidence.corpus`. Lightweight
packing and document-role vocabulary remain available from
[models.py](../genai_graph/evidence/models.py).
