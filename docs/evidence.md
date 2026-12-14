# Evidence engine: records, hybrid search and quoted fact extraction

`genai_graph.evidence` is a small, generic engine for answering questions over a corpus of Markdown
documents **without missing the answer and without losing its source**. It is domain-agnostic: a
domain only supplies a LinkML *fact profile* (what to extract) and, on its side, a checklist of
needs. The RFQ pricing application ([rfq-analyst](../../rfq-analyst/docs/corpus_evidence.md)) is the
first user.

Design rationale and the alternatives considered (decision-model routing, LLM summaries,
claim/evidence graph nodes) are in the study
[evidence_complete_corpus_analysis_study.md](../../rfq-analyst/docs/studies/evidence_complete_corpus_analysis_study.md).

## Pipeline

```text
Markdown files ──load_corpus──▶ documents (role, date, dedup) + records (table rows, paragraphs)
                                   │
                 ┌─────────────────┼────────────────────────┐
                 ▼                                          ▼
     RecordIndex (BM25 + embeddings, RRF)        extract_facts (cheap LLM, LinkML profile)
                 │                                          │ quote validation, cache, statuses
                 ▼                                          ▼
          search(query)                         CorpusEvidence (facts, rejected, statuses)
                 └──────────────┬───────────────────────────┘
                                ▼
                  pack_evidence (budget, overflow listed as citations)
```

| Module | Role |
|---|---|
| [models.py](../genai_graph/evidence/models.py) | `CorpusDocument`, `EvidenceRecord`, `ExtractedFact`, `RejectedFact`, `CorpusEvidence`, `EvidencePack`, `pack_evidence` |
| [records.py](../genai_graph/evidence/records.py) | `split_markdown_records`: one record per table row (`header: value \| …`, long rows split with row context), paragraphs merged/split to a size range |
| [corpus.py](../genai_graph/evidence/corpus.py) | `load_corpus`: role rules on filenames, date parsing, exact-hash and converter-twin de-duplication |
| [search.py](../genai_graph/evidence/search.py) | `RecordIndex`: BM25 + optional embeddings (npz cache keyed by text hash), fused with reciprocal-rank fusion (k = 60) |
| [profile.py](../genai_graph/evidence/profile.py) | `FactProfile.from_linkml`: reads a LinkML `FactAttribute` enum and `extraction_guidance`; builds a structured-output model whose `attribute` is a `Literal` of the profile values |
| [extract.py](../genai_graph/evidence/extract.py) | `extract_facts`: budget plan, batching, cached LLM calls, quote validation, per-record status |
| [profiles/generic_facts.yaml](../genai_graph/evidence/profiles/generic_facts.yaml) | Generic profile (14 attributes: quantities, dates, obligations, …) |

## Guarantees

- **Every record has a status**: `facts`, `no_fact`, `failed` (LLM error after a per-record retry)
  or `skipped_budget` (corpus over `max_corpus_chars`; lower-priority roles are skipped first).
  `CorpusEvidence.uncovered_records()` lists what was not read.
- **Every fact has a verbatim quote** checked against its record after normalization (case,
  punctuation, table separators). Accepted variants: the quote is in another record of the same
  batch (wrong ID cited); the quote is made of `|`/`…`-separated fragments found in order in one
  record (cells picked from a table row); the quote runs across two consecutive records of the same
  document (paragraph split by size). Anything else is kept in `rejected` for audit.
- **Nothing is silently truncated**: `pack_evidence` returns what fits in the character budget and
  lists the rest as overflow citations.
- **Cheap re-runs**: batch results are cached by prompt version, profile fingerprint, LLM and record
  texts; validation runs again on cached proposals, so validator changes cost no LLM calls.

## Usage

```python
from genai_graph.evidence import FactProfile, RecordIndex, extract_facts, load_corpus

corpus = load_corpus(folder, name="tender", role_rules=rules)
index = RecordIndex(corpus.records, embeddings=embeddings, cache_path=cache / "embeddings.npz")
hits = index.search("number of on-site tickets per month", k=5)
profile = FactProfile.from_linkml(GENERIC_PROFILE_PATH, domain_overlay)
evidence = await extract_facts(corpus, profile, llm, "claude-haiku", cache_dir=cache)
```

## Writing a fact profile

A profile is a LinkML schema whose `fact_profile_attribute_enum` schema annotation names an enum.
Each permissible value is an attribute the model may assign; its `description` and `examples` annotation
are shown to the model. A schema-level `extraction_guidance` annotation adds domain rules. Several
profiles can be merged (generic + domain overlay). Keep attributes specific: a catch-all attribute
(`other_volume`) attracts facts that belong to more specific ones, so describe it as "only when no
specific attribute fits".
