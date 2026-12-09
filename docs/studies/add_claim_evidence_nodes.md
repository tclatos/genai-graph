# Knowledge Compilation, Evidence Validation, and Decision-Gated Reading for `genai-graph`

**Updated architecture note | December 2026**

This document synthesizes the paper *Context as Infrastructure: Knowledge Compilation for Retrieval in Agentic Systems with Harnesses*, its complementarity with `genai-graph`, and a proposed implementation informed by a closer inspection of the RAGFlow source code. It distinguishes **paper claims**, **observed source behavior**, and **design recommendations**. It is not a verified patch against `genai-graph`.

## References

- Paper: https://arxiv.org/pdf/2610.41172
- `genai-graph` docs: https://github.com/tclatos/genai-graph/tree/main/docs
- RAGFlow: https://github.com/infiniflow/ragflow
- RAGFlow compiler: https://github.com/infiniflow/ragflow/blob/main/internal/ingestion/component/knowledge_compiler/component.go
- RAGFlow compiled knowledge serving: https://github.com/infiniflow/ragflow/blob/main/internal/agentic_rag/compiled_knowledge.go
- RAGFlow evidence: https://github.com/infiniflow/ragflow/blob/main/internal/agentic_rag/compiled_evidence.go
- RAGFlow serving: https://github.com/infiniflow/ragflow/blob/main/internal/agentic_rag/compiled_serve.go
- RAGFlow PageIndex template: https://github.com/infiniflow/ragflow/blob/main/internal/ingestion/knowledge_compile/templates/page_index.yaml

## 1. Executive assessment

**The approaches are complementary, not interchangeable.**

- **Document Graph** retains the document hierarchy, section context, original content, and source navigation.
- **Domain Knowledge Graph** supports typed entities, relations, joins, ontology constraints, and application-specific reasoning.
- **Compiled evidence** offers small, atomic, traceable assertions to reduce repeated reading.
- **Retrieval harness** searches, assembles evidence, decides whether it is sufficient, and falls back to original content.

The paper's reported token reductions are workload-specific. They do not establish that hierarchy, embeddings, or domain graphs are generally unnecessary. In particular, RFQ-to-pricing and railway ontology workflows involve semantic integration beyond passage QA.

**Updated finding from code analysis:** RAGFlow has genuine compilation and evidence-serving subsystems, but the source does not demonstrate that *every* compiled artifact implements the paper's idealized `claim + exact quote + character offsets + semantic validity` contract. `genai-graph` can usefully implement a stricter contract.

## 2. Comparison and complementarity

| Concern | Existing `genai-graph` direction | Paper / RAGFlow | Recommended synthesis |
|---|---|---|---|
| Source structure | Hierarchical document sections | Chunking and compiled navigation artifacts | Preserve canonical section hierarchy |
| Knowledge extraction | Section summaries and domain entities | Claims, graph, wiki, tree and other templates | Configurable compilation templates |
| Grounding | Document/section provenance | Document/chunk lineage, evidence projection | Exact source spans and versioned lineage |
| Search | Section navigation, lexical/graph tools | Lexical localization and compiled evidence substitution | Retain reliable search; add claim search as separate experiment |
| Query control | Agent chooses tools | Decision filtering and raw-text fallback | Aggregate-evidence gate, conservative fallback |
| Semantics | LinkML/Pydantic, typed graphs | Template-dependent schemas | LinkML for ontology semantics, not as workflow template |

## 3. Compilation templates

The paper organizes compilation as **Parse → Chunk → Enrich → Validate → Assemble → Register**. A template configures a compilation workflow and artifact type, not merely an extraction prompt.

| Template family | Typical output | Possible use |
|---|---|---|
| Tree | Evidence leaves and navigation hierarchy | Compact evidence and structured exploration |
| Graph | Entities and relationships | Cross-document associations |
| Ontology | Classes, properties, mappings and constraints | Semantic consistency and governance |
| Wiki | Linked synthesized articles | Background reading and onboarding |
| Timeline | Dated events | Temporal analysis |
| Mind Map | Concept map | Orientation |
| Memory | Durable interaction facts | Agent continuity, subject to privacy and expiry |

### RAGFlow source-level findings

The ingestion compiler dispatches template-specific processing. Document-level products are consolidated into dataset-level artifacts with source-document and source-chunk lineage, artifact kinds, and template identity. Template configuration is not the same as a runtime tool or a prompt preset.

The **Tree** path applies a claim extraction prompt at the leaf/chunk level, uses claims as semantic representations for clustering, and builds a hierarchy. Configuration includes claim and summarization prompts, clustering controls, and optional **re-chunking by Tree leaves**. That last option changes which chunks are retrievable, not just how evidence is displayed.

The paper's illustrative YAML (`require_verbatim_span`, `validate: span_match`, `serve: evidence_substitution`) is best treated as a declarative experimental description, **not necessarily literal current product configuration**.

### Proposed `genai-graph` configuration

```yaml
api_version: genai-graph/compilation/v1
pipeline: document_intelligence
source:
  parser: existing_markdown_pipeline
  canonical_text: normalized_section_markdown
  segmentation: existing_document_sections

compilers:
  - id: outline
    template: document_outline
    extract:
      schema: SectionOutline
      prompt: prompts/section_outline_v1
    validate: [schema]
    assemble: section_hierarchy
    register: document_graph

  - id: claims
    template: claim_evidence
    depends_on: [outline]
    input: canonical_sections
    extract:
      schema: CandidateClaimBatch
      prompt: prompts/claim_evidence_v1
      model_profile: fast_llm
    validate: [schema, exact_span_match, source_version, optional_entailment]
    assemble: claims_by_section
    register: claim_store
    index: [bm25_claim_text]

  - id: railway
    template: ontology
    enabled: false
    extract:
      schema_format: linkml
      schema_path: schemas/railway.yaml
    validate: [schema, domain_constraints, provenance]
    assemble: existing_json_to_graph_factory
    register: domain_graph

retrieval_profiles:
  evidence_aware:
    search: [existing_section_search, bm25_claim_text]
    projection: evidence_substitution
    gate: decision_model
    fallback: original_section
    max_expansions: 3
```

**All plugin names are proposed, not verified repository APIs.** Keep retrieval profiles separate from compilation templates even if both appear in one configuration file.

## 4. Critical distinction: three meanings of “claim”

The RAGFlow source analysis identifies different claim concepts:

1. **Ingestion-time Tree claims:** extracted from source chunks and used to represent content during clustering.
2. **PageIndex claims:** structured fact-like entities attached to a nearest title in a document hierarchy; not necessarily exact-span evidence units.
3. **Query-time claim targets:** decomposed questions/subquestions the agent attempts to cover with retrieved chunks. In one Python path, a claim is marked `is_verified=True` with fixed confidence when retrieval returns chunks. This is **retrieval coverage**, not semantic proof.

Avoid conflating these with a fourth, stricter concept: **a verified evidence unit** whose normalized assertion is supported by an exact source quotation.

Proposed names:

```python
class ExtractedFact(BaseModel):
    text: str
    parent_section_id: str

class CandidateEvidence(BaseModel):
    claim: str
    evidence_quote: str

class QueryClaimTarget(BaseModel):
    question_or_assertion: str
    retrieved_evidence_ids: list[str] = []
```

Only validated candidates become persisted `EvidenceUnit` records.

## 5. Extraction contract and source provenance

### Candidate schema (LLM output)

```python
from pydantic import BaseModel, Field

class CandidateEvidence(BaseModel):
    claim: str = Field(description="Atomic, self-contained, qualified assertion")
    evidence_quote: str = Field(description="Exact verbatim substring of source")

class CandidateClaimBatch(BaseModel):
    claims: list[CandidateEvidence] = Field(default_factory=list)
```

### Validated artifact (deterministic enrichment)

```python
from typing import Literal

class EvidenceUnit(BaseModel):
    claim_id: str
    claim: str
    evidence_quote: str
    document_id: str
    section_id: str
    source_hash: str
    start_offset: int
    end_offset: int
    compiler_version: str
    span_valid: bool
    entailment_status: Literal[
        "not_checked", "supported", "contradicted", "uncertain"
    ] = "not_checked"
```

Offsets must refer to a **specified canonical source representation**. Do not ask the LLM to invent offsets. Record canonicalizer, source hash, prompt and model versions for reproducibility. For tables or noncontiguous evidence, extend the contract to multiple spans and cell coordinates rather than pretending a single contiguous quotation exists.

### Extraction prompt principles

- Produce atomic, nonduplicated claims with exact verbatim supporting quotations.
- Retain scope, negation, qualifications, dates, units and conditional language.
- Never infer a fact absent from the provided section.
- Preserve document-level context when required to make a claim self-contained.
- Prefer omission to an unsupported claim.
- Keep navigation summaries separate from evidence claims.

## 6. Validation is a layered process

The source analysis suggests a more precise taxonomy than a single `validate` step:

| Level | Validation question | Source-code observation | Proposed requirement |
|---|---|---|---|
| V0 Schema | Is the output structurally valid? | Extractor/template schemas | Pydantic/JSON Schema validation |
| V1 Provenance | Can it be traced to a source? | Strong document/chunk lineage | Stable source IDs, hashes and access controls |
| V2 Span | Does the quoted text occur exactly, with offsets? | Paper requires this; not uniform across artifact paths | Mandatory for `EvidenceUnit` |
| V3 Entailment | Does the quotation logically support the claim? | Not established by exact matching or decision head | Separate optional semantic validator |
| V4 Sufficiency | Is collected evidence enough for this question? | Query-time decision filtering | Separate harness gate |

**Important source-level caveat:** the Wiki compilation path documents chunk-level citation anchors and no per-chunk byte offsets. Thus chunk provenance is not equivalent to the paper's exact character-span contract.

### Deterministic span validation

```python
def validate_candidate(section_text: str, candidate: CandidateEvidence):
    quote = candidate.evidence_quote
    if not quote:
        return None
    starts = []
    offset = 0
    while (pos := section_text.find(quote, offset)) >= 0:
        starts.append(pos)
        offset = pos + 1
    if len(starts) != 1:
        return None  # absent or ambiguous; re-extract or resolve explicitly
    start = starts[0]
    return {
        "claim": candidate.claim,
        "evidence_quote": quote,
        "start_offset": start,
        "end_offset": start + len(quote),
        "span_valid": True,
    }
```

Recommended policy:

- **Exact match:** accept span, then optionally check entailment.
- **Normalization-only match:** accept only with a recorded normalization mapping to original offsets.
- **Fuzzy match:** re-extract or mark uncertain; never silently treat as verified.
- **No match:** reject.
- **Repeated match:** resolve occurrence with context or reject as ambiguous.

Span validity does **not** imply semantic validity. Example: evidence “up to 30 minutes” does not entail “exactly 30 minutes.” Likewise, retrieved chunks do not establish a query-time claim is true.

## 7. Storage, registration, and lifecycle

Suggested logical records:

```text
SourceDocument(id, version_hash, access_policy, canonicalizer_version)
SourceSection(id, document_id, section_hash, structural_path)
CompilationRun(id, template_id, template_version, model_id, prompt_hash)
Artifact(id, type, payload, run_id, validation_status)
ArtifactSource(artifact_id, section_id, section_hash, offsets)
ArtifactRelation(source_artifact_id, relation_type, target_artifact_id)
```

Suggested graph:

```text
Document --HAS_SECTION--> Section --HAS_CLAIM--> EvidenceUnit
                                   |                   |
                                   |                   +-- source quote, offsets, hash
                                   +-- original content
EvidenceUnit --REFERS_TO--> DomainEntity  (only after resolution)
```

The registry must support idempotent upserts, source-version invalidation, ACL propagation, rebuild on model/prompt changes, and deletion of derived artifacts when source permissions or content change. Do not feed generated Wiki content back into canonical source as if it were original evidence.

## 8. What RAGFlow actually does at query time

The inspected code separates compilation from consumption. The compiled-knowledge integration checks whether datasets contain compiled artifacts before exposing relevant tools. Serving can project compiled statements associated with retrieved chunks and fall back to original chunk text.

```text
Question
  -> grep / BM25 localization
  -> source chunk IDs
  -> compiled statements associated with those chunks
  -> compact evidence projection
  -> decision filtering
       sufficient/useful -> retain compact evidence
       insufficient/uncertain -> read original source
  -> citation registration
  -> answer
```

This is **E2 evidence substitution**: preserve the localization strategy and change what is read after localization. It is safer to introduce first than **E1 evidence-first search**, which changes retrieval ranking and coverage.

### Decision head findings

The decision implementation uses a model to judge usefulness/sufficiency of a question-plus-evidence state. It is **not** a semantic entailment validator. The inspected decision-head path records calibrated sufficiency probability and whether a segment was judged. If the decision cannot be made (budget, failure, timeout), evidence is retained rather than discarded.

**Adopt the fail-open-for-evidence principle:** gate failures should cause more reading, not less evidence.

## 9. Proposed decision-gated reading in `genai-graph`

```python
from typing import Literal

class ReadingDecision(BaseModel):
    status: Literal["SUFFICIENT", "INSUFFICIENT", "UNCERTAIN"]
    unresolved_requirements: list[str] = Field(default_factory=list)
    supporting_claim_ids: list[str] = Field(default_factory=list)
    next_action: Literal[
        "answer", "search_more_claims", "read_source", "expand_context"
    ]
```

The gate evaluates the **aggregate evidence set**, not one claim in isolation. It should ask whether every subquestion has adequate cited support. It must not decide whether an individual extracted claim is true; that belongs to V3.

```python
async def answer_with_evidence(question, retriever, gate, answerer):
    evidence = await retriever.search(question)
    for _ in range(3):  # configurable budget
        try:
            decision = await gate.evaluate(question, evidence)
        except Exception:
            decision = ReadingDecision(
                status="UNCERTAIN", next_action="read_source"
            )
        if decision.status == "SUFFICIENT" and citations_valid(decision, evidence):
            return await answerer.answer(question, evidence)
        more = await retriever.expand_sources(
            question, evidence, decision.unresolved_requirements
        )
        if not more:
            break
        evidence = deduplicate(evidence + more)
    return await answerer.answer_or_abstain(question, evidence)
```

Here `citations_valid` and retrieval methods are illustrative interfaces. The harness must also enforce tool-call, token, latency and repeated-read budgets, detect contradictions, and distinguish missing evidence from a negative answer.

### Tool evolution (illustrative)

```python
search_claims(query: str, limit: int = 20) -> list[ClaimHit]
get_section_evidence(section_id: str) -> list[EvidenceUnit]
get_section_content(section_id: str, mode: str = "full") -> str
```

Keep the existing full-text behavior by default; add evidence mode behind a feature flag. Direct claim search is a separate experiment, not a prerequisite for substitution.

## 10. Implementation templates and interfaces

Prefer small composable contracts over a large framework:

```python
from dataclasses import dataclass
from typing import Any, Protocol

@dataclass(frozen=True)
class SourceSpan:
    document_id: str
    section_id: str
    source_hash: str
    start: int
    end: int

@dataclass(frozen=True)
class CompiledArtifact:
    artifact_id: str
    artifact_type: str
    payload: dict[str, Any]
    sources: tuple[SourceSpan, ...]
    compiler_version: str

class Extractor(Protocol):
    async def extract(self, source: Any, context: Any) -> list[Any]: ...

class Validator(Protocol):
    def validate(self, candidate: Any, source: Any) -> Any | None: ...

class Assembler(Protocol):
    def assemble(self, validated: list[Any]) -> list[CompiledArtifact]: ...

class ArtifactRegistry(Protocol):
    async def upsert(self, artifacts: list[CompiledArtifact]) -> None: ...
```

Wrap the existing outline/summarization step as `document_outline`; add `claim_evidence` as the first new compiler. Only introduce generalized dependency DAGs when more templates justify them. LinkML defines a domain artifact's semantic schema; it does not define the compilation execution protocol.

## 11. Workload-specific uses

### FinanceBench / document QA

Compile numerical claims with periods, currencies, units, table coordinates and footnotes. Use evidence substitution, then full-section fallback. Measure whether claims omit caveats or table headers.

### Railway ontology extraction

Use **LinkML → Pydantic → structured LLM output → deterministic normalization → JSON-to-graph factory** for typed entities. Keep `EvidenceUnit` as independent textual grounding; link claims to railway entities only after validated resolution. Graph semantics and evidence provenance solve different problems.

### RFQ-to-pricing

Compile requirements as evidence units (quantity, SLA, exclusions, dependencies), separately normalize requirements into domain entities, then join against pricing data. Do not treat a retrieved pricing match as proof of commercial equivalence.

## 12. Evaluation plan

| Variant | Compiled claims | Claim-first search | Evidence substitution | Decision gate |
|---|---:|---:|---:|---:|
| A. Existing baseline | No | No | No | No |
| B. Gate only | No | No | No | Yes |
| C. Substitution only | Yes | No | Yes | No |
| D. Substitution + gate | Yes | No | Yes | Yes |
| E. Claim-first + gate | Yes | Yes | Optional | Yes |

Hold corpus, parsing, models, prompts where applicable, and grading constant. Measure:

- Accuracy, groundedness, citation validity, and failure to answer.
- Input/output tokens, cost, tool calls, end-to-end latency.
- Compilation cost amortized across queries.
- Span-match rate, entailment error rate, coverage and duplicates.
- Gate false-sufficient and false-insufficient rates.
- Multi-hop questions, contradictory evidence, tables, scanned documents, source updates, and access-control changes.

### Tests made especially important by the RAGFlow code findings

1. Invented quotation: reject at V2.
2. Repeated quotation: resolve explicitly or reject ambiguity.
3. Unicode normalization: retain offsets into original canonical text.
4. Table value + header: allow multi-span/cell provenance.
5. Unsupported normalization (“up to” versus “exactly”): V2 passes, V3 flags.
6. Changed source version: invalidate old evidence and indexes.
7. Gate timeout/unavailable: keep evidence and read source.
8. Gate false acceptance: measure separately from final answer errors.
9. Retrieval returns chunks for a query claim: do **not** automatically mark semantic truth.
10. Template parameter propagation: verify changed prompt/rules actually affect compiled artifacts.

## 13. Incremental roadmap

| Milestone | Work | Done when |
|---|---|---|
| M1 | Minimal template registry; wrap existing outline | No baseline behavior regression |
| M2 | Candidate claims, exact-span validator, provenance | Verified source offsets and versioning |
| M3 | Persist and index claim records | Traceable claim search and source fallback |
| M4 | E2 evidence substitution | Accuracy/cost/latency measured against baseline |
| M5 | Aggregate sufficiency gate with fail-open fallback | Gate errors do not suppress evidence |
| M6 | Optional V3 entailment validator and LinkML ontology compiler | Clear separation of semantic and evidence contracts |
| M7 | E1 direct claim retrieval and additional templates | Demonstrated benefit on representative workloads |

## 14. Key risks and open decisions

- **Granularity:** section, chunk, sentence, or table cell; avoid false precision in offsets.
- **Combined versus separate LLM calls:** summaries and claims can share a call, but long outputs can hurt coverage and validity.
- **Deduplication:** merge equivalent claims without losing independent citations or contradictions.
- **Versioning:** prompt, model, canonicalizer and source changes can each invalidate compiled artifacts.
- **Security:** claims and cached evidence inherit source access restrictions.
- **Gate calibration:** a false `SUFFICIENT` can suppress a missing condition; default conservatively.
- **Scope:** don't implement all template families before the first two demonstrate value.

## 15. Final recommendation

**Do not merely modify the summarization prompt.** Introduce a small template-driven compilation layer, with the existing document outline as one compiler and a strict claim-evidence compiler as the second. Require V0 schema, V1 provenance, and V2 exact-span validation before promoting candidates to evidence units; add V3 entailment as a separate check where accuracy warrants it. Keep V4 query sufficiency in the harness, with fail-open evidence retention and original-source fallback.

The most useful RAGFlow lesson is its separation of **compilation, artifact lineage, evidence projection, decision filtering, and fallback**. The most important improvement for `genai-graph` is to enforce **exact span first, semantic support second, query sufficiency third** without conflating the three.

> **Document Graph for structure; Knowledge Graph for semantics; compiled Evidence Units for source-faithful retrieval; harness for disciplined reading.**
