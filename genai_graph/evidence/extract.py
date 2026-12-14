"""Profile-guided fact extraction at ingestion, with verbatim-quote validation.

Records are packed into bounded batches (whole records only, never cut) and an
LLM proposes atomic facts through structured output. Code then checks every
fact: its quote must appear in the cited record (whitespace, case and
punctuation-insensitive), otherwise the fact is *rejected* and kept for audit.

Every record ends with a terminal status: ``facts`` or ``no_fact`` when its
batch succeeded, ``failed`` when even a single-record retry failed, and
``skipped_budget`` when a corpus budget guard excluded it. Nothing is skipped
silently, so coverage can be reported and failed records retried.

Batch results are cached on disk by (record texts, profile, LLM, prompt
version), so re-running on an unchanged corpus is free.

Example:
    ```python
    corpus = load_corpus(folder, role_rules=rules)
    evidence = await extract_facts(corpus, profile, llm=get_llm("cheap_model"), llm_id="cheap_model")
    print(evidence.stats)
    ```
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import re
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger
from pydantic import BaseModel

from genai_graph.evidence.corpus import LoadedCorpus
from genai_graph.evidence.models import (
    CorpusDocument,
    CorpusEvidence,
    DocumentRole,
    EvidenceRecord,
    ExtractedFact,
    ExtractionStats,
    FactModality,
    FactSpeaker,
    RecordStatus,
    RejectedFact,
)
from genai_graph.evidence.profile import FactProfile

PROMPT_VERSION = "v2"
DEFAULT_ROLE_PRIORITY = [
    DocumentRole.CLARIFICATION,
    DocumentRole.PRIMARY,
    DocumentRole.INTERNAL_NOTE,
    DocumentRole.APPENDIX,
    DocumentRole.OTHER,
]
_NORM_RE = re.compile(r"\w+", re.UNICODE)

_SYSTEM_PROMPT = """You extract atomic facts from document records for later analysis.

Each record is one table row (rendered as "header: value | header: value") or one paragraph, with an ID.
Return the facts found, each tied to the ID of the record it comes from.

Rules:
- Only extract facts whose attribute is in the list below; ignore everything else.
- "quote" must be copied verbatim from that record's text (a short exact span, at most ~200 characters).
- "value" is the shortest form of the value; put the unit AND the period (per month, per year) in "unit".
- "statement" is one self-contained sentence a reader understands without the record.
- One fact per distinct value. A dense record (a slide, a long table row) often holds many facts:
  extract every one of them, not only the first few. Records without a relevant fact produce nothing.
- Choose the most specific attribute; use a generic "other" attribute only when no specific one fits.

{guidance}

Attributes:
{attributes}
"""


class ExtractionSettings(BaseModel):
    """Batching, budget and concurrency settings for one extraction run."""

    batch_chars: int = 7000
    max_corpus_chars: int | None = 600_000
    role_priority: list[DocumentRole] = DEFAULT_ROLE_PRIORITY
    concurrency: int = 4
    max_quote_chars: int = 400


def normalize_for_match(text: str) -> str:
    """Lowercase word tokens joined by single spaces (ignores punctuation, case, ``|`` and line breaks)."""
    return " ".join(_NORM_RE.findall(text.lower().replace("’", "'")))


_CONTEXT_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")


def _spanning_record(quote: str, batch: list[EvidenceRecord]) -> EvidenceRecord | None:
    """Return the first of two consecutive same-document records whose joined text contains *quote*.

    Long paragraphs are split by size, so a quote may run across the boundary; the second record's
    heading-context prefix is dropped before joining.
    """
    for first, second in itertools.pairwise(batch):
        if first.doc_id == second.doc_id:
            joined = f"{first.text} {_CONTEXT_PREFIX_RE.sub('', second.text)}"
            if quote_in_record(quote, joined):
                return first
    return None


_FRAGMENT_SPLIT_RE = re.compile(r"\s*(?:\||\.\.\.|…)\s*")


def quote_in_record(quote: str, record_text: str) -> bool:
    """Return True when *quote* appears in *record_text* after normalization.

    A quote made of fragments separated by ``|`` or an ellipsis (cells picked from one table row,
    elided prose) is accepted when every fragment appears in the record, in order.
    """
    q = normalize_for_match(quote)
    if not q:
        return False
    text = normalize_for_match(record_text)
    if q in text:
        return True
    fragments = [f for f in (normalize_for_match(p) for p in _FRAGMENT_SPLIT_RE.split(quote)) if f]
    if len(fragments) < 2:
        return False
    pos = 0
    for fragment in fragments:
        found = text.find(fragment, pos)
        if found < 0:
            return False
        pos = found + len(fragment)
    return True


def plan_budget(
    corpus: LoadedCorpus, settings: ExtractionSettings
) -> tuple[list[EvidenceRecord], list[EvidenceRecord]]:
    """Split records into (to extract, skipped by budget), reading higher-priority roles first."""
    if settings.max_corpus_chars is None:
        return list(corpus.records), []
    docs = {d.doc_id: d for d in corpus.documents}
    rank = {role: i for i, role in enumerate(settings.role_priority)}

    def doc_key(doc: CorpusDocument) -> tuple[int, int]:
        return (rank.get(doc.role, len(rank)), doc.chars)

    by_doc: dict[str, list[EvidenceRecord]] = {}
    for record in corpus.records:
        by_doc.setdefault(record.doc_id, []).append(record)
    keep: list[EvidenceRecord] = []
    skipped: list[EvidenceRecord] = []
    used = 0
    for doc in sorted((docs[d] for d in by_doc), key=doc_key):
        for record in by_doc[doc.doc_id]:
            if used + len(record.text) <= settings.max_corpus_chars:
                keep.append(record)
                used += len(record.text)
            else:
                skipped.append(record)
    return keep, skipped


def make_batches(records: list[EvidenceRecord], batch_chars: int) -> list[list[EvidenceRecord]]:
    """Pack whole records into batches of at most *batch_chars*, never mixing documents."""
    batches: list[list[EvidenceRecord]] = []
    current: list[EvidenceRecord] = []
    size = 0
    for record in records:
        if current and (size + len(record.text) > batch_chars or record.doc_id != current[-1].doc_id):
            batches.append(current)
            current, size = [], 0
        current.append(record)
        size += len(record.text)
    if current:
        batches.append(current)
    return batches


def _render_batch(batch: list[EvidenceRecord], doc: CorpusDocument) -> str:
    header = f"Document: {doc.filename} (role: {doc.role.value}"
    header += f", dated {doc.as_of.isoformat()})" if doc.as_of else ")"
    body = "\n\n".join(f"### RECORD {r.record_id} — {r.locator}\n{r.text}" for r in batch)
    return f"{header}\n\n{body}"


class _BatchOutcome(BaseModel):
    facts: list[dict[str, str]]
    ok: bool
    cached: bool = False


class FactExtractor:
    """Run profile-guided extraction over a loaded corpus."""

    def __init__(
        self,
        profile: FactProfile,
        llm: BaseChatModel,
        llm_id: str,
        cache_dir: Path | None = None,
        settings: ExtractionSettings | None = None,
    ) -> None:
        self.profile = profile
        self.llm = llm
        self.llm_id = llm_id
        self.cache_dir = cache_dir
        self.settings = settings or ExtractionSettings()
        self._batch_model = profile.batch_model()
        self._system = _SYSTEM_PROMPT.format(guidance=profile.guidance, attributes=profile.describe())

    def _cache_path(self, batch: list[EvidenceRecord]) -> Path | None:
        if not self.cache_dir:
            return None
        h = hashlib.sha256()
        for part in (PROMPT_VERSION, self.profile.fingerprint, self.llm_id):
            h.update(part.encode())
        for r in batch:
            h.update(r.record_id.encode())
            h.update(r.text.encode())
        return self.cache_dir / f"{h.hexdigest()[:24]}.json"

    async def _call(self, batch: list[EvidenceRecord], doc: CorpusDocument) -> _BatchOutcome:
        from genai_tk.extra.structured.linkml_processor import linkml_extract

        cache_path = self._cache_path(batch)
        if cache_path and cache_path.exists():
            return _BatchOutcome(facts=json.loads(cache_path.read_text()), ok=True, cached=True)
        messages = [SystemMessage(content=self._system), HumanMessage(content=_render_batch(batch, doc))]
        try:
            result = await linkml_extract(self.llm, messages, self._batch_model)
        except Exception as exc:
            logger.warning("Extraction failed for {} record(s) of {}: {}", len(batch), doc.doc_id, str(exc)[:200])
            return _BatchOutcome(facts=[], ok=False)
        facts = [
            {k: str(v) for k, v in f.model_dump().items()}
            for f in getattr(result, "facts", [])  # dynamic batch model
        ]
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(facts, ensure_ascii=False, indent=1))
        return _BatchOutcome(facts=facts, ok=True)

    async def _run_batch(
        self, batch: list[EvidenceRecord], doc: CorpusDocument, sem: asyncio.Semaphore
    ) -> list[tuple[list[EvidenceRecord], _BatchOutcome]]:
        async with sem:
            outcome = await self._call(batch, doc)
        if outcome.ok or len(batch) == 1:
            return [(batch, outcome)]
        logger.info("Retrying {} record(s) of {} one by one", len(batch), doc.doc_id)
        results: list[tuple[list[EvidenceRecord], _BatchOutcome]] = []
        for record in batch:
            async with sem:
                results.append(([record], await self._call([record], doc)))
        return results

    async def extract(self, corpus: LoadedCorpus) -> CorpusEvidence:
        """Extract facts from every record within budget and return the corpus evidence.

        Args:
            corpus: Loaded corpus (documents and records).

        Returns:
            Evidence with facts, rejected facts, per-record statuses and statistics.
        """
        docs = {d.doc_id: d for d in corpus.documents}
        to_extract, skipped = plan_budget(corpus, self.settings)
        batches = make_batches(to_extract, self.settings.batch_chars)
        sem = asyncio.Semaphore(self.settings.concurrency)
        logger.info(
            "Extracting facts from {} record(s) in {} batch(es); {} record(s) over budget",
            len(to_extract),
            len(batches),
            len(skipped),
        )
        grouped = await asyncio.gather(*(self._run_batch(b, docs[b[0].doc_id], sem) for b in batches))

        evidence = CorpusEvidence(
            corpus=corpus.name,
            profile=self.profile.name,
            llm=self.llm_id,
            documents=corpus.documents,
            records=corpus.records,
        )
        stats = ExtractionStats(batches=len(batches), skipped_chars=sum(len(r.text) for r in skipped))
        for record in skipped:
            evidence.statuses[record.record_id] = RecordStatus.SKIPPED_BUDGET
        for results in grouped:
            for batch, outcome in results:
                stats.cached_batches += int(outcome.cached)
                if not outcome.ok:
                    stats.failed_batches += 1
                    for record in batch:
                        evidence.statuses[record.record_id] = RecordStatus.FAILED
                    continue
                self._accept(batch, docs, outcome.facts, evidence)
        stats.facts = len(evidence.facts)
        stats.rejected = len(evidence.rejected)
        counts: dict[str, int] = {}
        for status in evidence.statuses.values():
            counts[status.value] = counts.get(status.value, 0) + 1
        stats.records_by_status = counts
        evidence.stats = stats
        return evidence

    def _accept(
        self,
        batch: list[EvidenceRecord],
        docs: dict[str, CorpusDocument],
        proposed: list[dict[str, str]],
        evidence: CorpusEvidence,
    ) -> None:
        """Validate proposed facts against their records and set statuses for the batch."""
        by_id = {r.record_id: r for r in batch}
        seen: set[tuple[str, str, str]] = set()
        counts: dict[str, int] = {}
        for fact in proposed:
            quote = fact.get("quote", "").strip()
            record = by_id.get(fact.get("record_id", ""))
            if record is None or not quote_in_record(quote, record.text):
                # The model may cite the wrong record of the batch: accept the record that contains the quote.
                record = next((r for r in batch if quote_in_record(quote, r.text)), None)
            if record is None:
                record = _spanning_record(quote, batch)
            if record is None or len(quote) > self.settings.max_quote_chars:
                evidence.rejected.append(
                    RejectedFact(
                        record_id=fact.get("record_id", ""),
                        attribute=fact.get("attribute", ""),
                        value=fact.get("value", ""),
                        quote=quote,
                        reason="quote not found in batch records" if record is None else "quote too long",
                    )
                )
                continue
            key = (record.record_id, fact.get("attribute", ""), normalize_for_match(fact.get("value", "")))
            if key in seen:
                continue
            seen.add(key)
            counts[record.record_id] = counts.get(record.record_id, 0) + 1
            doc = docs[record.doc_id]
            evidence.facts.append(
                ExtractedFact(
                    fact_id=f"{record.record_id}/f{counts[record.record_id]}",
                    record_id=record.record_id,
                    doc_id=record.doc_id,
                    attribute=fact.get("attribute", ""),
                    subject=fact.get("subject", ""),
                    value=fact.get("value", ""),
                    unit=fact.get("unit", ""),
                    modality=_enum_or(FactModality, fact.get("modality"), FactModality.INFO),
                    speaker=_enum_or(FactSpeaker, fact.get("speaker"), FactSpeaker.UNKNOWN),
                    statement=fact.get("statement", ""),
                    quote=quote,
                    locator=record.locator,
                    as_of=doc.as_of,
                    role=doc.role,
                )
            )
        for record in batch:
            evidence.statuses[record.record_id] = (
                RecordStatus.FACTS if counts.get(record.record_id) else RecordStatus.NO_FACT
            )


def _enum_or[E: (FactModality, FactSpeaker)](enum: type[E], value: str | None, default: E) -> E:
    try:
        return enum(value)
    except ValueError:
        return default


async def extract_facts(
    corpus: LoadedCorpus,
    profile: FactProfile,
    llm: BaseChatModel,
    llm_id: str,
    cache_dir: Path | None = None,
    settings: ExtractionSettings | None = None,
) -> CorpusEvidence:
    """Convenience wrapper around `FactExtractor.extract`."""
    return await FactExtractor(profile, llm, llm_id, cache_dir, settings).extract(corpus)
