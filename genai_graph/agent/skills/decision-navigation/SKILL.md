---
name: decision-navigation
description: Evidence-pack-first answering loop for decision-model-navigated runs — navigate_folder first, refine with hints (max 2 re-navigations), fall back to graph tools only on low confidence. Use when your toolset is built from create_decision_navigation_tools (a navigate_folder tool plus fallback graph tools).
version: 1.1.0
---

# Decision-Model Navigation Discipline

Navigation over the Document Graph is performed by a **decision model** (no LLM,
zero generated tokens): each `navigate_folder(query)` call jointly scores every
document and then every section of the top documents, fetching the best sections'
full text as an **evidence pack** with per-section relevance scores.

## The loop

1. **Navigate first.** Pass the user's question VERBATIM as `query` — the decision
   model scores semantic relevance, not keywords. Never pre-shred the question into
   keywords.
2. **Read the pack.** The result contains the selected sections with ids
   `[hash::sequence]`, source document names, and scores. Extract the needed
   numbers/facts directly from the pack.
3. **Refine at most twice.** If the pack is missing something, call
   `navigate_folder` again with `hints` describing precisely what is missing.
   Hard limit: 2 re-navigation calls per question.
4. **Over-budget sections are pointers, not omissions.** Sections listed with
   "[text omitted: N chars over pack budget]" were selected but not inlined — fetch
   exactly those with `get_section_content(section_ids=...)`. Never re-read an evicted
   pack through `read_file`; that multiplies tokens per page.
   Section reads are bounded: follow `PARTIAL` line/column continuation when needed,
   or use a TOC summary's `Lines A-B` coordinates to read the relevant range directly.
5. **Fall back to the graph tools when the pack is insufficient.** If the pack (still)
   reports `low_confidence: true`, `navigation failed`, or simply does not contain the
   content you need, navigate yourself with the classic loop: `list_documents` /
   `get_folder_toc` → `get_document_toc` → `get_section_content` (and `search_sections`
   with 2–3 keywords). Re-navigating with `hints` is the cheapest recovery, but never
   refuse to answer just because the pack was thin — the graph tools are always available.
6. **Visual questions**: figure/chart data is not in section text. Locate the
   candidate section (pack or one TOC pass) and use `query_image` on the referenced
   image early (budget: max 3 calls).
7. Then follow your domain skill for units, revision rules, domain formulas,
   `python_interpreter` arithmetic and citation formats.

## Near-ties and edition resolution

A `**Near-tie warning**` in the pack means two or more sections scored within a
few points of each other — usually near-identical series (revisions, aggregate
vs component lines) or overlapping editions. Relevance scoring cannot break
that tie; only the question's wording can. Before computing on any of them:

1. **Resolve the edition binding first.** If the question pins an edition or
   document ("According to the September 2011 bulletin", "in document X"), that
   edition wins even when newer revisions exist. Only when no edition is pinned,
   prefer the newest revision covering the target period.
2. **Quote the exact series label** (column header, row label, checklist item) of
   each tied candidate and match it against the question's wording — follow the
   domain skill's verification rule where it defines one. A table total, an
   aggregate line, and a component line are three different series.
3. **Fetch pointers.** If a tied section appears only as a pointer, fetch it
   with `get_section_content` before deciding — never compare on one side only.
4. **Re-navigate with `hints` naming the distinction** when two candidates stay
   plausible (e.g. "need the base 'National defense' line, not 'National defense
   and related activities'").

## Trace footer

Every pack ends with a `[[navigation-trace]]` JSON footer (decision-model calls,
tokens, cost, per-level scores, `low_confidence` / `unanswerable` flags). Read the
flags: `unanswerable: true` means the navigator judged the corpus cannot answer the
question — verify via fallback tools before declaring the information absent.
