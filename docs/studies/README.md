# Empirical Studies & Benchmark Research (genai-graph)

This directory contains research studies, comparative benchmark evaluations, and empirical investigation reports for **genai-graph**.

> **Policy**: Documents in this directory are strictly reserved for external surveys, comparative research, and architectural evaluations that have **not** been implemented in the codebase. Implemented features and architectural blueprints belong in [docs/design/](../design/README.md) or the core user guides.

---

## Index of Studies (Unimplemented Research & External Surveys)

| Study / Report | Focus | Summary |
|---|---|---|
| [lightrag_entity_extraction.md](lightrag_entity_extraction.md) | **LightRAG Dual-Level Entity Extraction** | Design proposal and benchmark evaluation for corpus-scale entity & relation layer over Document Graph |
| [wiki_agent_scaffolding_retrospective.md](wiki_agent_scaffolding_retrospective.md) | **Wiki Agent Scaffolding Retrospective** | Scaffolding retrospective, offline notes, and image query case study |
| [other_agentic_search_frameworks.md](other_agentic_search_frameworks.md) | **MMLongBench-Doc Agentic Survey** | Synthesis and comparative landscape of external agentic frameworks (DocAtlas, MDocAgent, VLD-RAG, DocLens, MAGE-RAG) on multimodal long documents |
| [codebase_audit_2026-09.md](codebase_audit_2026-09.md) | **Codebase Quality & Security Audit** | Static analysis review across `genai_graph/` covering security, schema validation, and maintainability |
| [decision_model_navigation.md](decision_model_navigation.md) | **Decision-Model Navigation (DecisionRAG)** | Design study adapting DecisionRAG (arXiv:2610.35868) to the Document Graph via genai-tk decision models: alternatives analysis, `decision` agent profile, OfficeQA Pro subset comparison protocol — implemented and **promoted to [docs/design/06_decision_model_navigation.md](../design/06_decision_model_navigation.md)**; first 33-question subset run with Clef-flash analyzed in §6 (pack budgeting identified as the blocker) |
| [modular_graph_database_partitioning.md](modular_graph_database_partitioning.md) | **Modular Graph DB: Partitions & Shared Reference** | One graph per partition (rfq-analyst opportunity) vs. single graph, built from Parquet bundles; shared reference data (portfolio, GRU, rules) via pinned copy-in vs. LadybugDB in-place storage (icebug-disk, ATTACH, DuckDB, Arrow) with empirically verified limits on 0.24.0; cross-deal analytics via a DuckDB deal lake — phases 0–2 implemented and **promoted to [docs/design/09_graph_topology_and_partitioning.md](../design/09_graph_topology_and_partitioning.md)**; mount mode (phase 3) still open |

---

## Promoted & Implemented Specifications

- **Rule-Selected Ingestion Routing**: Formerly an exploratory study, now fully implemented and documented in [docs/design/04_rule_selected_ingest_routing.md](../design/04_rule_selected_ingest_routing.md).
- **Access Control & Security Trimming**: Fully implemented and documented in [docs/design/03_access_control_and_security_trimming.md](../design/03_access_control_and_security_trimming.md) and [docs/access-control-security-trimming.md](../access-control-security-trimming.md).
- **Graph Topology & Partitioning**: Phases 0–2 of [modular_graph_database_partitioning.md](modular_graph_database_partitioning.md) promoted to [docs/design/09_graph_topology_and_partitioning.md](../design/09_graph_topology_and_partitioning.md) (`genai_graph/kg/topology.py`, `graph_bundle.py`, `lake.py`, `cli graph topology`).
- **Decision-Model Navigation (DecisionRAG)**: Promoted from [decision_model_navigation.md](decision_model_navigation.md) to [docs/design/06_decision_model_navigation.md](../design/06_decision_model_navigation.md) after the 2026-11-02 OfficeQA subset run (navigator + tool factory + telemetry implemented in `genai_graph/agent/`).

---

## Related Documentation

- [docs/README.md](../README.md) — Master documentation index
- [docs/design/README.md](../design/README.md) — Architectural design curriculum
- [docs/benchmark_framework.md](../benchmark_framework.md) — 6-Stage benchmark execution engine (`cli bench`)
- [docs/benchmarks_financebench_officeqa.md](../benchmarks_financebench_officeqa.md) — FinanceBench & OfficeQA Pro empirical evaluation
- [docs/document-graph.md](../document-graph.md) — Hierarchical Document Graph & vectorless agentic RAG
