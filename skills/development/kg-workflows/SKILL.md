---
name: kg-workflows
description: Work on genai-graph Python Prefect flows and KG/document-graph build commands, routing, and force stages.
---

# GenAI Graph Workflows

## Code Map

| Concern | Path |
|---|---|
| KG and document-graph flow helpers | `genai_graph/orchestration/workflow_steps.py` |
| KG creation flow | `genai_graph/orchestration/flows.py` |
| Prefect tasks | `genai_graph/orchestration/tasks.py` |
| Document graph flow | `genai_graph/orchestration/document_graph_flow.py` |
| KG configuration and manager | `genai_graph/kg/manager.py` |
| CLI commands | `genai_graph/core/commands_ekg.py`, `genai_graph/core/commands_docgraph.py` |

Genai-tk provides Python `WorkflowConfig` models, profile resolution, and
Prefect execution. Project YAML configures model fields; it does not define a
workflow DAG. Define custom orchestration as Python flows and tasks. See the
genai-tk `workflow-engine` skill and `docs/workflows.md`.

## Build Paths

- `kg_create_step` builds a configured KG profile.
- `kg_build_step` builds a KG using one inline graph factory configuration.
- `docgraph_build_flow` processes document sources, optionally dispatching
  through an ingest route table, then builds entity factories and the document
  graph. `docgraph_build_step` is an alias.
- `document_to_kg_flow` composes document processing and KG creation.

The KG helpers clear factory caches before running. For multiple factories,
prefer one KG profile with its configured `graphs` rather than a YAML pipeline.
Consult `genai_graph/kg/manager.py` and the `kg-factories` skill for the schema.

## Force and CLI

`ForceStage` in `genai_tk.workflow.force` defines ordered cache invalidation
stages: `unzip`, `pdf`, `md`, `parquet`, `graph`, `embed`, and `all`. Check each
command's help for supported options; `--delete-first` is separate from cache
invalidation.

```bash
uv run cli kg create <profile>
uv run cli kg create <profile> --force parquet
uv run cli kg create <profile> --delete-first
uv run cli docgraph build ./docs --db ./data/kg/tree.db
uv run cli docgraph run --workflow <kg-profile> --dry-run
uv run cli workflow list
uv run cli workflow validate
```

`cli docgraph run` selects a profile from `kg_configs` and can override sources
with `--source`. For a custom `cli workflow` entry, use a `WorkflowConfig`
subclass and point its `flow` to the Python flow.

## Related Skills

- `workflow-engine` — genai-tk profile resolution and Prefect execution.
- `kg-factories` and `kg-document-graph` — the factories and document graph.
- `kg-ingest` and `kg-cli` — ingestion internals and commands.
