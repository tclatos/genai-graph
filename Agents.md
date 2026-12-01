# Agent Guidelines

This document provides guidelines for AI coding agents working on this codebase.

See also **[Agents_Skills.md](Agents_Skills.md)** for step-by-step procedures
(merging node types, assessing dead fields, adding nodes, etc.).

## Type Checking

**Type checker: [ty](https://docs.astral.sh/ty/) (Astral).** Configuration lives in
`pyproject.toml` under `[tool.ty]` (the generated `genai_graph/baml_client/` code is
excluded); VS Code support comes from the `astral-sh.ty` extension (recommended in
`.vscode/extensions.json`).

- **Run `just ty` after every code change** (or `uv run ty check`) and fix reported
diagnostics before you consider the work done.
- Scope the check while iterating: `just ty genai_graph/kg/` — then run the full check
before finishing.
- Lint/format with `just lint` / `just fmt` (ruff).
- Suppress a diagnostic only with a targeted inline comment naming the rule, e.g.
`# ty: ignore[invalid-argument-type]`, and only when the code is correct but the checker
cannot know it (dynamic shims, third-party stub gaps). Never use blanket ignores to make
errors disappear; fix the types instead.
- Stale `# type: ignore` comments are reported as `unused-type-ignore-comment` warnings —
remove them when the underlying issue is fixed.
- When a signature change fixes diagnostics, prefer widening/annotating types over
changing runtime behavior.

## Data Modeling Guidelines

### Use Pydantic Models (Strongly Preferred)

This project uses **Pydantic v2** as the standard for data modeling. All new code should use Pydantic models for:

- Data transfer objects (DTOs)
- Configuration classes
- API request/response models
- Domain models
- Result objects from functions

**DO:**
```python
from pydantic import BaseModel, Field


class UserResult(BaseModel):
    """Result of user lookup operation."""

    user_id: str
    name: str
    email: str | None = None
    tags: list[str] = Field(default_factory=list)

    # Use model_config instead of class Config
    model_config = {"frozen": True}  # For immutable models
```

**DON'T:**
```python
# Avoid dataclasses - use Pydantic instead
from dataclasses import dataclass


@dataclass
class UserResult:  # ❌ Use Pydantic BaseModel
    user_id: str
    name: str
```

### JSON Serialization

Always use Pydantic's built-in serialization instead of `json.dumps()`:

**DO:**
```python
# Serialize Pydantic model to JSON string
json_string = model.model_dump_json(indent=2)

# Serialize to dict first if needed
data_dict = model.model_dump()

# Parse JSON to Pydantic model
model = MyModel.model_validate_json(json_string)

# Parse dict to Pydantic model
model = MyModel.model_validate(data_dict)
```

**DON'T:**
```python
import json

# Avoid manual JSON serialization when Pydantic models are involved
json_string = json.dumps(model.__dict__)  # ❌
json_string = json.dumps(model.model_dump())  # ❌ Use model_dump_json() instead
```

**Exception:** Direct `json.loads()`/`json.dumps()` is acceptable when:
- Reading/writing raw JSON files that aren't Pydantic models
- Interacting with external APIs that return plain JSON
- Processing JSONL files line by line (e.g., Neo4j import/export)
- Embedding JSON in HTML templates (e.g., D3.js visualization data)

### Avoid Anonymous Data Structures

**DON'T use:**
- Unnamed tuples: `return (status, count, message)`
- Plain dicts for structured data: `return {"status": "ok", "count": 5}`
- dataclasses (use Pydantic instead)

**DO use:**
```python
class OperationResult(BaseModel):
    status: str
    count: int
    message: str | None = None


def process() -> OperationResult:
    return OperationResult(status="ok", count=5)
```

### Type Hints and Optional Fields

Use modern Python type hints (3.10+ syntax):

```python
from pydantic import BaseModel, Field


class Config(BaseModel):
    # Use | None instead of Optional[str]
    name: str | None = None

    # Use list[str] instead of List[str]
    tags: list[str] = Field(default_factory=list)

    # Use dict[str, Any] instead of Dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
```

### Model Configuration

Use `model_config` dict instead of inner `Config` class:

```python
class MyModel(BaseModel):
    path: Path
    
    model_config = {
        "arbitrary_types_allowed": True,  # For non-JSON types like Path
        "frozen": True,  # For immutable models
        "extra": "forbid",  # Reject unknown fields
    }
```

## Legacy Code

### Remove Backward Compatibility Code

When you encounter code marked as "backward compatibility", "legacy", or similar:

1. Evaluate if the compatibility is still needed (usually it's not)
2. If the code path is not exercised by tests, consider removing it
3. Simplify the code by removing fallback paths
4. Update any callers to use the modern API

### Avoid Creating New Compatibility Layers

Don't add `# for backward compatibility` code. Instead:
- Migrate callers to the new API
- Use deprecation warnings if a transition period is needed
- Remove old APIs in the same PR when possible

## Error Handling

Use Pydantic validation for input validation:

```python
from pydantic import BaseModel, field_validator


class QueryInput(BaseModel):
    query: str
    limit: int = 10

    @field_validator("limit")
    @classmethod
    def validate_limit(cls, v: int) -> int:
        if v < 1 or v > 1000:
            raise ValueError("limit must be between 1 and 1000")
        return v
```

## Summary

1. **Pydantic v2** is the standard for all data models
2. **Avoid** `dataclass`, unnamed tuples, and plain dicts for structured data
3. **Use** `model_dump_json()` instead of `json.dumps()` for Pydantic models
4. **Remove** legacy/backward compatibility code when safe
5. **Use** modern Python 3.10+ type hints (`str | None`, `list[str]`)

## Knowledge Graph Backend

This project uses **Ladybug** as the graph database backend with full Cypher query support.

### Important Notes for LLM Integration

- Ladybug provides an embedded, vectorized Cypher graph engine that runs in-process with a single database file
- All Cypher queries run with full openCypher dialect support
- The `LadybugBackend` class in `genai_graph/kg/backend.py` provides the backend implementation
- JSON import/export formats support fast bulk loading via `COPY FROM`

### Resources

- **Ladybug Repository**: https://github.com/LadybugDB/ladybug
- **Ladybug Documentation**: Available in the GitHub repository
- **Cypher Query Support**: Full Cypher dialect support
- **Neo4j Import**: Use the `cli neo4j import` command to convert Neo4j exports to Ladybug format

## Workflow Integration

This project integrates with the **genai-tk Workflow Engine** for composable, YAML-driven orchestration of multi-step KG pipelines.

### Key Concepts

- **Workflows** — Define multi-step pipelines (office2pdf → markdownize → kg_create) in YAML
- **Profiles** — Bind workflows to specific data sources and configurations
- **Steps** — Each step references a Prefect flow or function using a dotted Python path
- **Dependencies** — Steps declare `needs:` to define execution order

### Quick Example

```yaml
workflows:
  full_rainbow_pipeline:
    description: "PPT → PDF → Markdown → Knowledge Graph"
    steps:
      - id: ppt_to_pdf
        uses: genai_tk.extra.office2pdf_prefect_flow.office2pdf_flow
        inputs:
          root_dir: "${profile.ppt_dir}"
          output_dir: "${profile.pdf_dir}"

      - id: to_markdown
        uses: genai_tk.workflow.markdownize.markdownize_flow
        needs: [ppt_to_pdf]
        inputs:
          root_dir: "${profile.pdf_dir}"
          output_dir: "${profile.md_dir}"

      - id: create_kg
        uses: genai_graph.orchestration.workflow_steps.kg_create_step
        needs: [to_markdown]
        inputs:
          config_name: "${profile.config_name}"

workflow_profiles:
  full_rainbow_pipeline:
    workflow: full_rainbow_pipeline
    values:
      ppt_dir: "${paths.data_root}/rainbow/ppts"
      pdf_dir: "${paths.data_root}/rainbow/pdfs"
      md_dir: "${paths.data_root}/rainbow/markdown"
      config_name: rainbow
```

Usage:

```bash
# Dry-run to see the execution plan
uv run cli workflow run full_rainbow_pipeline --dry-run

# Execute the full 3-step pipeline
uv run cli workflow run full_rainbow_pipeline
```

### Documentation

For comprehensive workflow documentation, see:

- **[docs/workflows.md](docs/workflows.md)** — genai-graph workflow examples and KG integration
- **[../genai-tk/docs/workflows.md](../genai-tk/docs/workflows.md)** — Core workflow engine documentation
- **[../genai-tk/docs/prefect.md](../genai-tk/docs/prefect.md)** — Prefect integration and flow writing guide

For graph schema authoring:

- **[docs/graph-definition-guide.md](docs/graph-definition-guide.md)** — 5-minute guide: models → GraphNode → schema → ingest → query
- **[docs/graph-authoring-patterns.md](docs/graph-authoring-patterns.md)** — JSON, tables, Neo4j, documents, similarity, canonical reuse
- **[docs/schema-compilation.md](docs/schema-compilation.md)** — Field-path deduction, `table_name`, exclusion, compiler functions

## Documentation & Skills Invariants (Mandatory on Every Commit)

**Rule: Documentation and skills MUST be updated in the same commit as the code changes.**

Whenever you introduce a new feature, refactor graph mechanics, or modify configurations/CLI flags:
1. **Update Skills**: Any change affecting graph tools, Cypher queries, MCP servers, or workflows must be reflected in the matching `skills/**/SKILL.md` file. Always run `uv run cli skills validate --all` to ensure zero schema errors.
2. **Update Design / Guides**:
   - `docs/design/`: Foundational architectural blueprints and specifications, organized in a didactic numbered sequence (`01_knowledge_graph_architecture.md`, `02_document_graph_decomposition.md`, ...). Update these when graph schemas, engines, access control, or routing mechanics evolve.
   - `docs/`: User-facing guides and tutorials (`document-graph.md`, `graph-definition-guide.md`, `workflows.md`, `kg_explorer.md`).
   - `docs/studies/`: Strictly reserved for research, external framework surveys (e.g. DocAtlas, MDocAgent), and proposals that have **not** yet been implemented. Once an architecture is implemented, promote the design to `docs/design/` or core documentation and remove it from `docs/studies/`.
3. **Update CHANGELOG.md**: Record notable changes under `## [Unreleased]` in a pedagogical, readable style explaining *what* changed and *why*.
4. **Linkification & Style**: Never use backticks around file links. Use clean Markdown links `[path/file.py](path/file.py)`. Do not cite line numbers with backticks.

Current docs index:

| File | Topic |
|---|---|
| `docs/design/README.md` | Didactic 5-part architectural design curriculum |
| `docs/design/01_knowledge_graph_architecture.md` | Ladybug embedded engine, Pydantic schema compilation, batch MERGE |
| `docs/design/02_document_graph_decomposition.md` | Structure-first outline decomposition, vectorless agentic navigation, hybrid search |
| `docs/design/03_access_control_and_security_trimming.md` | Document-level authorization, principal propagation, early-binding Cypher filtering |
| `docs/design/04_rule_selected_ingest_routing.md` | Rule-selected YAML workflows, route tables, single-writer fan-in |
| `docs/design/05_mcp_and_agent_navigation.md` | Document Graph MCP 2.0 servers (stdio/SSE), navigation tool suite |
| `docs/document-graph.md` | Hierarchical Document Graph & vectorless agentic RAG |
| `docs/document-decomposition-guide.md` | Multi-tier heading parser, token budgets, table/image preservation |
| `docs/docgraph-agent.md` | Autonomous DocGraph deep planning agent and query tools |
| `docs/access-control-security-trimming.md` | Enterprise access control & security trimming reference guide |
| `docs/graph-definition-guide.md` | 5-minute graph guide: models → GraphNode → schema → ingest → query |
| `docs/graph-authoring-patterns.md` | JSON, tables, Neo4j imports, documents, similarity, canonical reuse |
| `docs/schema-compilation.md` | Field-path deduction, primary key inference, metadata exclusions |
| `docs/graph_construction.md` | Multi-source merging, canonical types, batch parquet imports |
| `docs/primary_key_implementation.md` | Deterministic node hashing, MERGE mechanics, migration |
| `docs/workflows.md` | Composable YAML workflows, profile overrides, CLI reference |
| `docs/prefect_dag_pipeline.md` | Prefect DAG pipeline integration and concurrency |
| `docs/baml_extraction_guide.md` | High-throughput structured LLM extraction into graph entities |
| `docs/cache_management.md` | Fingerprint invalidation and intermediate parquet reuse |
| `docs/benchmark_framework.md` | 6-Stage benchmark execution engine (`cli bench`) |
| `docs/benchmarks_financebench_officeqa.md` | FinanceBench & OfficeQA Pro empirical evaluation |
| `docs/kg_explorer.md` | Streamlit interactive KG Explorer and D3 schema diagrams |
| `docs/studies/README.md` | Research & surveys directory (unimplemented studies) |

