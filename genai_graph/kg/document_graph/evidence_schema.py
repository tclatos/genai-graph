"""Schema evolution for graph-backed evidence source chunks."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from genai_graph.kg.backend import KgBackend


_RECORD_COLUMNS = {
    "kind": "STRING",
    "locator": "STRING",
    "source_start": "INT64",
    "source_end": "INT64",
    "line_start": "INT64",
    "line_end": "INT64",
    "contextual_text": "STRING",
    "chunker_fingerprint": "STRING",
}


def ensure_record_chunk_columns(backend: KgBackend) -> None:
    """Add evidence columns to an existing pre-record SectionChunk table."""
    columns = {str(row[1]) for row in backend.execute("CALL table_info('SectionChunk') RETURN *")}
    changed = False
    for name, column_type in _RECORD_COLUMNS.items():
        if name not in columns:
            backend.execute(f"ALTER TABLE SectionChunk ADD {name} {column_type}")
            changed = True
    if changed:
        getattr(backend, "_docgraph_col_cache", {}).pop("SectionChunk", None)
