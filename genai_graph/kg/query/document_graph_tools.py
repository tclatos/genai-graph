"""Navigation tools for the Document Graph.

Exposes read-only Cypher-backed functions an agent (or the `cli docgraph`
command) can call to walk a document's heading hierarchy, fetch individual
sections, and reconstruct a whole document from its sections. Documents are
addressed by the Document content hash (full or prefix), the filename, or the source path.

The tools are **schema-tolerant**: they introspect the actual Ladybug table
columns once (via ``CALL table_info``) and ``CALL show_tables`` for
relationships, then build RETURN clauses and traversals from what is present.
An older database that lacks ``Folder.parent_folder_id`` / ``HAS_SUBFOLDER``
or the ``description`` / ``summary`` columns is handled gracefully (those
fields are omitted, folder navigation falls back to flat) instead of raising a
raw Cypher binder error. Truly-missing structures surface as
:class:`DocumentGraphError` with a plain-English message.
"""

from __future__ import annotations

import contextlib
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import yaml
from loguru import logger
from pydantic import BaseModel, Field

from genai_graph.kg.backend import KgBackend, LadybugBackend
from genai_graph.kg.connections import get_connection
from genai_graph.kg.ids import is_bare_digest

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

    from genai_graph.kg.access.context import UserContext

_DOCUMENT_LABEL = "Document"
_SECTION_LABEL = "MarkdownSection"
_FOLDER_LABEL = "Folder"

# Native index queries (CALL QUERY_FTS_INDEX / QUERY_VECTOR_INDEX) corrupt the
# native heap in ladybug 0.16.1's pybind backend — every process that runs one
# (even single-threaded, even when the query only raises a catalog error)
# SIGSEGVs later at teardown. Set GENAI_GRAPH_DISABLE_NATIVE_INDEX_QUERIES=1
# to serve the keyword leg via plain Cypher CONTAINS instead until the native
# bug is fixed upstream.
_native_index_queries_disabled = os.getenv("GENAI_GRAPH_DISABLE_NATIVE_INDEX_QUERIES", "").strip().lower() in {
    "1",
    "true",
    "yes",
}


def _acl_required() -> bool:
    """Return True if deployments opted into fail-closed ACL enforcement.

    Deployments that rely on ACL enforcement should set
    ``GENAI_GRAPH_ACL_REQUIRED=1`` so a missing ``allowed_principals`` column
    (e.g. a pre-ACL database, or a schema migration gap) fails CLOSED (deny)
    instead of silently falling back to unfiltered access. Left unset,
    behavior is unchanged (fail open) for backward compatibility with
    existing deployments that never configured ACL.
    """
    return os.getenv("GENAI_GRAPH_ACL_REQUIRED", "").strip().lower() in {"1", "true", "yes"}


# Columns a caller can reasonably expect on each row type. Rows are normalized
# so every key is present (``None`` when the column does not exist in the DB),
# which keeps callers and the TUI/CLI from KeyErroing on an older schema.
_FOLDER_KEYS: tuple[str, ...] = (
    "folder_id",
    "parent_folder_id",
    "name",
    "kind",
    "uri",
    "doc_count",
    "allowed_principals",
)
_DOC_KEYS: tuple[str, ...] = (
    "content_hash",
    "filename",
    "section_count",
    "token_count",
    "description",
    "summary",
    "path",
    "folder_id",
    "allowed_principals",
)
_SECTION_TOC_KEYS: tuple[str, ...] = (
    "section_id",
    "parent_section_id",
    "title",
    "level",
    "line_start",
    "sequence",
    "token_count",
    "description",
    "summary",
    "summary_source",
)

# Per-backend introspection caches: stored on backend instances directly
# (e.g. backend._docgraph_col_cache) so distinct connections never share stale
# schemas or suffer from object ID reuse across tests.


class DocumentGraphError(Exception):
    """Raised when the Document Graph cannot answer because required data is missing.

    Carries a plain-English message suitable for surfacing to an agent or a CLI
    user (e.g. "no Document table — ingest first with `cli docgraph build`").
    """


class AccessDeniedError(DocumentGraphError):
    """Raised when the active user context is unauthorized to access a document or section."""


def _get_authorized_content_hashes(backend: KgBackend, user_context: Any = None) -> set[str] | None:
    """Return the set of Document content_hash values the user is authorized to read, or None if unfiltered."""
    from genai_graph.kg.access.context import UserContext, get_active_user_context

    ctx: UserContext = user_context if isinstance(user_context, UserContext) else get_active_user_context(user_context)
    if ctx.is_admin:
        return None
    if not _has_table(backend, _DOCUMENT_LABEL):
        return None
    cols = _table_columns(backend, _DOCUMENT_LABEL)
    if "allowed_principals" not in cols:
        if _acl_required():
            logger.error(
                "{}.allowed_principals column missing and GENAI_GRAPH_ACL_REQUIRED is set — "
                "denying all access (rebuild with `cli docgraph build` to add the column)",
                _DOCUMENT_LABEL,
            )
            return set()
        # Every tool call re-enters here; warn once per backend so bench logs stay readable.
        if not getattr(backend, "_docgraph_acl_warned", False):
            backend._docgraph_acl_warned = True
            logger.warning(
                "{}.allowed_principals column missing — access control is NOT enforced "
                "(likely a pre-ACL database; rebuild with `cli docgraph build` to add it, or set GENAI_GRAPH_ACL_REQUIRED=1 to fail closed instead)",
                _DOCUMENT_LABEL,
            )
        return None

    query = f"MATCH (d:{_DOCUMENT_LABEL}) RETURN d.content_hash AS mh, d.allowed_principals AS principals"
    rows, _ = _query_rows(backend, query)
    authorized: set[str] = set()
    for r in rows:
        mh = r.get("mh")
        principals = r.get("principals")
        if mh and ctx.has_access(principals):
            authorized.add(mh)
    return authorized


def _is_document_authorized(backend: KgBackend, document_id: str, user_context: Any = None) -> bool:
    """Return True if the active user is authorized to access the document."""
    from genai_graph.kg.access.context import UserContext, get_active_user_context

    ctx: UserContext = user_context if isinstance(user_context, UserContext) else get_active_user_context(user_context)
    if ctx.is_admin:
        return True
    if not _has_table(backend, _DOCUMENT_LABEL):
        return True
    cols = _table_columns(backend, _DOCUMENT_LABEL)
    if "allowed_principals" not in cols:
        if _acl_required():
            logger.error(
                "{}.allowed_principals column missing and GENAI_GRAPH_ACL_REQUIRED is set — "
                "denying access to {} (rebuild with `cli docgraph build` to add the column)",
                _DOCUMENT_LABEL,
                document_id,
            )
            return False
        if not getattr(backend, "_docgraph_acl_warned", False):
            backend._docgraph_acl_warned = True
            logger.warning(
                "{}.allowed_principals column missing — access control is NOT enforced for {} "
                "(likely a pre-ACL database; rebuild with `cli docgraph build` to add it, or set GENAI_GRAPH_ACL_REQUIRED=1 to fail closed instead)",
                _DOCUMENT_LABEL,
                document_id,
            )
        return True

    clean_id = document_id.strip()
    id_stem = Path(clean_id).stem
    query = (
        f"MATCH (d:{_DOCUMENT_LABEL}) "
        "WHERE d.content_hash = $id OR d.content_hash STARTS WITH $id "
        "OR d.filename = $id OR d.path = $id "
        "OR d.path STARTS WITH $stem "
        "RETURN d.allowed_principals AS principals LIMIT 1"
    )
    rows, _ = _query_rows(
        backend,
        query,
        {
            "id": clean_id,
            "id_md": f"{id_stem}.md",
            "id_pdf": f"{id_stem}.pdf",
            "stem": id_stem,
        },
    )
    if not rows:
        return True
    return ctx.has_access(rows[0].get("principals"))


def _table_columns(backend: KgBackend, table: str) -> set[str]:
    """Return the set of property names on a node table, introspected via ``table_info``.

    Returns an empty set when the table does not exist (e.g. a fresh DB that has
    never been ingested) so callers can fall back instead of crashing.
    """
    col_cache = getattr(backend, "_docgraph_col_cache", None)
    if col_cache is None:
        col_cache = {}
        with contextlib.suppress(Exception):
            backend._docgraph_col_cache = col_cache

    cached = col_cache.get(table)
    if cached is not None:
        return cached
    try:
        df = backend.execute_get_as_df(f"CALL table_info('{table}') RETURN *", None, union=False)
    except Exception as exc:
        if "does not exist" in str(exc):
            # Genuinely absent (fresh/partial DB): cache so we do not re-probe per call.
            col_cache[table] = set()
            logger.debug("table_info('{}'): table absent", table)
        else:
            # Transient failure — typically the native buffer manager being out of
            # memory. Do NOT cache: a poisoned empty entry silently downgrades every
            # later query (see _doc_key) and hides the real error behind a misleading
            # "Cannot find property content_hash" binder exception.
            logger.warning("table_info('{}') failed (not cached, will retry): {}", table, exc)
        return set()
    if df is None or df.empty:
        col_cache[table] = set()
        return set()
    name_col = df["name"] if "name" in df.columns else df.iloc[:, 1]
    cols = {str(v) for v in name_col}
    col_cache[table] = cols
    return cols


def _has_relationship(backend: KgBackend, rel_name: str) -> bool:
    """Return True when a relationship table named *rel_name* exists in the DB."""
    cached: set[str] | None = getattr(backend, "_docgraph_rel_cache", None)
    if cached is None:
        try:
            df = backend.execute_get_as_df("CALL show_tables() RETURN *", None, union=False)
            cached = {str(v) for v in (df.values.flatten() if df is not None else [])}
        except Exception as exc:
            logger.debug("show_tables() failed: {}", exc)
            cached = set()
        with contextlib.suppress(Exception):
            backend._docgraph_rel_cache = cached
    return rel_name in cached


def _has_table(backend: KgBackend, table: str) -> bool:
    """Return True when a node/rel table named *table* exists."""
    return bool(_table_columns(backend, table)) or _has_relationship(backend, table)


def _pick(cols: set[str], candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Return the subset of *candidates* that are present in *cols*, in order."""
    return tuple(c for c in candidates if c in cols)


def _doc_key(backend: KgBackend, table: str) -> str:
    """Return the column of *table* holding the parent document's content key.

    Current schema: ``content_hash``. Older databases (built before the rename,
    e.g. the Sep-2026 officeqa corpus) used ``markdown_hash`` with identical
    values — tolerating both keeps every query tool working without a rebuild.
    """
    cols = _table_columns(backend, table)
    if "content_hash" in cols:
        return "content_hash"
    if "markdown_hash" in cols:
        return "markdown_hash"
    if not cols:
        logger.error(
            "Could not introspect '{table}' to pick its document key column — falling back to "
            "'content_hash'. The table is missing, or schema introspection is failing (an exhausted "
            "Ladybug buffer pool does this). Subsequent queries may fail with a misleading binder error.",
            table=table,
        )
    return "content_hash"


def _return_fields(backend: KgBackend, table: str, alias: str, candidates: tuple[str, ...]) -> str:
    """Build a ``alias.col AS col, ...`` fragment from the columns that actually exist."""
    avail = _pick(_table_columns(backend, table), candidates)
    if not avail:
        raise DocumentGraphError(
            f"The '{table}' table has none of the expected columns ({', '.join(candidates)}). "
            "The database may not have been ingested as a Document Graph — run `cli docgraph build` first."
        )
    return ", ".join(f"{alias}.{c} AS {c}" for c in avail)


def _normalize_row(row: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Ensure every key in *keys* is present on *row* (defaulting to None)."""
    return {k: row.get(k) for k in keys}


def _query_rows(
    backend: KgBackend, query: str, parameters: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], str]:
    """Run a Cypher query and return (rows, query_string).

    A fresh (never-ingested) or just-dropped database legitimately has no
    Document/MarkdownSection tables — treat that as "no results".
    """
    try:
        df = backend.execute_get_as_df(query, parameters, union=False)
    except Exception as exc:
        if "does not exist" in str(exc):
            logger.debug("Document Graph table not found (not yet ingested?): {}", exc)
            return [], query
        raise
    # pandas renders SQL/Cypher NULLs (e.g. a root section's parent_section_id) as
    # float NaN rather than None — normalize so callers can compare with `is None`.
    records = cast(list[dict[str, Any]], df.astype(object).where(df.notna(), None).to_dict(orient="records"))
    return records, query


def _resolve_content_hash(backend: KgBackend, document_id: str) -> str | None:
    """Resolve a document reference to a Document.content_hash.

    Accepts a Document content hash (full, prefix, or bare digest), a filename,
    or a source Document path (with or without .md / .pdf extensions).
    """
    clean_id = document_id.strip()
    id_stem = Path(clean_id).stem
    bare_suffix = f"_{clean_id}" if is_bare_digest(clean_id) else "\x00"
    query = (
        f"MATCH (d:{_DOCUMENT_LABEL}) "
        "WHERE d.content_hash = $id OR d.content_hash STARTS WITH $id "
        "OR d.content_hash ENDS WITH $bare_suffix "
        "OR d.filename = $id OR d.path = $id "
        "OR d.filename = $id_md OR d.filename = $id_pdf OR d.filename STARTS WITH $stem "
        "OR d.path STARTS WITH $stem "
        "RETURN d.content_hash AS h LIMIT 1"
    )
    rows, _ = _query_rows(
        backend,
        query,
        {
            "id": clean_id,
            "bare_suffix": bare_suffix,
            "id_md": f"{id_stem}.md",
            "id_pdf": f"{id_stem}.pdf",
            "stem": id_stem,
        },
    )
    if rows:
        return rows[0]["h"]
    return None


def resolve_document_id(backend: KgBackend, document_id: str) -> str | None:
    """Resolve a document reference to a Document.content_hash.

    Accepts a Document content hash (full or prefix), a filename, or a source
    Document path.
    """
    return _resolve_content_hash(backend, document_id)


def resolve_folder_id(backend: KgBackend, folder_ref: str) -> str | None:
    """Resolve a folder reference to a Folder.folder_id.

    Accepts a typed id (``mdfold_<hex>``), an id prefix, a bare digest (the id without its
    kind), the source folder id stored in ``metadata.source_folder_id``, or a folder name.
    An exact id match wins over the looser matches.
    """
    ref = folder_ref.strip()
    clauses = ["f.folder_id = $id", "f.folder_id STARTS WITH $id", "f.name = $id"]
    params: dict[str, Any] = {"id": ref}
    if is_bare_digest(ref):
        clauses.append("f.folder_id ENDS WITH $suffix")
        params["suffix"] = f"_{ref}"
    if "metadata" in _table_columns(backend, _FOLDER_LABEL):
        clauses.append("list_contains(map_values(f.metadata), $id)")
    query = (
        f"MATCH (f:{_FOLDER_LABEL}) WHERE {' OR '.join(clauses)} "
        "RETURN f.folder_id AS id ORDER BY CASE WHEN f.folder_id = $id THEN 0 ELSE 1 END LIMIT 1"
    )
    rows, _ = _query_rows(backend, query, params)
    if rows:
        return rows[0]["id"]
    return None


def resolve_node_ref(backend: KgBackend, node_ref: str) -> tuple[str, str] | tuple[None, None]:
    """Resolve a node reference to either ('folder', folder_id) or ('document', content_hash)."""
    fid = resolve_folder_id(backend, node_ref)
    if fid is not None:
        return ("folder", fid)
    did = _resolve_content_hash(backend, node_ref)
    if did is not None:
        return ("document", did)
    return (None, None)


def get_folder_path(backend: KgBackend, folder_id: str) -> list[dict[str, Any]]:
    """Return the ancestor chain (root-first, ``folder_id``-last) for a folder, for breadcrumb display.

    On a schema without ``Folder.parent_folder_id`` the chain is just the folder
    itself (folders are stored flat).
    """
    cols = _table_columns(backend, _FOLDER_LABEL)
    if "parent_folder_id" not in cols:
        rows, _ = _query_rows(
            backend,
            f"MATCH (f:{_FOLDER_LABEL} {{folder_id: $id}}) "
            "RETURN f.folder_id AS folder_id, f.parent_folder_id AS parent_folder_id, f.name AS name, "
            "f.kind AS kind, f.uri AS uri",
            {"id": folder_id},
        )
        return [_normalize_row(r, _FOLDER_KEYS) for r in rows]

    chain: list[dict[str, Any]] = []
    current: str | None = folder_id
    seen: set[str] = set()
    while current and current not in seen:
        seen.add(current)
        rows, _ = _query_rows(
            backend,
            f"MATCH (f:{_FOLDER_LABEL} {{folder_id: $id}}) "
            "RETURN f.folder_id AS folder_id, f.parent_folder_id AS parent_folder_id, f.name AS name, "
            "f.kind AS kind, f.uri AS uri",
            {"id": current},
        )
        if not rows:
            break
        chain.append(_normalize_row(rows[0], _FOLDER_KEYS))
        current = rows[0]["parent_folder_id"]
    chain.reverse()
    return chain


def get_folder_tree(backend: KgBackend, root_folder_id: str | None = None) -> list[dict[str, Any]]:
    """Return the folder hierarchy (subfolders + direct document counts) rooted at *root_folder_id*.

    Each row is ``{folder_id, parent_folder_id, name, kind, uri, doc_count}``.
    When ``root_folder_id`` is None, returns every top-level source folder (those
    with no parent) plus their full descendant subtree.

    On a schema without ``HAS_SUBFOLDER`` the hierarchy is flat: the single root
    (when given) or every folder, each with its direct document count.
    """
    if not _has_table(backend, _FOLDER_LABEL):
        return []
    cols = _table_columns(backend, _FOLDER_LABEL)
    folder_fields = ", ".join(
        f"f.{c} AS {c}" for c in _pick(cols, ("folder_id", "parent_folder_id", "name", "kind", "uri"))
    )
    has_subfolder = _has_relationship(backend, "HAS_SUBFOLDER")

    def _with_counts(folder_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        for r in folder_rows:
            r = _normalize_row(r, _FOLDER_KEYS)
            r["doc_count"] = 0
            by_id[r["folder_id"]] = r
        if by_id and _has_table(backend, _DOCUMENT_LABEL):
            ids = list(by_id)
            count_rows, _ = _query_rows(
                backend,
                f"MATCH (f:{_FOLDER_LABEL})-[:CONTAINS]->(d:{_DOCUMENT_LABEL}) "
                "WHERE f.folder_id IN $ids RETURN f.folder_id AS fid, count(d) AS n",
                {"ids": ids},
            )
            for r in count_rows:
                fid = r["fid"]
                if fid in by_id:
                    by_id[fid]["doc_count"] = int(r["n"] or 0)
        return sorted(by_id.values(), key=lambda r: r["name"] or "")

    if not has_subfolder:
        if root_folder_id is not None:
            rows, _ = _query_rows(
                backend,
                f"MATCH (f:{_FOLDER_LABEL} {{folder_id: $id}}) RETURN {folder_fields}",
                {"id": root_folder_id},
            )
        else:
            rows, _ = _query_rows(backend, f"MATCH (f:{_FOLDER_LABEL}) RETURN {folder_fields}")
        return _with_counts(rows)

    if root_folder_id is None:
        root_rows, _ = _query_rows(
            backend, f"MATCH (r:{_FOLDER_LABEL}) WHERE r.parent_folder_id IS NULL RETURN r.folder_id AS folder_id"
        )
        root_ids = [r["folder_id"] for r in root_rows]
    else:
        root_ids = [root_folder_id]

    by_folder_id: dict[str, dict[str, Any]] = {}
    for root_id in root_ids:
        query = f"""
            MATCH (root:{_FOLDER_LABEL} {{folder_id: $root_id}})-[:HAS_SUBFOLDER*0..30]->(f:{_FOLDER_LABEL})
            OPTIONAL MATCH (f)-[:CONTAINS]->(d:{_DOCUMENT_LABEL})
            RETURN {folder_fields}, count(d) AS doc_count
        """
        rows, _ = _query_rows(backend, query, {"root_id": root_id})
        for row in rows:
            row = _normalize_row(row, _FOLDER_KEYS)
            row["doc_count"] = int(row.get("doc_count") or 0)
            by_folder_id[row["folder_id"]] = row

    return sorted(by_folder_id.values(), key=lambda r: r["name"] or "")


def list_documents(
    backend: KgBackend,
    folder_id: str | None = None,
    user_context: Any = None,
) -> list[dict[str, Any]]:
    """List ingested documents with their section count and hashes.

    Args:
        backend: KgBackend connection.
        folder_id: When given, only return documents under this folder's subtree
            (the folder itself or any nested subfolder). On a schema without
            ``HAS_SUBFOLDER``, restricted to the folder's direct documents.
        user_context: Optional UserContext for security trimming.

    Returns:
        List of ``{content_hash, filename, section_count, token_count,
        description, summary, path, folder_id}`` dicts (optional fields are ``None``
        when absent from the DB).
    """
    if not _has_table(backend, _DOCUMENT_LABEL):
        return []
    fields = _return_fields(backend, _DOCUMENT_LABEL, "d", _DOC_KEYS)
    order = "ORDER BY d.filename"

    if folder_id is None:
        query = f"MATCH (d:{_DOCUMENT_LABEL}) RETURN {fields} {order}"
        params: dict[str, Any] = {}
    elif _has_relationship(backend, "HAS_SUBFOLDER"):
        query = f"""
            MATCH (root:{_FOLDER_LABEL} {{folder_id: $folder_id}})-[:HAS_SUBFOLDER*0..30]->(f:{_FOLDER_LABEL})
            MATCH (f)-[:CONTAINS]->(d:{_DOCUMENT_LABEL})
            RETURN {fields} {order}
        """
        params = {"folder_id": folder_id}
    else:
        query = f"""
            MATCH (f:{_FOLDER_LABEL} {{folder_id: $folder_id}})-[:CONTAINS]->(d:{_DOCUMENT_LABEL})
            RETURN {fields} {order}
        """
        params = {"folder_id": folder_id}

    from genai_graph.kg.access.context import UserContext, get_active_user_context

    ctx: UserContext = user_context if isinstance(user_context, UserContext) else get_active_user_context(user_context)

    rows, _ = _query_rows(backend, query, params)
    out: list[dict[str, Any]] = []
    for row in rows:
        row = _normalize_row(row, _DOC_KEYS)
        if (
            not ctx.is_admin
            and row.get("allowed_principals") is not None
            and not ctx.has_access(row.get("allowed_principals"))
        ):
            continue
        row["section_count"] = int(row.get("section_count") or 0)
        row["token_count"] = int(row.get("token_count") or 0)
        out.append(row)
    return out


def get_document(backend: KgBackend, document_id: str) -> dict[str, Any] | None:
    """Return one Document's full metadata, including ``token_count`` and ``summary``.

    Accepts the same references as `get_document_toc`: a content hash (full or
    prefix), a filename, or a source path.
    """
    if not _has_table(backend, _DOCUMENT_LABEL):
        return None
    fields = _return_fields(backend, _DOCUMENT_LABEL, "d", _DOC_KEYS)
    query = (
        f"MATCH (d:{_DOCUMENT_LABEL}) "
        "WHERE d.content_hash = $id OR d.content_hash STARTS WITH $id "
        "OR d.filename = $id OR d.path = $id "
        f"RETURN {fields} LIMIT 1"
    )
    rows, _ = _query_rows(backend, query, {"id": document_id})
    if not rows:
        return None
    row = _normalize_row(rows[0], _DOC_KEYS)
    row["section_count"] = int(row.get("section_count") or 0)
    row["token_count"] = int(row.get("token_count") or 0)
    return row


def apply_section_summaries(backend: KgBackend, rows: list[dict[str, Any]]) -> int:
    """Write `description`/`summary`/`summary_source` onto MarkdownSection nodes.

    Args:
        rows: `{section_id, description, summary, summary_source}` dicts, one per section.

    Returns:
        Number of sections updated.
    """
    if not rows:
        return 0
    query = (
        "UNWIND $rows AS row "
        f"MATCH (s:{_SECTION_LABEL} {{section_id: row.section_id}}) "
        "SET s.description = row.description, s.summary = row.summary, s.summary_source = row.summary_source"
    )
    backend.execute(query, {"rows": rows})
    return len(rows)


def apply_document_summary(
    backend: KgBackend, content_hash: str, *, description: str | None = None, summary: str | None = None
) -> None:
    """Write the document-level description/abstract onto the Document with *content_hash*."""
    backend.execute(
        f"MATCH (d:{_DOCUMENT_LABEL} {{content_hash: $content_hash}}) "
        "SET d.description = $description, d.summary = $summary",
        {"content_hash": content_hash, "description": description, "summary": summary},
    )


@overload
def get_document_toc(
    backend: KgBackend, document_id: str, return_query: Literal[False] = False
) -> list[dict[str, Any]]: ...


@overload
def get_document_toc(
    backend: KgBackend, document_id: str, return_query: Literal[True]
) -> tuple[list[dict[str, Any]], str]: ...


def get_document_toc(
    backend: KgBackend, document_id: str, return_query: bool = False
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], str]:
    """Return the table of contents (heading tree) for one document.

    Section body text is not returned, but `token_count` and `summary` are — this
    is the map an agent uses to decide which sections to fetch in full with
    `get_section_content`.
    """
    content_hash = _resolve_content_hash(backend, document_id)
    if not content_hash:
        result: list[dict[str, Any]] = []
        query = f"-- No document found matching: {document_id}"
        return (result, query) if return_query else result

    # Document exists but its MarkdownSection table was dropped (e.g. after a partial
    # drop) — degrade to an empty TOC rather than raising a binder error.
    if not _has_table(backend, _SECTION_LABEL):
        result = []
        query = f"-- No sections table for document: {document_id}"
        return (result, query) if return_query else result

    doc_key = _doc_key(backend, _SECTION_LABEL)
    fields = _return_fields(backend, _SECTION_LABEL, "s", _SECTION_TOC_KEYS)
    query = f"""
        MATCH (s:{_SECTION_LABEL} {{{doc_key}: $content_hash}})
        RETURN {fields}
        ORDER BY s.sequence
    """
    rows, q = _query_rows(backend, query, {"content_hash": content_hash})
    rows = [_normalize_row(r, _SECTION_TOC_KEYS) for r in rows]

    # Attach images if Image table and HAS_IMAGE relation exist
    if _has_table(backend, "Image") and _has_relationship(backend, "HAS_IMAGE"):
        try:
            img_query = f"""
                MATCH (s:{_SECTION_LABEL} {{{doc_key}: $content_hash}})-[:HAS_IMAGE]->(i:Image)
                RETURN s.section_id AS section_id, i.image_id AS image_id, i.filename AS filename,
                       i.caption AS caption, i.description AS description
            """
            img_rows, _ = _query_rows(backend, img_query, {"content_hash": content_hash})
            imgs_by_sec: dict[str, list[dict[str, Any]]] = {}
            for ir in img_rows:
                sec_id = ir.get("section_id")
                if sec_id:
                    imgs_by_sec.setdefault(sec_id, []).append(
                        {
                            "image_id": ir.get("image_id"),
                            "filename": ir.get("filename"),
                            "caption": ir.get("caption"),
                            "description": ir.get("description"),
                        }
                    )
            for r in rows:
                sid = r.get("section_id")
                if sid in imgs_by_sec:
                    r["images"] = imgs_by_sec[sid]
        except Exception as exc:
            logger.debug("Could not query images for TOC: {}", exc)

    return (rows, q) if return_query else rows


def build_toc_tree(
    toc_rows: list[dict[str, Any]], *, include_summaries: bool = False, max_level: int | None = None
) -> list[dict[str, Any]]:
    """Nest flat `get_document_toc` rows into a tree by `parent_section_id`.

    Each node is `{id, title, description?, summary?, sections?}`. Heading level and
    token count are deliberately not emitted: level is redundant with the tree's own
    nesting, and token count adds nothing an agent can act on once `description`
    already answers "is this worth opening?". The synthetic level-0 root is
    unwrapped unless it has a summary or is the document's only readable section.

    Args:
        include_summaries: Also emit the fuller `summary` where one exists. Off by
            default so the agent sees descriptions first without blowing context.
        max_level: Drop sections deeper than this heading level.
    """
    by_parent: dict[str | None, list[dict[str, Any]]] = {}
    for row in toc_rows:
        by_parent.setdefault(row.get("parent_section_id"), []).append(row)

    def build(parent_id: str | None) -> list[dict[str, Any]]:
        nodes = []
        for row in sorted(by_parent.get(parent_id, []), key=lambda r: r["sequence"]):
            if max_level is not None and int(row["level"]) > max_level:
                continue
            node: dict[str, Any] = {
                "id": row["section_id"],
                "title": row["title"],
            }
            if row.get("description"):
                node["description"] = row["description"]
            if include_summaries and row.get("summary"):
                node["summary"] = row["summary"]
            if row.get("keywords"):
                node["keywords"] = row["keywords"]
            if row.get("images"):
                node["images"] = row["images"]
            children = build(row["section_id"])
            if children:
                node["sections"] = children
            nodes.append(node)
        return nodes

    root_rows = [r for r in toc_rows if r.get("level") == 0]
    if root_rows:
        children = build(root_rows[0]["section_id"])
        return children if children and not root_rows[0].get("summary") else build(None)
    return build(None)


def render_toc_outline(toc_rows: list[dict[str, Any]]) -> str:
    """Render a document's TOC as compact indented text (`- [id] Title`), for LLM prompts and the CLI."""
    lines = []
    for row in toc_rows:
        if int(row.get("level") or 0) == 0:
            continue  # synthetic root: not a navigable heading
        indent = "  " * max(int(row["level"]) - 1, 0)
        desc = f" — {row['description']}" if row.get("description") else ""
        images_info = ""
        if row.get("images"):
            img_labels = []
            for img in row["images"]:
                lbl = img.get("caption") or img.get("description") or img.get("filename")
                if lbl:
                    img_labels.append(f'"{lbl}"')
            if img_labels:
                images_info = f" [{len(row['images'])} image(s): {', '.join(img_labels)}]"
            else:
                images_info = f" [{len(row['images'])} image(s)]"
        lines.append(f"{indent}- [{row['section_id']}] {row['title']} (line {row['line_start']}){images_info}{desc}")
    return "\n".join(lines)


def document_toc_yaml(
    backend: KgBackend,
    document_id: str,
    *,
    include_summaries: bool = False,
    max_level: int | None = None,
    user_context: Any = None,
) -> str:
    """Return one document's table of contents as a YAML string.

    Section `description`s are always included (they are the routing signal), and
    the fuller per-section `summary` can be included by passing `include_summaries=True`.
    """
    if not _is_document_authorized(backend, document_id, user_context):
        return yaml.safe_dump(
            {"error": f"Access Denied: You do not have permission to view document '{document_id}'."},
            sort_keys=False,
        )

    doc = get_document(backend, document_id)
    toc_rows = get_document_toc(backend, document_id)
    if doc is None or not toc_rows:
        return yaml.safe_dump({"error": f"No document found matching: {document_id}"}, sort_keys=False)
    payload: dict[str, Any] = {
        "document": doc["filename"],
        "id": doc["content_hash"],
    }
    if doc.get("description"):
        payload["description"] = doc["description"]
    if doc.get("summary"):
        payload["summary"] = doc["summary"]
    payload["sections"] = build_toc_tree(
        toc_rows,  # type: ignore[arg-type]
        include_summaries=include_summaries,
        max_level=max_level,
    )
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def folder_toc_yaml(
    backend: KgBackend,
    folder_id: str | None,
    *,
    include_sections: bool = False,
    include_summaries: bool = True,
    max_level: int | None = None,
    user_context: Any = None,
) -> str:
    """Return the documents under a folder's subtree as one YAML string.

    Sections are omitted by default — this is the *orientation* view an agent reads
    first to pick a document, and inlining every section of every document defeats
    the point (and blows the context window on a large corpus). Call
    `document_toc_yaml` for the chosen document, or pass `include_sections=True`.
    """
    docs = list_documents(backend, folder_id=folder_id, user_context=user_context)
    if not docs:
        return yaml.safe_dump({"documents": []}, sort_keys=False)
    payload: dict[str, Any] = {"documents": []}
    for doc in docs:
        entry: dict[str, Any] = {
            "id": doc["content_hash"],
            "name": doc["filename"],
            "sections": doc["section_count"],
        }
        if doc.get("description"):
            entry["description"] = doc["description"]
        if include_summaries and doc.get("summary"):
            entry["summary"] = doc["summary"]
        if include_sections:
            toc_rows = get_document_toc(backend, doc["content_hash"])
            entry["toc"] = build_toc_tree(
                toc_rows,  # type: ignore[arg-type]
                include_summaries=include_summaries,
                max_level=max_level,
            )
        payload["documents"].append(entry)
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


class GraphEntry(BaseModel):
    """A subfolder or document listed by `docgraph ls`."""

    id: str
    name: str
    kind: Literal["folder", "file"]
    path: str
    description: str | None = None
    sections: int | None = None


def _root_folder_entries(backend: KgBackend) -> list[GraphEntry]:
    """Return the root folders of the graph (those without a parent)."""
    if not _has_table(backend, _FOLDER_LABEL):
        return []
    query = (
        f"MATCH (f:{_FOLDER_LABEL}) WHERE f.parent_folder_id IS NULL "
        "RETURN f.folder_id AS id, f.name AS name ORDER BY name"
    )
    rows, _ = _query_rows(backend, query, {})
    return [GraphEntry(id=r["id"], name=r["name"], kind="folder", path=f"{r['name']}/") for r in rows]


def _direct_children(backend: KgBackend, folder_id: str, prefix: str, ctx: UserContext) -> list[GraphEntry]:
    """Return the immediate subfolders and documents of a folder, with paths relative to *prefix*."""
    entries: list[GraphEntry] = []
    if _has_relationship(backend, "HAS_SUBFOLDER"):
        query = (
            f"MATCH (p:{_FOLDER_LABEL} {{folder_id: $id}})-[:HAS_SUBFOLDER]->(f:{_FOLDER_LABEL}) "
            "RETURN f.folder_id AS id, f.name AS name ORDER BY name"
        )
        rows, _ = _query_rows(backend, query, {"id": folder_id})
        entries.extend(
            GraphEntry(id=r["id"], name=r["name"], kind="folder", path=f"{prefix}{r['name']}/") for r in rows
        )
    if _has_table(backend, _DOCUMENT_LABEL):
        fields = _return_fields(backend, _DOCUMENT_LABEL, "d", _DOC_KEYS)
        query = (
            f"MATCH (f:{_FOLDER_LABEL} {{folder_id: $id}})-[:CONTAINS]->(d:{_DOCUMENT_LABEL}) "
            f"RETURN {fields} ORDER BY d.filename"
        )
        rows, _ = _query_rows(backend, query, {"id": folder_id})
        for raw in rows:
            row = _normalize_row(raw, _DOC_KEYS)
            if (
                not ctx.is_admin
                and row.get("allowed_principals") is not None
                and not ctx.has_access(row.get("allowed_principals"))
            ):
                continue
            entries.append(
                GraphEntry(
                    id=row["content_hash"],
                    name=row["filename"],
                    kind="file",
                    path=f"{prefix}{row['filename']}",
                    description=row.get("description") or None,
                    sections=int(row.get("section_count") or 0),
                )
            )
    return entries


def list_entries(
    backend: KgBackend,
    folder_id: str | None = None,
    *,
    recursive: bool = False,
    user_context: Any = None,
) -> list[GraphEntry]:
    """List the subfolders and documents of a folder, like the Unix `ls` command.

    Args:
        backend: KgBackend connection.
        folder_id: Folder to list. When None, lists the root folders of the graph.
        recursive: When True, descend into every subfolder (``ls -r``).
        user_context: Optional UserContext for security trimming.

    Returns:
        Entries in listing order, each subfolder followed by its own children when recursive.
    """
    from genai_graph.kg.access.context import UserContext, get_active_user_context

    ctx: UserContext = user_context if isinstance(user_context, UserContext) else get_active_user_context(user_context)

    def walk(children: list[GraphEntry]) -> list[GraphEntry]:
        out: list[GraphEntry] = []
        for entry in children:
            out.append(entry)
            if recursive and entry.kind == "folder":
                out.extend(walk(_direct_children(backend, entry.id, entry.path, ctx)))
        return out

    if folder_id is None:
        return walk(_root_folder_entries(backend))
    return walk(_direct_children(backend, folder_id, "", ctx))


def document_entry(backend: KgBackend, document_id: str) -> GraphEntry | None:
    """Return a single document as a `GraphEntry`, accepting the same references as `get_document`."""
    doc = get_document(backend, document_id)
    if doc is None:
        return None
    return GraphEntry(
        id=doc["content_hash"],
        name=doc["filename"],
        kind="file",
        path=doc["filename"],
        description=doc.get("description") or None,
        sections=doc["section_count"],
    )


@overload
def get_section_content(
    backend: KgBackend,
    section_ids: list[str],
    return_query: Literal[False] = False,
    user_context: Any = None,
) -> list[dict[str, Any]]: ...


@overload
def get_section_content(
    backend: KgBackend,
    section_ids: list[str],
    return_query: Literal[True],
    user_context: Any = None,
) -> tuple[list[dict[str, Any]], str]: ...


def get_section_content(
    backend: KgBackend,
    section_ids: list[str],
    return_query: bool = False,
    user_context: Any = None,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], str]:
    """Fetch the raw Markdown text of one or more sections.

    Each entry in *section_ids* may be a full ``section_id`` (``{content_hash}::{sequence}``)
    or a prefix of one — e.g. a bare (or truncated) document hash matches every section of
    that document, so `cli docgraph list`'s short hash column can be used directly.
    """
    doc_key = _doc_key(backend, _SECTION_LABEL)
    query = f"""
        UNWIND $section_ids AS sid
        MATCH (s:{_SECTION_LABEL})
        WHERE s.section_id = sid OR (s.section_id STARTS WITH sid AND NOT sid CONTAINS "::")
        RETURN DISTINCT s.section_id AS section_id, s.{doc_key} AS content_hash, s.title AS title,
               s.line_start AS line_start, s.line_end AS line_end, s.sequence AS sequence, s.text AS text
        ORDER BY content_hash, sequence
    """
    rows, _ = _query_rows(backend, query, {"section_ids": section_ids})
    auth_hashes = _get_authorized_content_hashes(backend, user_context)
    if auth_hashes is not None:
        rows = [r for r in rows if r.get("content_hash") in auth_hashes]
    return (rows, query) if return_query else rows


class SectionReadOptions(BaseModel):
    """Bounds shared by every section returned in one agent read."""

    start_line: int = Field(default=1, ge=1)
    start_column: int = Field(default=1, ge=1)
    max_lines: int = Field(default=120, ge=1, le=240)
    max_chars: int = Field(default=12000, ge=1000, le=16000)
    include_children: bool = True


class _SectionReadToolInput(SectionReadOptions):
    section_ids: str = Field(description="Comma-separated IDs of 1 to 10 sections to read.")


def read_section_content(
    backend: KgBackend,
    section_ids: list[str],
    options: SectionReadOptions | None = None,
    *,
    user_context: Any = None,
) -> str:
    """Read bounded, numbered source ranges with explicit continuation coordinates."""
    opts = options or SectionReadOptions()
    if not section_ids or len(section_ids) > 10:
        raise ValueError("Request between 1 and 10 section IDs.")
    rows = get_section_content(backend, section_ids, user_context=user_context)
    if not rows:
        return "No accessible sections found for the requested IDs."
    primary_ids = {row["section_id"] for row in rows}
    requested = set(primary_ids)
    expanded: list[dict[str, Any]] = []
    for row in rows:
        expanded.append(row)
        if (
            opts.include_children
            and opts.start_line == opts.start_column == 1
            and len(row["text"]) <= 800
            and len(row["text"].splitlines()) <= 8
        ):
            toc = get_document_toc(backend, row["content_hash"])
            parent = next((s for s in toc if s["section_id"] == row["section_id"]), None)
            if parent and parent["level"] == 1:
                children = [
                    s["section_id"]
                    for s in toc
                    if s["parent_section_id"] == row["section_id"] and s["section_id"] not in requested
                ]
                if children:
                    expanded.extend(get_section_content(backend, children, user_context=user_context))
                    requested.update(children)

    output: list[str] = []
    remaining_lines = opts.max_lines
    remaining_chars = opts.max_chars
    for index, row in enumerate(expanded):
        if remaining_lines == 0 or remaining_chars < 700:
            output.append(
                f"Unread sections: {len(expanded) - index}; next: get_section_content("
                f"section_ids='{row['section_id']}', include_children=False)."
            )
            break
        lines = row["text"].splitlines()
        start = opts.start_line - 1 if row["section_id"] in primary_ids else 0
        column = opts.start_column - 1 if row["section_id"] in primary_ids else 0
        if start >= len(lines) and lines:
            raise ValueError(f"{row['section_id']} has {len(lines)} lines; start_line={start + 1} is out of range.")
        if lines and column > len(lines[start]):
            raise ValueError(f"start_column is beyond line {start + 1} in {row['section_id']}.")
        header = (
            f"### [{row['section_id']}] {str(row['title'])[:180]}\n"
            f"Section-relative lines; source starts at document line {row['line_start']}. "
            f"Total: {len(lines)} lines.\n"
        )
        body: list[str] = []
        budget = remaining_chars - len(header) - 450
        cursor = start
        while cursor < len(lines) and remaining_lines > 0 and budget > 30:
            prefix = f"L{cursor + 1}" + (f":C{column + 1}" if column else "") + ": "
            text = lines[cursor][column:]
            available = budget - len(prefix) - 1
            if len(text) > available and body:
                break
            taken = text[:available]
            body.append(prefix + taken)
            budget -= len(prefix) + len(taken) + 1
            remaining_lines -= 1
            if len(taken) < len(text):
                column += len(taken)
                break
            cursor += 1
            column = 0
        if cursor < len(lines):
            footer = (
                f"\nPARTIAL: {len(lines) - cursor} lines remain (including a partial line if present). "
                f"Continue: get_section_content(section_ids='{row['section_id']}', "
                f"start_line={cursor + 1}, start_column={column + 1}, include_children=False)."
            )
        else:
            footer = "\nEND: section fully read." if start == 0 and opts.start_column == 1 else "\nEND of section."
        block = header + "\n".join(body) + footer
        output.append(block)
        remaining_chars -= len(block) + 2
        if cursor < len(lines):
            if index + 1 < len(expanded):
                output.append(f"Also unread: {len(expanded) - index - 1} section(s); inspect their TOC IDs.")
            break
    return "\n\n".join(output)


@overload
def reconstruct_document(backend: KgBackend, document_id: str, return_query: Literal[False] = False) -> str | None: ...


@overload
def reconstruct_document(
    backend: KgBackend, document_id: str, return_query: Literal[True]
) -> tuple[str | None, str]: ...


def reconstruct_document(
    backend: KgBackend, document_id: str, return_query: bool = False
) -> str | tuple[str | None, str] | None:
    """Rebuild a document's full Markdown text by concatenating its sections.

    Sections partition the document's lines without overlap, so concatenating
    their ``text`` in ``sequence`` order reproduces the original document.
    """
    doc_key = _doc_key(backend, _SECTION_LABEL)
    query = f"MATCH (s:{_SECTION_LABEL} {{{doc_key}: $content_hash}}) RETURN s.text AS text ORDER BY s.sequence"
    content_hash = _resolve_content_hash(backend, document_id)
    if not content_hash:
        return (None, query) if return_query else None
    rows, _ = _query_rows(backend, query, {"content_hash": content_hash})
    text = "\n".join(r["text"] for r in rows)
    return (text, query) if return_query else text


def _collect_subtree_section_ids(toc_rows: list[dict[str, Any]], root_section_id: str) -> list[str]:
    """Return *root_section_id* plus every descendant section_id (any depth)."""
    by_parent: dict[str | None, list[dict[str, Any]]] = {}
    for row in toc_rows:
        by_parent.setdefault(row["parent_section_id"], []).append(row)

    ids = [root_section_id]

    def collect(parent_id: str) -> None:
        for row in by_parent.get(parent_id, []):
            ids.append(row["section_id"])
            collect(row["section_id"])

    collect(root_section_id)
    return ids


@overload
def reconstruct_section(backend: KgBackend, section_id: str, return_query: Literal[False] = False) -> str | None: ...


@overload
def reconstruct_section(backend: KgBackend, section_id: str, return_query: Literal[True]) -> tuple[str | None, str]: ...


def reconstruct_section(
    backend: KgBackend, section_id: str, return_query: bool = False
) -> str | tuple[str | None, str] | None:
    """Rebuild the Markdown text of one section plus all of its nested subsections.

    Accepts a full ``section_id`` (``{content_hash}::{sequence}``) or a prefix of one.
    """
    doc_key = _doc_key(backend, _SECTION_LABEL)
    query = (
        f"MATCH (s:{_SECTION_LABEL}) WHERE s.section_id = $id OR (s.section_id STARTS WITH $id AND NOT $id CONTAINS '::') "
        f"RETURN s.section_id AS section_id, s.{doc_key} AS content_hash LIMIT 1"
    )
    rows, _ = _query_rows(backend, query, {"id": section_id})
    if not rows:
        return (None, query) if return_query else None

    resolved_id = rows[0]["section_id"]
    content_hash = rows[0]["content_hash"]

    toc = get_document_toc(backend, content_hash)
    subtree_ids = _collect_subtree_section_ids(toc, resolved_id)  # type: ignore[arg-type]

    content_rows = get_section_content(backend, subtree_ids)
    content_rows.sort(key=lambda r: r["sequence"])  # type: ignore[union-attr]
    text = "\n".join(r["text"] for r in content_rows)  # type: ignore[union-attr]
    return (text, query) if return_query else text


_CHUNK_LABEL = "SectionChunk"
# Index names must match genai_graph.kg.document_graph.retrieval defaults.
_CHUNK_VECTOR_INDEX = "chunk_embedding_index"
_IMAGE_VECTOR_INDEX = "image_embedding_index"
_SECTION_FTS_INDEX = "section_fts"
_RRF_K = 60
_HNSW_OVERFETCH = 5
_MAX_CHUNK_SNIPPET = 180


def get_available_indexes(backend: KgBackend) -> dict[str, bool]:
    """Check which indexes (vector, FTS) are available in the database."""
    if _native_index_queries_disabled:
        return {"vector": False, "fts": False, "image_vector": False}
    fts_available = False
    vector_available = False
    image_vector_available = False
    try:
        df = backend.execute_get_as_df("CALL SHOW_INDEXES() RETURN *", None, union=False)
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                tbl = str(row.get("table_name", ""))
                idx = str(row.get("index_name", ""))
                itype = str(row.get("index_type", ""))
                if tbl == _SECTION_LABEL and (idx == _SECTION_FTS_INDEX or itype == "FTS"):
                    fts_available = True
                if (tbl == _CHUNK_LABEL and idx == _CHUNK_VECTOR_INDEX) or itype == "VECTOR":
                    vector_available = True
                if (tbl == "Image" and idx == _IMAGE_VECTOR_INDEX) or (tbl == "Image" and itype == "VECTOR"):
                    image_vector_available = True
    except Exception as exc:
        logger.debug("CALL SHOW_INDEXES() failed: {}", exc)
    return {"vector": vector_available, "fts": fts_available, "image_vector": image_vector_available}


def _resolve_default_embeddings_id() -> str | None:
    """Return the default embeddings model ID from config, or None if unconfigured."""
    try:
        from genai_tk.core.factories.embeddings_factory import embeddings_config

        return embeddings_config().models.default
    except Exception:
        return None


def _scope_content_hashes(
    backend: KgBackend,
    folder_id: str | None = None,
    document_id: str | None = None,
    user_context: Any = None,
) -> set[str] | None:
    """Return the content_hash set under *folder_id*'s subtree and/or *document_id*, or None (no scope).

    Used to filter ranked candidates to one folder/document without folding the traversal
    into the vector/FTS index calls themselves. Also intersects with user's authorized hashes.
    """
    auth_hashes = _get_authorized_content_hashes(backend, user_context)

    if folder_id is None and document_id is None:
        return auth_hashes

    doc_hash: str | None = None
    if document_id is not None:
        doc_hash = _resolve_content_hash(backend, document_id)
        if doc_hash is None:
            return set()

    scoped: set[str] | None = None
    if folder_id is not None:
        if _has_relationship(backend, "HAS_SUBFOLDER"):
            query = (
                f"MATCH (root:{_FOLDER_LABEL} {{folder_id: $fid}})-[:HAS_SUBFOLDER*0..30]->(f:{_FOLDER_LABEL})"
                f"-[:CONTAINS]->(d:{_DOCUMENT_LABEL}) RETURN DISTINCT d.content_hash AS mh"
            )
        else:
            query = f"MATCH (f:{_FOLDER_LABEL} {{folder_id: $fid}})-[:CONTAINS]->(d:{_DOCUMENT_LABEL}) RETURN DISTINCT d.content_hash AS mh"
        rows, _ = _query_rows(backend, query, {"fid": folder_id})
        folder_hashes = {r["mh"] for r in rows}
        scoped = ({doc_hash} if doc_hash in folder_hashes else set()) if doc_hash is not None else folder_hashes
    elif doc_hash is not None:
        scoped = {doc_hash}

    if scoped is None:
        return auth_hashes
    if auth_hashes is None:
        return scoped
    return scoped & auth_hashes


def _semantic_section_hits(
    backend: KgBackend, query_vec: list[float], limit: int, allowed: set[str] | None
) -> list[dict[str, Any]]:
    """HNSW search over SectionChunk embeddings, deduped to parent sections (best chunk)."""
    if allowed is not None and not allowed:
        return []
    k = max(limit * _HNSW_OVERFETCH, 50)
    chunk_key = _doc_key(backend, _CHUNK_LABEL)
    query = (
        f"CALL QUERY_VECTOR_INDEX('{_CHUNK_LABEL}','{_CHUNK_VECTOR_INDEX}', $query_vector, {k}) "
        f"RETURN node.section_id AS section_id, node.{chunk_key} AS content_hash, "
        "node.chunk_id AS chunk_id, node.chunk_text AS chunk_text, distance AS distance "
        "ORDER BY distance ASC"
    )
    rows, _ = _query_rows(backend, query, {"query_vector": query_vec})
    best: dict[str, dict[str, Any]] = {}
    for r in rows:
        if allowed is not None and r.get("content_hash") not in allowed:
            continue
        sid = r["section_id"]
        if sid not in best or r["distance"] < best[sid]["distance"]:
            best[sid] = r
    return sorted(best.values(), key=lambda r: r["distance"])[:limit]


def _extract_query_phrases_and_terms(query: str, language_code: str = "en") -> list[str]:
    """Decompose natural language query into core entity phrases, table names, and keywords.

    Uses spaCy linguistic stop words from genai_tk.extra.nlp.stopwords.
    """
    from genai_tk.extra.nlp.stopwords import get_stopwords

    phrases: list[str] = []
    sw = get_stopwords(language_code)

    # 1. Match Table/Chart/Schedule/Exhibit identifiers (e.g. Table FFO-3, FFO-2, Table 3, FD-1, USCC-1)
    table_matches = re.findall(
        r"(?:Table|Chart|Schedule|Exhibit)\s+[\w\d\-\.]+|[A-Z]{2,4}-[\w\d\-\.]+", query, re.IGNORECASE
    )
    for tm in table_matches:
        s = tm.strip()
        if s and s not in phrases:
            phrases.append(s)

    # 2. Tokenize and filter standard spaCy stop words across the query
    clean = re.sub(r"[^\w\s\-\.\/]", " ", query)
    tokens = clean.split()
    content_tokens = [t for t in tokens if len(t) >= 3 and t.lower() not in sw]

    # 3. Add distinctive single content tokens (longer first)
    for t in sorted(set(content_tokens), key=lambda x: -len(x)):
        if t not in phrases:
            phrases.append(t)

    # 4. Form 2-word contiguous chunks from adjacent non-stop tokens
    for i in range(len(content_tokens) - 1):
        bigram = f"{content_tokens[i]} {content_tokens[i + 1]}"
        if bigram not in phrases:
            phrases.append(bigram)

    # 5. Extract specific 4-digit years (e.g. 1940, 1953, 1985)
    years = re.findall(r"\b(?:19|20)\d{2}\b", query)
    for y in years:
        if y not in phrases:
            phrases.append(y)

    if not phrases:
        phrases = [t for t in tokens if len(t) >= 2][:6]

    return phrases[:12]


def _contains_section_hits(
    backend: KgBackend,
    keyword: str,
    limit: int,
    folder_id: str | None = None,
    allowed: set[str] | None = None,
) -> list[dict[str, Any]]:
    """CONTAINS search (case-insensitive Cypher substring search over section title/text).

    Multi-word queries are decomposed into noun phrases and core terms OR-ed together
    and ranked by how many terms match, with multi-word phrase matches weighted higher.
    """
    cols = _table_columns(backend, _SECTION_LABEL)
    desc_field = ", s.description AS description" if "description" in cols else ""
    phrases = _extract_query_phrases_and_terms(keyword)
    if not phrases:
        return []

    conditions: list[str] = []
    score_parts: list[str] = []
    for p in phrases:
        escaped = p.lower().replace("'", "\\'")
        weight = 3 if " " in p else 1
        conditions.append(f"(lower(s.title) CONTAINS '{escaped}' OR lower(s.text) CONTAINS '{escaped}')")
        score_parts.append(
            f"(CASE WHEN lower(s.title) CONTAINS '{escaped}' OR lower(s.text) CONTAINS '{escaped}' THEN {weight} ELSE 0 END)"
        )

    doc_key = _doc_key(backend, _SECTION_LABEL)
    where = "(" + " OR ".join(conditions) + ")"
    score = " + ".join(score_parts)
    ret = (
        f"RETURN s.{doc_key} AS content_hash, s.section_id AS section_id, s.title AS title, "
        f"s.level AS level, s.line_start AS line_start{desc_field}, ({score}) AS score "
        f"ORDER BY score DESC, s.{doc_key}, s.line_start LIMIT {limit}"
    )

    if allowed is not None:
        if not allowed:
            return []
        allowed_list_str = "[" + ", ".join(f"'{h}'" for h in allowed) + "]"
        query = f"MATCH (s:{_SECTION_LABEL}) WHERE s.{doc_key} IN {allowed_list_str} AND {where} {ret}"
    elif folder_id is not None:
        escaped_fid = folder_id.replace("'", "\\'")
        if _has_relationship(backend, "HAS_SUBFOLDER"):
            query = (
                f"MATCH (root:{_FOLDER_LABEL} {{folder_id: '{escaped_fid}'}})-[:HAS_SUBFOLDER*0..30]->(f:{_FOLDER_LABEL}) "
                f"MATCH (f)-[:CONTAINS]->(d:{_DOCUMENT_LABEL}) "
                f"MATCH (s:{_SECTION_LABEL} {{{doc_key}: d.content_hash}}) WHERE {where} {ret}"
            )
        else:
            query = (
                f"MATCH (f:{_FOLDER_LABEL} {{folder_id: '{escaped_fid}'}})-[:CONTAINS]->(d:{_DOCUMENT_LABEL}) "
                f"MATCH (s:{_SECTION_LABEL} {{{doc_key}: d.content_hash}}) WHERE {where} {ret}"
            )
    else:
        query = f"MATCH (s:{_SECTION_LABEL}) WHERE {where} {ret}"

    rows, _ = _query_rows(backend, query)
    return rows


def _keyword_section_hits(
    backend: KgBackend,
    query: str,
    limit: int,
    folder_id: str | None = None,
    allowed: set[str] | None = None,
) -> list[dict[str, Any]]:
    """BM25 (FTS) search over MarkdownSection with dynamic relaxation and CONTAINS fallback."""
    if allowed is not None and not allowed:
        return []
    fts_hits: list[dict[str, Any]] = []
    if not _native_index_queries_disabled and isinstance(backend, LadybugBackend):
        try:
            backend.ensure_fts_extension()
            fetch_k = max(limit * 20, 200) if allowed is not None else limit
            cols = _table_columns(backend, _SECTION_LABEL)
            doc_key = _doc_key(backend, _SECTION_LABEL)
            desc_field = ", node.description AS description" if "description" in cols else ""

            def _run_fts(q_text: str) -> list[dict[str, Any]]:
                clean_q = re.sub(r"[^\w\s\-\.\/]", " ", q_text).strip().replace("'", "\\'")
                if not clean_q:
                    return []
                fts = (
                    f"CALL QUERY_FTS_INDEX('{_SECTION_LABEL}','{_SECTION_FTS_INDEX}', '{clean_q}') "
                    f"RETURN node.{doc_key} AS content_hash, node.section_id AS section_id, "
                    f"node.title AS title, node.level AS level, node.line_start AS line_start{desc_field}, "
                    f"score AS score ORDER BY score DESC LIMIT {fetch_k}"
                )
                r, _ = _query_rows(backend, fts)
                if allowed is not None:
                    r = [row for row in r if row.get("content_hash") in allowed]
                return r

            # 1. Primary FTS query
            fts_hits = _run_fts(query)

            # 2. Dynamic Query Relaxation if primary query returned 0 or few hits
            if len(fts_hits) < min(limit, 3):
                phrases = _extract_query_phrases_and_terms(query)
                relaxed_candidates = [p for p in phrases if " " in p] or phrases[:3]
                existing_sids = {h["section_id"] for h in fts_hits}
                for cand in relaxed_candidates:
                    cand_hits = _run_fts(cand)
                    for ch in cand_hits:
                        if ch["section_id"] not in existing_sids:
                            fts_hits.append(ch)
                            existing_sids.add(ch["section_id"])
                    if len(fts_hits) >= limit:
                        break

            if fts_hits:
                return fts_hits[:limit]
        except Exception as exc:
            logger.debug("FTS search unavailable or failed, falling back to CONTAINS: {}", exc)

    # 3. Fallback to case-insensitive multi-term Cypher CONTAINS
    return _contains_section_hits(backend, query, limit, folder_id=folder_id, allowed=allowed)


def _fetch_section_meta(backend: KgBackend, section_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Return section_id -> {title, level, line_start, content_hash, description} for the given ids."""
    if not section_ids:
        return {}
    cols = _table_columns(backend, _SECTION_LABEL)
    desc_field = ", s.description AS description" if "description" in cols else ""
    doc_key = _doc_key(backend, _SECTION_LABEL)
    query = (
        f"MATCH (s:{_SECTION_LABEL}) WHERE s.section_id IN $ids "
        f"RETURN s.section_id AS section_id, s.title AS title, s.level AS level, "
        f"s.line_start AS line_start, s.{doc_key} AS content_hash{desc_field}"
    )
    rows, _ = _query_rows(backend, query, {"ids": section_ids})
    return {r["section_id"]: r for r in rows}


def search_sections(
    backend: KgBackend,
    query: str,
    limit: int = 20,
    folder_id: str | None = None,
    *,
    document_id: str | None = None,
    mode: str = "hybrid",
    embeddings_id: str | None = None,
    user_context: Any = None,
) -> list[dict[str, Any]]:
    """Search sections by hybrid (HNSW + BM25/RRF), semantic/vector, BM25/FTS, or native Cypher mode.

    Args:
        backend: KgBackend connection.
        query: Natural-language query (embedded for semantic; used as the BM25/keyword
            term).
        limit: Max sections to return.
        folder_id: Restrict to one folder's subtree.
        document_id: Restrict to a single document (hash, prefix, filename, or path).
        mode: Search mode:
            - "hybrid" (default): fuses vector + BM25 via reciprocal rank fusion (RRF);
              falls back to BM25 or native Cypher if vector index/embeddings are unavailable.
            - "vector" / "semantic": uses only the SectionChunk vector index.
            - "bm25" / "fts": uses only the MarkdownSection FTS (BM25) index.
            - "cypher" / "native" / "keyword" / "contains": uses native Cypher CONTAINS substring search.
        embeddings_id: Model id for query embedding. If omitted, uses configured default embeddings model.
        user_context: Optional UserContext for security trimming.

    Returns:
        Ranked section dicts (best first) with ``section_id``, ``content_hash``,
        ``title``, ``level``, ``line_start``, ``score`` and, when a chunk matched,
        ``matched_chunk``.
    """
    mode = mode.lower().strip()
    allowed = _scope_content_hashes(backend, folder_id=folder_id, document_id=document_id, user_context=user_context)
    if allowed is not None and not allowed:
        return []

    if mode in ("cypher", "native", "keyword", "contains"):
        kw = _contains_section_hits(backend, query, limit, folder_id=folder_id, allowed=allowed)
        meta = _fetch_section_meta(backend, [r["section_id"] for r in kw])
        return [
            {
                "section_id": r["section_id"],
                "content_hash": meta.get(r["section_id"], {}).get("content_hash") or r.get("content_hash"),
                "title": meta.get(r["section_id"], {}).get("title") or r.get("title"),
                "description": meta.get(r["section_id"], {}).get("description") or r.get("description"),
                "level": meta.get(r["section_id"], {}).get("level") or r.get("level"),
                "line_start": meta.get(r["section_id"], {}).get("line_start") or r.get("line_start"),
                "score": 0.0,
                "matched_chunk": None,
                "distance": None,
            }
            for r in kw
        ]

    effective_embeddings_id = embeddings_id or _resolve_default_embeddings_id()
    indexes = get_available_indexes(backend)

    sem: list[dict[str, Any]] = []
    if (
        mode in ("hybrid", "all", "semantic", "vector")
        and indexes.get("vector")
        and effective_embeddings_id
        and isinstance(backend, LadybugBackend)
    ):
        try:
            from genai_graph.kg.embeddings_handler import EmbeddingsHandler

            handler = EmbeddingsHandler(embeddings_id=effective_embeddings_id)
            query_vec = handler.compute_embeddings(query)
            sem = _semantic_section_hits(backend, query_vec, limit, allowed)
        except Exception as exc:
            logger.debug("Semantic search unavailable: {}", exc)
            sem = []

    kw = []
    if mode in ("hybrid", "all", "bm25", "fts") or (mode in ("semantic", "vector") and not sem):
        kw = _keyword_section_hits(backend, query, limit, folder_id=folder_id, allowed=allowed)

    sem_sorted = sorted(sem, key=lambda r: r["distance"])
    sem_rank = {r["section_id"]: i for i, r in enumerate(sem_sorted)}
    sem_by_sid = {r["section_id"]: r for r in sem_sorted}

    kw_sorted = sorted(kw, key=lambda r: (r.get("score") is None, -(r.get("score") or 0)))
    kw_rank = {r["section_id"]: i for i, r in enumerate(kw_sorted)}
    kw_by_sid = {r["section_id"]: r for r in kw}

    sem_available = bool(sem)
    all_sids = set(sem_rank) | set(kw_rank)
    meta = _fetch_section_meta(backend, list(all_sids))

    results: list[dict[str, Any]] = []
    for sid in all_sids:
        m = meta.get(sid, {})
        srow = sem_by_sid.get(sid, {})
        krow = kw_by_sid.get(sid, {})
        if mode in ("hybrid", "all") and sem_available:
            sc = 0.0
            if sid in sem_rank:
                sc += 1.0 / (_RRF_K + sem_rank[sid] + 1)
            if sid in kw_rank:
                sc += 1.0 / (_RRF_K + kw_rank[sid] + 1)
        elif mode in ("semantic", "vector") and sem_available:
            d = srow.get("distance")
            sc = (1.0 - (d / 2.0)) if d is not None else 0.0
        else:  # bm25 / keyword, or hybrid/semantic degraded to keyword-only
            sc = krow.get("score") or 0.0
        chunk = srow.get("chunk_text")
        if chunk and len(chunk) > _MAX_CHUNK_SNIPPET:
            chunk = chunk[:_MAX_CHUNK_SNIPPET] + "…"
        results.append(
            {
                "section_id": sid,
                "content_hash": m.get("content_hash") or srow.get("content_hash") or krow.get("content_hash"),
                "title": m.get("title") or krow.get("title"),
                "description": m.get("description") or krow.get("description"),
                "level": m.get("level") or krow.get("level"),
                "line_start": m.get("line_start") or krow.get("line_start"),
                "score": round(sc, 6),
                "matched_chunk": chunk,
                "distance": srow.get("distance"),
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:limit]


def search_images(
    backend: KgBackend,
    query: str | None = None,
    *,
    document_id: str | None = None,
    section_id: str | None = None,
    limit: int = 10,
    embeddings_id: str | None = None,
) -> list[dict[str, Any]]:
    """Search images in the Document Graph by caption/description, filename, section, or vector similarity."""
    cols = _table_columns(backend, "Image")
    if not cols:
        return []
    image_doc_key = _doc_key(backend, "Image")

    target_content_hash: str | None = None
    if document_id:
        target_content_hash = resolve_document_id(backend, document_id)
        if target_content_hash is None:
            return []

    indexes = get_available_indexes(backend)
    q_str = query.strip() if query else ""
    vector_hits: list[dict[str, Any]] = []
    if q_str and q_str not in ("*", "all") and indexes.get("image_vector") and isinstance(backend, LadybugBackend):
        try:
            effective_embeddings_id = embeddings_id or _resolve_default_embeddings_id()
            if effective_embeddings_id:
                from genai_graph.kg.embeddings_handler import EmbeddingsHandler

                handler = EmbeddingsHandler(embeddings_id=effective_embeddings_id)
                query_vec = handler.compute_embeddings(q_str)
                k = max(limit * _HNSW_OVERFETCH, 20)
                cypher_vec = (
                    f"CALL QUERY_VECTOR_INDEX('Image', 'image_embedding_index', $vec, {k}) RETURN node, distance"
                )
                df = backend.execute_get_as_df(cypher_vec, {"vec": query_vec}, union=False)
                if df is not None and not df.empty:
                    for _, row in df.iterrows():
                        node = row["node"]
                        if not isinstance(node, dict):
                            continue
                        m_hash = node.get(image_doc_key)
                        if target_content_hash and m_hash != target_content_hash:
                            continue
                        if section_id and node.get("section_id") != section_id:
                            continue
                        dist = float(row["distance"])
                        vector_hits.append(
                            {
                                "image_id": node.get("image_id"),
                                "name": node.get("name"),
                                "filename": node.get("filename"),
                                "path": node.get("path"),
                                "description": node.get("description"),
                                "size": node.get("size"),
                                "section_id": node.get("section_id"),
                                "content_hash": m_hash,
                                "distance": dist,
                                "score": round(max(0.0, 1.0 - (dist / 2.0)), 6),
                            }
                        )
        except Exception as exc:
            logger.debug("Image vector search error: {}", exc)

    params: dict[str, Any] = {"limit": limit}
    conditions: list[str] = []

    if target_content_hash:
        conditions.append(f"i.{image_doc_key} = $md_hash")
        params["md_hash"] = target_content_hash

    if section_id:
        conditions.append("i.section_id = $section_id")
        params["section_id"] = section_id

    if q_str and q_str not in ("*", "all"):
        conditions.append(
            "(lower(coalesce(i.description, '')) CONTAINS $q OR "
            "lower(coalesce(i.filename, '')) CONTAINS $q OR "
            "lower(coalesce(i.name, '')) CONTAINS $q OR "
            "lower(coalesce(s.title, '')) CONTAINS $q)"
        )
        params["q"] = q_str.lower()

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    cypher = f"""
    MATCH (s:{_SECTION_LABEL})-[:HAS_IMAGE]->(i:Image)
    {where_clause}
    OPTIONAL MATCH (d:Document) WHERE d.content_hash = i.{image_doc_key}
    RETURN i.image_id AS image_id,
           i.name AS name,
           i.filename AS filename,
           i.path AS path,
           i.description AS description,
           i.size AS size,
           i.section_id AS section_id,
           s.title AS section_title,
           d.filename AS document_name,
           i.{image_doc_key} AS content_hash
    LIMIT $limit
    """
    rows, _ = _query_rows(backend, cypher, params)

    if vector_hits:
        seen_ids = set()
        merged: list[dict[str, Any]] = []
        for vh in vector_hits:
            if vh["image_id"] not in seen_ids:
                seen_ids.add(vh["image_id"])
                merged.append(vh)
        for r in rows:
            if r["image_id"] not in seen_ids:
                seen_ids.add(r["image_id"])
                merged.append(r)
        return merged[:limit]

    return rows


def search_tables(
    backend: KgBackend,
    query: str | None = None,
    *,
    document_id: str | None = None,
    section_id: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search tables in the Document Graph by caption, title, name, format, or content."""
    cols = _table_columns(backend, "MarkdownTable")
    if not cols:
        return []

    params: dict[str, Any] = {"limit": limit}
    conditions: list[str] = []

    if document_id:
        content_hash = resolve_document_id(backend, document_id)
        if content_hash is None:
            return []
        conditions.append("t.content_hash = $md_hash")
        params["md_hash"] = content_hash

    if section_id:
        conditions.append("t.section_id = $section_id")
        params["section_id"] = section_id

    q_lower = query.strip().lower() if query else ""
    if q_lower and q_lower not in ("*", "all", ""):
        conditions.append(
            "(lower(coalesce(t.caption, '')) CONTAINS $q OR "
            "lower(coalesce(t.name, '')) CONTAINS $q OR "
            "lower(coalesce(s.title, '')) CONTAINS $q OR "
            "lower(coalesce(t.content, '')) CONTAINS $q)"
        )
        params["q"] = q_lower

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    cypher = f"""
    MATCH (s:{_SECTION_LABEL})-[:HAS_TABLE]->(t:MarkdownTable)
    {where_clause}
    OPTIONAL MATCH (d:Document) WHERE d.content_hash = t.content_hash
    RETURN t.table_id AS table_id,
           t.name AS name,
           t.table_format AS table_format,
           t.caption AS caption,
           t.token_count AS token_count,
           t.content AS content,
           t.section_id AS section_id,
           s.title AS section_title,
           d.filename AS document_name,
           t.content_hash AS content_hash
    LIMIT $limit
    """
    rows, _ = _query_rows(backend, cypher, params)
    return rows


def execute_image_query(
    backend: KgBackend,
    image_ref: str,
    question: str,
    model: str | None = None,
    user_context: Any = None,
) -> str:
    """Analyze an image with a vision-language model (VLM) and answer a question."""
    from pathlib import Path

    candidate_path: str = image_ref
    caption_context: str | None = None
    b64_from_db: str | None = None
    img_format: str = "png"

    # 1. Try DB lookup if Image table exists (pull base64_data directly from node)
    cols = _table_columns(backend, "Image")
    if cols:
        image_doc_key = _doc_key(backend, "Image")
        fields = [f"i.{image_doc_key} AS image_doc_key", "i.image_id AS image_id", "i.filename AS filename"]
        if "description" in cols:
            fields.append("i.description AS description")
        if "caption" in cols:
            fields.append("i.caption AS caption")
        if "format" in cols:
            fields.append("i.format AS format")
        if "base64_data" in cols:
            fields.append("i.base64_data AS base64_data")
        if "path" in cols:
            fields.append("i.path AS path")

        # Older schemas express ACL via allowed_roles/allowed_users (handled by
        # the security-trimming layer elsewhere); only gate on the column when present.
        doc_cols = _table_columns(backend, _DOCUMENT_LABEL)
        if "allowed_principals" in doc_cols:
            fields_str = ", ".join(fields) + ", d.allowed_principals AS doc_principals"
        else:
            fields_str = ", ".join(fields)
        query = f"""
            MATCH (i:Image)
            WHERE i.image_id = $ref OR i.filename = $ref
               OR (i.image_hash IS NOT NULL AND i.image_hash = $ref)
               OR (i.name IS NOT NULL AND i.name = $ref)
            OPTIONAL MATCH (d:Document) WHERE d.content_hash = i.{image_doc_key}
            RETURN {fields_str}, d.allowed_principals AS doc_principals
            LIMIT 1
        """
        try:
            rows, _ = _query_rows(backend, query, {"ref": image_ref})
            if rows:
                row = rows[0]
                doc_principals = row.get("doc_principals")
                from genai_graph.kg.access.context import UserContext, get_active_user_context

                ctx: UserContext = (
                    user_context if isinstance(user_context, UserContext) else get_active_user_context(user_context)
                )
                if not ctx.is_admin and doc_principals is not None and not ctx.has_access(doc_principals):
                    return f"Access Denied: You do not have permission to access image '{image_ref}'."

                caption_context = cast("str | None", row.get("caption") or row.get("description"))
                img_format = row.get("format") or "png"
                if row.get("base64_data"):
                    b64_from_db = row.get("base64_data")
                elif row.get("path"):
                    candidate_path = cast("str", row.get("path"))
        except Exception as exc:
            logger.debug("Error looking up image {}: {}", image_ref, exc)

    if b64_from_db:
        mime_type: str | None = f"image/{img_format.lower()}"
        if img_format.lower() in ("jpg", "jpeg"):
            mime_type = "image/jpeg"
        data_url = f"data:{mime_type};base64,{b64_from_db}"
    else:
        # 2. Resolve to a real file path on disk (fallback)
        resolved_path: Path | None = None
        ref_p = Path(candidate_path)
        if ref_p.is_absolute() and ref_p.exists():
            resolved_path = ref_p
        else:
            clean_name = ref_p.name
            candidates = [
                Path.cwd() / ref_p,
                Path.cwd() / "images" / clean_name,
                Path.cwd() / "data" / ref_p,
                Path.cwd() / "data" / "images" / clean_name,
                Path.cwd() / "data" / "markdown_multi" / ref_p,
                Path.cwd() / "data" / "markdown_multi" / "images" / clean_name,
                Path.cwd() / "data" / "saved_markdown" / "images" / clean_name,
                Path.cwd() / "data" / "pdfs" / ref_p,
            ]
            for cand in candidates:
                if cand.exists() and cand.is_file():
                    resolved_path = cand
                    break

            # If still not found, try recursive search in data/ and images/
            if resolved_path is None:
                for search_root in (Path.cwd() / "data", Path.cwd() / "images"):
                    if search_root.exists():
                        for match in search_root.rglob(clean_name):
                            if match.is_file():
                                resolved_path = match
                                break
                        if resolved_path is not None:
                            break

        if resolved_path is None or not resolved_path.exists():
            return (
                f"Error: Image '{image_ref}' not found in database or on disk. "
                "Check the image filename or reference in the section."
            )

        # 3. Guard: only real image files can be sent to the VLM.
        image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
        if resolved_path.suffix.lower() not in image_extensions:
            return (
                f"Error: '{resolved_path.name}' is not an image file (type '{resolved_path.suffix or 'unknown'}'). "
                "query_image only accepts image files."
            )

        import base64
        import mimetypes

        from genai_tk.extra.markdownize.image_describer import upscale_small_image

        raw_bytes = upscale_small_image(resolved_path)
        if len(raw_bytes) > 20 * 1024 * 1024:
            return f"Error: Image file too large ({len(raw_bytes)} bytes). Ask about a smaller image or crop."
        b64_str = base64.b64encode(raw_bytes).decode("utf-8")
        mime_type, _ = mimetypes.guess_type(str(resolved_path))
        if not mime_type or not mime_type.startswith("image/"):
            ext = resolved_path.suffix.lower()
            if ext in (".jpg", ".jpeg"):
                mime_type = "image/jpeg"
            elif ext == ".webp":
                mime_type = "image/webp"
            elif ext == ".gif":
                mime_type = "image/gif"
            else:
                mime_type = "image/png"

        data_url = f"data:{mime_type};base64,{b64_str}"

    from genai_tk.core.factories.llm_factory import get_llm
    from langchain_core.messages import HumanMessage, SystemMessage

    system_prompt = (
        "You are an expert visual document and image analyst. Inspect the provided image "
        "(chart, line plot, bar graph, diagram, infographic, table, or photograph) and answer the user's "
        "question accurately and completely, citing exact numbers, axes, labels, legends, or text where visible."
    )
    if caption_context:
        system_prompt += f"\nImage context / caption: {caption_context}"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        ),
    ]

    # 'default_vlm' is a config tag (llm.models in app config); pass an explicit
    # model id to override it.
    vlm_model_id = model or "default_vlm"
    try:
        llm = get_llm(vlm_model_id, request_timeout=60.0)
        resp = llm.invoke(messages)
        return str(resp.content)
    except Exception as exc:
        logger.warning("Failed invoking VLM with '{}': {}", vlm_model_id, exc)
        for fallback in ("default_vlm", "default"):
            if vlm_model_id == fallback:
                continue
            try:
                logger.info("Retrying vision query with fallback '{}'...", fallback)
                llm = get_llm(fallback, request_timeout=60.0)
                resp = llm.invoke(messages)
                return str(resp.content)
            except Exception:
                continue
        return f"Error analyzing image with model '{vlm_model_id}': {exc}"


def _connect(db_path: str) -> KgBackend:
    """Return the calling thread's Document Graph connection, creating it once.

    The lifecycle (one connection per thread and target, explicit release, ordered
    shutdown) is owned by :mod:`genai_graph.kg.connections`; the database is opened
    read-only whenever the file already exists.
    """
    return get_connection(db_path)


def _tool_error(exc: Exception) -> str:
    """Turn an exception into a concise, agent-friendly tool result string."""
    # Tool failures otherwise vanish from the console (they only surface inside
    # the tool result the agent sees), which hid the run-degrading buffer-manager
    # errors during the 2026-09-18 MMLongBench overnight run.
    logger.warning("Document-graph tool failed — {}: {}", type(exc).__name__, exc)
    if isinstance(exc, DocumentGraphError):
        return f"Error: {exc}"
    return f"Error: {type(exc).__name__}: {exc}"


def scoped_folder_id(backend: KgBackend, folder_ref: str | None, scope_folder_id: str | None) -> str | None:
    """Resolve *folder_ref* inside the tool scope.

    Without a scope this is :func:`resolve_folder_id` (None meaning the whole corpus). With a
    scope, an omitted reference (including the literal strings ``"None"``/``"null"`` that LLMs
    emit) defaults to the scope, and a folder outside the scope's subtree is refused.

    Raises:
        DocumentGraphError: The reference matches no folder, or a folder outside the scope.
    """
    if folder_ref is not None and folder_ref.strip().casefold() in {"", "none", "null"}:
        folder_ref = None
    if folder_ref is None:
        return scope_folder_id
    resolved = resolve_folder_id(backend, folder_ref)
    if resolved is None:
        hint = (
            "Omit folder_id to use the current scope." if scope_folder_id else "Omit folder_id to cover every document."
        )
        raise DocumentGraphError(f"No folder found matching {folder_ref!r}. {hint}")
    if scope_folder_id and scope_folder_id not in {row["folder_id"] for row in get_folder_path(backend, resolved)}:
        raise DocumentGraphError(
            f"Folder {folder_ref!r} is outside this agent's scope ({scope_folder_id}). Omit folder_id to use it."
        )
    return resolved


def create_document_graph_tools(
    db_path: str,
    *,
    embeddings_id: str | None = None,
    max_image_queries: int = 3,
    trimming_feedback: str = "aggregate_notice",
    scope_folder_id: str | None = None,
) -> list[BaseTool]:
    """Build the LangChain tools an agent uses to navigate a Document Graph.

    Args:
        db_path: Path to the Ladybug database holding the ingested graph.
        embeddings_id: Optional embeddings model id enabling the hybrid (vector +
            BM25) ``search_sections`` mode. None keeps keyword search only.
        max_image_queries: Maximum number of visual VLM queries allowed per turn.
        trimming_feedback: How security trimming is communicated to the agent:
            'zero_knowledge' (silent omission), 'aggregate_notice' (summary note),
            or 'placeholder' (restricted placeholder rows).
        scope_folder_id: Resolved folder id the tools are pinned to. Folder-level tools default to
            it and refuse folders outside its subtree, so sub-agents that never saw the scoped
            system prompt cannot read another corpus (e.g. another customer's RFQ).

    Returns:
        ``[get_folder_toc, get_document_toc, get_section_content, search_sections, query_image, list_documents]`` tools.
    """
    from langchain_core.tools import tool

    from genai_graph.kg.access.context import UserContext, get_active_user_context

    query_image_count = 0

    @tool("list_documents")
    def _list_documents() -> str:
        """List every ingested document with its section count and one-line description."""
        try:
            backend = _connect(db_path)
            ctx = get_active_user_context()
            rows = list_documents(backend, folder_id=scope_folder_id, user_context=ctx)
            total_rows = (
                list_documents(backend, folder_id=scope_folder_id, user_context=UserContext(is_admin=True))
                if trimming_feedback != "zero_knowledge"
                else rows
            )
        except Exception as exc:
            return _tool_error(exc)
        if not rows:
            if total_rows:
                return "No accessible documents found (all ingested documents require permissions you do not possess)."
            return "No documents ingested yet. Build the graph first with `cli docgraph build`."
        lines = []
        for r in rows:
            line = f"- [{r['content_hash']}] {r['filename']} ({r['section_count']} sections, {r['token_count']} tokens)"
            if r.get("description"):
                line += f"\n  {r['description']}"
            lines.append(line)

        trimmed = max(0, len(total_rows) - len(rows))
        if trimmed > 0:
            if trimming_feedback == "aggregate_notice":
                lines.append(f"\n[Note: {trimmed} document(s) omitted due to access permissions]")
            elif trimming_feedback == "placeholder":
                lines.append(f"\n- [restricted] {trimmed} additional document(s) (access restricted)")

        return "\n".join(lines)

    @tool("get_folder_toc")
    def _get_folder_toc(folder_id: str | None = None) -> str:
        """Start here. List the documents in a folder, each with an id and a one-line description.

        Sections are NOT included — pick a document from this list, then call
        `get_document_toc` with its id to see that document's sections.
        Omit `folder_id` to cover every ingested document.
        """
        try:
            backend = _connect(db_path)
            ctx = get_active_user_context()
            resolved = scoped_folder_id(backend, folder_id, scope_folder_id)
            return folder_toc_yaml(backend, resolved, user_context=ctx)
        except Exception as exc:
            return _tool_error(exc)

    @tool("get_document_toc")
    def _get_document_toc(document_id: str, include_summaries: bool = True, max_level: int | None = None) -> str:
        """Get one document's section tree as YAML: each section's id, title, size and description.

        Use the section ids from here with `get_section_content` to read the actual text.
        `document_id` is a content hash (full or prefix), a filename, or a source path.
        Per-section `summary` is included by default where one was generated; pass
        `include_summaries=False` to omit them. Use `max_level` to show only the
        top-level sections of a very long document.
        """
        try:
            ctx = get_active_user_context()
            return document_toc_yaml(
                _connect(db_path),
                document_id,
                include_summaries=include_summaries,
                max_level=max_level,
                user_context=ctx,
            )
        except Exception as exc:
            return _tool_error(exc)

    @tool("get_section_content", args_schema=_SectionReadToolInput)
    def _get_section_content(
        section_ids: str,
        start_line: int = 1,
        max_lines: int = 120,
        start_column: int = 1,
        max_chars: int = 12000,
        include_children: bool = True,
    ) -> str:
        """Read numbered source lines for comma-separated section IDs, within a shared budget.

        Request 1 to 10 IDs. Lines and columns are section-relative and 1-based.
        Defaults: 120 lines / 12000 characters total; limits: 240 lines / 16000
        characters. Follow PARTIAL continuation coordinates to read more, or use
        line ranges from the TOC summary. Short H1 introductions also include direct
        children within that same budget; pass include_children=False for exact reads.
        start_column permits continuing a single very long table row without losing text.
        """
        ids = [s.strip() for s in section_ids.split(",") if s.strip()]
        try:
            backend = _connect(db_path)
            ctx = get_active_user_context()
            return read_section_content(
                backend,
                ids,
                SectionReadOptions(
                    start_line=start_line,
                    start_column=start_column,
                    max_lines=max_lines,
                    max_chars=max_chars,
                    include_children=include_children,
                ),
                user_context=ctx,
            )
        except Exception as exc:
            return _tool_error(exc)

    @tool("search_sections")
    def _search_sections(
        query: str,
        limit: int = 20,
        folder_id: str | None = None,
        document_id: str | None = None,
        node_id: str | None = None,
        mode: str = "hybrid",
    ) -> str:
        """Semantic + keyword search over section titles, text, and chunks, ranked by relevance.

        Hybrid (default) fuses SectionChunk vector search with BM25 keyword search
        (FTS over section title/text) via reciprocal rank fusion. Use ``mode="vector"``,
        ``mode="bm25"``, or ``mode="cypher"`` to restrict to a specific search method.
        Pass ``folder_id``, ``document_id``, or ``node_id`` to restrict to a subtree/document.
        Results are ranked best-first with a relevance score and, when a chunk matched,
        a short snippet of the matching text.
        """
        try:
            backend = _connect(db_path)
            ctx = get_active_user_context()
            f_id = folder_id
            d_id = document_id
            if node_id:
                node_type, n_id = resolve_node_ref(backend, node_id)
                if node_type == "folder":
                    f_id = n_id
                elif node_type == "document":
                    d_id = n_id
            if f_id or scope_folder_id:
                f_id = scoped_folder_id(backend, f_id, scope_folder_id)
            if d_id:
                d_id = _resolve_content_hash(backend, d_id)
            rows = search_sections(
                backend,
                query,
                limit=limit,
                folder_id=f_id,
                document_id=d_id,
                mode=mode,
                embeddings_id=embeddings_id,
                user_context=ctx,
            )
        except Exception as exc:
            return _tool_error(exc)
        if not rows:
            return (
                f"No sections matched: {query!r} (tried hybrid vector + BM25 and keyword fallback). "
                "Try 2-3 simpler keywords instead of a long phrase, or map the document with "
                "`get_document_toc` and read the likely sections via `get_section_content`."
            )
        lines = []
        for r in rows:
            line = f"- [{r['section_id']}] {r['title']} (line {r['line_start']}) — score {r['score']}"
            if r.get("matched_chunk"):
                line += f"\n    matched: {r['matched_chunk']!r}"
            lines.append(line)
        return "\n".join(lines)

    @tool("query_image")
    def _query_image(
        image: str,
        question: str,
        model: str | None = None,
    ) -> str:
        """Inspect an image from the Document Graph using a Vision-Language Model (VLM).

        Args:
            image: Image reference: filename (e.g. 'figure1.png'), image_id, or path.
            question: Question to ask about the image (e.g. 'What are the axes and values in the chart?').
            model: Optional VLM model id override (e.g. 'gpt-4o', 'gemini-1.5-flash').
        """
        nonlocal query_image_count
        if query_image_count >= max_image_queries:
            return (
                f"Error: Maximum image query limit ({max_image_queries}) reached for this question. "
                "Do NOT attempt further image queries or repeated searches. Synthesize your final "
                "answer now from the text, section content, and image descriptions already retrieved."
            )
        query_image_count += 1
        try:
            ctx = get_active_user_context()
            return execute_image_query(
                _connect(db_path), image_ref=image, question=question, model=model, user_context=ctx
            )
        except Exception as exc:
            return _tool_error(exc)

    return [
        _get_folder_toc,
        _get_document_toc,
        _get_section_content,
        _search_sections,
        _query_image,
        _list_documents,
    ]
