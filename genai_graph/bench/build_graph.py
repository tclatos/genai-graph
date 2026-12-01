"""Bench plumbing for the Document Graph build.

The build pipeline itself lives in `genai_graph.kg.document_graph.build` (the
single baseline shared with `cli docgraph build` and the workflow engine); the
functions here only map benchmark doc names to staged Markdown files and fill
in bench-default paths:

1. OCR or convert target document PDF/Office files to Markdown text, writing to
   saved_markdown_dir (persistent backup/mirror) using configured markdownize profiles.
2. Stage that Markdown into project-relative markdown_dir (e.g. data/markdown_multi/).
3. Ingest into Ladybug Document Graph database (Folder -> Document -> Section)
   via the shared core builder.
"""

from __future__ import annotations

import random
import shutil
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, cast

from loguru import logger

from genai_graph.kg.document_graph.build import build_document_graph as _build_document_graph_core
from genai_graph.kg.document_graph.build import warm_outline_cache as _warm_outline_cache_core

MD_FILENAME_SUFFIX = "_pdf.md"


def _convert_pdf(pdf_path: Path, markdownize_profile: str = "medium", vlm_model: str | None = None) -> str:
    """Return the Markdown text for *pdf_path* via the configured markdownize profile.

    Args:
        pdf_path: PDF file to convert.
        markdownize_profile: Name of the markdownize profile selecting the converter.
        vlm_model: VLM model id used to describe uncaptioned images; None keeps
            the converter default (the 'default_vlm' config tag).
    """
    import asyncio
    import inspect

    from genai_tk.extra.markdownize.factory import ConverterFactory
    from genai_tk.workflow.markdownize.config import get_markdownize_profile

    def _sync_convert(conv_obj: Any, path: Path) -> str:
        ret = conv_obj.convert(path)
        if inspect.isawaitable(ret):
            coro = cast("Coroutine[Any, Any, Any]", ret)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                # Running inside existing loop (e.g. nested task)
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    ret = pool.submit(asyncio.run, coro).result()
            else:
                ret = asyncio.run(coro)
        if hasattr(ret, "content"):
            return str(ret.content)
        return str(ret)

    try:
        prof = get_markdownize_profile(markdownize_profile)
        converter_name = prof.select_route(pdf_path)
    except Exception as exc:
        logger.warning(
            "Failed to resolve markdownize profile '{}': {}; defaulting to mistral_ocr.",
            markdownize_profile,
            exc,
        )
        converter_name = "mistral_ocr"

    max_retries = 3 if converter_name in ("mistral_ocr", "mistral", "lighton_ocr") else 1
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "Converting {} with '{}' (attempt {}/{})",
                pdf_path.name,
                converter_name,
                attempt,
                max_retries,
            )
            converter_kwargs = {"vlm_model": vlm_model} if vlm_model else {}
            conv = ConverterFactory.create(converter_name, **converter_kwargs)
            content = _sync_convert(conv, pdf_path)
            if content and content.strip():
                return content
            last_exc = RuntimeError(f"Converter '{converter_name}' returned empty Markdown")
        except Exception as exc:
            last_exc = exc
            logger.warning("Conversion attempt {} failed for {}: {}", attempt, pdf_path.name, exc)
        if attempt < max_retries:
            # Retry the SAME converter (with rate-limit-aware backoff) — degraded
            # output from a different converter silently poisons the graph.
            err = str(last_exc).lower() if last_exc else ""
            if "429" in err or "rate limit" in err:
                time.sleep(min(60.0, 5 * 2**attempt) + random.uniform(0, 5))
            else:
                time.sleep(2**attempt)
    raise RuntimeError(
        f"Converter '{converter_name}' failed for {pdf_path} after {max_retries} attempt(s): {last_exc}"
    ) from last_exc


def find_pdf_path(doc_name: str, pdf_root: Path | None = None) -> Path:
    """Resolve the PDF path for a benchmark doc_name."""
    clean_doc = doc_name[:-4] if doc_name.lower().endswith(".pdf") else doc_name
    root = pdf_root or (Path.cwd() / "data" / "pdfs")
    candidates = [
        root / f"{clean_doc}.pdf",
        root / doc_name,
        root / "documents" / f"{clean_doc}.pdf",
        root / "documents" / doc_name,
    ]
    # Files smaller than 1KB cannot be real documents (e.g. leftover error stubs
    # written as <doc>.pdf); skipping them lets the real copy in documents/ win.
    pdf_path = next(
        (p for p in candidates if p.exists() and p.is_file() and p.stat().st_size > 1000),
        None,
    )
    if pdf_path is None:
        matches = list(root.rglob(f"{clean_doc}.pdf")) or list(root.rglob(doc_name))
        if matches:
            pdf_path = matches[0]
        else:
            raise FileNotFoundError(
                f"Source document file not found for doc {doc_name!r} at {root / f'{clean_doc}.pdf'}. Run fetch step first."
            )
    return pdf_path


def find_source_file_path(doc_name: str, sources_root: Path | None = None) -> Path:
    """Resolve the source file (JSON or PDF) for a benchmark doc_name."""
    clean_doc = doc_name
    for ext in (".json", ".pdf", ".txt", ".md"):
        if clean_doc.lower().endswith(ext):
            clean_doc = clean_doc[: -len(ext)]
            break

    root = sources_root or (Path.cwd() / "data" / "sources")
    candidates = [
        root / f"{clean_doc}.json",
        root / f"{clean_doc}.pdf",
        root / doc_name,
        root / "jsons" / f"{clean_doc}.json",
        root / "documents" / f"{clean_doc}.pdf",
        root / "documents" / doc_name,
    ]
    path = next(
        (p for p in candidates if p.exists() and p.is_file() and p.stat().st_size > 50),
        None,
    )
    if path is None:
        matches = (
            list(root.rglob(f"{clean_doc}.json")) or list(root.rglob(f"{clean_doc}.pdf")) or list(root.rglob(doc_name))
        )
        if matches:
            path = matches[0]
        else:
            raise FileNotFoundError(
                f"Source document file not found for doc {doc_name!r} at {root}. Run fetch step first."
            )
    return path


def markdownize_target(
    doc_name: str,
    *,
    force: bool = False,
    pdfs_dir: Path | None = None,
    saved_markdown_dir: Path | None = None,
    onedrive_markdown_dir: Path | None = None,
    markdownize_profile: str = "medium",
    vlm_model: str | None = None,
) -> Path:
    """Ensure document PDF is converted to Markdown and saved in saved_markdown_dir.

    Args:
        doc_name: Benchmark document name.
        force: Reconvert even when the output Markdown already exists.
        pdfs_dir: Directory holding source PDFs.
        saved_markdown_dir: Persistent backup/mirror directory for the Markdown.
        onedrive_markdown_dir: Fallback saved directory when saved_markdown_dir is None.
        markdownize_profile: Name of the markdownize profile selecting the converter.
        vlm_model: VLM model id used to describe uncaptioned images; None keeps
            the converter default (the 'default_vlm' config tag).
    """
    target_saved_dir = saved_markdown_dir or onedrive_markdown_dir or (Path.cwd() / "data" / "saved_markdown")
    target_saved_dir.mkdir(parents=True, exist_ok=True)
    out_md = target_saved_dir / f"{doc_name}{MD_FILENAME_SUFFIX}"

    if out_md.exists() and not force and out_md.stat().st_size > 0:
        logger.debug("Markdown already exists in saved dir: {}", out_md)
        return out_md

    pdf_root = pdfs_dir or (Path.cwd() / "data" / "pdfs")
    source_path = find_source_file_path(doc_name, pdf_root)

    if source_path.suffix.lower() == ".json":
        # Check if project provides a custom JSON-to-Markdown transformer (e.g. OfficeQA Pro V2)
        try:
            from officeqa.json_transformer import parse_json_document_to_markdown  # ty: ignore[import-not-found]  # optional officeqa extra

            content = parse_json_document_to_markdown(source_path)
        except ImportError:
            import json

            raw_data = json.loads(source_path.read_text(encoding="utf-8"))
            content = f"# {doc_name}\n\n```json\n{json.dumps(raw_data, indent=2)}\n```\n"
    else:
        content = _convert_pdf(source_path, markdownize_profile=markdownize_profile, vlm_model=vlm_model)

    out_md.write_text(content, encoding="utf-8")
    logger.success("Wrote Markdown ({} bytes) -> {}", len(content), out_md)
    return out_md


def markdownize_targets_batch(
    doc_names: list[str],
    *,
    force: bool = False,
    pdfs_dir: Path | None = None,
    saved_markdown_dir: Path | None = None,
    onedrive_markdown_dir: Path | None = None,
    markdownize_profile: str = "medium",
    vlm_model: str | None = None,
    workers: int = 4,
) -> list[Path]:
    """Batch convert documents to Markdown using the converter's batch API when available.

    1. Checks saved_markdown_dir for already converted files.
    2. Collects all missing or forced document PDFs.
    3. If multiple PDFs and converter supports batch_convert, executes batch conversion (e.g. Mistral Batch OCR).
    4. Falls back to individual conversions in parallel for any missing files.
    """
    import asyncio
    import inspect

    from genai_tk.extra.markdownize.factory import ConverterFactory
    from genai_tk.workflow.markdownize.config import get_markdownize_profile

    target_saved_dir = saved_markdown_dir or onedrive_markdown_dir or (Path.cwd() / "data" / "saved_markdown")
    target_saved_dir.mkdir(parents=True, exist_ok=True)
    pdf_root = pdfs_dir or (Path.cwd() / "data" / "pdfs")

    to_convert: list[tuple[str, Path, Path]] = []  # (doc_name, pdf_path, out_md)
    result_paths: dict[str, Path] = {}

    for doc_name in doc_names:
        out_md = target_saved_dir / f"{doc_name}{MD_FILENAME_SUFFIX}"
        if out_md.exists() and not force and out_md.stat().st_size > 0:
            logger.debug("Markdown already exists in saved dir: {}", out_md)
            result_paths[doc_name] = out_md
        else:
            try:
                src_p = find_source_file_path(doc_name, pdf_root)
                to_convert.append((doc_name, src_p, out_md))
            except Exception as exc:
                logger.error("Could not find source document for {}: {}", doc_name, exc)

    if not to_convert:
        return [result_paths[d] for d in doc_names if d in result_paths]

    # If any file is JSON, route through individual conversion rather than batch OCR
    has_json = any(src_p.suffix.lower() == ".json" for _, src_p, _ in to_convert)

    try:
        prof = get_markdownize_profile(markdownize_profile)
        converter_name = prof.select_route(to_convert[0][1])
    except Exception as exc:
        logger.warning(
            "Failed to resolve markdownize profile '{}': {}; defaulting to mistral_ocr.",
            markdownize_profile,
            exc,
        )
        converter_name = "mistral_ocr"

    def _sync_batch_convert(conv_obj: Any, paths: list[Path]) -> dict[str, str]:
        ret = conv_obj.batch_convert(paths)
        if inspect.isawaitable(ret):
            coro = cast("Coroutine[Any, Any, Any]", ret)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    ret = pool.submit(asyncio.run, coro).result()
            else:
                ret = asyncio.run(coro)
        return ret

    # If multiple files and converter has batch_convert, run batch conversion (for PDFs only)
    if not has_json and len(to_convert) > 1:
        try:
            converter_kwargs = {"vlm_model": vlm_model} if vlm_model else {}
            conv = ConverterFactory.create(converter_name, **converter_kwargs)
            pdf_paths = [pdf_p for _, pdf_p, _ in to_convert]
            logger.info("Batch converting {} document(s) with '{}' (Batch API)", len(pdf_paths), converter_name)
            batch_results = _sync_batch_convert(conv, pdf_paths)
            for doc_name, pdf_p, out_md in to_convert:
                content = batch_results.get(str(pdf_p))
                if content and content.strip():
                    out_md.write_text(content, encoding="utf-8")
                    logger.success("Wrote Markdown ({} bytes) -> {}", len(content), out_md)
                    result_paths[doc_name] = out_md
        except Exception as exc:
            logger.warning(
                "Batch conversion failed with '{}': {}; falling back to single conversions",
                converter_name,
                exc,
            )

    # Convert any remaining missing documents individually (in parallel when workers > 1)
    missing = [item for item in to_convert if item[0] not in result_paths]
    if missing:

        def _convert_one(item: tuple[str, Path, Path]) -> tuple[str, Path | None]:
            d_name, _, _ = item
            try:
                out = markdownize_target(
                    d_name,
                    force=force,
                    pdfs_dir=pdf_root,
                    saved_markdown_dir=target_saved_dir,
                    markdownize_profile=markdownize_profile,
                    vlm_model=vlm_model,
                )
                return d_name, out
            except Exception as exc:
                logger.error("Failed to convert {}: {}", d_name, exc)
                return d_name, None

        if workers > 1 and len(missing) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as pool:
                conv_results = list(pool.map(_convert_one, missing))
        else:
            conv_results = [_convert_one(item) for item in missing]

        for d_name, out_p in conv_results:
            if out_p is not None:
                result_paths[d_name] = out_p

    return [result_paths[d] for d in doc_names if d in result_paths]


def copy_markdown_to_project(
    source_md: Path,
    markdown_dir: Path | None = None,
) -> Path:
    """Copy a Markdown file into the project-relative markdown directory."""
    dest_dir = markdown_dir or (Path.cwd() / "data" / "markdown_multi")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / source_md.name
    shutil.copy2(source_md, dest_file)
    logger.debug("Copied Markdown -> {}", dest_file)
    return dest_file


def _resolve_sources(md_dir: Path, doc_names: list[str] | None) -> list[str]:
    """Map selected benchmark doc names to staged markdown files (whole dir when None)."""
    if not doc_names:
        return [str(md_dir)]
    sources = []
    for name in doc_names:
        doc_md = md_dir / f"{name}{MD_FILENAME_SUFFIX}"
        if doc_md.exists():
            sources.append(str(doc_md))
    missing = len(doc_names) - len(sources)
    if missing:
        logger.warning("{} selected doc(s) have no staged markdown in {}; skipping them", missing, md_dir)
    if not sources:
        raise FileNotFoundError(f"No staged markdown found for {doc_names} in {md_dir}")
    return sources


def warm_outline_cache(
    doc_names: list[str] | None = None,
    *,
    markdown_dir: Path | None = None,
    kg_db: Path | None = None,
    llm: str | None = None,
    structure_strategy: str = "auto",
    generate_summaries: bool = True,
    workers: int = 4,
    summary_min_tokens: int = 800,
    context_safety_ratio: float = 0.9,
) -> dict[str, Any]:
    """Extract outlines for the selected documents without touching the database.

    Thin bench wrapper over `genai_graph.kg.document_graph.build.warm_outline_cache`
    (see it for the full docstring): maps benchmark doc names to staged Markdown
    files and fills in bench-default paths. No DB access and no shared state, so
    this is safe to run per document from parallel Prefect tasks (per-document
    fault isolation). A document whose LLM extraction ultimately fails here is
    simply missing from the cache and degrades to algorithmic parsing at merge time.

    Args:
        doc_names: Benchmark doc names to warm (matched as ``<name>_pdf.md`` in
            *markdown_dir*); None warms every ``*.md`` in the directory.
        markdown_dir: Directory holding staged Markdown files.
        kg_db: Ladybug database path (only used to derive the cache root).
        llm: Build LLM id (``name@provider`` or tag); None keeps the algorithmic path.
        structure_strategy: Outline strategy: 'auto' | 'algo' | 'toc_preamble' | 'llm_full'.
        generate_summaries: Generate LLM section descriptions & summaries.
        workers: Parallel LLM workers for branch summarization within a document.
        summary_min_tokens: Prompt heuristic for 'substantial' sections.
        context_safety_ratio: Degrade a document to algorithmic parsing when its
            token count exceeds this fraction of the model's context window.

    Returns:
        `OutlineStats` dict for the warmed documents.
    """
    md_dir = markdown_dir or (Path.cwd() / "data" / "markdown_multi")
    db_p = kg_db or (Path.cwd() / "data" / "kg" / "bench.db")
    return _warm_outline_cache_core(
        _resolve_sources(md_dir, doc_names),
        db_path=db_p,
        llm=llm,
        structure_strategy=structure_strategy,
        generate_summaries=generate_summaries,
        workers=workers,
        summary_min_tokens=summary_min_tokens,
        context_safety_ratio=context_safety_ratio,
    )


def build_document_graph(
    doc_names: list[str] | None = None,
    *,
    force: bool = False,
    llm: str | None = None,
    structure_strategy: str = "auto",
    generate_summaries: bool = True,
    workers: int = 4,
    summary_min_tokens: int = 800,
    context_safety_ratio: float = 0.9,
    markdown_dir: Path | None = None,
    kg_db: Path | None = None,
    embeddings_id: str | None = None,
    fts: bool = True,
    chunk_size_tokens: int = 1500,
    outline_pre_pass: bool = True,
    embed_workers: int | None = None,
) -> dict[str, Any]:
    """Ingest Markdown files into Ladybug Document Graph database.

    Args:
        doc_names: Restrict ingestion to these benchmark documents (matched as
            ``<name>_pdf.md`` inside *markdown_dir*); None ingests the directory.
        force: Rebuild sections for documents already present in the graph.
        llm: Build LLM id (``name@provider`` or tag); None keeps the algorithmic path.
        structure_strategy: Outline strategy: 'auto' | 'algo' | 'toc_preamble' | 'llm_full'.
        generate_summaries: Generate LLM section descriptions & summaries.
        workers: Parallel LLM/embedding workers (cross-document pre-pass and
            per-document branch calls).
        summary_min_tokens: Prompt heuristic for 'substantial' sections.
        context_safety_ratio: Degrade a document to algorithmic parsing when its
            token count exceeds this fraction of the model's context window.
        markdown_dir: Directory holding staged Markdown files.
        kg_db: Ladybug database path.
        embeddings_id: Embeddings model for SectionChunk vectors (None disables).
        fts: Create the native BM25/FTS index over sections.
        chunk_size_tokens: Target chunk size for long sections.
        outline_pre_pass: Warm the content-addressed outline cache in parallel
            across documents before ingesting (recommended; set False when the
            cache was already warmed by `warm_outline_cache`, e.g. per-document
            Prefect tasks).
        embed_workers: Parallel workers for per-document chunk-embedding batches
            during ingest; defaults to *workers*. 1 keeps embedding serial.

    Returns:
        Ingest statistics with per-stage ``timings`` (seconds) and warnings.
    """
    md_dir = markdown_dir or (Path.cwd() / "data" / "markdown_multi")
    db_p = kg_db or (Path.cwd() / "data" / "kg" / "bench.db")
    return _build_document_graph_core(
        _resolve_sources(md_dir, doc_names),
        db_p,
        force=force,
        llm=llm,
        structure_strategy=structure_strategy,
        generate_summaries=generate_summaries,
        workers=workers,
        summary_min_tokens=summary_min_tokens,
        context_safety_ratio=context_safety_ratio,
        embed_workers=embed_workers,
        outline_pre_pass=outline_pre_pass,
        embeddings_id=embeddings_id,
        fts=fts,
        chunk_size_tokens=chunk_size_tokens,
    )
