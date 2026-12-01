"""Python Prefect flows and step helpers for Knowledge Graph and Document Graph builds."""

from __future__ import annotations

from typing import Any

from loguru import logger
from prefect import flow


def _clear_factory_caches() -> None:
    from genai_graph.kg.factories import (
        JsonFileBackedFactory,
        MarkdownBamlFactory,
        Neo4jFactory,
        TableBackedFactory,
    )

    JsonFileBackedFactory.clear_cache()
    MarkdownBamlFactory.clear_cache()
    TableBackedFactory.clear_cache()
    Neo4jFactory.clear_cache()


def _result_dict(config_name: str, result: Any) -> dict[str, Any]:
    return {
        "config_name": config_name,
        "total_processed": result.stats.total_processed,
        "total_failed": result.stats.total_failed,
        "warnings_count": len(result.warnings),
        "db_path": str(result.db_path),
    }


def kg_create_step(
    *,
    config_name: str,
    delete_first: bool = False,
    export_html: bool = True,
    force_stage: str | None = None,
) -> dict[str, Any]:
    """Execute the KG creation flow for a configured ``kg_configs`` profile."""
    from genai_tk.workflow.force import ForceStage, stage_active

    from genai_graph.orchestration.flows import create_kg_flow

    _clear_factory_caches()
    logger.info("Running KG creation flow for config: {}", config_name)

    result = create_kg_flow(
        config_name=config_name,
        delete_first=delete_first or stage_active(force_stage, ForceStage.graph),
        export_html=export_html,
        force_rebuild=stage_active(force_stage, ForceStage.parquet),
    )

    return _result_dict(config_name, result)


def kg_build_step(
    *,
    graph: dict[str, Any],
    kg_name: str = "inline",
    delete_first: bool = False,
    export_html: bool = True,
    force_stage: str | None = None,
) -> dict[str, Any]:
    """Execute the KG creation flow with a single inline graph configuration."""
    from genai_tk.workflow.force import ForceStage, stage_active

    from genai_graph.kg.manager import KgGraphConfig, KgProfileConfig, get_kg_manager
    from genai_graph.orchestration.flows import create_kg_flow

    force_rebuild = stage_active(force_stage, ForceStage.parquet)
    if stage_active(force_stage, ForceStage.graph):
        delete_first = True

    _clear_factory_caches()

    manager = get_kg_manager()
    profile_cfg = KgProfileConfig(graphs=[KgGraphConfig(**graph)])
    manager.ekg_config.kg_configs[kg_name] = profile_cfg
    manager.profile = kg_name
    manager.reset_cached_paths()

    logger.info("Running KG build flow for inline config '{}' with factory '{}'", kg_name, graph.get("factory", "?"))

    result = create_kg_flow(
        config_name=kg_name,
        delete_first=delete_first,
        export_html=export_html,
        force_rebuild=force_rebuild,
    )

    return _result_dict(kg_name, result)


@flow(name="docgraph_build")
def docgraph_build_flow(
    *,
    kg_name: str,
    sources: list[str] | str,
    factories: list[dict[str, Any]] | None = None,
    routes: str | None = None,
    md_output_dir: str | None = None,
    cache_dir: str | None = None,
    markdownize_profile: str = "fast",
    build_document_graph: bool = True,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    delete_first: bool = False,
    export_html: bool = True,
    force_stage: str | None = None,
) -> dict[str, Any]:
    """Ingest sources to Markdown, then build entity sub-graphs + Document Graph into one KG."""
    from genai_tk.config_mgmt.file_patterns import resolve_config_path
    from genai_tk.workflow.force import ForceStage, stage_active
    from genai_tk.workflow.markdownize.flow import markdownize_flow
    from genai_tk.workflow.routing.dispatcher import ingest_dispatch_flow

    from genai_graph.kg.manager import KgGraphConfig, KgProfileConfig, get_kg_manager
    from genai_graph.orchestration.flows import create_kg_flow

    source_list = (
        [resolve_config_path(sources)] if isinstance(sources, str) else [resolve_config_path(s) for s in sources]
    )
    resolved_md_dir = resolve_config_path(md_output_dir) if md_output_dir else None
    resolved_cache = resolve_config_path(cache_dir) if cache_dir else None

    _clear_factory_caches()

    if stage_active(force_stage, ForceStage.graph):
        delete_first = True

    if routes:
        if not resolved_md_dir:
            raise ValueError("docgraph_build_flow: md_output_dir is required when routes is set")
        logger.info("Dispatching {} source(s) through route table '{}'", len(source_list), routes)
        ingest_dispatch_flow(
            sources=source_list,
            md_output_dir=resolved_md_dir,
            routes=routes,
            force_stage=force_stage,
        )
    elif resolved_md_dir and source_list:
        markdownize_flow(
            sources=source_list,
            md_output_dir=resolved_md_dir,
            cache_dir=resolved_cache,
            profile=markdownize_profile,
            force_stage=force_stage,
        )

    entity_result: Any = None
    if factories:
        manager = get_kg_manager()
        profile_cfg = KgProfileConfig(graphs=[KgGraphConfig(**f) for f in factories])
        manager.ekg_config.kg_configs[kg_name] = profile_cfg
        manager.profile = kg_name
        manager.reset_cached_paths()
        logger.info("Running entity extraction for '{}' ({} factory/ies)", kg_name, len(factories))
        entity_result = create_kg_flow(
            config_name=kg_name,
            delete_first=delete_first,
            export_html=export_html,
            force_rebuild=stage_active(force_stage, ForceStage.parquet),
        )
        delete_first = False

    doc_result: dict[str, Any] | None = None
    if build_document_graph:
        if not resolved_md_dir:
            raise ValueError("docgraph_build_flow: md_output_dir is required to build the document graph")
        from genai_graph.kg.document_graph.build import build_document_graph as build_doc_graph
        from genai_graph.kg.manager import get_kg_manager

        doc_stats = build_doc_graph(
            sources=[resolved_md_dir],
            db_path=str(get_kg_manager().get_db_path_for(kg_name)),
            include=include or ["*.md"],
            exclude=exclude or [],
            delete_first=delete_first,
            force=stage_active(force_stage, ForceStage.graph),
            structure_strategy="algo",
            outline_pre_pass=False,
            embeddings_id=None,
            fts=False,
        )
        doc_result = {
            "db_path": doc_stats["db_path"],
            "documents_processed": doc_stats["documents_processed"],
            "sections_created": doc_stats["sections_created"],
            "relationships_created": doc_stats["relationships_created"],
        }

    summary: dict[str, Any] = {"kg_name": kg_name}
    if entity_result is not None:
        summary.update(_result_dict(kg_name, entity_result))
    if doc_result is not None:
        summary["document_graph"] = doc_result
    return summary


# Alias preserved for callers
docgraph_build_step = docgraph_build_flow


@flow(name="document_to_kg")
def document_to_kg_flow(
    sources: list[str] | str,
    md_output_dir: str,
    graph: dict[str, Any],
    *,
    routes: str = "default",
    kg_name: str = "inline",
    delete_first: bool = False,
    export_html: bool = True,
    force_stage: str | None = None,
) -> dict[str, Any]:
    """Route sources to Markdown, then build a single-factory KG."""
    from genai_tk.workflow.routing.dispatcher import ingest_dispatch_flow

    src_list = [sources] if isinstance(sources, str) else list(sources)
    ingest_res = ingest_dispatch_flow(
        sources=src_list,
        md_output_dir=md_output_dir,
        routes=routes,
        force_stage=force_stage,
    )
    kg_res = kg_build_step(
        graph=graph,
        kg_name=kg_name,
        delete_first=delete_first,
        export_html=export_html,
        force_stage=force_stage,
    )
    return {"ingest_dispatch": ingest_res, "create_kg": kg_res}


def build_kg_profile(
    profile_name: str,
    *,
    delete_first: bool = False,
    export_html: bool = True,
    force_stage: str | None = None,
    sources_override: list[str] | None = None,
) -> dict[str, Any]:
    """Execute the appropriate Python Prefect flow for a configured ``kg_configs`` profile."""
    from genai_graph.kg.manager import get_kg_manager

    manager = get_kg_manager()
    if profile_name not in manager.ekg_config.kg_configs:
        available = sorted(manager.ekg_config.kg_configs.keys())
        raise KeyError(f"KG profile '{profile_name}' not found in kg_configs. Available: {available}")

    prof = manager.ekg_config.kg_configs[profile_name]
    eff_sources = sources_override if sources_override is not None else prof.sources

    if eff_sources is not None or prof.build_document_graph:
        if eff_sources is None:
            raise ValueError(f"KG profile '{profile_name}' requires 'sources' when build_document_graph is enabled")
        return docgraph_build_flow(
            kg_name=profile_name,
            sources=eff_sources,
            factories=[g.model_dump() for g in prof.graphs] if prof.graphs else None,
            routes=prof.routes,
            md_output_dir=prof.md_output_dir,
            cache_dir=prof.cache_dir,
            markdownize_profile=prof.markdownize_profile,
            build_document_graph=prof.build_document_graph,
            include=prof.include,
            exclude=prof.exclude,
            delete_first=delete_first,
            export_html=export_html,
            force_stage=force_stage,
        )

    return kg_create_step(
        config_name=profile_name,
        delete_first=delete_first,
        export_html=export_html,
        force_stage=force_stage,
    )
