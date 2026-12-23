"""Configuration management for benchmarks and Document Graph profiles in genai-graph.

Uses :class:`~genai_tk.config_mgmt.config_model.ProfiledConfig` and
:class:`~genai_tk.workflow.config.WorkflowConfig` for unified ``default`` +
named-profile YAML sections with ``_model`` class metadata.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, ClassVar, Literal

from dotenv import load_dotenv
from genai_tk.config_mgmt.config_mngr import global_config
from genai_tk.config_mgmt.config_model import ProfiledConfig
from genai_tk.workflow.config import WorkflowConfig
from loguru import logger
from pydantic import AliasChoices, BaseModel, Field

from genai_graph.ui.config.graph import DocGraphVisualizationConfig

ALL_STEPS = ("fetch", "build", "run", "grade")


def load_env() -> None:
    """Load ~/.env and ensure local hosts bypass any system proxy."""
    home_env = Path.home() / ".env"
    if home_env.exists():
        load_dotenv(home_env, override=False)

    loopback_hosts = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
    for key in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(key, "")
        existing = {h.strip() for h in current.split(",") if h.strip()}
        os.environ[key] = ",".join(sorted(existing | loopback_hosts))


# ---------------------------------------------------------------------------
# DocGraph Profile Models
# ---------------------------------------------------------------------------


class DocGraphPathsConfig(BaseModel):
    """File and directory paths for Document Graph construction."""

    sources_dir: str = Field(
        default="data/pdfs",
        validation_alias=AliasChoices("sources_dir", "pdfs_dir"),
    )
    markdown_dir: str = "data/markdown_multi"
    kg_db: str = "data/kg/bench.db"
    saved_markdown_dir: str = "~/OneDrive/prj/bench/markdown"
    # Content-addressed outline/summary cache. When unset, builds use `<db stem>_outlines/`;
    # set it to share LLM outlines across several databases (e.g. one DB per partition).
    outline_cache_dir: str | None = None

    model_config = {"arbitrary_types_allowed": True, "populate_by_name": True}


class DocGraphLlmsConfig(BaseModel):
    """LLM configurations for Document Graph construction."""

    summary: str = "deepseek-v4-flash-0731(none)@openrouter"
    image: str | None = None

    model_config = {"arbitrary_types_allowed": True}


class DocGraphImagesConfig(BaseModel):
    """Multimodal image processing configuration for Document Graph."""

    enabled: bool = False
    describe_uncaptioned: bool = False
    min_size_bytes: int = 10240
    max_queries_per_turn: int = 3

    model_config = {"arbitrary_types_allowed": True}


class DocGraphBuildConfig(BaseModel):
    """Build and extraction settings for Document Graph construction."""

    llm: str | None = None
    structure_strategy: str = "auto"
    generate_summaries: bool = True
    summary_min_tokens: int = 800
    context_safety_ratio: float = 0.9
    fts: bool = True
    chunk_size_tokens: int = 1500
    workers: int = 4
    skip_ocr: bool = False
    force: bool = False

    model_config = {"arbitrary_types_allowed": True}


class DocGraphAccessControlConfig(BaseModel):
    """Access control and security trimming configuration."""

    provider: str = "default"
    inheritance_mode: Literal["intersection", "override", "union"] = "intersection"
    trimming_feedback: Literal["zero_knowledge", "aggregate_notice", "placeholder"] = "aggregate_notice"
    options: dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}


class DocGraphProfileConfig(ProfiledConfig):
    """Complete profile definition for Document Graph creation."""

    config_section: ClassVar[str] = "docgraph"
    config_file: ClassVar[str] = "docgraph.yaml"

    profile_name: str = "default"
    description: str = ""
    markdownize_profile: str = "best"
    ingest_routes: str | None = None
    paths: DocGraphPathsConfig = Field(default_factory=DocGraphPathsConfig)
    llms: DocGraphLlmsConfig = Field(default_factory=DocGraphLlmsConfig)
    images: DocGraphImagesConfig = Field(default_factory=DocGraphImagesConfig)
    build: DocGraphBuildConfig = Field(default_factory=DocGraphBuildConfig)
    access_control: DocGraphAccessControlConfig = Field(default_factory=DocGraphAccessControlConfig)
    visualization: DocGraphVisualizationConfig = Field(default_factory=DocGraphVisualizationConfig)
    project_root: Path = Field(default_factory=Path.cwd)

    model_config = {"arbitrary_types_allowed": True}

    def model_post_init(self, __context: Any) -> None:
        """Resolve all relative paths against project_root and expand '~'."""

        def _abs(p: str) -> str:
            path = Path(p).expanduser()
            return str(path if path.is_absolute() else (self.project_root / path).resolve())

        self.paths.sources_dir = _abs(self.paths.sources_dir)
        self.paths.markdown_dir = _abs(self.paths.markdown_dir)
        self.paths.kg_db = _abs(self.paths.kg_db)
        self.paths.saved_markdown_dir = _abs(self.paths.saved_markdown_dir)
        if self.paths.outline_cache_dir:
            self.paths.outline_cache_dir = _abs(self.paths.outline_cache_dir)


# ---------------------------------------------------------------------------
# Benchmark Profile Models
# ---------------------------------------------------------------------------


class GraderConfig(BaseModel):
    """LLM-as-judge evaluation configuration."""

    enabled: bool = True
    llm: str = "DeepSeek-V4-Pro-0813@openrouter"
    concurrency: int = 5

    model_config = {"arbitrary_types_allowed": True}


class RunnerConfig(BaseModel):
    """Question execution runtime configuration."""

    concurrency: int = 10
    folder_id: str | None = None
    monitoring: str | list[str] | None = None

    model_config = {"arbitrary_types_allowed": True}


class BenchFilesConfig(BaseModel):
    """Document filtering and slicing options."""

    pathspecs: list[str] = Field(default_factory=list)
    docs: list[str] = Field(default_factory=list)
    limit: int | None = None

    model_config = {"arbitrary_types_allowed": True}


def _resolve_agent_llm(agent_profile_name: str, project_root: Path) -> str:
    """Resolve the agent LLM model identifier from config/agents.yaml."""
    try:
        from genai_tk.agents.harness.profiles import load_agent_profiles

        profiles, _defaults, _default_key = load_agent_profiles(str(project_root / "config" / "agents.yaml"))
        if agent_profile_name in profiles:
            return getattr(profiles[agent_profile_name], "llm", "default") or "default"
    except Exception as exc:
        logger.debug("Could not resolve agent LLM for '{}': {}", agent_profile_name, exc)
    return "default"


class BenchConfig(WorkflowConfig):
    """Configuration model for a benchmark execution profile (and ``full_bench_flow``)."""

    config_section: ClassVar[str] = "bench"
    config_file: ClassVar[str] = "bench.yaml"
    flow: ClassVar[str] = "genai_graph.bench.flows.full_bench_flow"

    profile_name: str = Field(default="default", exclude=True)
    dataset_adapter: str = ""
    description: str = Field(default="", exclude=True)
    docgraph_profile: str = "default"
    docgraph: DocGraphProfileConfig = Field(default_factory=DocGraphProfileConfig)
    agent_profile: str = "default"
    agent_llm: str = ""
    grader: GraderConfig = Field(default_factory=GraderConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    files: BenchFilesConfig = Field(default_factory=BenchFilesConfig)
    question_ids: list[str] = Field(default_factory=list)
    force_run: bool = False
    runs: str = "data/bench/{profile}/runs.jsonl"
    scores: str = "data/bench/{profile}/scores.jsonl"
    scores_summary: str = "data/bench/{profile}/scores_summary.json"
    project_root: Path = Field(default_factory=Path.cwd, exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def model_post_init(self, __context: Any) -> None:
        """Expand '~', interpolate '{profile}', and resolve relative paths to project_root."""
        if not self.agent_llm:
            self.agent_llm = _resolve_agent_llm(self.agent_profile, self.project_root)

        def _interpolate(p: str) -> str:
            return p.format(profile=self.profile_name)

        self.runs = _interpolate(self.runs)
        self.scores = _interpolate(self.scores)
        self.scores_summary = _interpolate(self.scores_summary)

        def _abs(p: str) -> str:
            path = Path(p).expanduser()
            return str(path if path.is_absolute() else (self.project_root / path).resolve())

        self.runs = _abs(self.runs)
        self.scores = _abs(self.scores)
        self.scores_summary = _abs(self.scores_summary)

    def resolve_docs(
        self,
        available_docs: list[str],
        *,
        docs_override: list[str] | None = None,
        pathspecs_override: list[str] | None = None,
    ) -> list[str]:
        """Resolve target doc_names applying overrides and pathspecs."""
        from genai_graph.bench.adapters.base import match_docs_by_pathspecs

        if docs_override:
            return docs_override

        specs = pathspecs_override or self.files.pathspecs
        if specs:
            matched = match_docs_by_pathspecs(available_docs, specs)
            if matched:
                return matched
            logger.warning("No docs matched pathspecs: {}. Using configured docs or all docs.", specs)

        if self.files.docs:
            return self.files.docs

        return available_docs


# ---------------------------------------------------------------------------
# Thin Profile Accessors (delegating to ConfigModel / ProfiledConfig)
# ---------------------------------------------------------------------------


def list_docgraph_profiles(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> list[str]:
    """Return all configured DocGraph profile names."""
    return DocGraphProfileConfig.list_profiles(config_path=config_path, project_root=project_root)


def load_docgraph_profile(
    profile_name: str | None = None,
    config_path: Path | None = None,
    project_root: Path | None = None,
    **overrides: Any,
) -> DocGraphProfileConfig:
    """Load and instantiate a :class:`DocGraphProfileConfig`."""
    return DocGraphProfileConfig.from_profile(
        profile_name,
        config_path=config_path,
        project_root=project_root,
        **overrides,
    )


def resolve_visualization_config(
    profile_name: str | None = None,
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> DocGraphVisualizationConfig:
    """Resolve DocGraph visualization configuration from profile or global UI config."""
    try:
        prof = DocGraphProfileConfig.from_profile(
            profile_name,
            config_path=config_path,
            project_root=project_root,
        )
        return prof.visualization
    except Exception:
        pass

    try:
        viz = global_config().section("ui.display.graph", DocGraphVisualizationConfig, default=None)
        if viz is not None:
            return viz
    except Exception:
        pass

    return DocGraphVisualizationConfig()


def list_bench_profiles(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> list[str]:
    """Return all configured benchmark profile names."""
    return BenchConfig.list_profiles(config_path=config_path, project_root=project_root)


def load_bench_profile(
    profile_name: str | None = None,
    config_path: Path | None = None,
    docgraph_config_path: Path | None = None,
    project_root: Path | None = None,
    **overrides: Any,
) -> BenchConfig:
    """Load and instantiate a :class:`BenchConfig` linked to its DocGraph profile."""
    root = project_root or Path.cwd()
    bench_cfg = BenchConfig.from_profile(
        profile_name,
        config_path=config_path,
        project_root=root,
    )
    bench_cfg.docgraph = DocGraphProfileConfig.from_profile(
        bench_cfg.docgraph_profile,
        config_path=docgraph_config_path,
        project_root=root,
    )

    for k, v in overrides.items():
        if v is None:
            continue
        if k == "limit":
            bench_cfg.files.limit = v
        elif k == "docs":
            bench_cfg.files.docs = v if isinstance(v, list) else [v]
        elif k == "pathspecs":
            bench_cfg.files.pathspecs = v if isinstance(v, list) else [v]
        elif k == "force_run":
            bench_cfg.force_run = bool(v)
        elif k == "question_ids":
            bench_cfg.question_ids = v if isinstance(v, list) else [v]
        elif hasattr(bench_cfg, k):
            setattr(bench_cfg, k, v)

    return bench_cfg


def configure_bench_monitoring(monitoring: str | list[str] | None, project_name: str = "bench") -> None:
    """Configure tracing monitoring providers (langsmith, langfuse, local, otel)."""
    if not monitoring:
        return
    methods = [monitoring] if isinstance(monitoring, str) else list(monitoring)
    try:
        from genai_tk.core.monitoring import setup_monitoring  # ty: ignore[import-not-found]  # optional monitoring extra, guarded below

        setup_monitoring(methods, project_name=project_name)
    except Exception as exc:
        logger.warning("Failed to initialize bench monitoring ({}): {}", methods, exc)
