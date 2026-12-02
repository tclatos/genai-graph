"""Reconciler protocol and composition helpers for Stage-4 graph reconciliation.

`LinkMLGraphFactory.reconcile_graph` runs every configured reconciler in order
via `run_reconcilers`, then calls the domain `reconcile_graph_extra` hook, so
new reconciliation strategies plug in declaratively without factory edits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Protocol, runtime_checkable

from loguru import logger
from pydantic import Field

from genai_graph.kg.reconcile.concept import ConceptGrounder, ConceptGrounderConfig
from genai_graph.kg.reconcile.registry import RegistryReconciler, RegistryReconcilerConfig

if TYPE_CHECKING:
    from genai_graph.kg.backend import KgBackend
    from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult


@runtime_checkable
class Reconciler(Protocol):
    """Pluggable deterministic post-ingest graph reconciler."""

    def reconcile(self, backend: KgBackend, result: LinkMLIngestResult) -> dict[str, Any]: ...


ReconcilerConfig = Annotated[
    RegistryReconcilerConfig | ConceptGrounderConfig,
    Field(discriminator="kind"),
]
"""Declarative reconciler configuration; discriminated on the ``kind`` field."""


def build_reconciler(entry: Any) -> Reconciler | None:
    """Materialize a declarative config into a reconciler instance, passing ready reconcilers through."""
    if isinstance(entry, RegistryReconcilerConfig):
        return RegistryReconciler(config=entry)
    if isinstance(entry, ConceptGrounderConfig):
        return ConceptGrounder(config=entry)
    if isinstance(entry, Reconciler):
        return entry
    logger.warning(f"Unsupported reconciler entry ignored: {type(entry).__name__}")
    return None


def run_reconcilers(
    reconcilers: list[Any],
    backend: KgBackend,
    result: LinkMLIngestResult,
) -> dict[str, Any]:
    """Run reconcilers in configuration order and merge their metrics dicts.

    Args:
        reconcilers: Mixed list of declarative configs and ready reconciler instances.
        backend: Connected graph backend to reconcile.
        result: Ingest result of the current pipeline run.

    Returns:
        Merged reconciliation metrics; each reconciler owns its namespaced keys.
    """
    metrics: dict[str, Any] = {}
    for entry in reconcilers or []:
        reconciler = build_reconciler(entry)
        if reconciler is None:
            continue
        name = getattr(reconciler, "name", type(reconciler).__name__)
        try:
            out = reconciler.reconcile(backend, result)
        except Exception as exc:
            logger.warning(f"Reconciler '{name}' failed: {exc}")
            continue
        if out:
            metrics.update(out)
    return metrics
