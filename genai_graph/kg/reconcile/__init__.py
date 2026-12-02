"""Pluggable Stage-4 graph reconcilers.

Provides the `Reconciler` protocol, declarative `ReconcilerConfig` models, the
deterministic `RegistryReconciler`, and the retrieval-based `ConceptGrounder`
used by `LinkMLGraphFactory.reconcile_graph`.
"""

from genai_graph.kg.reconcile.base import (
    Reconciler,
    ReconcilerConfig,
    build_reconciler,
    run_reconcilers,
)
from genai_graph.kg.reconcile.concept import (
    ConceptGrounder,
    ConceptGrounderConfig,
    ConceptGroundingPair,
    GroundingCandidate,
    GroundingDecision,
)
from genai_graph.kg.reconcile.registry import (
    MatchField,
    RegistryPair,
    RegistryReconciler,
    RegistryReconcilerConfig,
    normalize_match_value,
)

__all__ = [
    "ConceptGrounder",
    "ConceptGrounderConfig",
    "ConceptGroundingPair",
    "GroundingCandidate",
    "GroundingDecision",
    "MatchField",
    "Reconciler",
    "ReconcilerConfig",
    "RegistryPair",
    "RegistryReconciler",
    "RegistryReconcilerConfig",
    "build_reconciler",
    "normalize_match_value",
    "run_reconcilers",
]
