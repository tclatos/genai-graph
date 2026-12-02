"""Declarative registry reconciler materializing epistemic resolution links.

Resolves observation nodes (e.g. unresolved extraction mentions) against one or
more authoritative registry tables using normalized (case/accent/punctuation
insensitive) field matching:

* a unique registry entity match writes a `RESOLVED_AS` edge,
* multiple distinct matches write scored `CANDIDATE_RESOLUTION` edges for review,
* an optional status column on the observation node records the outcome.

Example:
    ```python
    from genai_graph.kg.reconcile import (
        MatchField,
        RegistryPair,
        RegistryReconciler,
        RegistryReconcilerConfig,
    )

    reconciler = RegistryReconciler(
        config=RegistryReconcilerConfig(
            pairs=[
                RegistryPair(
                    observation_label="UnresolvedObservation",
                    registry_labels=["RegistryItem"],
                    match_fields=[MatchField(observation_field="label", registry_field="identifiant")],
                    status_field="resolution_status",
                )
            ]
        )
    )
    metrics = reconciler.reconcile(backend, result)
    ```
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from genai_graph.kg.backend import KgBackend
    from genai_graph.kg.factories.linkml_factory import LinkMLIngestResult

RESOLUTION_EDGE_COLUMNS = "label STRING, matched_on STRING, method STRING, score DOUBLE"

_METRIC_KEYS = ("checked", "resolved", "ambiguous", "unmatched", "resolved_edges", "candidate_edges")


def _is_null_scalar(value: Any) -> bool:
    """Return True for None and IEEE NaN scalars produced by pandas DataFrames."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def extract_string_values(value: Any) -> list[str]:
    """Extract non-empty stripped strings from a scalar, list, tuple, or array cell."""
    if _is_null_scalar(value):
        return []
    if isinstance(value, (list, tuple, set)):
        items = list(value)
    elif hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        converted = value.tolist()
        items = converted if isinstance(converted, list) else [converted]
    else:
        items = [value]
    out: list[str] = []
    for item in items:
        if _is_null_scalar(item):
            continue
        s = str(item).strip()
        if s:
            out.append(s)
    return out


def normalize_match_value(value: Any) -> str:
    """Fold case and accents and reduce punctuation/underscores to single spaces for matching."""
    if _is_null_scalar(value):
        return ""
    text = unicodedata.normalize("NFD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"[\s_]+", " ", text).strip()
    return text.casefold()


class MatchField(BaseModel):
    """One observation/registry field pair used for normalized matching."""

    observation_field: str
    registry_field: str
    weight: float = 1.0


class RegistryPair(BaseModel):
    """Declarative (observation label -> registry labels) reconciliation rule."""

    observation_label: str
    registry_labels: list[str]
    observation_pk: str = "id"
    registry_pk: str = "id"
    match_fields: list[MatchField]
    observation_where: str | None = None
    registry_where: str | None = None
    resolved_rel: str = "RESOLVED_AS"
    candidate_rel: str = "CANDIDATE_RESOLUTION"
    status_field: str | None = None
    method: str = "REGISTRY_EXACT"

    @property
    def key(self) -> str:
        """Stable metrics key for this pair."""
        return f"{self.observation_label}->{'+'.join(self.registry_labels)}"


class RegistryReconcilerConfig(BaseModel):
    """Declarative configuration for registry-based reconciliation."""

    kind: Literal["registry"] = "registry"
    name: str = "registry"
    pairs: list[RegistryPair] = Field(default_factory=list)


class RegistryReconciler(BaseModel):
    """Deterministic reconciler writing RESOLVED_AS / CANDIDATE_RESOLUTION edges."""

    config: RegistryReconcilerConfig

    @property
    def name(self) -> str:
        return self.config.name

    def reconcile(self, backend: KgBackend, result: LinkMLIngestResult) -> dict[str, Any]:
        """Match observation nodes against registry tables and write resolution links.

        Args:
            backend: Connected graph backend holding both observation and registry tables.
            result: Ingest result of the current pipeline run (unused; the reconciler
                operates on the persisted graph).

        Returns:
            Metrics namespaced under the reconciler name, with per-pair breakdowns
            and aggregated checked/resolved/ambiguous/unmatched counters.
        """
        self._ensure_rel_tables(backend)
        pair_metrics: dict[str, Any] = {}
        totals: dict[str, int] = dict.fromkeys(_METRIC_KEYS, 0)
        for pair in self.config.pairs:
            metrics = self._reconcile_pair(backend, pair)
            pair_metrics[pair.key] = metrics
            for k in _METRIC_KEYS:
                totals[k] += int(metrics.get(k, 0))
        return {self.name: {"pairs": pair_metrics, **totals}}

    def _ensure_rel_tables(self, backend: KgBackend) -> None:
        combos: dict[str, set[tuple[str, str]]] = {}
        for pair in self.config.pairs:
            for reg_label in pair.registry_labels:
                combos.setdefault(pair.resolved_rel, set()).add((pair.observation_label, reg_label))
                combos.setdefault(pair.candidate_rel, set()).add((pair.observation_label, reg_label))
        for rel_name, endpoints in sorted(combos.items()):
            from_to = ", ".join(f"FROM {obs} TO {reg}" for obs, reg in sorted(endpoints))
            stmt = f"CREATE REL TABLE IF NOT EXISTS {rel_name}({from_to}, {RESOLUTION_EDGE_COLUMNS})"
            try:
                backend.execute(stmt)
            except Exception as exc:
                logger.debug(f"RegistryReconciler DDL skipped for {rel_name}: {exc}")

    def _reconcile_pair(self, backend: KgBackend, pair: RegistryPair) -> dict[str, Any]:
        metrics: dict[str, Any] = dict.fromkeys(_METRIC_KEYS, 0)
        index = self._load_registry_index(backend, pair)
        if index is None:
            metrics["error"] = "registry_load_failed"
            return metrics
        rows = self._load_observations(backend, pair)
        if rows is None:
            metrics["error"] = "observation_load_failed"
            return metrics

        for row in rows:
            obs_pks = extract_string_values(row.get("pk"))
            if not obs_pks:
                continue
            obs_pk = obs_pks[0]
            metrics["checked"] += 1
            fallback_label = next(
                (
                    vals[0]
                    for i in range(len(pair.match_fields))
                    if (vals := extract_string_values(row.get(f"obs_{i}")))
                ),
                "",
            )
            matches = self._match_row(row, index, pair)
            if not matches:
                metrics["unmatched"] += 1
                self._set_status(backend, pair, obs_pk, "UNMATCHED")
                continue
            if len(matches) == 1:
                (reg_label, reg_pk), (score, matched_on, matched_label) = next(iter(matches.items()))
                metrics["resolved"] += 1
                if self._write_edge(
                    backend,
                    pair,
                    pair.resolved_rel,
                    obs_pk,
                    reg_label,
                    reg_pk,
                    matched_label or fallback_label,
                    score,
                    matched_on,
                    pair.method,
                ):
                    metrics["resolved_edges"] += 1
                self._set_status(backend, pair, obs_pk, "RESOLVED")
            else:
                metrics["ambiguous"] += 1
                for (reg_label, reg_pk), (score, matched_on, matched_label) in sorted(matches.items()):
                    if self._write_edge(
                        backend,
                        pair,
                        pair.candidate_rel,
                        obs_pk,
                        reg_label,
                        reg_pk,
                        matched_label or fallback_label,
                        score,
                        matched_on,
                        "REGISTRY_CANDIDATE",
                    ):
                        metrics["candidate_edges"] += 1
                self._set_status(backend, pair, obs_pk, "AMBIGUOUS")
        return metrics

    def _load_registry_index(
        self, backend: KgBackend, pair: RegistryPair
    ) -> dict[str, list[tuple[str, str, float, str]]] | None:
        selects = ", ".join(f"r.{mf.registry_field} AS reg_{i}" for i, mf in enumerate(pair.match_fields))
        where_clause = f" WHERE {pair.registry_where}" if pair.registry_where else ""
        index: dict[str, list[tuple[str, str, float, str]]] = {}
        for reg_label in pair.registry_labels:
            query = (
                f"MATCH (r:{reg_label}){where_clause} "
                f"RETURN r.{pair.registry_pk} AS pk, {selects} ORDER BY r.{pair.registry_pk}"
            )
            try:
                df = backend.execute_get_as_df(query, union=False)
            except Exception as exc:
                logger.warning(f"RegistryReconciler: registry load failed for {reg_label}: {exc}")
                return None
            if df is None or df.empty:
                continue
            for _, row in df.iterrows():
                pks = extract_string_values(row.get("pk"))
                if not pks:
                    continue
                pk = pks[0]
                for i, mf in enumerate(pair.match_fields):
                    for raw_val in extract_string_values(row.get(f"reg_{i}")):
                        key = normalize_match_value(raw_val)
                        if not key:
                            continue
                        entry = (reg_label, pk, mf.weight, mf.registry_field)
                        bucket = index.setdefault(key, [])
                        if entry not in bucket:
                            bucket.append(entry)
        return index

    def _load_observations(self, backend: KgBackend, pair: RegistryPair) -> list[dict[str, Any]] | None:
        selects = ", ".join(f"o.{mf.observation_field} AS obs_{i}" for i, mf in enumerate(pair.match_fields))
        where_clause = f" WHERE {pair.observation_where}" if pair.observation_where else ""
        query = (
            f"MATCH (o:{pair.observation_label}){where_clause} RETURN o.{pair.observation_pk} AS pk, {selects} "
            f"ORDER BY o.{pair.observation_pk}"
        )
        try:
            df = backend.execute_get_as_df(query, union=False)
        except Exception as exc:
            logger.warning(f"RegistryReconciler: observation load failed for {pair.observation_label}: {exc}")
            return None
        if df is None or df.empty:
            return []
        return df.to_dict("records")

    def _match_row(
        self,
        row: dict[str, Any],
        index: dict[str, list[tuple[str, str, float, str]]],
        pair: RegistryPair,
    ) -> dict[tuple[str, str], tuple[float, str, str]]:
        matches: dict[tuple[str, str], tuple[float, list[str], str]] = {}
        for i in range(len(pair.match_fields)):
            for raw_obs in extract_string_values(row.get(f"obs_{i}")):
                key = normalize_match_value(raw_obs)
                if not key:
                    continue
                for reg_label, reg_pk, weight, reg_field in index.get(key, []):
                    entity = (reg_label, reg_pk)
                    score, fields, first_lbl = matches.get(entity, (0.0, [], raw_obs))
                    score = max(score, weight)
                    if reg_field not in fields:
                        fields.append(reg_field)
                    matches[entity] = (score, fields, first_lbl)
        return {entity: (score, ",".join(fields), first_lbl) for entity, (score, fields, first_lbl) in matches.items()}

    def _write_edge(
        self,
        backend: KgBackend,
        pair: RegistryPair,
        rel_name: str,
        obs_pk: str,
        reg_label: str,
        reg_pk: str,
        label_value: str,
        score: float,
        matched_on: str,
        method: str,
    ) -> bool:
        query = (
            f"MATCH (o:{pair.observation_label} {{{pair.observation_pk}: $opk}}), "
            f"(t:{reg_label} {{{pair.registry_pk}: $tpk}}) "
            f"MERGE (o)-[r:{rel_name}]->(t) "
            "SET r.label = $label, r.matched_on = $matched_on, r.method = $method, r.score = $score"
        )
        try:
            backend.execute(
                query,
                {
                    "opk": obs_pk,
                    "tpk": reg_pk,
                    "label": label_value,
                    "matched_on": matched_on,
                    "method": method,
                    "score": float(score),
                },
            )
            return True
        except Exception as exc:
            logger.debug(f"RegistryReconciler: {rel_name} edge write failed {obs_pk}->{reg_pk}: {exc}")
            return False

    def _set_status(self, backend: KgBackend, pair: RegistryPair, obs_pk: str, status: str) -> None:
        if not pair.status_field:
            return
        query = (
            f"MATCH (o:{pair.observation_label} {{{pair.observation_pk}: $opk}}) SET o.{pair.status_field} = $status"
        )
        try:
            backend.execute(query, {"opk": obs_pk, "status": status})
        except Exception as exc:
            logger.debug(f"RegistryReconciler: status update failed for {obs_pk}: {exc}")
