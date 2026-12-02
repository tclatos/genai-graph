"""Tests for LinkMLGraphFactory.transform_specs (Stage 2a linkml-map transformation)."""

from __future__ import annotations

import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from genai_graph.kg.backend import create_in_memory_backend

pytest.importorskip("linkml")
pytest.importorskip("linkml_map")

from genai_graph.kg.factories.linkml_factory import IngestContext, LinkMLGraphFactory

CANONICAL_YAML = """
id: https://example.org/canonical_kg
name: canonical_kg
imports:
  - linkml:types
default_prefix: ex
default_range: string
prefixes:
  ex: https://example.org/canonical_kg/

enums:
  CanonicalTrackType:
    permissible_values:
      MAIN_TRACK:
      SERVICE_TRACK:

classes:
  CanonicalAsset:
    annotations:
      kg_key_from: id
      kg_name_from: name
    attributes:
      id:
        identifier: true
        required: true
      name:
        required: true
      km_post:
        range: float
      track_type:
        range: CanonicalTrackType
      site: {}

  CanonicalView:
    tree_root: true
    attributes:
      assets:
        range: CanonicalAsset
        multivalued: true
        inlined_as_list: true
"""

LEGACY_YAML = """
id: https://example.org/legacy_shapes
name: legacy_shapes
imports:
  - linkml:types
default_prefix: lg
default_range: string
prefixes:
  lg: https://example.org/legacy_shapes/

enums:
  LegacyTrackType:
    permissible_values:
      VOIE_PRINCIPALE:
      VOIE_DE_SERVICE:

classes:
  LegacyDiagramElement:
    attributes:
      signal_name:
        required: true
      longueur_m:
        range: float
      type_enum:
        range: LegacyTrackType

  LegacyDiagramPayload:
    attributes:
      statut: {}
      elements:
        range: LegacyDiagramElement
        multivalued: true
        inlined_as_list: true
"""

SPEC_YAML = """
source_schema:
  name: legacy_shapes
  source_file: legacy.yaml
target_schema:
  name: canonical_kg
  source_file: canonical.yaml

class_derivations:
  CanonicalView:
    populated_from: LegacyDiagramPayload
    filter_rows: "{statut} == 'ACTIF'"
    slot_derivations:
      assets:
        populated_from: elements

  # Element derivations for inlined lists must be top-level: the runtime
  # dispatches list items through _map_value_by_range, which looks derivations
  # up by populated_from among top-level class_derivations only.
  CanonicalAsset:
    populated_from: LegacyDiagramElement
    slot_derivations:
      id:
        expr: "upper(slugify({signal_name}))"
      name:
        populated_from: signal_name
      km_post:
        populated_from: longueur_m
        unit_conversion:
          source_unit: m
          target_unit: km
      track_type:
        populated_from: type_enum
      site:
        expr: "ctx('site_nom')"

enum_derivations:
  CanonicalTrackType:
    populated_from: LegacyTrackType
    permissible_value_derivations:
      MAIN_TRACK:
        populated_from: VOIE_PRINCIPALE
      SERVICE_TRACK:
        populated_from: VOIE_DE_SERVICE
"""


@dataclass
class _Project:
    dir: Path
    canonical: Path
    legacy: Path
    spec: Path
    gen_canonical: types.ModuleType
    gen_legacy: types.ModuleType


def _gen_module(schema_path: Path, name: str) -> types.ModuleType:
    from genai_tk.extra.structured.linkml_contract import LinkMLContract

    mod = types.ModuleType(name)
    code = LinkMLContract(schema_path).generate_pydantic_code()
    exec(compile(code, f"<{name}>", "exec"), mod.__dict__)
    return mod


@pytest.fixture
def project(tmp_path: Path) -> _Project:
    canonical = tmp_path / "canonical.yaml"
    canonical.write_text(CANONICAL_YAML.strip() + "\n", encoding="utf-8")
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(LEGACY_YAML.strip() + "\n", encoding="utf-8")
    spec = tmp_path / "transform.yaml"
    spec.write_text(SPEC_YAML.strip() + "\n", encoding="utf-8")
    return _Project(
        dir=tmp_path,
        canonical=canonical,
        legacy=legacy,
        spec=spec,
        gen_canonical=_gen_module(canonical, "_test_canonical_gen"),
        gen_legacy=_gen_module(legacy, "_test_legacy_gen"),
    )


def _make_factory(project: _Project, spec_path: Path | None = None, **overrides: object) -> LinkMLGraphFactory:
    params: dict = {
        "schema_paths": [project.canonical],
        "generated_modules": {"canonical_kg": project.gen_canonical},
        "compute_embeddings": False,
        "transform_specs": {"LegacyDiagramPayload": spec_path or project.spec},
    }
    params.update(overrides)
    return LinkMLGraphFactory(**params)


def _payload(project: _Project, *, statut: str = "ACTIF", longueur_m: float = 81200.0) -> object:
    gen = project.gen_legacy
    return gen.LegacyDiagramPayload(
        statut=statut,
        elements=[
            gen.LegacyDiagramElement(
                signal_name="Signal 68/07",
                longueur_m=longueur_m,
                type_enum=gen.LegacyTrackType.VOIE_PRINCIPALE,
            ),
            gen.LegacyDiagramElement(signal_name="Signal 12", longueur_m=1500.0, type_enum="VOIE_DE_SERVICE"),
        ],
    )


def test_legacy_payload_transforms_into_canonical_view(project: _Project) -> None:
    backend = create_in_memory_backend()
    factory = _make_factory(project)

    res = factory.ingest_models(backend, [_payload(project)], context=IngestContext(site_nom="DREUX"))

    assert not [w for w in res.warnings if "[transform]" in w], res.warnings
    assert res.node_counts.get("CanonicalAsset") == 2

    df = backend.execute_get_as_df(
        "MATCH (a:CanonicalAsset) RETURN a.id AS id, a.name AS name, a.km_post AS km, "
        "a.track_type AS tt, a.site AS site ORDER BY a.id",
        union=False,
    )
    assert len(df) == 2
    by_id = {row["id"]: row for _, row in df.iterrows()}
    main = next(row for rid, row in by_id.items() if "68" in rid)
    service = next(row for rid, row in by_id.items() if "12" in rid)
    assert main["name"] == "Signal 68/07"
    assert float(main["km"]) == pytest.approx(81.2)
    assert main["tt"] == "MAIN_TRACK"
    assert float(service["km"]) == pytest.approx(1.5)
    assert service["tt"] == "SERVICE_TRACK"
    assert main["site"] == "DREUX"
    assert service["site"] == "DREUX"


def test_transform_failure_keeps_original_envelope_with_warning(project: _Project) -> None:
    broken_spec = project.dir / "broken.yaml"
    broken_spec.write_text(
        SPEC_YAML.replace("populated_from: signal_name", "populated_from: signal_nam"),
        encoding="utf-8",
    )
    backend = create_in_memory_backend()
    factory = _make_factory(project, spec_path=broken_spec)

    res = factory.ingest_models(backend, [_payload(project)], context=IngestContext(site_nom="DREUX"))

    assert any("[transform]" in w for w in res.warnings), res.warnings
    assert any("Unrecognized envelope class" in w for w in res.warnings), res.warnings
    assert res.node_counts.get("CanonicalAsset") in (None, 0)


def test_filter_rows_drops_record(project: _Project) -> None:
    backend = create_in_memory_backend()
    factory = _make_factory(project)

    res = factory.ingest_models(backend, [_payload(project, statut="OBSOLETE")])

    assert res.records_processed == 0
    assert any("filtered out" in w for w in res.warnings), res.warnings
    assert res.total_nodes == 0


def test_envelope_without_spec_passes_through(project: _Project) -> None:
    factory = _make_factory(project)
    view = project.gen_canonical.CanonicalView(
        assets=[project.gen_canonical.CanonicalAsset(id="a1", name="Asset 1", km_post=1.0, track_type="MAIN_TRACK")],
    )
    env = factory.wrap_models([view])[0]

    warnings: list[str] = []
    out = factory.apply_transform_spec(env, warnings)

    assert out is env
    assert warnings == []


def test_config_fingerprint_tracks_spec_and_schema_changes(project: _Project) -> None:
    fp1 = _make_factory(project).config_fingerprint()

    project.spec.write_text(project.spec.read_text(encoding="utf-8") + "\n# touched\n", encoding="utf-8")
    fp2 = _make_factory(project).config_fingerprint()
    assert fp2 != fp1

    project.legacy.write_text(project.legacy.read_text(encoding="utf-8") + "\n# touched\n", encoding="utf-8")
    fp3 = _make_factory(project).config_fingerprint()
    assert fp3 != fp2


def test_raw_json_file_and_dict_payload_transform_without_source_pydantic_codegen(project: _Project) -> None:
    import json

    data_dir = project.dir / "raw_inputs"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_dict = {
        "statut": "ACTIF",
        "elements": [
            {"signal_name": "Signal 68/07", "longueur_m": 81200.0, "type_enum": "VOIE_PRINCIPALE"},
            {"signal_name": "Signal 12", "longueur_m": 1500.0, "type_enum": "VOIE_DE_SERVICE"},
        ],
    }
    (data_dir / "legacy_01.json").write_text(json.dumps(raw_dict), encoding="utf-8")

    # 1. File-discovered ingestion (ingest_into_backend) with zero generated source module registered
    backend_file = create_in_memory_backend()
    factory = _make_factory(project, data_root=str(data_dir))
    res_file = factory.ingest_into_backend(backend_file, context=IngestContext(site_nom="DREUX"))
    assert not [w for w in res_file.warnings if "[transform]" in w], res_file.warnings
    assert res_file.node_counts.get("CanonicalAsset") == 2

    # 2. Direct dict ingestion via ingest_models
    backend_dict = create_in_memory_backend()
    res_dict = factory.ingest_models(backend_dict, [raw_dict], context=IngestContext(site_nom="CHARTRES"))
    assert res_dict.node_counts.get("CanonicalAsset") == 2
    df = backend_dict.execute_get_as_df("MATCH (a:CanonicalAsset) RETURN DISTINCT a.site AS s", union=False)
    assert df["s"].tolist() == ["CHARTRES"]

