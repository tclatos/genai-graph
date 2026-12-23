"""Unit tests for graph bundles, the partition topology and the Parquet lake."""

from __future__ import annotations

from pathlib import Path

import ladybug
import pytest

from genai_graph.kg.graph_bundle import GraphBundleManifest, export_graph_bundle, load_graph_bundle
from genai_graph.kg.topology import (
    GraphTopology,
    GraphTopologyConfig,
    SharedBundleRef,
    bind_partition,
    current_partition,
    normalize_partition,
    open_connection,
    read_graph_meta,
    use_partition,
)

pytestmark = pytest.mark.integration


def _rows(conn: ladybug.Connection, query: str) -> list[list[object]]:
    result = conn.execute(query)
    out = []
    while result.has_next():
        out.append(result.get_next())
    return out


def _seed_reference(path: Path, offerings: list[str]) -> None:
    with open_connection(path) as conn:
        conn.execute("CREATE NODE TABLE Offering(id STRING, name STRING, vec FLOAT[2], PRIMARY KEY(id))")
        conn.execute("CREATE NODE TABLE Unit(id STRING, PRIMARY KEY(id))")
        conn.execute("CREATE REL TABLE MAPS_TO(FROM Offering TO Unit, weight DOUBLE)")
        conn.execute("CREATE (:Unit {id: 'u1'})")
        for off in offerings:
            conn.execute(f"CREATE (:Offering {{id: '{off}', name: 'n-{off}', vec: [1.0, 2.0]}})")
            conn.execute(
                f"MATCH (o:Offering {{id: '{off}'}}), (u:Unit {{id: 'u1'}}) CREATE (o)-[:MAPS_TO {{weight: 0.5}}]->(u)"
            )


@pytest.fixture
def topology(tmp_path: Path) -> GraphTopology:
    cfg = GraphTopologyConfig(
        mode="per_partition",
        partition_root=str(tmp_path / "parts"),
        reference_root=str(tmp_path / "ref"),
        single_db=str(tmp_path / "single.lbdb"),
        shared=[SharedBundleRef(name="catalog", version="v1")],
    )
    topo = GraphTopology(cfg)
    src = tmp_path / "src_v1.lbdb"
    _seed_reference(src, ["o1", "o2"])
    with open_connection(src, read_only=True) as conn:
        topo.publish_reference(conn, "catalog", "v1", node_tables=["Offering", "Unit"])
    return topo


def _add_deal(topo: GraphTopology, partition: str, offering: str) -> None:
    with open_connection(topo.db_path(partition)) as conn:
        conn.execute("CREATE NODE TABLE IF NOT EXISTS Item(id STRING, PRIMARY KEY(id))")
        conn.execute("CREATE NODE TABLE IF NOT EXISTS Doc(hash STRING, PRIMARY KEY(hash))")
        conn.execute("CREATE REL TABLE IF NOT EXISTS REQUESTS(FROM Item TO Offering)")
        conn.execute(f"CREATE (:Item {{id: '{partition}_i1'}})")
        conn.execute("MERGE (:Doc {hash: 'shared-doc'})")
        conn.execute(
            f"MATCH (i:Item {{id: '{partition}_i1'}}), (o:Offering {{id: '{offering}'}}) CREATE (i)-[:REQUESTS]->(o)"
        )


def test_bundle_roundtrip_preserves_rows_and_arrays(tmp_path: Path) -> None:
    src = tmp_path / "src.lbdb"
    _seed_reference(src, ["o1", "o2"])
    with open_connection(src, read_only=True) as conn:
        manifest = export_graph_bundle(conn, tmp_path / "b", kind="reference", name="c", version="1")
    assert {t.name: t.rows for t in manifest.node_tables} == {"Offering": 2, "Unit": 1}
    with open_connection(tmp_path / "dst.lbdb") as conn:
        load_graph_bundle(conn, tmp_path / "b")
        rows = _rows(conn, "MATCH (o:Offering)-[r:MAPS_TO]->(u:Unit) RETURN o.id, o.vec, r.weight ORDER BY o.id")
    assert rows == [["o1", [1.0, 2.0], 0.5], ["o2", [1.0, 2.0], 0.5]]


def test_merge_load_is_idempotent(tmp_path: Path) -> None:
    src = tmp_path / "src.lbdb"
    _seed_reference(src, ["o1"])
    with open_connection(src, read_only=True) as conn:
        export_graph_bundle(conn, tmp_path / "b", kind="reference", name="c", version="1")
    with open_connection(tmp_path / "dst.lbdb") as conn:
        load_graph_bundle(conn, tmp_path / "b")
        load_graph_bundle(conn, tmp_path / "b", mode="merge")
        assert _rows(conn, "MATCH ()-[r:MAPS_TO]->() RETURN count(r)") == [[1]]


def test_new_partition_gets_pinned_reference(topology: GraphTopology) -> None:
    with use_partition("Network Rail"):
        path = topology.db_path()
    assert path == topology.partition_root / "network_rail" / "graph.lbdb"
    with open_connection(path, read_only=True) as conn:
        meta = read_graph_meta(conn)
        assert _rows(conn, "MATCH (o:Offering) RETURN count(o)") == [[2]]
    assert meta is not None and meta.reference_versions == {"catalog": "v1"}


def test_partition_less_calls_use_reference_db(topology: GraphTopology) -> None:
    assert current_partition() is None
    assert topology.db_path() == topology.reference_db


def test_upgrade_reference_drops_removed_shared_nodes(topology: GraphTopology, tmp_path: Path) -> None:
    _add_deal(topology, "alko", "o2")
    src = tmp_path / "src_v2.lbdb"
    _seed_reference(src, ["o1", "o3"])
    with open_connection(src, read_only=True) as conn:
        topology.publish_reference(conn, "catalog", "v2", node_tables=["Offering", "Unit"])

    report = topology.upgrade_reference("alko", "catalog", "v2")

    assert (report.from_version, report.to_version) == ("v1", "v2")
    assert report.removed_nodes == {"Offering": 1}
    assert (report.cross_edges_before, report.cross_edges_after) == (1, 0)
    assert topology.pinned_versions("alko") == {"catalog": "v2"}


def test_assemble_single_merges_partitions_and_shared_rows(topology: GraphTopology) -> None:
    _add_deal(topology, "alko", "o1")
    _add_deal(topology, "kesko", "o2")

    report = topology.assemble_single()

    assert report.partitions == ["alko", "kesko"]
    with open_connection(topology.single_db, read_only=True) as conn:
        assert _rows(conn, "MATCH (o:Offering) RETURN count(o)") == [[2]]
        assert _rows(conn, "MATCH (d:Doc) RETURN count(d)") == [[1]]
        assert _rows(conn, "MATCH (:Item)-[r:REQUESTS]->(:Offering) RETURN count(r)") == [[2]]


def test_lake_unions_partitions_with_partition_column(topology: GraphTopology) -> None:
    _add_deal(topology, "alko", "o1")
    _add_deal(topology, "kesko", "o2")
    for part in ("alko", "kesko"):
        topology.export_partition(part)

    lake = topology.lake()

    rows = lake.sql('SELECT r.partition, o.name FROM REQUESTS r JOIN Offering o ON r."to" = o.id ORDER BY 1').fetchall()
    assert rows == [("alko", "n-o1"), ("kesko", "n-o2")]


def test_partition_bundle_excludes_shared_tables(topology: GraphTopology) -> None:
    _add_deal(topology, "alko", "o1")
    manifest = topology.export_partition("alko")
    assert manifest.node_table_names == {"Item", "Doc"}
    assert GraphBundleManifest.read(topology.partition_bundle_dir("alko")).rel_tables[0].name == "REQUESTS"


@pytest.mark.parametrize(("raw", "expected"), [("Network Rail", "network_rail"), ("opportunity=Alko", "alko")])
def test_normalize_partition(raw: str, expected: str) -> None:
    assert normalize_partition(raw) == expected


def test_bind_partition_binds_named_argument() -> None:
    @bind_partition("opportunity")
    def run(opportunity: str) -> str | None:
        return current_partition()

    assert run("Network Rail") == "network_rail"
    assert current_partition() is None


def test_bind_partition_ignores_paths() -> None:
    @bind_partition("opportunity")
    def run(opportunity: str) -> str | None:
        return current_partition()

    assert run("/tmp/deal.zip") is None


def test_upgrade_ignores_edges_from_other_shared_bundles(topology: GraphTopology, tmp_path: Path) -> None:
    rules_src = tmp_path / "rules.lbdb"
    _seed_reference(rules_src, ["o1", "o2"])
    with open_connection(rules_src) as conn:
        conn.execute("CREATE NODE TABLE Rule(id STRING, PRIMARY KEY(id))")
        conn.execute("CREATE REL TABLE APPLIES_TO(FROM Rule TO Offering)")
        conn.execute("CREATE (:Rule {id: 'r1'})")
        conn.execute("MATCH (r:Rule), (o:Offering {id: 'o1'}) CREATE (r)-[:APPLIES_TO]->(o)")
    topology.config.shared.append(
        SharedBundleRef(name="rules", version="r1", node_tables=["Rule"], rel_targets=["Offering"])
    )
    with open_connection(rules_src, read_only=True) as conn:
        topology.publish_configured(conn, "rules", "r1")
    _add_deal(topology, "alko", "o1")

    report = topology.upgrade_reference("alko", "catalog", "v1")

    assert (report.cross_edges_before, report.cross_edges_after) == (1, 1)
