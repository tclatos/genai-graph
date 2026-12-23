"""Tests for GraphCommands CLI (`cli graph display`, `cli graph schema`, `cli graph query`)."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import ladybug
import pytest
import typer
from typer.testing import CliRunner

from genai_graph.core.commands_graph import GraphCommands, resolve_graph_db_path
from genai_graph.kg.backend import LadybugBackend


class FakeExplorerProcess:
    def __init__(self, output: str, returncode: int) -> None:
        self.stdout = io.StringIO(output)
        self.returncode = returncode

    def wait(self) -> int:
        return self.returncode


def _cli_app() -> typer.Typer:
    app = typer.Typer()
    GraphCommands().register(app)
    return app


@pytest.fixture
def sample_graph_db(temp_db_path: str) -> str:
    backend = LadybugBackend()
    backend.connect(temp_db_path)
    backend.execute("CREATE NODE TABLE Item(id INT64, title STRING, PRIMARY KEY(id))")
    backend.execute("CREATE (i:Item {id: 1, title: 'Test Item'})")
    backend.close()
    return temp_db_path


def test_graph_commands_description() -> None:
    cmd = GraphCommands()
    name, desc = cmd.get_description()
    assert name == "graph"
    assert "Graph database" in desc


def test_resolve_graph_db_path_explicit() -> None:
    path = resolve_graph_db_path("/custom/path/db.db")
    assert path == "/custom/path/db.db"


def test_cli_graph_info_counts(temp_db_path: str) -> None:
    backend = LadybugBackend()
    backend.connect(temp_db_path)
    backend.execute("CREATE NODE TABLE `Odd Name`(id INT64, PRIMARY KEY(id))")
    backend.execute("CREATE NODE TABLE Other(id INT64, PRIMARY KEY(id))")
    backend.execute("CREATE REL TABLE Links(FROM `Odd Name` TO Other)")
    backend.execute("CREATE (a:`Odd Name` {id: 1})-[:Links]->(b:Other {id: 2})")
    backend.close()

    result = CliRunner().invoke(_cli_app(), ["graph", "info", "--db", temp_db_path])

    assert result.exit_code == 0, result.output
    assert str(Path(temp_db_path).resolve()) in result.output
    assert "Nodes: 2 (2 types)" in result.output
    assert "Relationships: 1 (1 types)" in result.output
    assert "Odd Name" in result.output
    assert "Links" in result.output


def test_cli_graph_info_empty(sample_graph_db: str) -> None:
    result = CliRunner().invoke(_cli_app(), ["graph", "info", "--db", sample_graph_db])

    assert result.exit_code == 0, result.output
    assert "Relationships: 0 (0 types)" in result.output


@pytest.mark.parametrize("command", ["info", "explorer"])
def test_cli_graph_new_commands_missing_db(command: str, tmp_path: Path) -> None:
    result = CliRunner().invoke(_cli_app(), ["graph", command, "--db", str(tmp_path / "missing")])

    assert result.exit_code == 1
    assert "Graph database not found" in result.output


def test_cli_graph_info_locked_database(sample_graph_db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(ladybug, "Database", locked)
    result = CliRunner().invoke(_cli_app(), ["graph", "info", "--db", sample_graph_db])

    assert result.exit_code == 1
    assert "database is locked" in result.output
    assert "process holding the database lock" in result.output


@pytest.mark.parametrize("read_only", [True, False])
def test_cli_graph_explorer_command(sample_graph_db: str, monkeypatch: pytest.MonkeyPatch, read_only: bool) -> None:
    commands: list[list[str]] = []

    def fake_popen(command: list[str], **kwargs: object) -> FakeExplorerProcess:
        commands.append(command)
        return FakeExplorerProcess("Deployed server started on port: 8000\n", 0)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    args = ["graph", "explorer", "--db", sample_graph_db, "--port", "8765", "--image", "example/explorer:dev"]
    if read_only:
        args.append("--read-only")
    result = CliRunner().invoke(_cli_app(), args)

    assert result.exit_code == 0, result.output
    path = Path(sample_graph_db).resolve()
    assert commands == [
        [
            "docker",
            "run",
            "--rm",
            "-p",
            "127.0.0.1:8765:8000",
            "--mount",
            f"type=bind,source={path.parent},target=/database",
            "-e",
            f"LBUG_FILE={path.name}",
            *(["-e", "MODE=READ_ONLY"] if read_only else []),
            "example/explorer:dev",
        ]
    ]


@pytest.mark.parametrize("failure", ["missing", "exit", "startup"])
def test_cli_graph_explorer_docker_failure(sample_graph_db: str, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    def fake_popen(command: list[str], **kwargs: object) -> FakeExplorerProcess:
        if failure == "missing":
            raise FileNotFoundError("docker")
        return FakeExplorerProcess("Error getting version of Lbug: incompatible database\n", int(failure == "exit"))

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    result = CliRunner().invoke(_cli_app(), ["graph", "explorer", "--db", sample_graph_db])

    assert result.exit_code == 1
    assert ("Docker was not found" if failure == "missing" else "database lock") in result.output


def test_cli_graph_display(sample_graph_db: str, tmp_path: Path) -> None:
    runner = CliRunner()
    app = _cli_app()
    out_html = tmp_path / "viz.html"

    result = runner.invoke(
        app,
        [
            "graph",
            "display",
            "--db",
            sample_graph_db,
            "--output",
            str(out_html),
            "--no-browser",
        ],
    )
    assert result.exit_code == 0
    assert out_html.exists()
    assert len(out_html.read_text(encoding="utf-8")) > 1000
    assert "HTML graph visualization created" in result.output


def test_cli_graph_query_batch(sample_graph_db: str) -> None:
    runner = CliRunner()
    app = _cli_app()

    result = runner.invoke(
        app,
        [
            "graph",
            "query",
            "--db",
            sample_graph_db,
            "-q",
            "MATCH (i:Item) RETURN i.title",
            "--batch",
        ],
    )
    assert result.exit_code == 0
    assert "Test Item" in result.output
    assert "1 rows" in result.output


def test_cli_graph_query_batch_missing_query(sample_graph_db: str) -> None:
    runner = CliRunner()
    app = _cli_app()

    result = runner.invoke(
        app,
        [
            "graph",
            "query",
            "--db",
            sample_graph_db,
            "--batch",
        ],
    )
    assert result.exit_code == 1
    assert "--query is required" in result.output


def test_cli_graph_missing_db() -> None:
    runner = CliRunner()
    app = _cli_app()

    result = runner.invoke(
        app,
        [
            "graph",
            "display",
            "--db",
            "/nonexistent/db_path_12345.db",
            "--no-browser",
        ],
    )
    assert result.exit_code == 1
    assert "Graph database not found" in result.output


def test_cli_graph_schema(sample_graph_db: str, tmp_path: Path) -> None:
    runner = CliRunner()
    app = _cli_app()
    out_html = tmp_path / "schema.html"

    result = runner.invoke(
        app,
        [
            "graph",
            "schema",
            "--db",
            sample_graph_db,
            "--output",
            str(out_html),
            "--no-browser",
        ],
    )
    assert result.exit_code == 0
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert len(content) > 1000
    assert "Item" in content
    assert "HTML schema visualization created" in result.output


def test_cli_graph_schema_with_relationships(temp_db_path: str, tmp_path: Path) -> None:
    backend = LadybugBackend()
    backend.connect(temp_db_path)
    backend.execute("CREATE NODE TABLE Document(id INT64, title STRING, PRIMARY KEY(id))")
    backend.execute("CREATE NODE TABLE Section(id INT64, heading STRING, PRIMARY KEY(id))")
    backend.execute("CREATE REL TABLE HAS_SECTION(FROM Document TO Section, position INT64)")
    backend.close()

    runner = CliRunner()
    app = _cli_app()
    out_html = tmp_path / "doc_schema.html"

    result = runner.invoke(
        app,
        [
            "graph",
            "schema",
            "--db",
            temp_db_path,
            "--output",
            str(out_html),
            "--no-browser",
        ],
    )
    assert result.exit_code == 0
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "Document" in content
    assert "Section" in content
    assert "HAS_SECTION" in content
    assert "HTML schema visualization created" in result.output


def test_cli_graph_schema_from_json(tmp_path: Path) -> None:
    schema_json = tmp_path / "custom_schema.json"
    schema_data = {
        "meta": {"format": "genai_graph.resolved_schema", "format_version": 1, "graphs": ["custom"]},
        "nodes": [
            {
                "id": "Entity",
                "label": "Entity",
                "description": "An entity",
                "primary_key": "id",
                "name_from": "id",
                "index_fields": ["id"],
                "fields": [
                    {
                        "name": "id",
                        "type_human": "STRING",
                        "type_ladybug": "STRING",
                        "type_kuzu": "STRING",
                        "description": "",
                        "indexed": True,
                        "embedded": False,
                    }
                ],
            }
        ],
        "links": [],
        "vector_indexes": [],
    }
    schema_json.write_text(json.dumps(schema_data), encoding="utf-8")

    runner = CliRunner()
    app = _cli_app()
    out_html = tmp_path / "json_schema.html"

    result = runner.invoke(
        app,
        [
            "graph",
            "schema",
            "--db",
            str(schema_json),
            "--output",
            str(out_html),
            "--no-browser",
        ],
    )
    assert result.exit_code == 0
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "Entity" in content
    assert "HTML schema visualization created" in result.output


def test_cli_graph_schema_missing_db() -> None:
    runner = CliRunner()
    app = _cli_app()

    result = runner.invoke(
        app,
        [
            "graph",
            "schema",
            "--db",
            "/nonexistent/db_path_schema_12345.db",
            "--no-browser",
        ],
    )
    assert result.exit_code == 1
    assert "Graph database not found" in result.output
