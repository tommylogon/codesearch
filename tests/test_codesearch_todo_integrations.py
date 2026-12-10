import asyncio
import json
import sqlite3
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from codesearch import config, db, embedder, gap_reporter, indexer, interpreter
from codesearch.search import Searcher


def test_mcp_search_reports_partial_index_failures(monkeypatch):
    from codesearch import mcp_server

    monkeypatch.setattr(mcp_server.registry, "all_entries", lambda **_: {"working": True, "offline": True})

    async def run_index(tool_name, index, callback, **kwargs):
        if index == "offline":
            raise OSError("index unavailable")
        return {"total_matched": 1, "results": [{"id": 1, "file": "one.py", "score": 1.0}],
                "media_coverage": {"image": {"indexed": 2, "embedded": 1}}}

    monkeypatch.setattr(mcp_server, "_call_index_async", run_index)
    search_code = getattr(mcp_server.search_code, "fn", mcp_server.search_code)
    output = asyncio.run(search_code(query="example"))
    assert output["results"][0]["index"] == "working"
    assert output["indexes"]["offline"]["error"] == "index unavailable"
    assert output["indexes"]["working"]["media_coverage"]["image"]["embedded"] == 1


def test_interpreted_sidecar_preserves_raw_recall_and_tracks_source_changes(tmp_path):
    path = tmp_path / "notes.txt"
    original = "Exact verbatim marker\nThe bridge is closed."
    path.write_text(original, encoding="utf-8")
    sidecar = interpreter.sidecar_path(tmp_path, path.name)
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({
        "source_hash": interpreter.source_hash(original), "schema_version": interpreter.SCHEMA_VERSION,
        "model": "test", "payload": {"sections": [{
            "title": "Travel", "content": "Crossing unavailable", "kind": "topic",
            "tags": ["travel"], "source_lines": [2, 2],
        }]},
    }), encoding="utf-8")
    with db.connect(":memory:") as conn:
        indexer.index(conn, root=tmp_path)
        searcher = Searcher(conn)
        assert searcher.search("verbatim marker", semantic=False)
        assert searcher.search("Crossing unavailable", semantic=False)[0]["line_start"] == 2
        path.write_text("Bridge reopened", encoding="utf-8")
        report = indexer.index(conn, root=tmp_path)
        assert any("interpretation ignored" in problem for problem in report["problems"])
        assert not searcher.search("Crossing unavailable", semantic=False)


def test_chat_ingestion_and_repository_references(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "dispatch.py").write_text("def dispatch(): pass", encoding="utf-8")
    (tmp_path / "chat.json").write_text(json.dumps({"messages": [
        {"role": "user", "content": "PC upgrade paths in src/dispatch.py"},
        {"role": "tool", "content": "hidden diagnostic dump"},
    ]}), encoding="utf-8")
    with sqlite3.connect(tmp_path / "kilo.db") as source:
        source.executescript("""
            CREATE TABLE message (id, session_id, time_created, data);
            CREATE TABLE part (id, message_id, time_created, data);
        """)
        source.execute("INSERT INTO message VALUES (?, ?, ?, ?)", ("1", "s", 1, '{"role":"assistant"}'))
        source.execute("INSERT INTO part VALUES (?, ?, ?, ?)", ("1", "1", 1, '{"type":"text","text":"Frozen river"}'))
    with db.connect(":memory:") as conn:
        indexer.index(conn, root=tmp_path)
        searcher = Searcher(conn)
        assert not searcher.search("PC upgrade paths", semantic=False, include_chat=False)
        assert searcher.search("PC upgrade paths", semantic=False, kinds=["conversation"])
        assert not searcher.search("hidden diagnostic dump", semantic=False)
        assert searcher.search("Frozen river", semantic=False, kinds=["conversation"])
        assert conn.execute(
            "SELECT target.qualified_name FROM edges JOIN nodes target ON target.id = edges.target_id "
            "WHERE edges.kind = 'REFERENCES'"
        ).fetchone()[0] == "src/dispatch.py"


def test_gap_reports_are_deduplicated_and_scanned_pdf_pages_get_vectors(tmp_path, monkeypatch):
    from pypdf import PdfWriter

    for name in ("a.docx", "b.docx"):
        (tmp_path / name).write_text("unsupported", encoding="utf-8")
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(tmp_path / "scan.pdf")
    service = pytest.importorskip("taskweave.service")
    monkeypatch.setattr(config, "PDF_PAGE_IMAGES", True)
    with db.connect(":memory:") as conn:
        result = indexer.index(conn, root=tmp_path)
        assert result["gaps"][".docx: unsupported extension"]["count"] == 2
        (tmp_path / "tasks").mkdir()
        copyfile(Path(__file__).resolve().parents[1] / "tasks" / "taskweave.yaml",
                 tmp_path / "tasks" / "taskweave.yaml")
        assert len(gap_reporter.report(result["gaps"], project=str(tmp_path))) == 2
        assert not gap_reporter.report(result["gaps"], project=str(tmp_path))
        assert service.list_tasks(project=tmp_path)["total"] == 2
        assert conn.execute("SELECT line_start FROM nodes WHERE kind = 'image_page'").fetchone()[0] == 1
        monkeypatch.setattr(embedder, "preflight_images", lambda: None)
        monkeypatch.setattr(embedder.subprocess, "run", lambda *args, **kwargs: None)
        monkeypatch.setattr(embedder, "_embed_chunk", lambda paths: ([np.ones(2, dtype=np.float32)] * len(paths), []))
        assert embedder._build_images(conn, lambda _: None, None, None, root=tmp_path)["images_embedded"] == 1
        assert conn.execute("SELECT COUNT(*) FROM node_parts WHERE part = 'image'").fetchone()[0] == 1


def test_cli_index_all_refreshes_deduped_registry_and_handles_missing_dirs(tmp_path, monkeypatch, capsys):
    from codesearch import cli, registry

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    missing = tmp_path / "missing_repo"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "alpha.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (repo_b / "beta.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

    entries = {
        "alpha": registry.IndexEntry(id="alpha", path=repo_a),
        "alpha_alias": registry.IndexEntry(id="alpha_alias", path=repo_a),
        "beta": registry.IndexEntry(id="beta", path=repo_b),
        "gone": registry.IndexEntry(id="gone", path=missing),
    }
    monkeypatch.setattr(registry, "all_entries", lambda **_: entries)

    rc = cli.main(["index", "--all", "--no-embed"])
    assert rc == 1  # 1 failed (missing dir), 2 succeeded
    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("{")]
    payload = json.loads(out_lines[-1])
    assert payload["all"] is True
    assert payload["total"] == 3  # alpha + beta + gone (alpha_alias deduplicated)
    assert payload["refreshed"] == 2
    assert payload["failed"] == 1
    assert (repo_a / ".codesearch" / "codesearch.db").is_file()
    assert (repo_b / ".codesearch" / "codesearch.db").is_file()


def test_mcp_refresh_index_all_and_single(tmp_path, monkeypatch):
    from codesearch import mcp_server, registry

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    missing = tmp_path / "missing_repo"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    (repo_b / "b.py").write_text("def b():\n    return 2\n", encoding="utf-8")

    entries = {
        "a": registry.IndexEntry(id="a", path=repo_a),
        "a_dup": registry.IndexEntry(id="a_dup", path=repo_a),
        "b": registry.IndexEntry(id="b", path=repo_b),
        "missing": registry.IndexEntry(id="missing", path=missing),
    }
    monkeypatch.setattr(mcp_server.registry, "all_entries", lambda **_: entries)

    refresh_index = getattr(mcp_server.refresh_index, "fn", mcp_server.refresh_index)

    all_res = asyncio.run(refresh_index(embed=False))
    assert all_res["all"] is True
    assert all_res["count"] == 3
    assert all_res["refreshed"] == 2
    assert all_res["failed"] == 1
    assert all_res["total_changed"] == 2
    assert any(r["index"] == "missing" and "error" in r for r in all_res["results"])

    single_res = asyncio.run(refresh_index(index="a", embed=False))
    assert single_res["index"] == "a"
    assert single_res["changed"] == 0
    assert single_res["unchanged"] == 1
