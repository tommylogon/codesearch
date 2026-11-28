"""Tests for writable registry flag, single-file incremental indexing, basic-memory Markdown parsing, and MCP memory tools."""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from pathlib import Path

import pytest

from codesearch import cli, config, db, embedder, indexer, mcp_server, memory, registry
from codesearch.parsers import md_parser
from codesearch.search import Searcher


def _call_mcp(tool, *args, **kwargs):
    fn = getattr(tool, "fn", tool)
    res = fn(*args, **kwargs)
    return asyncio.run(res) if inspect.iscoroutine(res) else res


def test_registry_writable_flag_persistence_and_guard(tmp_path, monkeypatch):
    reg_file = tmp_path / "indexes.json"
    monkeypatch.setattr(registry, "REGISTRY_FILE", reg_file, raising=False)
    monkeypatch.setenv("CODESEARCH_REGISTRY", str(reg_file))

    vault = tmp_path / "memory"
    code_dir = tmp_path / "code"
    vault.mkdir()
    code_dir.mkdir()

    # Register writable vault and read-only code repo
    e_mem = registry.upsert_entry(vault, name="memory", description="Agent vault", writable=True)
    e_code = registry.upsert_entry(code_dir, name="code", description="Source repo")
    assert e_mem.writable is True
    assert e_code.writable is False

    # Clean JSON diff: writable omitted when False, present when True
    raw = json.loads(reg_file.read_text(encoding="utf-8"))
    assert raw["indexes"]["memory"]["writable"] is True
    assert "writable" not in raw["indexes"]["code"]

    # Subsequent upsert_entry (e.g. from `codesearch index`) preserves writable=True
    e_mem2 = registry.upsert_entry(vault)
    assert e_mem2.writable is True

    # Legacy string entry still loads cleanly with writable=False
    raw["indexes"]["legacy"] = str(tmp_path / "legacy")
    reg_file.write_text(json.dumps(raw), encoding="utf-8")
    loaded = registry.load_file_registry(reg_file)
    assert loaded["legacy"].writable is False
    assert loaded["memory"].writable is True

    # index_summary exposes writable boolean
    summaries = {item["id"]: item for item in registry.index_summary(loaded)}
    assert summaries["memory"]["writable"] is True
    assert summaries["code"]["writable"] is False

    # require_writable_index allows memory, rejects code
    assert registry.require_writable_index("memory", reg_path=reg_file).id == "memory"
    with pytest.raises(PermissionError, match="read-only"):
        registry.require_writable_index("code", reg_path=reg_file)

    # CLI registry add --writable works
    vault2 = tmp_path / "vault2"
    vault2.mkdir()
    assert cli.main(["registry", "add", str(vault2), "--name", "vault2", "--writable"]) == 0
    assert registry.load_file_registry(reg_file)["vault2"].writable is True


def test_md_parser_observations_frontmatter_and_typed_wikilinks(tmp_path):
    note_a = (
        "---\n"
        "title: SQLite Memory Design\n"
        "status: active\n"
        "tags: [memory, sqlite]\n"
        "updated: 2026-11-28\n"
        "---\n\n"
        "# SQLite Memory Design\n\n"
        "## Observations\n\n"
        "- [decision] Keep Markdown files as the human-readable source of truth.\n"
        "- [insight] Reuse FTS5 and 4-space vector RRF.\n\n"
        "## Relations\n\n"
        "- supersedes [[Legacy Cache Spec]]\n"
        "- depends_on [[2026-11-20-registry]]\n"
        "Also see [[2026-11-20-registry#Config]] inline.\n"
    )
    note_old = (
        "---\n"
        "title: Legacy Cache Spec\n"
        "status: superseded\n"
        "superseded_by: [[SQLite Memory Design]]\n"
        "---\n\n"
        "# Legacy Cache Spec\n\n"
        "- [risk] Separate database drifts from code graph.\n"
    )
    note_reg = (
        "---\n"
        "title: Registry Notes\n"
        "status: active\n"
        "---\n\n"
        "# Registry Notes\n\n"
        "## Config\n\n"
        "Registry holds writable flags.\n"
    )
    (tmp_path / "decisions").mkdir()
    (tmp_path / "decisions" / "2026-11-28-sqlite-memory.md").write_text(note_a, encoding="utf-8")
    (tmp_path / "decisions" / "2026-11-01-legacy-cache.md").write_text(note_old, encoding="utf-8")
    (tmp_path / "2026-11-20-registry.md").write_text(note_reg, encoding="utf-8")

    parsed = md_parser.parse(note_a, "decisions/2026-11-28-sqlite-memory.md")
    obs = [n for n in parsed["nodes"] if n["kind"] == "observation"]
    assert len(obs) == 2
    assert obs[0]["signature"] == "[decision]"
    assert "source of truth" in obs[0]["docstring"]
    typed_refs = [r for r in parsed["refs"] if r["qualifier"] == "wiki_rel"]
    assert {(r["target"], r["meta"]) for r in typed_refs} == {
        ("Legacy Cache Spec", "rel:supersedes"),
        ("2026-11-20-registry", "rel:depends_on"),
    }

    # Check embedder.part_texts handles observation explicitly
    obs_parts = embedder.part_texts({
        "kind": "observation",
        "name": obs[0]["name"],
        "qualified_name": f"decisions/2026-11-28-sqlite-memory.md::{obs[0]['qname']}",
        "rel_path": "decisions/2026-11-28-sqlite-memory.md",
        "signature": obs[0]["signature"],
        "docstring": obs[0]["docstring"],
        "source": "",
    })
    assert obs_parts["comment"].startswith("decisions/2026-11-28-sqlite-memory.md > [decision]")

    conn = db.connect(":memory:")
    indexer.index(conn, root=tmp_path)

    # Superseded file node has 'markdown [superseded]' signature
    old_file_sig = conn.execute(
        "SELECT n.signature FROM nodes n JOIN files f ON f.id = n.file_id "
        "WHERE f.rel_path = 'decisions/2026-11-01-legacy-cache.md' AND n.kind = 'file'"
    ).fetchone()["signature"]
    assert old_file_sig == "markdown [superseded]"

    # Typed LINKS_TO edges resolved by both title ('Legacy Cache Spec') and stem ('2026-11-20-registry')
    edges = {
        (r["sf"], r["tf"], r["meta"])
        for r in conn.execute(
            "SELECT sf.rel_path AS sf, tf.rel_path AS tf, e.meta "
            "FROM edges e "
            "JOIN nodes sn ON sn.id = e.source_id JOIN files sf ON sf.id = sn.file_id "
            "JOIN nodes tn ON tn.id = e.target_id JOIN files tf ON tf.id = tn.file_id "
            "WHERE e.kind = 'LINKS_TO'"
        )
    }
    assert ("decisions/2026-11-28-sqlite-memory.md", "decisions/2026-11-01-legacy-cache.md", "rel:supersedes") in edges
    assert ("decisions/2026-11-28-sqlite-memory.md", "2026-11-20-registry.md", "rel:depends_on") in edges
    assert ("decisions/2026-11-01-legacy-cache.md", "decisions/2026-11-28-sqlite-memory.md", "rel:superseded_by") in edges

    # Search by kind='observation' works
    searcher = Searcher(conn)
    obs_hits = searcher.search("source of truth", kinds=["observation"], semantic=False)
    assert len(obs_hits) == 1
    assert obs_hits[0]["kind"] == "observation"
    assert obs_hits[0]["signature"] == "[decision]"
    conn.close()


def test_indexer_index_files_incremental_delete_and_offline_embed(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "a.md").write_text("# Note A\n\n- relates_to [[b]]\n", encoding="utf-8")
    db_path = vault / ".codesearch" / "codesearch.db"

    res1 = indexer.index_files(vault, ["a.md"], db_path=db_path, embed=False)
    assert res1["updated"] == ["a.md"]

    # Add b.md later: incoming wiki_rel from a.md -> b.md must resolve immediately!
    (vault / "b.md").write_text("# Note B\n\n- [fact] Created second.\n", encoding="utf-8")
    monkeypatch.setattr(embedder, "preflight", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    res2 = indexer.index_files(vault, ["b.md"], db_path=db_path, embed=True, embed_timeout=0.5)
    assert res2["updated"] == ["b.md"]
    assert res2["embed"]["skipped"] is True

    conn = db.connect(db_path)
    edge = conn.execute("SELECT meta FROM edges WHERE kind = 'LINKS_TO'").fetchone()
    assert edge is not None and edge["meta"] == "rel:relates_to"
    conn.close()

    # Delete b.md and verify files, nodes, edges, and nodes_fts are all cleaned up
    (vault / "b.md").unlink()
    res3 = indexer.index_files(vault, ["b.md"], db_path=db_path, embed=False)
    assert res3["removed"] == ["b.md"]
    conn = db.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM files WHERE rel_path = 'b.md'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM nodes_fts WHERE nodes_fts MATCH 'Created'").fetchone()[0] == 0
    conn.close()


def test_memory_mcp_write_supersede_build_context_and_recent_memories(tmp_path, monkeypatch):
    orig_root = config.REPO_ROOT
    mcp_server.clear_caches()
    try:
        reg_file = tmp_path / "indexes.json"
        monkeypatch.setattr(registry, "REGISTRY_FILE", reg_file, raising=False)
        monkeypatch.setenv("CODESEARCH_REGISTRY", str(reg_file))
        monkeypatch.setattr(embedder, "preflight", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))

        vault = tmp_path / "memory_vault"
        ro_repo = tmp_path / "ro_repo"
        vault.mkdir()
        ro_repo.mkdir()
        registry.upsert_entry(vault, name="mem", description="Memory vault", writable=True)
        registry.upsert_entry(ro_repo, name="ro", description="Read-only code", writable=False)

        # Read-only index rejects write_memory
        ro_err = _call_mcp(mcp_server.write_memory, "ro", "Should Fail", body="Nope", embed=False)
        assert "error" in ro_err and "read-only" in ro_err["error"].lower()

        # Path traversal rejected
        trav_err = _call_mcp(mcp_server.write_memory, "mem", "Escape", folder="../outside", embed=False)
        assert "error" in trav_err

        # Write two linked notes
        w1 = _call_mcp(
            mcp_server.write_memory,
            "mem",
            "Auth Architecture",
            observations=[{"category": "decision", "text": "Use short-lived JWT tokens."}],
            tags=["auth"],
            folder="decisions",
            embed=True,
        )
        assert w1["written"] is True
        assert w1["path"].startswith("decisions/")

        w2 = _call_mcp(
            mcp_server.write_memory,
            "mem",
            "Session Storage",
            observations=["[insight] Keep refresh tokens in SQLite."],
            relations=[{"type": "depends_on", "target": w1["stem"]}],
            folder="decisions",
            embed=False,
        )
        assert w2["written"] is True

        # Append to w2
        w2_app = _call_mcp(
            mcp_server.write_memory,
            "mem",
            "Session Storage",
            observations=["[action] Add rotation cron."],
            folder="decisions",
            mode="append",
            embed=False,
        )
        assert w2_app["written"] is True
        assert w2_app["path"] == w2["path"]

        # Supersede Auth Architecture
        sup = _call_mcp(
            mcp_server.supersede_memory,
            "mem",
            w1["stem"],
            "OAuth2 Session Architecture",
            observations=[{"category": "decision", "text": "Switch to opaque OAuth2 sessions."}],
            reason="Simpler revocation",
            embed=False,
        )
        assert sup["superseded"] is True
        old_text = (vault / w1["path"]).read_text(encoding="utf-8")
        assert "status: superseded" in old_text
        assert f"[[{sup['new_stem']}]]" in old_text

        # build_context on new note excludes superseded old note by default, includes when requested
        ctx_active = _call_mcp(mcp_server.build_context, "mem", sup["new_stem"], depth=2, compact=True, include_superseded=False)
        assert ctx_active["target"]["file"] == sup["new_path"]
        assert "sections" not in ctx_active["target"]
        assert w1["path"] in ctx_active["skipped_superseded"]

        ctx_all = _call_mcp(mcp_server.build_context, "mem", sup["new_stem"], depth=2, compact=False, include_superseded=True)
        rel_files = {r["file"] for r in ctx_all["related"]}
        assert w1["path"] in rel_files
        assert w2["path"] in rel_files
        assert any(t["relation"] == "supersedes" for t in ctx_all["relations"])

        # recent_memories filters superseded by default and filters by category
        rec_active = _call_mcp(mcp_server.recent_memories, "mem", days=7, category="decision", include_superseded=False)
        rec_files = {m["file"] for m in rec_active["memories"]}
        assert sup["new_path"] in rec_files
        assert w1["path"] not in rec_files

        rec_all = _call_mcp(mcp_server.recent_memories, "mem", days=7, include_superseded=True)
        assert w1["path"] in {m["file"] for m in rec_all["memories"]}
    finally:
        mcp_server.clear_caches()
        config.set_root(orig_root)
