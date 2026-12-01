"""Local-first, Obsidian-compatible agentic memory layer for codesearch.

Markdown files inside a writable vault index are the source of truth:
  - YAML frontmatter (`title`, `status`, `tags`, `created`, `updated`, `superseded_by`)
  - Structured observation bullets (`- [category] text`)
  - Typed wikilink relations (`- supersedes [[old-note-stem]]`)

Every write uses atomic `os.replace` with strict vault-root path confinement and
immediately calls `indexer.index_files()` so the SQLite graph + FTS5 stay in sync.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import posixpath
import re
import sqlite3
import tempfile
import time
from collections import deque
from itertools import combinations
from pathlib import Path
from typing import Any

from . import db, indexer
from .parsers import md_parser

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(?P<header>.*?)^---[ \t]*(?:\n|$)", re.M | re.S)
_MEMORY_DATES_RE = re.compile(r"^(?:created|updated):[^\n]*\n", re.M)
_CLAIM_RE = re.compile(r"^\s*[-*] +\[[\w-]+\] +(.+)$", re.M)
_STOP_WORDS = set("a an and are as at be by for from has have in is it of on or the this to was were with should must will".split())
_NEGATION = {"never", "no", "not", "without"}
_OPPOSITES = {"disable": "enable", "disallow": "allow", "forbid": "allow", "reject": "accept"}


def _slugify(text: str, max_len: int = 64) -> str:
    cleaned = _SLUG_RE.sub("-", (text or "").strip().lower()).strip("-")
    if not cleaned:
        cleaned = "memory"
    return cleaned[:max_len].rstrip("-") or "memory"


def _today_iso() -> str:
    return dt.date.today().isoformat()


def _without_memory_dates(content: str) -> str:
    header = _FRONTMATTER_RE.match(content)
    if header is None:
        return content
    start, end = header.span("header")
    return content[:start] + _MEMORY_DATES_RE.sub("", header["header"]) + content[end:]


def _safe_vault_path(vault_root: Path, rel_path: str) -> Path:
    root = vault_root.expanduser().resolve()
    clean = str(rel_path or "").replace("\\", "/").strip().lstrip("/")
    if not clean or ".." in clean.split("/"):
        raise ValueError(f"Invalid vault-relative path: {rel_path!r}")
    target = (root / clean).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path {rel_path!r} escapes vault root {root}") from exc
    if target == root:
        raise ValueError("Target path must be a file inside the vault root")
    return target


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mem_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _format_frontmatter(fields: dict[str, Any]) -> str:
    lines = ["---"]
    for key, val in fields.items():
        if val is None:
            continue
        if isinstance(val, list):
            clean_items = [str(item).strip() for item in val if str(item).strip()]
            if clean_items:
                joined = ", ".join(clean_items)
                lines.append(f"{key}: [{joined}]")
        else:
            text = str(val).strip()
            if text:
                if any(ch in text for ch in (":", "#", "[", "]")) and not (text.startswith('"') and text.endswith('"')):
                    escaped = text.replace('"', '\\"')
                    lines.append(f'{key}: "{escaped}"')
                else:
                    lines.append(f"{key}: {text}")
    lines.append("---")
    return "\n".join(lines)


def _normalize_observations(observations: list[Any] | None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in observations or []:
        if isinstance(item, dict):
            cat = str(item.get("category") or item.get("type") or "note").strip().lower()
            text = str(item.get("text") or item.get("content") or "").strip()
            if text:
                out.append((cat or "note", text))
        elif isinstance(item, str):
            raw = item.strip()
            if not raw:
                continue
            m = re.match(r"^(?:[-*]\s+)?\[([a-zA-Z0-9_-]{2,40})\]\s+(.+)$", raw)
            if m:
                out.append((m.group(1).strip().lower(), m.group(2).strip()))
            else:
                out.append(("note", raw))
    return list(dict.fromkeys(out))


def _normalize_relations(relations: list[Any] | None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in relations or []:
        if isinstance(item, dict):
            rel_type = str(item.get("type") or item.get("relation") or "relates_to").strip().lower()
            target = str(item.get("target") or "").strip().strip("[] ")
            if target:
                out.append((rel_type or "relates_to", target))
        elif isinstance(item, str):
            raw = item.strip()
            if not raw:
                continue
            m = re.match(r"^(?:[-*]\s+)?([a-z][a-z0-9_]{1,40})\s+\[\[([^\]]+)\]\]$", raw)
            if m:
                out.append((m.group(1).strip().lower(), m.group(2).strip()))
            else:
                target = raw.strip("[] ")
                if target:
                    out.append(("relates_to", target))
    return list(dict.fromkeys(out))


def render_memory_note(
    *,
    title: str,
    observations: list[Any] | None = None,
    relations: list[Any] | None = None,
    body: str = "",
    tags: list[str] | None = None,
    status: str = "active",
    created: str = "",
    updated: str = "",
    superseded_by: str = "",
) -> str:
    """Render an Obsidian-compatible basic-memory Markdown note."""
    today = _today_iso()
    fm: dict[str, Any] = {
        "title": title.strip(),
        "status": (status or "active").strip().lower(),
        "tags": [str(t).strip().lower() for t in (tags or []) if str(t).strip()],
        "created": created or today,
        "updated": updated or today,
    }
    if superseded_by:
        fm["superseded_by"] = f"[[{superseded_by.strip('[] ')}]]"

    parts: list[str] = [_format_frontmatter(fm), "", f"# {title.strip()}", ""]
    clean_body = (body or "").strip()
    if clean_body:
        parts.extend([clean_body, ""])

    obs_list = _normalize_observations(observations)
    if obs_list:
        parts.append("## Observations")
        parts.append("")
        for cat, text in obs_list:
            parts.append(f"- [{cat}] {text}")
        parts.append("")

    rel_list = _normalize_relations(relations)
    if rel_list:
        parts.append("## Relations")
        parts.append("")
        for rel_type, target in rel_list:
            parts.append(f"- {rel_type} [[{target}]]")
        parts.append("")

    return "\n".join(parts).rstrip() + "\n"


def _update_frontmatter_in_text(text: str, updates: dict[str, Any]) -> str:
    """Update or insert YAML frontmatter keys while preserving the Markdown body verbatim."""
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        end_idx = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break
        if end_idx is not None:
            existing_fm = md_parser.parse_frontmatter_meta("\n".join(lines[1:end_idx]))
            merged = dict(existing_fm)
            for k, v in updates.items():
                if v is not None:
                    merged[k] = v
            body_rest = "\n".join(lines[end_idx + 1:]).lstrip("\n")
            return _format_frontmatter(merged) + "\n\n" + body_rest + ("\n" if body_rest and not body_rest.endswith("\n") else "")
    merged = {k: v for k, v in updates.items() if v is not None}
    return _format_frontmatter(merged) + "\n\n" + text.lstrip("\n")


def _resolve_note_in_db(conn: sqlite3.Connection, vault_root: Path, target: str) -> tuple[int, str] | None:
    """Resolve a memory note by rel_path, filename stem, frontmatter title, or H1 heading."""
    raw = str(target or "").replace("\\", "/").strip().strip("[] ")
    if not raw:
        return None
    while raw.startswith("./"):
        raw = raw[2:]
    raw = raw.lstrip("/")

    # 1. Exact or case-insensitive rel_path (with or without .md)
    candidates = [raw]
    if not raw.lower().endswith(".md"):
        candidates.append(raw + ".md")
    for cand in candidates:
        row = conn.execute(
            "SELECT id, rel_path FROM files WHERE LOWER(rel_path) = LOWER(?) LIMIT 1",
            (cand,),
        ).fetchone()
        if row is not None:
            return int(row["id"]), str(row["rel_path"])

    # 2. Stem match across indexed markdown files
    low_stem = posixpath.splitext(posixpath.basename(raw))[0].lower()
    md_files = conn.execute("SELECT id, rel_path FROM files WHERE language = 'markdown' ORDER BY rel_path").fetchall()
    for row in md_files:
        if posixpath.splitext(posixpath.basename(row["rel_path"]))[0].lower() == low_stem:
            return int(row["id"]), str(row["rel_path"])

    # 3. Frontmatter title match
    low_target = raw.lower()
    for row in conn.execute(
        "SELECT f.id, f.rel_path, n.docstring FROM files f JOIN nodes n ON n.file_id = f.id "
        "WHERE f.language = 'markdown' AND n.kind = 'file' AND n.docstring != ''"
    ):
        fm = md_parser.parse_frontmatter_meta(row["docstring"])
        if str(fm.get("title") or "").strip().lower() == low_target:
            return int(row["id"]), str(row["rel_path"])

    # 4. H1 heading match
    row = conn.execute(
        "SELECT f.id, f.rel_path FROM files f JOIN nodes n ON n.file_id = f.id "
        "WHERE f.language = 'markdown' AND n.kind = 'section' AND n.signature LIKE '# %' "
        "AND LOWER(n.name) = LOWER(?) LIMIT 1",
        (raw,),
    ).fetchone()
    if row is not None:
        return int(row["id"]), str(row["rel_path"])

    # 5. Fallback to direct file on disk if not indexed yet
    for cand in candidates:
        try:
            fp = _safe_vault_path(vault_root, cand)
            if fp.is_file():
                rel = fp.relative_to(vault_root.resolve()).as_posix()
                return -1, rel
        except ValueError:
            pass
    return None


def write_memory(
    vault_root: Path | str,
    db_path: Path | str,
    *,
    title: str,
    observations: list[Any] | None = None,
    relations: list[Any] | None = None,
    body: str = "",
    tags: list[str] | None = None,
    folder: str = "",
    mode: str = "create",
    filename: str = "",
    embed: bool = True,
    embed_timeout: float = 1.5,
) -> dict[str, Any]:
    """Create, overwrite, or append an Obsidian-compatible Markdown memory note and re-index it immediately."""
    root = Path(vault_root).expanduser().resolve()
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("Parameter 'title' is required and cannot be empty")
    clean_mode = (mode or "create").strip().lower()
    if clean_mode not in ("create", "append", "overwrite"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'create', 'append', or 'overwrite'")

    folder_clean = str(folder or "").replace("\\", "/").strip().strip("/")
    if filename:
        fname = filename.strip()
        if not fname.lower().endswith(".md"):
            fname += ".md"
    else:
        fname = f"{_today_iso()}-{_slugify(clean_title)}.md"
    rel_path = f"{folder_clean}/{fname}" if folder_clean else fname
    target_path = _safe_vault_path(root, rel_path)
    rel_posix = target_path.relative_to(root).as_posix()

    if clean_mode == "append" and target_path.is_file():
        existing = target_path.read_text(encoding="utf-8", errors="replace")
        existing_lines = {line.strip() for line in existing.splitlines()}
        extra_chunks: list[str] = []
        if (body or "").strip():
            extra_chunks.append((body or "").strip())
        observation_lines = [f"- [{cat}] {txt}" for cat, txt in _normalize_observations(observations)]
        relation_lines = [f"- {rtype} [[{tgt}]]" for rtype, tgt in _normalize_relations(relations)]
        for lines in (observation_lines, relation_lines):
            new_lines = [line for line in lines if line not in existing_lines]
            if new_lines:
                extra_chunks.append("\n".join(new_lines))
        if extra_chunks:
            updated_text = _update_frontmatter_in_text(existing, {"updated": _today_iso()})
            updated_text = updated_text.rstrip() + "\n\n" + "\n\n".join(extra_chunks) + "\n"
            _atomic_write_text(target_path, updated_text)
    else:
        content = render_memory_note(
            title=clean_title,
            observations=observations,
            relations=relations,
            body=body,
            tags=tags,
            status="active",
        )
        if clean_mode == "create" and not filename and not target_path.exists():
            signature = _without_memory_dates(content)
            pattern = f"????-??-??-{_slugify(clean_title)}.md"
            for candidate in sorted(target_path.parent.glob(pattern), reverse=True):
                if candidate.is_symlink() or not candidate.is_file():
                    continue
                if _without_memory_dates(candidate.read_text(encoding="utf-8", errors="replace")) == signature:
                    rel_posix = candidate.relative_to(root).as_posix()
                    break
            else:
                _atomic_write_text(target_path, content)
        else:
            _atomic_write_text(target_path, content)

    idx_res = indexer.index_files(
        root,
        [rel_posix],
        db_path=db_path,
        embed=embed,
        embed_timeout=embed_timeout,
    )
    return {
        "written": True,
        "mode": clean_mode,
        "path": rel_posix,
        "stem": posixpath.splitext(posixpath.basename(rel_posix))[0],
        "title": clean_title,
        "nodes": idx_res.get("nodes", 0),
        "edges": idx_res.get("edges", {}),
        "index_ms": idx_res.get("ms", 0.0),
        **({"embed": idx_res["embed"]} if "embed" in idx_res else {}),
    }


def supersede_memory(
    vault_root: Path | str,
    db_path: Path | str,
    *,
    old_note: str,
    new_title: str,
    observations: list[Any] | None = None,
    relations: list[Any] | None = None,
    body: str = "",
    tags: list[str] | None = None,
    folder: str = "",
    reason: str = "",
    embed: bool = True,
    embed_timeout: float = 1.5,
) -> dict[str, Any]:
    """Create a replacement note with `- supersedes [[old_stem]]` and mark the old note `status: superseded`."""
    root = Path(vault_root).expanduser().resolve()
    conn = db.connect(db_path)
    try:
        found = _resolve_note_in_db(conn, root, old_note)
    finally:
        conn.close()
    if found is None:
        raise FileNotFoundError(f"Could not resolve existing note {old_note!r} in vault {root}")
    _old_fid, old_rel = found
    old_path = _safe_vault_path(root, old_rel)
    if not old_path.is_file():
        raise FileNotFoundError(f"Old note file missing on disk: {old_rel}")
    old_stem = posixpath.splitext(posixpath.basename(old_rel))[0]

    # Default replacement folder to the old note's folder if none supplied.
    eff_folder = folder.strip() if folder else posixpath.dirname(old_rel)
    new_fname = f"{_today_iso()}-{_slugify(new_title)}.md"
    new_rel = f"{eff_folder.strip('/')}/{new_fname}" if eff_folder.strip("/") else new_fname
    new_path = _safe_vault_path(root, new_rel)
    version = 2
    while new_path.exists() or new_path == old_path:
        new_fname = f"{_today_iso()}-{_slugify(new_title)}-v{version}.md"
        new_rel = f"{eff_folder.strip('/')}/{new_fname}" if eff_folder.strip("/") else new_fname
        new_path = _safe_vault_path(root, new_rel)
        version += 1
    new_rel_posix = new_path.relative_to(root).as_posix()
    new_stem = posixpath.splitext(posixpath.basename(new_rel_posix))[0]

    merged_relations = list(relations or [])
    merged_relations.insert(0, {"type": "supersedes", "target": old_stem})
    merged_obs = list(observations or [])
    if reason.strip():
        merged_obs.insert(0, {"category": "decision", "text": f"Supersedes {old_stem}: {reason.strip()}"})

    new_content = render_memory_note(
        title=new_title,
        observations=merged_obs,
        relations=merged_relations,
        body=body,
        tags=tags,
        status="active",
    )
    _atomic_write_text(new_path, new_content)

    old_text = old_path.read_text(encoding="utf-8", errors="replace")
    updated_old = _update_frontmatter_in_text(
        old_text,
        {
            "status": "superseded",
            "superseded_by": f"[[{new_stem}]]",
            "updated": _today_iso(),
        },
    )
    _atomic_write_text(old_path, updated_old)

    idx_res = indexer.index_files(
        root,
        [old_rel, new_rel_posix],
        db_path=db_path,
        embed=embed,
        embed_timeout=embed_timeout,
    )
    return {
        "superseded": True,
        "old_path": old_rel,
        "old_stem": old_stem,
        "new_path": new_rel_posix,
        "new_stem": new_stem,
        "nodes": idx_res.get("nodes", 0),
        "edges": idx_res.get("edges", {}),
        "index_ms": idx_res.get("ms", 0.0),
        **({"embed": idx_res["embed"]} if "embed" in idx_res else {}),
    }


def _file_status(conn: sqlite3.Connection, file_id: int) -> tuple[str, dict[str, Any]]:
    row = conn.execute(
        "SELECT signature, docstring FROM nodes WHERE file_id = ? AND kind = 'file' LIMIT 1",
        (file_id,),
    ).fetchone()
    if row is None:
        return "active", {}
    fm = md_parser.parse_frontmatter_meta(row["docstring"] or "")
    sig = (row["signature"] or "").lower()
    if "[superseded]" in sig or str(fm.get("status") or "").strip().lower() == "superseded":
        return "superseded", fm
    status = str(fm.get("status") or "active").strip().lower()
    return status or "active", fm


def _serialize_memory_file(
    conn: sqlite3.Connection,
    file_id: int,
    rel_path: str,
    *,
    compact: bool,
    distance: int,
    char_budget: int = 4000,
) -> dict[str, Any]:
    status, fm = _file_status(conn, file_id)
    obs_rows = conn.execute(
        "SELECT signature, docstring, line_start FROM nodes "
        "WHERE file_id = ? AND kind = 'observation' ORDER BY line_start, id",
        (file_id,),
    ).fetchall()
    observations = [
        {
            "category": (r["signature"] or "").strip("[] "),
            "text": r["docstring"],
            "line": r["line_start"],
        }
        for r in obs_rows
    ]
    item: dict[str, Any] = {
        "file": rel_path,
        "title": str(fm.get("title") or posixpath.splitext(posixpath.basename(rel_path))[0]),
        "status": status,
        "distance": distance,
        "tags": fm.get("tags") if isinstance(fm.get("tags"), list) else [],
        "updated": str(fm.get("updated") or ""),
        "observations": observations,
    }
    if fm.get("superseded_by"):
        item["superseded_by"] = str(fm["superseded_by"])
    if not compact:
        sec_rows = conn.execute(
            "SELECT name, signature, docstring, line_start, line_end FROM nodes "
            "WHERE file_id = ? AND kind = 'section' ORDER BY line_start, id",
            (file_id,),
        ).fetchall()
        sections: list[dict[str, Any]] = []
        used_chars = 0
        for r in sec_rows:
            doc = (r["docstring"] or "").strip()
            if not doc:
                continue
            rem = char_budget - used_chars
            if rem <= 0:
                break
            clipped = doc[:rem]
            used_chars += len(clipped)
            sections.append({
                "heading": r["name"],
                "lines": [r["line_start"], r["line_end"]],
                "text": clipped,
            })
        item["sections"] = sections
    return item


def build_context(
    conn: sqlite3.Connection,
    vault_root: Path | str,
    *,
    target: str,
    depth: int = 2,
    compact: bool = False,
    include_superseded: bool = False,
    include_mentions: bool = True,
    max_notes: int = 25,
) -> dict[str, Any]:
    """Walk 1..depth hops of file-level rolled-up LINKS_TO (and optional MENTIONS) edges around `target`."""
    root = Path(vault_root).expanduser().resolve()
    found = _resolve_note_in_db(conn, root, target)
    if found is None or found[0] < 0:
        raise FileNotFoundError(f"Note {target!r} not found in index")
    root_fid, root_rel = found
    max_depth = max(1, min(int(depth), 4))

    file_rel_by_id = {
        int(r["id"]): str(r["rel_path"])
        for r in conn.execute("SELECT id, rel_path FROM files").fetchall()
    }

    visited: dict[int, int] = {root_fid: 0}
    queue: deque[tuple[int, int]] = deque([(root_fid, 0)])
    relation_triples: list[dict[str, str]] = []
    seen_triples: set[tuple[str, str, str]] = set()
    skipped_superseded: list[str] = []

    while queue and len(visited) < max_notes:
        cur_fid, dist = queue.popleft()
        if dist >= max_depth:
            continue

        # Roll up outgoing/incoming LINKS_TO first, then optional MENTIONS so explicit
        # relations always take priority within max_notes.
        edge_passes = ("LINKS_TO", "MENTIONS") if include_mentions else ("LINKS_TO",)
        cur_rel = file_rel_by_id.get(cur_fid, "")
        for edge_kind in edge_passes:
            out_rows = conn.execute(
                "SELECT tn.file_id AS other_fid, e.meta "
                "FROM edges e "
                "JOIN nodes sn ON sn.id = e.source_id "
                "JOIN nodes tn ON tn.id = e.target_id "
                "WHERE e.kind = ? AND sn.file_id = ? AND tn.file_id != ?",
                (edge_kind, cur_fid, cur_fid),
            ).fetchall()
            in_rows = conn.execute(
                "SELECT sn.file_id AS other_fid, e.meta "
                "FROM edges e "
                "JOIN nodes sn ON sn.id = e.source_id "
                "JOIN nodes tn ON tn.id = e.target_id "
                "WHERE e.kind = ? AND tn.file_id = ? AND sn.file_id != ?",
                (edge_kind, cur_fid, cur_fid),
            ).fetchall()

            for direction, rows in (("out", out_rows), ("in", in_rows)):
                for r in rows:
                    other_fid = int(r["other_fid"])
                    other_rel = file_rel_by_id.get(other_fid, "")
                    if not other_rel:
                        continue
                    other_status, _ = _file_status(conn, other_fid)
                    if other_status == "superseded" and not include_superseded:
                        if other_rel not in skipped_superseded:
                            skipped_superseded.append(other_rel)
                        continue
                    if edge_kind == "MENTIONS":
                        rel_label = "mentions"
                    else:
                        rel_label = (r["meta"] or "links_to").removeprefix("rel:") or "links_to"
                    src_rel = cur_rel if direction == "out" else other_rel
                    dst_rel = other_rel if direction == "out" else cur_rel
                    triple_key = (src_rel, rel_label, dst_rel)
                    if triple_key not in seen_triples:
                        seen_triples.add(triple_key)
                        relation_triples.append({"source": src_rel, "relation": rel_label, "target": dst_rel})
                    if other_fid not in visited and len(visited) < max_notes:
                        visited[other_fid] = dist + 1
                        queue.append((other_fid, dist + 1))

    target_bundle = _serialize_memory_file(conn, root_fid, root_rel, compact=compact, distance=0)
    related_notes = [
        _serialize_memory_file(conn, fid, file_rel_by_id[fid], compact=compact, distance=d)
        for fid, d in sorted(visited.items(), key=lambda kv: (kv[1], file_rel_by_id.get(kv[0], "")))
        if fid != root_fid
    ]
    return {
        "target": target_bundle,
        "related": related_notes,
        "relations": relation_triples,
        "depth": max_depth,
        "compact": compact,
        "include_superseded": include_superseded,
        "skipped_superseded": skipped_superseded,
    }


def _read_memory_note(root: Path, rel_path: str) -> tuple[Path, str, re.Match[str] | None, dict[str, Any]]:
    path = _safe_vault_path(root, rel_path)
    if path.suffix.lower() != ".md":
        raise ValueError(f"Expected a Markdown note: {rel_path}")
    content = path.read_text(encoding="utf-8")
    header = _FRONTMATTER_RE.match(content)
    metadata = md_parser.parse_frontmatter_meta(header["header"]) if header else {}
    return path, content, header, metadata


def _memory_revision(content: str, mtime_ns: int) -> str:
    return hashlib.sha256(f"{mtime_ns}\n{content}".encode()).hexdigest()


def _claim_terms(claim: str) -> tuple[set[str], bool, set[str]]:
    words = set(re.findall(r"[^\W_]+", claim.casefold())) - _STOP_WORDS
    negated = bool(words & (_NEGATION | _OPPOSITES.keys()))
    numbers = {word for word in words if word.isdecimal()}
    terms = {_OPPOSITES.get(word, word) for word in words - _NEGATION - numbers}
    return terms, negated, numbers


def _claim_match(left: str, right: str) -> tuple[float, str]:
    terms, negated, numbers = _claim_terms(left)
    other_terms, other_negated, other_numbers = _claim_terms(right)
    shared = terms & other_terms
    if len(shared) < 2:
        return 0.0, ""
    score = len(shared) / len(terms | other_terms)
    conflict = negated != other_negated or bool(numbers and other_numbers and numbers != other_numbers)
    return score, "possible_conflict" if conflict else "near_duplicate"


def maintain_memories(
    vault_root: Path | str,
    db_path: Path | str,
    *,
    stale_days: int = 90,
    retire_path: str = "",
    replacement_path: str = "",
    embed: bool = True,
    folder: str = "",
    include_similar: bool = False,
    retirements: list[dict[str, str]] | None = None,
    expected_revision: str = "",
    query: str = "",
) -> dict[str, Any]:
    """Review indexed active notes or retire one explicitly named note in place."""
    root = Path(vault_root).expanduser().resolve()
    if stale_days < 1:
        raise ValueError("stale_days must be at least 1")

    cutoff = time.time() - stale_days * 86400
    if retirements is not None:
        if retire_path or replacement_path or expected_revision:
            raise ValueError("Use either retirements or a single retirement")
        results = []
        for item in retirements:
            selected = item.get("path", "")
            revision = item.get("revision", "")
            try:
                if not selected or not revision:
                    raise ValueError("Each selection requires a path and its preview revision")
                results.append(maintain_memories(
                    root, db_path, stale_days=stale_days, retire_path=selected,
                    replacement_path=item.get("replacement_path", ""), embed=embed,
                    expected_revision=revision,
                ))
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                results.append({"path": selected, "error": str(exc)})
        return {"retirements": results}

    if retire_path:
        path, content, header, metadata = _read_memory_note(root, retire_path)
        rel_path = path.relative_to(root).as_posix()
        if expected_revision:
            stat = path.stat()
            if _memory_revision(content, stat.st_mtime_ns) != expected_revision or stat.st_mtime >= cutoff:
                raise ValueError("Note changed or is no longer stale. Review it again before retiring it.")
        replacement = ""
        if replacement_path:
            target, _, _, target_meta = _read_memory_note(root, replacement_path)
            if target == path or str(target_meta.get("status", "active")).lower() != "active":
                raise ValueError("Choose a different, active replacement note")
            replacement = target.relative_to(root).with_suffix("").as_posix()
        status = str(metadata.get("status", "active")).lower()
        link = f"[[{replacement}]]" if replacement else ""
        if status == "active":
            fields = {"status": "superseded", "updated": _today_iso(), "superseded_by": link}
            previous = header["header"] if header else ""
            preserved = re.sub(r"^(?:status|updated|superseded_by):[^\n]*\n", "", previous, flags=re.M)
            body = content[header.end():] if header else content
            updates = _format_frontmatter(fields).splitlines()[1:-1]
            _atomic_write_text(path, "---\n" + preserved + "\n".join(updates) + "\n---\n" + body)
        elif status != "superseded" or str(metadata.get("superseded_by") or "") != link:
            raise ValueError("The note is already inactive with a different lifecycle or replacement")
        indexer.index_files(root, [rel_path], db_path=db_path, embed=embed, embed_timeout=1.5)
        return {"retired": rel_path, "replacement": replacement_path or None}

    if replacement_path or expected_revision:
        raise ValueError("A replacement or revision requires retire_path")
    scope = _safe_vault_path(root, folder).relative_to(root).as_posix() if folder else ""
    groups: dict[tuple[str, str], list[str]] = {}
    stale: list[dict[str, Any]] = []
    claims_by_folder: dict[str, list[tuple[str, str, list[str]]]] = {}
    matches = []
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT rel_path FROM files WHERE language = 'markdown' ORDER BY rel_path"
        )
        for (rel_path,) in rows:
            if scope and not rel_path.startswith(scope + "/"):
                continue
            try:
                path, content, header, metadata = _read_memory_note(root, rel_path)
                stat = path.stat()
            except (OSError, ValueError):
                continue
            if header is None or str(metadata.get("status") or "").lower() != "active":
                continue
            parent = posixpath.dirname(rel_path)
            title = str(metadata.get("title") or path.stem)
            body = content[header.end():]
            if query or include_similar:
                claims = _CLAIM_RE.findall(body)
                if not claims:
                    claims = [line.strip() for line in body.splitlines() if line.strip() and not line.lstrip().startswith("#")]
                if query:
                    score, evidence = max(
                        ((_claim_match(query, claim)[0], claim) for claim in [title, *claims]), default=(0.0, ""),
                    )
                    if query.casefold().strip() == title.casefold():
                        score, evidence = 1.0, title
                    if score >= 0.45:
                        matches.append({"path": rel_path, "title": title, "score": score, "evidence": evidence})
                    continue
            signature = _without_memory_dates(content)
            groups.setdefault((parent, signature), []).append(rel_path)
            if include_similar:
                claims_by_folder.setdefault(parent, []).append((rel_path, signature, claims))
            if stat.st_mtime < cutoff:
                stale.append({
                    "path": rel_path, "title": title, "status": "active",
                    "modified_at": dt.datetime.fromtimestamp(stat.st_mtime, tz=dt.timezone.utc).isoformat(),
                    "revision": _memory_revision(content, stat.st_mtime_ns), "tags": metadata.get("tags", []),
                })
    finally:
        conn.close()
    if query:
        return {"candidates": sorted(matches, key=lambda item: (-item["score"], item["path"]))[:20]}
    similar = []
    for notes in claims_by_folder.values():
        for (left_path, left_signature, left_claims), (right_path, right_signature, right_claims) in combinations(notes, 2):
            if left_signature == right_signature:
                continue
            best: dict[str, dict[str, Any]] = {}
            for left in left_claims:
                for right in right_claims:
                    score, kind = _claim_match(left, right)
                    if score >= 0.55 and score > best.get(kind, {}).get("score", 0):
                        best[kind] = {"kind": kind, "score": score, "paths": [left_path, right_path], "evidence": [left, right]}
            similar.extend(best.values())
    return {
        "stale_days": stale_days, "stale": [item["path"] for item in stale], "stale_candidates": stale,
        "duplicates": [paths for paths in groups.values() if len(paths) > 1],
        "similar": sorted(similar, key=lambda item: (-item["score"], item["kind"], item["paths"]))[:50],
    }


def remember(
    vault_root: Path | str,
    db_path: Path | str,
    *,
    title: str,
    action: str = "preview",
    target: str = "",
    query: str = "",
    folder: str = "",
    observations: list[Any] | None = None,
    relations: list[Any] | None = None,
    body: str = "",
    tags: list[str] | None = None,
    embed: bool = True,
) -> dict[str, Any]:
    """Review scoped candidates and apply the caller's explicit choice of memory action."""
    if not title.strip():
        raise ValueError("title is required")
    if action not in {"preview", "create", "reuse", "append", "replace"}:
        raise ValueError("action must be preview, create, reuse, append, or replace")
    if action == "preview":
        if target:
            raise ValueError("target is for reuse, append, or replace")
        if not Path(db_path).is_file():
            return {"action": action, "candidates": []}
        result = maintain_memories(vault_root, db_path, folder=folder, query=query.strip() or title.strip())
        return {"action": action, **result}

    root = Path(vault_root).expanduser().resolve()
    selected = ""
    if action == "create":
        if target:
            raise ValueError("target is for reuse, append, or replace")
    else:
        path, _, _, metadata = _read_memory_note(root, target)
        if str(metadata.get("status", "active")).lower() != "active":
            raise ValueError("Choose an active target note")
        selected = path.relative_to(root).as_posix()
    if action == "reuse":
        return {"action": action, "path": selected}

    payload = dict(observations=observations, relations=relations, body=body, tags=tags, embed=embed)
    if action == "replace":
        result = supersede_memory(root, db_path, old_note=selected, new_title=title, folder=folder, **payload)
    else:
        if action == "create":
            parent = _safe_vault_path(root, folder) if folder else root
            stem = f"{_today_iso()}-{_slugify(title)}"
            content = render_memory_note(title=title, observations=observations, relations=relations, body=body, tags=tags)
            signature = _without_memory_dates(content)
            version = 1
            while True:
                name = f"{stem}.md" if version == 1 else f"{stem}-v{version}.md"
                candidate = (parent / name).relative_to(root).as_posix()
                path = _safe_vault_path(root, candidate)
                if not path.exists():
                    if version > 1:
                        selected = candidate
                    break
                if _without_memory_dates(path.read_text(encoding="utf-8")) == signature:
                    return {"action": action, "path": candidate, "reused": True}
                version += 1
        result = write_memory(
            root, db_path, title=title, folder="" if selected else folder, filename=selected,
            mode="append" if action == "append" else "create", **payload,
        )
    return {"action": action, **result}


def recent_memories(
    conn: sqlite3.Connection,
    *,
    days: int = 7,
    category: str | None = None,
    limit: int = 20,
    include_superseded: bool = False,
) -> dict[str, Any]:
    """Return recently updated memory notes and matching observation bullets."""
    cutoff = time.time() - max(0, int(days)) * 86400.0
    cat_filter = f"[{(category or '').strip().strip('[] ').lower()}]" if category and category.strip() else ""
    rows = conn.execute(
        "SELECT id, rel_path, mtime FROM files "
        "WHERE language = 'markdown' AND mtime >= ? "
        "ORDER BY mtime DESC, rel_path",
        (cutoff,),
    )

    results: list[dict[str, Any]] = []
    for r in rows:
        fid = int(r["id"])
        status, fm = _file_status(conn, fid)
        if status == "superseded" and not include_superseded:
            continue
        if cat_filter:
            obs_rows = conn.execute(
                "SELECT signature, docstring, line_start FROM nodes "
                "WHERE file_id = ? AND kind = 'observation' AND LOWER(signature) = ? "
                "ORDER BY line_start, id",
                (fid, cat_filter),
            ).fetchall()
            if not obs_rows:
                continue
        else:
            obs_rows = conn.execute(
                "SELECT signature, docstring, line_start FROM nodes "
                "WHERE file_id = ? AND kind = 'observation' ORDER BY line_start, id",
                (fid,),
            ).fetchall()

        results.append({
            "file": r["rel_path"],
            "title": str(fm.get("title") or posixpath.splitext(posixpath.basename(r["rel_path"]))[0]),
            "status": status,
            "mtime": dt.datetime.fromtimestamp(float(r["mtime"]), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tags": fm.get("tags") if isinstance(fm.get("tags"), list) else [],
            "observations": [
                {
                    "category": (o["signature"] or "").strip("[] "),
                    "text": o["docstring"],
                    "line": o["line_start"],
                }
                for o in obs_rows
            ],
        })
        if len(results) >= max(1, int(limit)):
            break

    return {
        "days": days,
        "category": category or None,
        "include_superseded": include_superseded,
        "count": len(results),
        "memories": results,
    }
