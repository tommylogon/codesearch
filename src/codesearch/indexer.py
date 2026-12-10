"""Directory scanner and incremental indexer.

Pipeline: scan -> hash -> parse changed files -> insert nodes, DEFINES/ANNOTATES edges,
FTS rows and raw refs -> resolve every ref into graph edges (CALLS, REFERENCES, IMPORTS,
INHERITS, LINKS_TO). Unchanged files (same content hash) are never re-parsed.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path
from urllib.parse import unquote

from pathspec import GitIgnoreSpec

from . import config, db, embedder, entity_linker, gap_reporter
from .parsers import character_card, csv_parser, html_parser, js_bridge, json_parser, md_parser, pdf_parser, py_parser, subtitle_parser

RESOLVED_KINDS = ("CALLS", "REFERENCES", "IMPORTS", "INHERITS", "LINKS_TO", "CONNECTS_TO", "MENTIONS")
JS_BATCH = 150
# Hashing a photo library is disk-latency bound, not CPU bound. Threads overlap the I/O.
READ_WORKERS = 8
PARSE_WORKERS = min(os.cpu_count() or 4, 8)
STORE_COMMIT_BATCH = 250
BUILTIN_ATTR_CALLS = {
    "get", "set", "has", "add", "delete", "clear", "keys", "values", "entries", "items",
    "push", "pop", "shift", "unshift", "slice", "splice", "map", "filter", "forEach",
    "reduce", "find", "some", "every", "includes", "indexOf", "join", "split", "trim",
    "replace", "startswith", "endswith", "lower", "upper", "strip", "lstrip", "rstrip",
    "append", "extend", "update", "copy", "toString", "valueOf", "then", "catch", "finally",
    "sort", "reverse", "popitem", "setdefault", "discard", "remove", "insert", "format",
}


def _lang_family(lang: str) -> str:
    if lang in ("typescript", "javascript", "html"):
        return "js"
    return lang


# --------------------------------------------------------------------------- scan
def _load_workspace_ignore(root: Path) -> GitIgnoreSpec:
    try:
        rules = (root / ".codesearchignore").read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return GitIgnoreSpec([])
    return GitIgnoreSpec.from_lines(rules.splitlines())


def scan(root: Path, progress=lambda msg: None, *, gaps: dict | None = None) -> tuple[list[dict], dict]:
    """Walk the repo. Returns (files, skipped) where skipped counts why files were left out."""
    files: list[dict] = []
    skipped = defaultdict(int)
    root = Path(root)
    ignore = _load_workspace_ignore(root)
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        dirnames[:] = [d for d in dirnames if d not in config.IGNORE_DIRS]
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        if ignore.patterns:
            kept = [d for d in dirnames if not ignore.match_file(f"{prefix}{d}/")]
            skipped["ignored_directories"] += len(dirnames) - len(kept)
            dirnames[:] = kept
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            lang = config.LANGUAGES.get(ext) or config.IMAGE_LANGUAGES.get(ext)
            if fn.lower() in ("kilo.db", "opencode.db"):
                lang = "agent-db"
            rel = fn if rel_dir == "." else f"{rel_dir}/{fn}"
            if ignore.patterns and ignore.match_file(rel):
                skipped["ignored_files"] += 1
                continue
            if rel.startswith(config.IGNORE_PREFIXES) or fn in config.IGNORE_FILES:
                skipped["vendored"] += 1
                continue
            if any(fnmatch(fn, pat) for pat in config.IGNORE_FILE_PATTERNS):
                skipped["generated_index"] += 1
                continue
            if lang is None:
                if ext and gaps is not None:
                    gap_reporter.add_gap(gaps, rel, "unsupported extension")
                    skipped["unsupported_extension"] += 1
                continue
            if fn.endswith(".d.ts"):
                skipped["declaration"] += 1
                continue
            full = Path(dirpath) / fn
            try:
                st = full.stat()
            except OSError:
                continue
            max_bytes = (config.MAX_JSON_BYTES if lang == "json"
                         else config.IMAGE_MAX_BYTES if lang == "image"
                         else config.MAX_FILE_BYTES)
            if max_bytes is not None and st.st_size > max_bytes:
                skipped["too_large"] += 1
                continue
            if (config.SKIP_JS_WITH_TS_SIBLING and ext == ".js"
                    and full.with_suffix(".ts").exists()):
                skipped["compiled_js"] += 1
                continue
            files.append({"rel": rel, "path": full, "language": lang,
                          "mtime": st.st_mtime, "size": st.st_size})
            if len(files) % 1500 == 0:
                progress(f"  [scan] discovered {len(files)} files so far (dir: {rel_dir}) ...")
    return files, dict(skipped)


def _read(path: Path) -> str | None:
    with path.open("rb") as fh:
        if b"\x00" in fh.read(4096):
            return None
    return path.read_text(encoding="utf-8", errors="replace")


def _hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def _hash_bytes(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _media_sidecars(path: Path) -> list[Path]:
    return [
        candidate for extension in (".txt", ".srt", ".vtt", ".json")
        for candidate in (path.with_suffix(extension), path.with_name(path.name + extension))
        if candidate.is_file()
    ]


def _media_description(paths: list[Path]) -> str:
    parts = []
    for path in paths:
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                text = stream.read(24_000).strip()
            if text:
                parts.append(text)
        except OSError:
            continue
    return "\n".join(parts)


def _image_dims(path: Path) -> str:
    """Pixel size, e.g. 1214x1295. It goes in the file node's docstring, which means it is
    also keyword-searchable and part of the filename embedding."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return f"{im.width}x{im.height}"
    except Exception:
        return ""


# --------------------------------------------------------------------------- parse
_CPU_PARSE_LANGS = ("python", "markdown", "text", "json", "csv", "html")


def _parse_cpu_one(item: tuple[str, str, str]) -> tuple[str, str, dict, float]:
    """Top-level picklable worker for multiprocess CPU-bound parsing."""
    rel, lang, text = item
    t0 = time.time()
    if lang == "python":
        res = py_parser.parse(text, rel)
    elif lang == "markdown":
        res = md_parser.parse(text, rel)
    elif lang == "text":
        if rel.lower().endswith((".srt", ".vtt")) or text.lstrip().startswith("WEBVTT"):
            res = subtitle_parser.parse(text, rel)
        else:
            res = md_parser.parse_text(text)
    elif lang == "json":
        res = json_parser.parse(text, rel)
    elif lang == "csv":
        res = csv_parser.parse(text, rel)
    elif lang == "html":
        res = html_parser.parse(text, rel)
    else:
        res = {"file_doc": "", "nodes": [], "refs": []}
    return rel, lang, res, (time.time() - t0) * 1000.0


def _parse_files(changed: list[dict], progress=lambda msg: None) -> tuple[dict[str, dict], list[str]]:
    """Return {rel: parsed} and a list of 'rel: reason' parse problems."""
    parsed: dict[str, dict] = {}
    problems: list[str] = []
    js_jobs: list[dict] = []
    html_scripts: dict[str, list[dict]] = {}
    cpu_jobs: list[tuple[str, str, str]] = []
    other_files: list[dict] = []

    for f in changed:
        lang = f["language"]
        if lang in _CPU_PARSE_LANGS:
            cpu_jobs.append((f["rel"], lang, f["text"]))
        else:
            other_files.append(f)

    if len(cpu_jobs) >= 64 and PARSE_WORKERS > 1:
        progress(f"  [parse] parsing {len(cpu_jobs)} files across {PARSE_WORKERS} worker processes ...")
        with ProcessPoolExecutor(max_workers=PARSE_WORKERS) as pool:
            for i, (rel, lang, res, f_ms) in enumerate(pool.map(_parse_cpu_one, cpu_jobs, chunksize=8), 1):
                parsed[rel] = res
                if lang == "html":
                    for i2, s in enumerate(res.get("scripts", [])):
                        js_jobs.append({"id": f"{rel}#{i2}", "text": s["text"], "ts": False, "offset": s["offset"]})
                    html_scripts[rel] = res.get("scripts", [])
                if i % 100 == 0 or i == len(cpu_jobs):
                    progress(f"  [parse {i}/{len(cpu_jobs)}] {rel} ({lang})")
                if f_ms >= 250.0:
                    n_cnt = len((res or {}).get("nodes") or ())
                    progress(f"    -> parsed {rel} in {f_ms:.0f}ms ({n_cnt} nodes)")
    else:
        for i, item in enumerate(cpu_jobs, 1):
            rel, lang, res, f_ms = _parse_cpu_one(item)
            parsed[rel] = res
            if lang == "html":
                for i2, s in enumerate(res.get("scripts", [])):
                    js_jobs.append({"id": f"{rel}#{i2}", "text": s["text"], "ts": False, "offset": s["offset"]})
                html_scripts[rel] = res.get("scripts", [])
            if lang == "text" or len(changed) <= 250 or i % 25 == 0 or i == len(cpu_jobs):
                progress(f"  [parse {i}/{len(cpu_jobs)}] {rel} ({lang}, {len(item[2]):,} chars)")
            if f_ms >= 250.0:
                n_cnt = len((res or {}).get("nodes") or ())
                progress(f"    -> parsed {rel} in {f_ms:.0f}ms ({n_cnt} nodes)")

    for f in other_files:
        f_t0 = time.time()
        text, lang, rel = f["text"], f["language"], f["rel"]
        if lang in ("typescript", "javascript"):
            js_jobs.append({"id": rel, "text": text, "ts": lang == "typescript", "offset": 0})
        elif lang == "pdf":
            res = pdf_parser.parse(f["path"], rel, progress=progress)
            f["lines"] = res.get("page_count", 0)
            parsed[rel] = res
        elif lang == "agent-db":
            from .extractors import agent_db

            parsed[rel] = agent_db.parse(f["path"])
        elif lang in ("image", "audio", "video"):
            card_res = character_card.parse_png_card(f["path"], rel) if lang == "image" else None
            if card_res is not None:
                parsed[rel] = card_res
            else:
                parsed[rel] = {"file_doc": "", "nodes": [], "refs": []}
            description = f.get("media_description", "")
            if description:
                parsed[rel]["file_doc"] = "\n".join(filter(None, (parsed[rel]["file_doc"], description)))
        f_ms = (time.time() - f_t0) * 1000.0
        if f_ms >= 250.0:
            n_cnt = len((parsed.get(rel) or {}).get("nodes") or ())
            progress(f"    -> parsed {rel} in {f_ms:.0f}ms ({n_cnt} nodes)")
    results: dict[str, dict] = {}
    if js_jobs:
        progress(f"  [parse:js] running Acorn AST bridge on {len(js_jobs)} JS/TS script(s) ...")
    for i in range(0, len(js_jobs), JS_BATCH):
        batch = js_jobs[i:i + JS_BATCH]
        results.update(js_bridge.parse_batch(batch))
        progress(f"  [parse:js] completed {min(i + JS_BATCH, len(js_jobs))}/{len(js_jobs)} JS/TS script(s)")
    for f in changed:
        rel, lang = f["rel"], f["language"]
        if lang in ("typescript", "javascript"):
            res = results.get(rel, {"error": "no result"})
            if "error" in res:
                problems.append(f"{rel}: {res['error']}")
                parsed[rel] = {"file_doc": "", "nodes": [], "refs": []}
            else:
                parsed[rel] = res
        elif lang == "html":
            base = parsed[rel]
            for i, _ in enumerate(html_scripts.get(rel, [])):
                res = results.get(f"{rel}#{i}", {"error": "no result"})
                if "error" in res:
                    problems.append(f"{rel} <script> {i}: {res['error']}")
                    continue
                base["nodes"].extend(res["nodes"])
                base["refs"].extend(res["refs"])
    for rel, res in parsed.items():
        for msg in res.get("problems", []):
            problems.append(f"{rel}: {msg}")
    return parsed, problems


# --------------------------------------------------------------------------- insert
def _annotation_target(c: dict, others: list[dict]) -> int | None:
    """The node a comment describes: the one starting right after it, else the
    innermost node containing it. Returns an index into `others`."""
    best, best_key = None, None
    for i, n in enumerate(others):
        gap = n["line_start"] - c["line_end"]
        if 1 <= gap <= 2:
            key = (gap, -(n["line_end"] - n["line_start"]))
            if best_key is None or key < best_key:
                best, best_key = i, key
    if best is not None:
        return best
    best_span = None
    for i, n in enumerate(others):
        if n["line_start"] <= c["line_start"] and n["line_end"] >= c["line_end"]:
            span = n["line_end"] - n["line_start"]
            if best_span is None or span < best_span:
                best, best_span = i, span
    return best


_INSERT_CHUNK = 50_000


def _insert_file(conn: sqlite3.Connection, f: dict, parsed: dict, progress=lambda msg: None) -> int:
    rel = f["rel"]
    is_image = f["language"] == "image"
    is_pdf = f["language"] == "pdf"
    lines = 0 if f["language"] in ("image", "audio", "video") else int(f.get("lines", 0)) if is_pdf else f["text"].count("\n") + 1
    cur = conn.execute("INSERT INTO files(rel_path, language, hash, mtime, lines) VALUES (?,?,?,?,?)",
                       (rel, f["language"], f["hash"], f["mtime"], lines))
    file_id = cur.lastrowid

    next_id = (conn.execute("SELECT COALESCE(MAX(id), 0) FROM nodes").fetchone()[0] or 0) + 1
    file_node = next_id
    next_id += 1

    doc = parsed.get("file_doc", "") or (_image_dims(f["path"]) if is_image else "")
    file_sig = str(parsed.get("file_signature") or f["language"])
    conn.execute(
        "INSERT INTO nodes(id, file_id, kind, name, qualified_name, parent_id, signature, docstring, source,"
        " line_start, line_end) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (file_node, file_id, "file", posixpath.basename(rel), rel, None, file_sig, doc, "", 1, max(lines, 1)),
    )
    file_row_obj = {"kind": "file", "name": posixpath.basename(rel), "qualified_name": rel,
                    "signature": file_sig, "docstring": doc, "source": "", "rel_path": rel}
    file_parts = [(file_node, part, embedder.text_hash(text))
                  for part, text in embedder.part_texts(file_row_obj).items()]
    if file_parts:
        conn.executemany("INSERT OR REPLACE INTO node_parts(node_id, part, hash) VALUES (?,?,?)", file_parts)
    db.insert_fts(conn, [db.fts_row(file_node, posixpath.basename(rel), "", file_sig, doc, rel, "")])

    nodes_raw = parsed["nodes"]
    qnames: list[str] = []
    node_ids: list[int] = []
    ids: dict[str, int] = {}
    has_comments = False
    for n in nodes_raw:
        qn = n["qname"]
        if qn in ids:
            qn = f"{qn}@{n['line_start']}"
        nid = next_id
        next_id += 1
        ids[qn] = nid
        qnames.append(qn)
        node_ids.append(nid)
        if n["kind"] == "comment":
            has_comments = True

    total = len(nodes_raw)
    node_sql = (
        "INSERT INTO nodes(id, file_id, kind, name, qualified_name, parent_id, signature, docstring, source,"
        " line_start, line_end) VALUES (?,?,?,?,?,?,?,?,?,?,?)"
    )
    edge_sql = "INSERT OR IGNORE INTO edges(source_id, target_id, kind, meta) VALUES (?,?,?,?)"
    part_sql = "INSERT OR REPLACE INTO node_parts(node_id, part, hash) VALUES (?,?,?)"

    for start in range(0, total, _INSERT_CHUNK):
        end = min(start + _INSERT_CHUNK, total)
        node_rows: list[tuple] = []
        edge_rows: list[tuple] = []
        part_rows: list[tuple] = []
        fts_rows: list[tuple] = []
        for idx in range(start, end):
            n = nodes_raw[idx]
            nid = node_ids[idx]
            qn = qnames[idx]
            full_qname = f"{rel}::{qn}" if qn else rel
            parent = ids.get(n["parent"]) if n["parent"] else None
            node_rows.append((nid, file_id, n["kind"], n["name"], full_qname, parent,
                              n["signature"], n["docstring"], n["source"], n["line_start"], n["line_end"]))
            fts_rows.append(db.fts_row(nid, n["name"], qn, n["signature"], n["docstring"], rel, n["source"]))
            row_obj = {"kind": n["kind"], "name": n["name"], "qualified_name": full_qname,
                       "signature": n["signature"], "docstring": n["docstring"],
                       "source": n["source"], "rel_path": rel}
            for part, text in embedder.part_texts(row_obj).items():
                part_rows.append((nid, part, embedder.text_hash(text)))
            if n["kind"] != "comment":
                edge_rows.append((parent if parent is not None else file_node, nid, "DEFINES", ""))
        conn.executemany(node_sql, node_rows)
        if edge_rows:
            conn.executemany(edge_sql, edge_rows)
        if part_rows:
            conn.executemany(part_sql, part_rows)
        db.insert_fts(conn, fts_rows)
        if total >= 100_000:
            progress(f"  storing {rel}: {end}/{total} nodes")

    if has_comments:
        others = [(nodes_raw[i], node_ids[i]) for i in range(total) if nodes_raw[i]["kind"] != "comment"]
        other_dicts = [o[0] for o in others]
        ann_edges: list[tuple] = []
        for i, n in enumerate(nodes_raw):
            if n["kind"] != "comment":
                continue
            idx = _annotation_target(n, other_dicts)
            target = others[idx][1] if idx is not None else file_node
            ann_edges.append((node_ids[i], target, "ANNOTATES", ""))
        if ann_edges:
            conn.executemany(edge_sql, ann_edges)

    ref_rows = []
    for r in parsed["refs"]:
        src = file_node if r["source"] == "" else ids.get(r["source"])
        if src is None:
            continue
        ref_rows.append((src, r["kind"], r["target"], r.get("qualifier", ""), r.get("meta", "")))
    if ref_rows:
        conn.executemany("INSERT INTO refs(source_id, kind, target, qualifier, meta) VALUES (?,?,?,?,?)", ref_rows)
    return file_id


# --------------------------------------------------------------------------- resolve
def resolve(conn: sqlite3.Connection, root: Path | None = None) -> dict:
    """Rebuild every resolved edge from the refs table."""
    conn.execute("DELETE FROM edges WHERE kind IN (%s)" % ",".join("?" * len(RESOLVED_KINDS)),
                 RESOLVED_KINDS)
    refs = conn.execute("SELECT source_id, kind, target, qualifier, meta FROM refs ORDER BY id").fetchall()
    if not refs:
        return {}

    rel_by_file: dict[int, str] = {}
    fam_by_file: dict[int, str] = {}
    for r in conn.execute("SELECT id, rel_path, language FROM files"):
        rel_by_file[r["id"]] = r["rel_path"]
        fam_by_file[r["id"]] = _lang_family(r["language"])
    file_by_rel = {v: k for k, v in rel_by_file.items()}
    file_node = {r["file_id"]: r["id"] for r in conn.execute("SELECT id, file_id FROM nodes WHERE kind='file'")}

    def _by_ids(cols: str, where_col: str, id_list: list[int], extra: str = ""):
        rows = []
        for off in range(0, len(id_list), 800):
            chunk = id_list[off:off + 800]
            ph = ",".join("?" * len(chunk))
            rows.extend(conn.execute(f"SELECT {cols} FROM nodes WHERE {where_col} IN ({ph}) {extra}", chunk))
        return rows

    node_file: dict[int, int] = {}
    node_parent: dict[int, int | None] = {}
    node_name: dict[int, str] = {}
    source_ids = sorted({r["source_id"] for r in refs})
    for r in _by_ids("id, file_id, name, parent_id", "id", source_ids):
        node_file[r["id"]] = r["file_id"]
        node_parent[r["id"]] = r["parent_id"]
        node_name[r["id"]] = r["name"]

    ref_kinds = {r["kind"] for r in refs}
    by_name: dict[str, list[tuple]] = defaultdict(list)
    by_qname: dict[str, int] = {}
    if ref_kinds & {"CALLS", "REFERENCES", "INHERITS"}:
        missing_parents: set[int] = set()
        for r in conn.execute(
            "SELECT id, file_id, kind, name, qualified_name, parent_id FROM nodes "
            "WHERE kind IN ('function', 'method', 'class', 'variable')"
        ):
            node_file[r["id"]] = r["file_id"]
            node_parent[r["id"]] = r["parent_id"]
            node_name[r["id"]] = r["name"]
            by_qname[r["qualified_name"]] = r["id"]
            by_name[r["name"]].append((r["id"], r["file_id"], r["kind"], r["parent_id"]))
            if r["parent_id"] is not None:
                missing_parents.add(r["parent_id"])
        need_parents = sorted(pid for pid in missing_parents if pid not in node_name)
        if need_parents:
            for r in _by_ids("id, name", "id", need_parents):
                node_name[r["id"]] = r["name"]
        class_ref_files = sorted({
            node_file[r["source_id"]] for r in refs
            if r["kind"] == "REFERENCES" and r["qualifier"].startswith("class:") and r["source_id"] in node_file
        })
        if class_ref_files:
            for r in _by_ids("id, qualified_name", "file_id", class_ref_files):
                by_qname[r["qualified_name"]] = r["id"]

    # JSON records are link targets: a `target`/`way_id`/`area_from` value names a record
    # in the same file, while `task:*` qualifiers resolve taskweave task records across files.
    record_by_file: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    task_record_by_id: dict[str, list[int]] = defaultdict(list)
    if "CONNECTS_TO" in ref_kinds:
        connect_files = sorted({
            node_file[r["source_id"]] for r in refs
            if r["kind"] == "CONNECTS_TO" and r["source_id"] in node_file
        })
        for r in _by_ids("id, file_id, name, qualified_name", "file_id", connect_files, "AND kind = 'record'"):
            keys = {r["name"].strip().lower()}
            tail = r["qualified_name"].split("::", 1)[-1].rsplit("::", 1)[-1]
            keys.add(tail.strip().lower())
            for k in keys:
                if k:
                    record_by_file[r["file_id"]][k].append(r["id"])
        has_task_connects = any(
            r["kind"] == "CONNECTS_TO" and (r["qualifier"] or "").startswith("task:")
            for r in refs
        )
        if has_task_connects:
            for r in conn.execute(
                "SELECT id, name FROM nodes WHERE kind = 'record' AND signature LIKE 'task [%'"
            ):
                k = (r["name"] or "").strip().lower()
                if k:
                    task_record_by_id[k].append(int(r["id"]))

    ent_lexicon = entity_linker.build_entity_lexicon(conn)

    root_posix = Path(root or config.REPO_ROOT).resolve().as_posix().rstrip("/").lower()

    # Markdown, structured text, and PDF sections can be linked by heading name or anchor.
    section_by_name: dict[str, list[int]] = defaultdict(list)
    section_by_file: dict[int, list[tuple[str, int]]] = defaultdict(list)
    if any(r["kind"] == "LINKS_TO" and r["qualifier"] in ("wiki", "section") for r in refs):
        for r in conn.execute("SELECT id, file_id, name, signature FROM nodes WHERE kind = 'section'"):
            sig = (r["signature"] or "").strip().lower()
            if sig.startswith("page "):
                continue
            k = re.sub(r"\s+", " ", r["name"]).strip().lower()
            if k and k not in ("(intro)", "(text)", "table of contents"):
                section_by_name[k].append(r["id"])
                section_by_file[r["file_id"]].append((k, r["id"]))

    out: list[tuple] = []
    counts: dict[str, int] = defaultdict(int)
    explicit_links: set[tuple[int, int]] = set()

    def emit(src, dst, kind, meta=""):
        if src != dst:
            out.append((src, dst, kind, meta))
            counts[kind] += 1
            if kind == "LINKS_TO":
                explicit_links.add((src, dst))

    # ---- module resolvers
    py_mod: dict[str, int] = {}
    for rel, fid in file_by_rel.items():
        if rel.endswith(".py"):
            stem = rel[:-3]
            if stem.endswith("/__init__"):
                stem = stem[: -len("/__init__")]
            py_mod[stem] = fid
    stem_to_files: dict[str, list[int]] = defaultdict(list)
    for rel, fid in file_by_rel.items():
        stem_to_files[posixpath.splitext(posixpath.basename(rel))[0].lower()].append(fid)
    # Also map Markdown frontmatter `title:` and first H1 heading to file_id for [[Note Title]] resolution.
    if any(r["kind"] == "LINKS_TO" and r["qualifier"] in ("wiki", "wiki_rel") for r in refs):
        for r in conn.execute(
            "SELECT n.file_id, n.docstring FROM nodes n JOIN files f ON f.id = n.file_id "
            "WHERE n.kind = 'file' AND f.language = 'markdown' AND n.docstring != ''"
        ):
            fm_meta = md_parser.parse_frontmatter_meta(r["docstring"])
            title_val = str(fm_meta.get("title") or "").strip().lower()
            if title_val and r["file_id"] not in stem_to_files[title_val]:
                stem_to_files[title_val].append(r["file_id"])
        for r in conn.execute(
            "SELECT n.file_id, n.name FROM nodes n JOIN files f ON f.id = n.file_id "
            "WHERE n.kind = 'section' AND f.language = 'markdown' AND n.signature LIKE '# %'"
        ):
            h1_key = (r["name"] or "").strip().lower()
            if h1_key and r["file_id"] not in stem_to_files[h1_key]:
                stem_to_files[h1_key].append(r["file_id"])

    def resolve_py(source_rel: str, module: str, level: int, names: list[str]) -> list[int]:
        found: list[int] = []
        if level > 0:
            base = posixpath.dirname(source_rel)
            for _ in range(level - 1):
                base = posixpath.dirname(base)
            parts = module.split(".") if module else []
            path = posixpath.join(base, *parts) if parts else base
            path = posixpath.normpath(path) if path else ""
            cands = [path] if module else []
            cands += [posixpath.join(path, n) for n in names]
        else:
            path = module.replace(".", "/")
            cands = [path] + [f"{path}/{n}" for n in names]
        for c in cands:
            c = c.lstrip("./") if level == 0 else c
            if c in py_mod:
                found.append(py_mod[c])
            elif level == 0:
                suffix = "/" + c
                hits = [fid for stem, fid in py_mod.items() if stem.endswith(suffix)]
                if len(hits) == 1:
                    found.append(hits[0])
        return list(dict.fromkeys(found))

    def resolve_path(source_rel: str, target: str) -> int | None:
        target = target.split("?")[0].split("#")[0]
        if not target or "://" in target:
            return None
        if target.startswith("/"):
            base = target.lstrip("/")
        elif target.startswith("."):
            base = posixpath.normpath(posixpath.join(posixpath.dirname(source_rel), target))
        else:
            sibling = posixpath.normpath(posixpath.join(posixpath.dirname(source_rel), target))
            if sibling in file_by_rel:
                return file_by_rel[sibling]
            return None
        variants = [base]
        stem, ext = posixpath.splitext(base)
        if ext in (".js", ".mjs", ".cjs"):
            variants.append(stem + ".ts")
        variants += [base + e for e in (".ts", ".js", ".mjs", ".py", ".md")]
        variants += [base + "/index.ts", base + "/index.js"]
        for v in variants:
            if v in file_by_rel:
                return file_by_rel[v]
        return None

    # ---- imports first: REFERENCES resolution needs the imported-file sets
    imported: dict[int, set[int]] = defaultdict(set)
    for r in refs:
        if r["kind"] != "IMPORTS":
            continue
        src_file = node_file[r["source_id"]]
        src_rel = rel_by_file[src_file]
        if src_rel.endswith(".py"):
            names = [n for n in r["meta"].split(",") if n and n != "*"]
            targets = resolve_py(src_rel, r["target"], int(r["qualifier"] or 0), names)
        else:
            t = resolve_path(src_rel, r["target"])
            targets = [t] if t is not None else []
        for t in targets:
            if t != src_file:
                imported[src_file].add(t)
                emit(file_node[src_file], file_node[t], "IMPORTS", r["meta"] if len(r["meta"]) < 200 else "")

    def pick(cands, src_id, src_file, src_parent, qualifier, allow_methods, target_name):
        src_fam = fam_by_file.get(src_file)
        pool = [c for c in cands
                if (allow_methods or c[2] != "method") and fam_by_file.get(c[1]) == src_fam]
        if qualifier == "self" and src_parent is not None:
            same = [c for c in pool if c[3] == src_parent]
            if same:
                return same
        if qualifier.startswith("recv:"):
            recv = qualifier[5:].lower()
            by_recv = [c for c in pool if c[3] is not None and (
                node_name.get(c[3], "").lower() in (recv, recv + "impl"))]
            if by_recv:
                return by_recv
        if qualifier not in ("", "self"):
            pool = [c for c in pool if c[0] != src_id]
            if target_name in BUILTIN_ATTR_CALLS:
                return []
        same_file = [c for c in pool if c[1] == src_file]
        if same_file:
            return same_file
        in_imports = [c for c in pool if c[1] in imported.get(src_file, ())]
        if in_imports:
            return in_imports[:config.MAX_AMBIGUOUS_TARGETS]
        if len(pool) <= config.MAX_AMBIGUOUS_TARGETS:
            return pool
        return []

    for r in refs:
        kind, src = r["kind"], r["source_id"]
        if kind == "IMPORTS":
            continue
        src_file = node_file[src]
        src_fam = fam_by_file.get(src_file)
        if kind == "CALLS":
            cands = [c for c in by_name.get(r["target"], ()) if c[2] in ("function", "method", "class")]
            allow_methods = r["qualifier"] != ""
            for c in pick(cands, src, src_file, node_parent.get(src), r["qualifier"], allow_methods, r["target"]):
                emit(src, c[0], "CALLS")
        elif kind == "REFERENCES":
            if r["qualifier"] == "repo_path":
                target_file = file_by_rel.get(r["target"])
                if target_file in file_node:
                    emit(src, file_node[target_file], "REFERENCES", r["meta"])
            elif r["qualifier"].startswith("class:"):
                qn = f"{rel_by_file[src_file]}::{r['qualifier'][6:]}::{r['target']}"
                tgt = by_qname.get(qn)
                if tgt is not None:
                    emit(src, tgt, "REFERENCES", r["meta"])
            elif r["qualifier"] == "attr":
                # obj.attr on some other object: the receiver type is unknown, so link only
                # when the attribute name is distinctive (few variables carry it in the same language).
                cands = [c for c in by_name.get(r["target"], ())
                         if c[2] == "variable" and fam_by_file.get(c[1]) == src_fam]
                if 0 < len(cands) <= config.MAX_AMBIGUOUS_TARGETS:
                    for c in cands:
                        emit(src, c[0], "REFERENCES", r["meta"])
            else:
                for c in by_name.get(r["target"], ()):
                    if c[2] == "variable" and c[3] is None and (
                            c[1] == src_file or c[1] in imported.get(src_file, ())):
                        emit(src, c[0], "REFERENCES", r["meta"])
        elif kind == "INHERITS":
            cands = [c for c in by_name.get(r["target"], ())
                     if c[2] == "class" and fam_by_file.get(c[1]) == src_fam]
            same = [c for c in cands if c[1] == src_file]
            chosen = same or (cands if len(cands) == 1 else [c for c in cands if c[1] in imported.get(src_file, ())])
            for c in chosen:
                emit(src, c[0], "INHERITS")
        elif kind == "LINKS_TO":
            src_rel = rel_by_file[src_file]
            if r["qualifier"] in ("wiki", "wiki_rel"):
                name = r["target"].strip()
                stem = posixpath.basename(name).lower()
                hits = stem_to_files.get(stem, [])
                if not hits:
                    hits = stem_to_files.get(name.lower(), [])
                if "/" in name:
                    narrowed = [h for h in hits if posixpath.splitext(rel_by_file[h])[0].lower().endswith(name.lower())]
                    hits = narrowed or hits
                edge_meta = r["meta"] if r["qualifier"] == "wiki_rel" else ""
                for h in hits[:config.MAX_AMBIGUOUS_TARGETS]:
                    emit(src, file_node[h], "LINKS_TO", edge_meta)

                # Also link directly to matching markdown section headings (only for standard untyped wiki links)
                if r["qualifier"] == "wiki":
                    target_sec = (r["meta"] or name).strip().lower()
                    sec_hits = section_by_name.get(target_sec, [])
                    if not sec_hits and not hits:
                        sec_hits = [sid for sname, sids in section_by_name.items() if target_sec in sname for sid in sids]
                    for sid in sec_hits[:config.MAX_AMBIGUOUS_TARGETS]:
                        emit(src, sid, "LINKS_TO")
            elif r["qualifier"] == "section":
                target_sec = re.sub(r"\s+", " ", r["target"]).strip().lower()
                if len(target_sec) >= 2:
                    local_secs = section_by_file.get(src_file, ())
                    hits = [nid for sname, nid in local_secs if sname == target_sec]
                    if not hits:
                        hits = [
                            nid for sname, nid in local_secs
                            if sname.startswith(target_sec + ":")
                            or sname.startswith(target_sec + " ")
                            or target_sec in sname
                        ]
                    if not hits:
                        hits = section_by_name.get(target_sec, [])
                    if not hits:
                        hits = [
                            sid for sname, sids in section_by_name.items()
                            if sname.startswith(target_sec + ":") or sname.startswith(target_sec + " ")
                            for sid in sids
                        ]
                    for sid in hits[:config.MAX_AMBIGUOUS_TARGETS]:
                        emit(src, sid, "LINKS_TO", "section")
            elif r["qualifier"] == "entity":
                for t in entity_linker.resolve_entity_name(r["target"], ent_lexicon):
                    if t != src_file and t in file_node:
                        emit(src, file_node[t], "LINKS_TO", "entity")
            else:
                raw_t = r["target"]
                if raw_t.lower().startswith("file://"):
                    cand = unquote(re.sub(r"^file://+", "", raw_t, flags=re.IGNORECASE)).replace("\\", "/")
                    if cand.lower().startswith(root_posix + "/"):
                        raw_t = cand[len(root_posix) + 1:]
                    else:
                        raw_t = cand.lstrip("/")
                t = file_by_rel.get(raw_t.lstrip("./"))
                if t is None:
                    t = resolve_path(src_rel, raw_t) if raw_t.startswith(("/", ".")) else None
                if t is None:
                    sibling = posixpath.normpath(posixpath.join(posixpath.dirname(src_rel), raw_t))
                    t = file_by_rel.get(sibling)
                if t is not None:
                    emit(src, file_node[t], "LINKS_TO")
        elif kind == "CONNECTS_TO":
            key = r["target"].strip().lower()
            qual = r["qualifier"] or ""
            if qual.startswith("task:"):
                for c in task_record_by_id.get(key, [])[:config.MAX_AMBIGUOUS_TARGETS]:
                    emit(src, c, "CONNECTS_TO", qual)
            else:
                for c in record_by_file.get(src_file, {}).get(key, [])[:config.MAX_AMBIGUOUS_TARGETS]:
                    emit(src, c, "CONNECTS_TO", qual)

    if not ent_lexicon.is_empty:
        mention_edges = entity_linker.scan_prose_mentions(
            conn,
            ent_lexicon,
            explicit_links=explicit_links,
            file_node_by_file=file_node,
        )
        if mention_edges:
            out.extend(mention_edges)
            counts["MENTIONS"] += len(mention_edges)

    conn.executemany("INSERT OR IGNORE INTO edges(source_id, target_id, kind, meta) VALUES (?,?,?,?)", out)
    return dict(counts)


# --------------------------------------------------------------------------- driver
def index(conn: sqlite3.Connection, root: Path | None = None, force: bool = False,
          progress=lambda msg: None) -> dict:
    from . import interpreter

    root = Path(root or config.REPO_ROOT)
    t0 = time.time()
    progress(f"[index] scanning directory tree: {root} (force={force}) ...")
    gaps: dict = {}
    files, skipped = scan(root, progress=progress, gaps=gaps)
    t_scan = time.time() - t0
    progress(f"[index] scan complete in {t_scan:.2f}s: {len(files)} indexable files on disk (skipped={skipped})")

    t_db0 = time.time()
    existing = {r["rel_path"]: r for r in conn.execute("SELECT id, rel_path, hash, mtime FROM files")}
    progress(f"[index] loaded {len(existing)} existing file records from DB in {time.time() - t_db0:.2f}s")
    on_disk = {f["rel"] for f in files}

    removed = [rel for rel in existing if rel not in on_disk]
    for rel in removed:
        progress(f"  [remove] {rel}")
        db.delete_file(conn, existing[rel]["id"])

    changed: list[dict] = []
    unchanged = 0

    # Only files whose mtime moved are re-read. The read is I/O bound (a photo library is
    # tens of GB), so it runs on a thread pool: disk latency overlaps instead of stacking.
    todo_read: list[dict] = []
    for f in files:
        prev = existing.get(f["rel"])
        if f["language"] in ("image", "audio", "video"):
            f["media_sidecars"] = _media_sidecars(f["path"])
            for sidecar in f["media_sidecars"]:
                try:
                    f["mtime"] = max(f["mtime"], sidecar.stat().st_mtime)
                except OSError:
                    continue
        if prev and not force and prev["mtime"] == f["mtime"] and not f["rel"].lower().endswith(".txt"):
            unchanged += 1
        else:
            todo_read.append(f)
    progress(f"[index] mtime diff: {len(todo_read)} to hash-check, {unchanged} unchanged by mtime, {len(removed)} removed")

    def _read_one(f: dict) -> tuple[dict, str | None]:
        """Return (file, None) or (file, skip-reason)."""
        if f["language"] in ("image", "audio", "video", "pdf", "agent-db"):
            try:
                raw = f["path"].read_bytes()
            except OSError:
                return f, "unreadable"
            f["text"] = ""                 # never UTF-8 decoded: images are pixels, PDFs are parsed per page
            f["hash"] = _hash_bytes(raw)
            if f.get("media_sidecars"):
                f["media_description"] = _media_description(f["media_sidecars"])
                if f["media_description"]:
                    f["hash"] = _hash(f["hash"] + "\0" + f["media_description"])
            return f, None
        text = _read(f["path"])
        if text is None:
            return f, "binary"
        f["text"] = text
        f["hash"] = _hash(text)
        if f["rel"].lower().endswith(".txt"):
            sidecar = interpreter.sidecar_path(root, f["rel"])
            try:
                f["interpreted"] = interpreter.read_sections(sidecar, text)
                f["hash"] = _hash(text + "\0" + json.dumps(f["interpreted"], sort_keys=True))
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as exc:
                f["interpret_warning"] = f"{f['rel']}: interpretation ignored: {exc}"
        return f, None

    t_read = time.time()
    read = 0
    interpretation_warnings = []
    if todo_read:
        with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
            for f, skip in pool.map(_read_one, todo_read):
                read += 1
                if skip:
                    skipped[skip] = skipped.get(skip, 0) + 1
                    progress(f"  [skip:{skip}] {f['rel']}")
                    continue
                prev = existing.get(f["rel"])
                if "interpret_warning" in f:
                    interpretation_warnings.append(f["interpret_warning"])
                if prev and not force and prev["hash"] == f["hash"]:
                    conn.execute("UPDATE files SET mtime = ? WHERE id = ?", (f["mtime"], prev["id"]))
                    unchanged += 1
                    continue
                changed.append(f)
                if len(todo_read) <= 50 or read % 50 == 0 or read == len(todo_read):
                    rate = read / max(time.time() - t_read, 1e-6)
                    progress(f"  [hash] {read}/{len(todo_read)} hashed ({len(changed)} content-changed, {rate:.0f}/s): {f['rel']}")
    progress(f"scan: {len(files)} files, {len(changed)} changed, {unchanged} unchanged, "
             f"{len(removed)} removed, skipped {skipped}")

    problems: list[str] = interpretation_warnings
    if changed:
        t_parse = time.time()
        progress(f"[index] parsing {len(changed)} changed file(s) ...")
        parsed, parse_problems = _parse_files(changed, progress)
        problems.extend(parse_problems)
        parse_gaps = {
            (rel.split(" <script> ", 1)[0],
             "no extractable text" if "no extractable text" in reason else "parse failure")
            for rel, _, reason in (problem.partition(": ") for problem in parse_problems)
        }
        for rel, cause in sorted(parse_gaps):
            gap_reporter.add_gap(gaps, rel, cause)
        t_store = time.time()
        for i, f in enumerate(changed, 1):
            t_f0 = time.time()
            prev = existing.get(f["rel"])
            p_res = parsed.pop(f["rel"])
            if f.get("interpreted"):
                p_res["nodes"].extend(interpreter.section_nodes(f["interpreted"]))
            n_nodes = len(p_res.get("nodes") or ())
            n_refs = len(p_res.get("refs") or ())
            if prev:
                if n_nodes >= 1000:
                    progress(f"  [store {i}/{len(changed)}] replacing old DB rows for {f['rel']} ({n_nodes} new nodes) ...")
                db.delete_file(conn, prev["id"])
            _insert_file(conn, f, p_res, progress=progress)
            f.pop("text", None)
            if i % STORE_COMMIT_BATCH == 0:
                conn.commit()
                progress(f"  [checkpoint] committed {i}/{len(changed)} files to DB")
            dt_ms = (time.time() - t_f0) * 1000.0
            rate = i / max(time.time() - t_store, 1e-6)
            progress(f"  [store {i}/{len(changed)}] {f['rel']} ({f['language']}, {n_nodes} nodes, {n_refs} refs, {dt_ms:.0f}ms, {rate:.1f} files/s)")
        conn.commit()
        progress(f"parsed and stored {len(changed)} files in {time.time() - t_parse:.2f}s")

    counts = {}
    if changed or removed or force:
        t_res = time.time()
        progress("[index] resolving cross-file graph edges (CALLS, REFERENCES, IMPORTS, LINKS_TO, CONNECTS_TO) ...")
        counts = resolve(conn, root=root)
        progress(f"resolved edges in {time.time() - t_res:.2f}s: {counts}")
        db.bump_vec_generation(conn)
    db.set_meta(conn, "indexed_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
    conn.commit()
    return {"files": len(files), "changed": len(changed), "unchanged": unchanged,
            "removed": len(removed), "skipped": skipped, "problems": problems, "gaps": gaps,
            "edges": counts, "seconds": round(time.time() - t0, 2)}


def _resolve_links_for_files(
    conn: sqlite3.Connection,
    touched_file_ids: list[int],
    *,
    root: Path | None = None,
) -> dict[str, int]:
    """Incrementally resolve outgoing and incoming LINKS_TO refs touching `touched_file_ids`."""
    if not touched_file_ids:
        return {}
    touched_set = set(touched_file_ids)
    file_rows = conn.execute("SELECT id, rel_path, language FROM files").fetchall()
    file_by_rel = {r["rel_path"]: r["id"] for r in file_rows}
    rel_by_file = {r["id"]: r["rel_path"] for r in file_rows}
    file_node = {
        r["file_id"]: r["id"]
        for r in conn.execute("SELECT id, file_id FROM nodes WHERE kind = 'file'")
    }
    stem_to_files: dict[str, list[int]] = defaultdict(list)
    touched_keys: set[str] = set()
    for rel, fid in file_by_rel.items():
        st = posixpath.splitext(posixpath.basename(rel))[0].lower()
        stem_to_files[st].append(fid)
        if fid in touched_set:
            touched_keys.add(st)
            touched_keys.add(posixpath.splitext(rel)[0].lower())
    for r in conn.execute(
        "SELECT n.file_id, n.docstring FROM nodes n JOIN files f ON f.id = n.file_id "
        "WHERE n.kind = 'file' AND f.language = 'markdown' AND n.docstring != ''"
    ):
        fm_meta = md_parser.parse_frontmatter_meta(r["docstring"])
        title_val = str(fm_meta.get("title") or "").strip().lower()
        if title_val:
            if r["file_id"] not in stem_to_files[title_val]:
                stem_to_files[title_val].append(r["file_id"])
            if r["file_id"] in touched_set:
                touched_keys.add(title_val)
    for r in conn.execute(
        "SELECT n.file_id, n.name FROM nodes n JOIN files f ON f.id = n.file_id "
        "WHERE n.kind = 'section' AND f.language = 'markdown' AND n.signature LIKE '# %'"
    ):
        h1_key = (r["name"] or "").strip().lower()
        if h1_key:
            if r["file_id"] not in stem_to_files[h1_key]:
                stem_to_files[h1_key].append(r["file_id"])
            if r["file_id"] in touched_set:
                touched_keys.add(h1_key)

    placeholders = ",".join("?" * len(touched_file_ids))
    # Remove stale outgoing LINKS_TO and MENTIONS edges from touched files.
    conn.execute(
        f"DELETE FROM edges WHERE kind IN ('LINKS_TO', 'MENTIONS') AND source_id IN "
        f"(SELECT id FROM nodes WHERE file_id IN ({placeholders}))",
        touched_file_ids,
    )

    ent_lexicon = entity_linker.build_entity_lexicon(conn)

    # Fetch outgoing LINKS_TO refs from touched files AND incoming wiki/path refs matching touched stems/titles.
    out_refs = conn.execute(
        f"SELECT r.source_id, r.kind, r.target, r.qualifier, r.meta, n.file_id AS src_file "
        f"FROM refs r JOIN nodes n ON n.id = r.source_id "
        f"WHERE r.kind = 'LINKS_TO' AND n.file_id IN ({placeholders})",
        touched_file_ids,
    ).fetchall()

    in_refs: list = []
    if touched_keys:
        all_wiki_refs = conn.execute(
            "SELECT r.source_id, r.kind, r.target, r.qualifier, r.meta, n.file_id AS src_file "
            "FROM refs r JOIN nodes n ON n.id = r.source_id "
            "WHERE r.kind = 'LINKS_TO' AND r.qualifier IN ('wiki', 'wiki_rel')"
        ).fetchall()
        for r in all_wiki_refs:
            if r["src_file"] in touched_set:
                continue
            tgt_low = (r["target"] or "").strip().lower()
            tgt_stem = posixpath.basename(tgt_low)
            if tgt_low in touched_keys or tgt_stem in touched_keys:
                in_refs.append(r)

    edges_out: list[tuple] = []
    explicit_links: set[tuple[int, int]] = set()
    for r in list(out_refs) + in_refs:
        src = int(r["source_id"])
        src_file = int(r["src_file"])
        qual = r["qualifier"] or ""
        if qual in ("wiki", "wiki_rel"):
            name = (r["target"] or "").strip()
            stem = posixpath.basename(name).lower()
            hits = stem_to_files.get(stem, []) or stem_to_files.get(name.lower(), [])
            if "/" in name:
                narrowed = [h for h in hits if posixpath.splitext(rel_by_file[h])[0].lower().endswith(name.lower())]
                hits = narrowed or hits
            edge_meta = r["meta"] if qual == "wiki_rel" else ""
            for h in hits[:config.MAX_AMBIGUOUS_TARGETS]:
                dst = file_node.get(h)
                if dst and dst != src:
                    edges_out.append((src, dst, "LINKS_TO", edge_meta))
                    explicit_links.add((src, dst))
        elif qual == "entity":
            for t in entity_linker.resolve_entity_name(r["target"] or "", ent_lexicon):
                dst = file_node.get(t)
                if dst and t != src_file and dst != src:
                    edges_out.append((src, dst, "LINKS_TO", "entity"))
                    explicit_links.add((src, dst))
        elif qual == "path":
            raw_t = (r["target"] or "").strip()
            src_rel = rel_by_file.get(src_file, "")
            t = file_by_rel.get(raw_t.lstrip("./"))
            if t is None and src_rel:
                sibling = posixpath.normpath(posixpath.join(posixpath.dirname(src_rel), raw_t))
                t = file_by_rel.get(sibling)
            if t is not None and t in file_node and file_node[t] != src:
                dst = file_node[t]
                edges_out.append((src, dst, "LINKS_TO", ""))
                explicit_links.add((src, dst))

    links_count = len(edges_out)
    mentions_count = 0
    if not ent_lexicon.is_empty:
        mention_edges = entity_linker.scan_prose_mentions(
            conn,
            ent_lexicon,
            file_ids=touched_file_ids,
            explicit_links=explicit_links,
            file_node_by_file=file_node,
        )
        if mention_edges:
            edges_out.extend(mention_edges)
            mentions_count = len(mention_edges)

    if edges_out:
        conn.executemany(
            "INSERT OR IGNORE INTO edges(source_id, target_id, kind, meta) VALUES (?,?,?,?)",
            edges_out,
        )
    result = {"LINKS_TO": links_count}
    if mentions_count:
        result["MENTIONS"] = mentions_count
    return result


def index_files(
    root: Path | str,
    rel_paths: list[str],
    db_path: Path | str | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    embed: bool = False,
    embed_timeout: float = 1.5,
) -> dict:
    """Incrementally re-index (or remove) specific repo-relative files without walking the full workspace."""
    t0 = time.perf_counter()
    root_path = Path(root).expanduser().resolve()
    ignore = _load_workspace_ignore(root_path)
    owns_conn = conn is None
    if conn is None:
        target_db = Path(db_path) if db_path is not None else (root_path / ".codesearch" / "codesearch.db")
        conn = db.connect(target_db)
    try:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in rel_paths:
            clean = str(raw).replace("\\", "/").strip().lstrip("/")
            while clean.startswith("./"):
                clean = clean[2:]
            if clean and clean not in seen:
                seen.add(clean)
                normalized.append(clean)

        updated_files: list[dict] = []
        removed: list[str] = []
        problems: list[str] = []

        for rel in normalized:
            fp = (root_path / rel).resolve()
            if root_path not in fp.parents:
                problems.append(f"{rel}: path outside repository root")
                continue
            existing_row = conn.execute("SELECT id FROM files WHERE rel_path = ?", (rel,)).fetchone()
            # A negation for a child cannot reopen an ignored parent directory.
            ignored = ignore.patterns and (
                ignore.match_file(rel)
                or any(ignore.match_file(f"{parent.as_posix()}/") for parent in Path(rel).parents if parent != Path("."))
            )
            if ignored or not fp.is_file():
                if existing_row is not None:
                    db.delete_file(conn, int(existing_row["id"]))
                    removed.append(rel)
                continue
            ext = fp.suffix.lower()
            lang = config.LANGUAGES.get(ext) or config.IMAGE_LANGUAGES.get(ext)
            if fp.name.lower() in ("kilo.db", "opencode.db"):
                lang = "agent-db"
            if lang is None:
                problems.append(f"{rel}: unsupported extension {ext!r}")
                continue
            st = fp.stat()
            if lang in ("image", "audio", "video", "pdf", "agent-db"):
                raw_bytes = fp.read_bytes()
                f_rec = {"path": fp, "rel": rel, "language": lang, "mtime": st.st_mtime,
                         "text": "", "hash": _hash_bytes(raw_bytes)}
            else:
                text = _read(fp)
                if text is None:
                    problems.append(f"{rel}: unreadable or binary file")
                    continue
                f_rec = {"path": fp, "rel": rel, "language": lang, "mtime": st.st_mtime,
                         "text": text, "hash": _hash(text)}
            updated_files.append(f_rec)

        touched_file_ids: list[int] = []
        total_nodes = 0
        if updated_files:
            parsed_map, parse_problems = _parse_files(updated_files)
            problems.extend(parse_problems)
            for f_rec in updated_files:
                prev = conn.execute("SELECT id FROM files WHERE rel_path = ?", (f_rec["rel"],)).fetchone()
                if prev is not None:
                    db.delete_file(conn, int(prev["id"]))
                p_res = parsed_map.pop(f_rec["rel"])
                fid = _insert_file(conn, f_rec, p_res)
                touched_file_ids.append(fid)
                total_nodes += len(p_res.get("nodes") or ()) + 1

        edge_counts: dict[str, int] = {}
        if touched_file_ids:
            all_md_or_text = all(f["language"] in ("markdown", "text") for f in updated_files)
            if all_md_or_text:
                edge_counts = _resolve_links_for_files(conn, touched_file_ids, root=root_path)
            else:
                edge_counts = resolve(conn, root=root_path)

        if touched_file_ids or removed:
            db.bump_vec_generation(conn)
        db.set_meta(conn, "indexed_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
        conn.commit()

        embed_info: dict = {}
        if embed and touched_file_ids:
            embed_info = embedder.embed_file_ids(conn, touched_file_ids, timeout=embed_timeout)

        out: dict = {
            "updated": [f["rel"] for f in updated_files],
            "removed": removed,
            "file_ids": touched_file_ids,
            "nodes": total_nodes,
            "edges": edge_counts,
            "problems": problems,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if embed_info:
            out["embed"] = embed_info
        return out
    finally:
        if owns_conn:
            conn.close()
