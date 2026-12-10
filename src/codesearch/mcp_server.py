"""codesearch MCP server (stdio). Multi-index, structure-dense tools for agents.

`search_code` searches all registered indexes when `index` is omitted, or one
selected alias/path when passed. All other index-scoped tools require an explicit
`index` argument (registered alias or indexed repository directory path).

Tools:
    list_indexes()
    search_code(index, query, part, kind, language, path, not_path, strict, rerank, must_terms, should_terms, not_terms, limit, offset, after, before)
    code_neighbors(index, symbol, direction, depth)
    find_references(index, symbol)
    file_outline(index, path)
    get_code(index, path, start, end)
    render_code_graph(index, symbol, depth, expand, edge_kinds, return_image)
    refresh_index(index, force, embed, embed_limit)
    write_memory / supersede_memory / remember / maintain_memories / build_context / recent_memories
    codesearch_stats(index)
    codesearch_logs(lines, index, component)
"""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Optional, Union


def _boot_log_path() -> Path:
    env_dir = os.environ.get("CODESEARCH_LOG_DIR", "").strip()
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".codesearch")
    return base / "mcp.log"


def _log_boot_crash(label: str, exc: BaseException) -> None:
    """Write an uncaught startup or runtime crash directly to mcp.log without touching stdout."""
    try:
        log_path = _boot_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        with open(log_path, "a", encoding="utf-8", errors="replace") as fh:
            fh.write(f"{stamp} ERROR [mcp] {label} pid={os.getpid()}: {exc}\n{tb_text}\n")
            fh.flush()
    except Exception:
        pass


try:
    import anyio
    from pydantic import Field

    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        __package__ = "codesearch"

    from fastmcp import FastMCP                                  # noqa: E402
    from fastmcp.utilities.types import Image                    # noqa: E402

    from . import config, db, diag, embedder, graph, indexer, memory, registry, renderer  # noqa: E402
    from .parsers import pdf_parser                              # noqa: E402
    from .search import Searcher                                 # noqa: E402
except BaseException as _boot_exc:
    _log_boot_crash("MCP_BOOT_CRASH", _boot_exc)
    raise

MCP_INSTRUCTIONS = """\
Multi-index hybrid keyword (SQLite FTS5) + 4-part semantic vector search and relational graph server.

CRITICAL RULES (READ BEFORE CALLING `search_code`):
0. Omit `index` on `search_code` or `refresh_index` to operate on all registered indexes. Pass an index alias or repo path to scope a search/refresh or use graph, outline, code, and stats tools.
1. WRITE `query` AS A NATURAL GRAMMATICAL SENTENCE OR QUESTION (NOT A KEYWORD LIST)!
   - WRONG (space-separated noun pile / synonym bag):
     `search_code(index="viwo", query="habits quirks involuntary persona traits speech_pattern fears traumas")`
     `search_code(index="millwood", query="Kyrie sleepover night clothes underwear pajamas touch looking forward to", should_terms=["pajamas", "bag"])`
     (Why wrong: `query` is embedded as a natural sentence AND keyword-searched with FTS5. Space-separated noun piles muddy the embedding vector, duplicate `should_terms`, and break keyword matching!)
   - RIGHT (Natural sentence/question on ONE focused topic + OR keywords in `should_terms` - longer grammatical sentences are totally fine!):
     `search_code(index="viwo", query="How do character persona habits and involuntary quirks shape behavior?", should_terms=["habits", "quirks", "speech_pattern", "fears", "traumas"])`
     `search_code(index="millwood", query="What did Kyrie pack in her overnight bag for Jake's house?", should_terms=["pajamas", "underwear", "sweater", "bag", "CVS"])`
   - RIGHT (Exact symbol / literal identifier lookup):
     `search_code(index="viwo", must_terms=["ThreatDetector"], strict=True)`
   - RIGHT (Strict OR across multiple field names / identifiers, no semantic noise):
     `search_code(index="viwo", should_terms=["habits", "quirks", "speech_pattern", "fears", "traumas"], strict=True)`
   - RIGHT (Boolean AND + OR + NOT):
     `search_code(index="viwo", query="How does character fear trigger panic in combat?", must_terms=["fear"], should_terms=["panic", "threat", "flee"], not_terms=["goblin"], not_path="tests/")`
   - Split multi-part questions into separate focused calls rather than jamming unrelated nouns into one `query`.
   - Boolean semantics:
     * `query`: Natural grammatical English sentence/question about one focused topic (longer sentences work well with the embedder) or single identifier. Used for semantic embedding + FTS5 AND (auto-relaxes via quorum/OR when `strict=False` and `must_terms` is empty).
     * `must_terms`: List of words/phrases that MUST ALL appear (FTS5 AND). With `strict=True`, also blocks semantic-only hits that lack them.
     * `should_terms`: List of alternative/synonym words where ANY match boosts ranking (FTS5 OR). Always put keyword/synonym bags here, NEVER in `query`.
     * `not_terms`: List of words to exclude (FTS5 NOT). ALWAYS excludes BOTH keyword AND semantic hits.
2. Filters on `search_code`:
   - `part`: `'comment'` (docstrings/prose), `'function_name'` (symbols/paths), `'function'` (full signatures + implementation bodies), `'filename'` (file paths).
   - `path` / `not_path`: repo-relative prefix(es) with forward slashes ONLY (e.g. `path='engine/'`, `not_path='tests/'`, NEVER `'F:\\AI\\...'`).
   - `language`: `'python'`, `'typescript'`, `'javascript'`, `'markdown'`, `'json'`, `'csv'`, `'html'`, `'text'`, `'pdf'`, `'image'`.
   - `kind`: `'file'`, `'class'`, `'function'`, `'method'`, `'variable'`, `'comment'`, `'section'`, `'block'` (fenced code or large-function chunk), `'record'`, `'tag'`.
   - `after` / `before`: `'YYYY-MM-DD'`, ISO datetime, or Unix epoch.
   - `rerank=True`: optional stage-2 cross-encoder reranking (falls back cleanly to RRF if offline).
   - Every hit includes raw max cosine similarity `sim` (0..1) and per-channel `ranks` (`keyword` vs `vec:*`).
3. Every `search_code` hit already includes its 1-hop graph relations (`called_by`, `calls`, `referenced_by`, `reads`, `writes`).
4. Walk deeper with `code_neighbors(index=..., symbol=..., direction='both', depth=1)` or `find_references(index=..., symbol=...)` (`[r]` reads / `[w]` writes).
5. Inspect structure before reading: `file_outline(index=..., path=...)` -> `get_code(index=..., path=..., start=..., end=...)` (for `.pdf`, `start`/`end` are 1-based pages, max 20/call).
6. Vision agents: `render_code_graph(index=..., symbol=..., depth=1, expand='id1,id2')` renders a Set-of-Mark (`#id`) PNG.
"""

mcp = FastMCP("codesearch", instructions=MCP_INSTRUCTIONS)

_CLI_INDEX_SPECS: list[str] = []
_vector_caches: dict[str, dict] = {}
_vector_locks: dict[str, threading.RLock] = {}
_caches_lock = threading.Lock()
_banner_logged: set[str] = set()
_log = diag.get_logger("mcp")
_VALID_LOG_COMPONENTS = frozenset({"mcp", "cli", "web", "public_api"})
_INDEX_LIMITER = anyio.CapacityLimiter(8)
_MEMORY_WRITE_LIMITER = anyio.CapacityLimiter(1)
_DIAG_LIMITER = anyio.CapacityLimiter(4)


def _log_dir() -> Path:
    override = os.environ.get("CODESEARCH_MCP_LOG_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return registry.registry_path().parent


def _ensure_log() -> logging.Logger:
    return diag.configure("mcp", log_dir=_log_dir())


def clear_caches() -> None:
    """Clear per-index vector caches and startup banner flags (primarily for tests)."""
    with _caches_lock:
        _vector_caches.clear()
        _vector_locks.clear()
        _banner_logged.clear()


def _index_error_payload(
    exc: Exception,
    available: dict[str, registry.IndexEntry] | None = None,
) -> dict:
    entries = available if available is not None else registry.all_entries(extra_specs=_CLI_INDEX_SPECS)
    return {
        "error": str(exc),
        "hint": "Call list_indexes() to see available indexes, then pass `index` explicitly.",
        "available_indexes": registry.index_summary(entries),
    }


@contextmanager
def _open_index(index: str):
    log = _ensure_log()
    entry = registry.resolve_index(index, extra_specs=_CLI_INDEX_SPECS)
    if not entry.db_path.is_file():
        raise registry.IndexResolutionError(
            f"Index {entry.id!r} has no database at {entry.db_path}. "
            f"Run `codesearch -r \"{entry.path}\" index` first.",
            registry.all_entries(extra_specs=_CLI_INDEX_SPECS),
        )

    cache_key = str(entry.path).lower()
    with _caches_lock:
        vec_cache = _vector_caches.setdefault(cache_key, {})
        vec_lock = _vector_locks.setdefault(cache_key, threading.RLock())
        first_open = cache_key not in _banner_logged
        if first_open:
            _banner_logged.add(cache_key)

    t0 = time.perf_counter()
    conn = db.connect(entry.db_path)
    try:
        if first_open:
            diag.log_startup_banner(
                log,
                component=f"mcp:{entry.id}",
                repo_root=entry.path,
                db_path=entry.db_path,
                conn=conn,
            )
            log.info("MCP_DB_READY index=%s connect_ms=%.1f", entry.id, (time.perf_counter() - t0) * 1000.0)
            diag.flush()
        searcher = Searcher(
            conn,
            repo_root=entry.path,
            vector_cache=vec_cache,
            vector_lock=vec_lock,
            background_pack_build=True,
        )
        yield entry, conn, searcher
    finally:
        conn.close()


@contextmanager
def _trace_tool(tool_name: str, **fields):
    log = _ensure_log()
    t0 = time.perf_counter()
    arg_str = " ".join(f"{k}={v!r}" for k, v in fields.items() if v is not None and v != "")
    log.debug("MCP_CALL tool=%s %s", tool_name, arg_str)
    diag.flush()
    span: dict[str, object] = {}
    try:
        with diag.watch_slow(f"mcp:{tool_name}", logger=log):
            yield span
    except Exception:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        log.exception("MCP_ERR tool=%s ms=%.1f %s", tool_name, dt_ms, arg_str)
        diag.flush()
        raise
    dt_ms = (time.perf_counter() - t0) * 1000.0
    level = logging.WARNING if (dt_ms >= config.SLOW_QUERY_MS or "error" in span) else logging.DEBUG
    span_str = diag.format_timings(span)
    log.log(level, "MCP_DONE tool=%s ms=%.1f %s", tool_name, dt_ms, span_str)
    diag.flush()


def _call_index(tool_name: str, index: str, fn, **fields) -> dict | list:
    with _trace_tool(tool_name, index=index, **fields) as span:
        try:
            with _open_index(index) as (entry, conn, searcher):
                span["resolved"] = entry.id
                return fn(entry, conn, searcher, span)
        except registry.IndexResolutionError as exc:
            span["error"] = "invalid_index"
            return _index_error_payload(exc, exc.available)


async def _call_index_async(tool_name: str, index: str, fn, **fields) -> dict | list:
    return await anyio.to_thread.run_sync(
        lambda: _call_index(tool_name, index, fn, **fields),
        limiter=_INDEX_LIMITER,
    )


_GRAMMAR_GLUE_WORDS = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "being",
    "how", "what", "where", "when", "which", "who", "why",
    "do", "does", "did", "has", "have", "had", "will", "would", "could", "should", "can", "may", "might",
    "it", "its", "this", "that", "these", "those",
    "with", "by", "from", "as", "at", "into", "onto", "about", "over", "under", "through", "between",
    "after", "before", "while", "if", "because", "so", "than", "then", "not", "no",
    "i", "me", "my", "we", "our", "you", "your", "she", "her", "he", "him", "his", "they", "them", "their",
})


def _detect_keyword_salad(query: str, should_terms: list[str] | None = None) -> str | None:
    """Return a concise guidance warning when `query` looks like a keyword/noun pile instead of a sentence."""
    q = (query or "").strip()
    if not q:
        return None
    words = re.findall(r"[A-Za-z0-9_']+", q.lower())
    if len(words) < 6:
        return None

    glue_count = sum(1 for w in words if w in _GRAMMAR_GLUE_WORDS)
    glue_ratio = glue_count / len(words)
    has_question_mark = "?" in q

    should_singles = {
        str(t).strip().lower()
        for t in (should_terms or [])
        if str(t).strip() and " " not in str(t).strip()
    }
    dup_should = sorted({w for w in words if w in should_singles})

    is_noun_pile = (not has_question_mark) and glue_count <= 1 and glue_ratio < 0.15
    is_dup_bag = len(dup_should) >= 2
    if not is_noun_pile and not is_dup_bag:
        return None

    reasons: list[str] = []
    if is_noun_pile:
        reasons.append(f"{len(words)} words with almost no grammar structure")
    if is_dup_bag:
        reasons.append("repeats should_terms: " + ", ".join(dup_should[:5]))
    return (
        "query looks like a keyword list (" + "; ".join(reasons) + ") rather than a natural sentence. "
        "Write `query` as a plain grammatical English sentence/question on one topic (longer sentences are fine) "
        "and keep alternative keywords/synonyms only in `should_terms`."
    )


def _compact(hit: dict) -> dict:
    """One result, trimmed of presentation noise. Docstrings are returned whole."""
    out = {
        "id": hit["id"],
        "kind": hit["kind"],
        "name": hit["qualified_name"].split("::", 1)[-1] if "::" in hit["qualified_name"] else hit["name"],
        "file": hit["file"],
        "lines": [hit["line_start"], hit["line_end"]],
        "score": hit["score"],
        "matched": hit["matched"],
    }
    if hit.get("sim") is not None:
        out["sim"] = hit["sim"]
    if hit.get("language") == "pdf":
        out["pages"] = out["lines"]
    if hit.get("ranks"):
        out["ranks"] = hit["ranks"]
    if hit["signature"]:
        out["signature"] = hit["signature"]
    if hit["docstring"]:
        out["doc"] = hit["docstring"]
    for key, rel in hit["relations"].items():
        out[key] = rel["items"] if rel["count"] == len(rel["items"]) else {"count": rel["count"], "first": rel["items"]}
    return out


@mcp.tool()
async def list_indexes() -> dict:
    """List all registered/discovered codesearch indexes so callers know which `index` to pass."""
    def _run() -> dict:
        with _trace_tool("list_indexes") as span:
            entries = registry.all_entries(extra_specs=_CLI_INDEX_SPECS)
            items = registry.index_summary(entries)
            span["count"] = len(items)
            return {
                "count": len(items),
                "usage": "Omit `index` to search all indexes. Pass an index id or path to scope searches and use file or graph tools.",
                "registry_file": str(registry.registry_path()),
                "indexes": items,
            }

    return await anyio.to_thread.run_sync(_run, limiter=_DIAG_LIMITER)


@mcp.tool()
async def search_code(
    index: str | None = None,
    query: str = "",
    part: str | None = None,
    kind: str | None = None,
    language: str | None = None,
    path: str | None = None,
    not_path: str | list[str] | None = None,
    strict: bool = False,
    rerank: bool | None = None,
    must_terms: list[str] | None = None,
    should_terms: list[str] | None = None,
    not_terms: list[str] | None = None,
    limit: int = 8,
    offset: int = 0,
    after: str | None = None,
    before: str | None = None,
    include_chat: bool = False,
) -> dict:
    """Hybrid keyword and semantic search across all registered indexes or one selected `index`.

    HOW TO CALL THIS TOOL CORRECTLY:
    1. Natural sentence/question + OR keywords (BEST for exploration; longer natural sentences are fine):
       search_code(index="viwo", query="How do character persona habits and involuntary quirks shape behavior?", should_terms=["habits", "quirks", "speech_pattern", "fears", "traumas"], path="engine/")
    2. Exact symbol / field-name lookup (NO semantic noise):
       search_code(index="viwo", should_terms=["habits", "quirks", "speech_pattern"], path="engine/", strict=True)
    3. Required + excluded terms:
       search_code(index="viwo", query="How does character fear trigger panic?", must_terms=["fear"], not_terms=["goblin"], not_path="tests/")

    NEVER stuff a space-separated list of nouns/synonyms into `query`! `query` is embedded as a natural sentence AND keyword-searched; write a real grammatical sentence/question for one focused topic and put keyword/synonym lists in `should_terms`.
    Each hit returns `sim` (raw max cosine 0..1), `ranks` (keyword vs vec:* breakdown), and 1-hop graph relations."""

    query_warning = _detect_keyword_salad(query, should_terms)
    vectors: dict[tuple[str, str, str], Future] = {}
    vector_lock = threading.Lock()

    def query_vector(modality, model, text):
        if modality == "text" and (
            config.IMAGE_EMBED_PROTOCOL == "llama.cpp"
            and model == config.IMAGE_EMBED_REQUEST_MODEL
            and config.EMBED_ENDPOINT.rstrip("/") == config.IMAGE_EMBED_ENDPOINT.rstrip("/")
            and not config.EMBED_QUERY_INSTRUCTION
        ):
            modality, model = "image", config.IMAGE_EMBED_MODEL
        key = (modality, model, text)
        with vector_lock:
            future = vectors.get(key)
            leader = future is None
            if leader:
                future = vectors[key] = Future()
        if leader:
            try:
                if modality == "image":
                    future.set_result(embedder.image_query(text))
                else:
                    future.set_result(embedder.embed_query(text, model=model))
            except BaseException as exc:
                future.set_exception(exc)
        return future.result()

    def _run(entry: registry.IndexEntry, conn, searcher: Searcher, span: dict) -> dict:
        safe_offset = max(0, int(offset or 0)) if index is not None else 0
        try:
            hits = searcher.search(
                query,
                limit=limit if index is not None else limit + max(0, offset),
                offset=safe_offset,
                kinds=[kind] if kind else None,
                languages=[language] if language else None,
                path_prefix=path,
                not_path=not_path,
                part=part,
                strict=strict,
                rerank=rerank,
                must_terms=must_terms,
                should_terms=should_terms,
                not_terms=not_terms,
                after=after,
                before=before,
                include_chat=include_chat,
                include_media=True,
                query_vector=query_vector,
            )
        except ValueError as exc:
            span["error"] = str(exc)
            return {"index": entry.id, "error": f"invalid date filter: {exc}"}
        out: dict = {
            "index": entry.id,
            "total_matched": getattr(searcher, "last_total_matched", len(hits)),
            "results": [_compact(h) for h in hits],
        }
        if part in (None, config.IMAGE_PART):
            coverage = conn.execute(
                "SELECT f.language, COUNT(*), COUNT(v.hash) FROM files f JOIN nodes n ON n.file_id = f.id "
                "LEFT JOIN node_parts p ON p.node_id = n.id AND p.part = ? "
                "LEFT JOIN vec_cache v ON v.part = p.part AND v.hash = p.hash AND v.model = ? "
                "WHERE (n.kind = 'file' AND f.language IN ('image', 'audio', 'video')) "
                "OR n.kind = 'image_page' GROUP BY f.language",
                (config.IMAGE_PART, config.IMAGE_EMBED_MODEL),
            ).fetchall()
            if coverage:
                out["media_coverage"] = {
                    language: {"indexed": total, "embedded": embedded}
                    for language, total, embedded in coverage
                }
        if query_warning:
            out["query_warning"] = query_warning
        if safe_offset:
            out["offset"] = safe_offset
        notes: list[str] = []
        if searcher.last_vector_error:
            notes.append(searcher.last_vector_error)
            span["vec_err"] = searcher.last_vector_error
        if getattr(searcher, "last_rerank_error", None):
            notes.append("rerank fallback: " + str(searcher.last_rerank_error))
            span["rerank_err"] = searcher.last_rerank_error
        if notes:
            out["note"] = "; ".join(notes)
        span["hits"] = len(out["results"])
        if searcher.last_timings:
            span["breakdown"] = diag.format_timings(searcher.last_timings)
            if os.environ.get("CODESEARCH_DEBUG_TIMINGS", "").strip().lower() in ("1", "true", "yes"):
                out["timings_ms"] = searcher.last_timings
        return out

    if index is None:
        results = {}
        entries = registry.all_entries(extra_specs=_CLI_INDEX_SPECS)

        async def search_index(index_id: str) -> None:
            try:
                results[index_id] = await _call_index_async("search_code", index_id, _run)
            except Exception as exc:
                results[index_id] = {"error": str(exc)}

        async with anyio.create_task_group() as group:
            for index_id in entries:
                group.start_soon(search_index, index_id)
        hits = [
            {**hit, "index": index_id}
            for index_id, result in results.items()
            for hit in result.get("results", [])
        ]
        hits.sort(key=lambda hit: (-hit["score"], hit["index"], hit["file"], hit["id"]))
        start = max(0, offset)
        multi_out: dict = {
            "results": hits[start:start + limit],
            "total_matched": sum(result.get("total_matched", 0) for result in results.values()),
            "indexes": {
                index_id: {k: v for k, v in results[index_id].items()
                           if k in ("error", "note", "total_matched", "media_coverage")}
                for index_id in sorted(results)
            },
        }
        if query_warning:
            multi_out["query_warning"] = query_warning
        return multi_out

    return await _call_index_async(
        "search_code",
        index,
        _run,
        q=query[:80],
        part=part,
        kind=kind,
        lang=language,
        path=path,
        limit=limit,
        strict=strict,
    )


_SEARCH_CODE_PARAM_DOCS = {
    "index": "Registered index alias or absolute repo path. Omit to search all registered indexes.",
    "query": (
        "Natural grammatical English sentence or question on ONE focused topic (longer natural sentences work well with the embedder, e.g. 'What did Kyrie pack in her overnight bag for Jake's house?') or a single symbol name. "
        "NEVER write a space-separated keyword list / noun pile here (e.g. DO NOT pass 'Kyrie sleepover night clothes underwear pajamas touch looking forward to' or 'habits quirks persona speech_pattern fears traumas'). "
        "Put lists of alternative keywords/identifiers in `should_terms` and required words in `must_terms` instead. "
        "May be empty ('') when using `must_terms` or `should_terms` alone."
    ),
    "part": "Optional vector space filter: 'comment' (docstrings/prose), 'function' (signatures + full code bodies), 'function_name' (symbol names/paths), 'filename' (file paths), or 'image'.",
    "kind": "Optional AST/doc node kind: 'file', 'class', 'function', 'method', 'variable', 'comment', 'section', 'observation', 'block' (fenced code or large-function chunk), 'record', or 'tag'.",
    "language": "Optional language filter: 'python', 'typescript', 'javascript', 'markdown', 'json', 'csv', 'html', 'text', 'pdf', or 'image'.",
    "path": "Optional repo-relative folder/file prefix using forward slashes ONLY (e.g. 'engine/', 'docs/'). NEVER pass an absolute path like 'F:\\AI\\...'.",
    "not_path": "Optional repo-relative path prefix(es) to exclude (e.g. 'tests/' or ['tests/', 'docs/virtualWorld/dev_tasks/']).",
    "strict": "If true, ONLY return hits that match the keyword/boolean terms (blocks semantic-only hits). Use strict=true for exact identifier or field-name searches.",
    "rerank": "If true, run optional stage-2 cross-encoder reranking on top candidates (falls back cleanly to RRF if offline).",
    "must_terms": "Explicit AND list: EVERY term in this list must appear in keyword matches (e.g. ['resolve_guess_time'] or ['fear', 'panic']). Pair with strict=true to require them on all returned hits.",
    "should_terms": "Explicit OR list: ANY term in this list boosts keyword matches (e.g. ['habits', 'quirks', 'speech_pattern', 'fears', 'traumas']). ALWAYS put synonym bags and lists of candidate field names here instead of in `query`.",
    "not_terms": "Explicit NOT list: terms to exclude from BOTH keyword AND semantic results (e.g. ['mock', 'deprecated', 'goblin']).",
    "limit": "Maximum number of ranked hits to return (default 8).",
    "after": "Optional lower file-mtime bound: 'YYYY-MM-DD', ISO datetime, or Unix epoch.",
    "before": "Optional upper file-mtime bound: 'YYYY-MM-DD', ISO datetime, or Unix epoch.",
}
for _pname, _pdesc in _SEARCH_CODE_PARAM_DOCS.items():
    if _pname in search_code.parameters.get("properties", {}):
        search_code.parameters["properties"][_pname]["description"] = _pdesc


@mcp.tool()
async def code_neighbors(index: str, symbol: str, direction: str = "both", depth: int = 1) -> dict:
    """Callers, callees and variable references of a symbol in a required `index`
    (name, Class.method or path::name). direction: callers|callees|both. depth>1 walks transitively."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict:
        found = graph.find_symbol(conn, symbol)
        if not found:
            span["error"] = "not_found"
            return {"index": entry.id, "error": f"no symbol matches {symbol!r}"}
        node = found[0]
        out: dict = {
            "index": entry.id,
            "symbol": node["qualified_name"],
            "file": node["file"],
            "line": node["line_start"],
            "other_matches": [f"{f['qualified_name']}:{f['line_start']}" for f in found[1:6]],
        }

        def fmt(rows):
            return [
                {
                    "name": r["qualified_name"].split("::", 1)[-1],
                    "file": r["file"],
                    "line": r["line_start"],
                    **({"mode": r["mode"]} if "mode" in r else {}),
                }
                for r in rows
            ]

        def walk(start: int, fn):
            seen, layer, acc = {start}, [start], []
            for _ in range(max(1, min(depth, 4))):
                nxt = []
                for nid in layer:
                    for r in fn(conn, nid):
                        if r["id"] not in seen:
                            seen.add(r["id"])
                            nxt.append(r["id"])
                            acc.append(r)
                layer = nxt
            return acc

        if direction in ("callers", "both"):
            out["callers"] = fmt(walk(node["id"], graph.callers))
            if lf := walk(node["id"], graph.linked_from):
                out["linked_from"] = fmt(lf)
            if mf := walk(node["id"], graph.mentioned_in):
                out["mentioned_in"] = fmt(mf)
            if cf := walk(node["id"], graph.connected_from):
                out["connected_from"] = fmt(cf)
        if direction in ("callees", "both"):
            out["callees"] = fmt(walk(node["id"], graph.callees))
            if lt := walk(node["id"], graph.links_to):
                out["links_to"] = fmt(lt)
            if mt := walk(node["id"], graph.mentions):
                out["mentions"] = fmt(mt)
            if ct := walk(node["id"], graph.connects_to):
                out["connects_to"] = fmt(ct)
        if node["kind"] == "variable":
            out["referenced_by"] = fmt(graph.references(conn, node["id"]))
        span["matches"] = len(found)
        return out

    return await _call_index_async("code_neighbors", index, _run, symbol=symbol, direction=direction, depth=depth)


@mcp.tool()
async def find_references(index: str, symbol: str) -> dict:
    """Everything that touches a symbol in a required `index`: callers (functions),
    readers/writers (variables), importers, subclasses, wikilinks, and prose MENTIONS."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict:
        found = graph.find_symbol(conn, symbol)
        if not found:
            span["error"] = "not_found"
            return {"index": entry.id, "error": f"no symbol matches {symbol!r}"}
        node = found[0]
        rel = graph.summary(conn, node["id"], limit=200)
        span["rel_keys"] = len(rel)
        return {
            "index": entry.id,
            "symbol": node["qualified_name"],
            "file": node["file"],
            "line": node["line_start"],
            "kind": node["kind"],
            **{
                k: v["items"]
                for k, v in rel.items()
                if k in ("called_by", "referenced_by", "imported_by", "inherited_by", "linked_from", "mentioned_in")
            },
        }

    return await _call_index_async("find_references", index, _run, symbol=symbol)


@mcp.tool()
async def file_outline(index: str, path: str) -> dict:
    """Skeleton of one file in a required `index` (classes, functions, variables, doc sections)
    with line numbers, instead of reading the whole file."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict:
        resolved, candidates = graph.resolve_indexed_path(conn, path)
        if resolved is None:
            span["error"] = "ambiguous_path" if candidates else "not_indexed"
            if candidates:
                return {
                    "index": entry.id,
                    "error": f"{path} matches multiple indexed files in {entry.id}",
                    "candidates": candidates,
                }
            return {"index": entry.id, "error": f"{path} is not indexed in {entry.id}"}
        out = graph.outline(conn, resolved)
        if out is None:
            span["error"] = "not_indexed"
            return {"index": entry.id, "error": f"{path} is not indexed in {entry.id}"}
        out["index"] = entry.id
        out["items"] = [it for it in out["items"] if it["kind"] != "comment"]
        span["items"] = len(out["items"])
        return out

    return await _call_index_async("file_outline", index, _run, path=path)


@mcp.tool()
async def get_code(index: str, path: str, start: int, end: int) -> dict:
    """Return source lines (or PDF pages, max 20/call) [start, end] (1-based, inclusive)
    of a file inside the required `index` repository."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict:
        root = entry.path.resolve()
        raw_clean = (path or "").replace("\\", "/").strip()
        if ".." in raw_clean.split("/"):
            span["error"] = "outside_or_missing"
            return {"index": entry.id, "error": f"path must be a file inside index {entry.id!r}"}
        display_path = path
        target = (root / raw_clean.lstrip("/")).resolve()
        if root not in target.parents or not target.is_file():
            resolved, candidates = graph.resolve_indexed_path(conn, raw_clean)
            if resolved is not None:
                cand_target = (root / resolved).resolve()
                if root in cand_target.parents and cand_target.is_file():
                    target = cand_target
                    display_path = resolved
            elif candidates:
                span["error"] = "ambiguous_path"
                return {
                    "index": entry.id,
                    "error": f"{path} matches multiple indexed files in {entry.id}",
                    "candidates": candidates,
                }
        if root not in target.parents or not target.is_file():
            span["error"] = "outside_or_missing"
            return {"index": entry.id, "error": f"path must be a file inside index {entry.id!r}"}
        if target.suffix.lower() == ".pdf":
            res = pdf_parser.read_pages(target, start, end, max_pages=20)
            if "error" in res:
                span["error"] = res["error"]
                return {"index": entry.id, "error": res["error"]}
            out = {
                "index": entry.id,
                "file": display_path,
                "unit": "pages",
                "start": res["start"],
                "end": res["end"],
                "total_pages": res["total_pages"],
                "code": "\n".join(res["lines"]),
            }
            if res["clamped"]:
                out["note"] = (
                    f"clamped to {res['end'] - res['start'] + 1} pages per call; "
                    f"call get_code again from page {res['end'] + 1}"
                )
            span["pages"] = res["end"] - res["start"] + 1
            return out
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        lo, hi = max(1, start), min(len(lines), end)
        span["lines"] = max(0, hi - lo + 1)
        return {
            "index": entry.id,
            "file": display_path,
            "start": lo,
            "end": hi,
            "total_lines": len(lines),
            "code": "\n".join(f"{n}: {lines[n - 1]}" for n in range(lo, hi + 1)),
        }

    return await _call_index_async("get_code", index, _run, path=path, start=start, end=end)


@mcp.tool()
async def codesearch_stats(index: str) -> dict:
    """Index health for a required `index`: file/node/edge counts, vector coverage, paths, and log file."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict:
        st = db.stats(conn)
        st["index"] = entry.id
        st["repo_root"] = str(entry.path)
        st["db_path"] = str(entry.db_path)
        st["vecpacks"] = (entry.data_dir / "vecpacks").is_dir()
        st["embed_endpoint"] = config.EMBED_ENDPOINT
        st["embed_model"] = config.EMBED_MODEL
        st["log_file"] = str(diag.current_log_path() or "")
        span["files"] = st["files"]
        span["nodes"] = st["nodes"]
        return st

    return await _call_index_async("codesearch_stats", index, _run)


@mcp.tool()
async def codesearch_logs(lines: int = 80, index: str | None = None, component: str = "mcp") -> dict:
    """Return the tail of the MCP diagnostic log (timings, fallbacks, stall watchdogs),
    or pass `index` + `component` ('cli'|'web'|'public_api') to inspect an index-local log."""
    def _run() -> dict:
        _ensure_log()
        comp = (component or "mcp").strip().lower()
        if comp not in _VALID_LOG_COMPONENTS:
            return {"error": f"invalid component {component!r}; choose from {sorted(_VALID_LOG_COMPONENTS)}"}

        target_index: str | None = None
        if index:
            try:
                entry = registry.resolve_index(index, extra_specs=_CLI_INDEX_SPECS)
            except registry.IndexResolutionError as exc:
                return _index_error_payload(exc, exc.available)
            target_index = entry.id
            candidate = entry.data_dir / f"{comp}.log"
            log_path = candidate if (candidate.is_file() or comp != "mcp") else diag.current_log_path()
        else:
            log_path = diag.current_log_path()

        tail = diag.tail_lines(log_path, limit=lines)
        return {
            "index": target_index,
            "component": comp,
            "log_file": str(log_path or ""),
            "count": len(tail),
            "lines": tail,
        }

    return await anyio.to_thread.run_sync(_run, limiter=_DIAG_LIMITER)


def _resolve_node_id(conn, token: str | int) -> int | None:
    if isinstance(token, int):
        return token if graph.get_node(conn, token) else None
    s = str(token).strip().lstrip("#")
    if s.isdigit():
        nid = int(s)
        if graph.get_node(conn, nid):
            return nid
    found = graph.find_symbol(conn, s, kinds=("file", "class", "function", "method", "variable", "section", "record"))
    return found[0]["id"] if found else None


@mcp.tool()
async def render_code_graph(
    index: str,
    symbol: str | int,
    depth: int = 1,
    expand: str = "",
    edge_kinds: str = "",
    return_image: bool = False,
) -> dict | list:
    """Render an interactive Set-of-Mark (SoM) code graph PNG for a required `index`.
    Every node card displays its numeric mark (#id), symbol name, kind, and file:line.
    Pass visible #id values into `expand` (comma-separated) to expand neighbors in place,
    or `return_image=True` to include an inline MCP Image block."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict | list:
        root_id = _resolve_node_id(conn, symbol)
        if root_id is None:
            span["error"] = "not_found"
            return {"index": entry.id, "error": f"no symbol or node id matches {symbol!r} in {entry.id}"}
        expand_ids: list[int] = []
        for part in (expand or "").split(","):
            part = part.strip()
            if not part:
                continue
            eid = _resolve_node_id(conn, part)
            if eid is not None:
                expand_ids.append(eid)
        kinds = tuple(k.strip() for k in (edge_kinds or "").split(",") if k.strip()) or None
        res = renderer.render_subgraph(
            conn,
            root_id,
            depth=max(1, min(depth, 2)),
            expand_ids=expand_ids,
            kinds=kinds,
            renders_dir=entry.data_dir / "renders",
        )
        res["index"] = entry.id
        span["nodes"] = res.get("node_count")
        span["edges"] = res.get("edge_count")
        if return_image:
            return [res, Image(path=res["image_path"])]
        return res

    return await _call_index_async(
        "render_code_graph",
        index,
        _run,
        symbol=symbol,
        depth=depth,
        expand=expand,
        edge_kinds=edge_kinds,
        return_image=return_image,
    )


def _refresh_one_entry(
    entry: registry.IndexEntry,
    *,
    force: bool = False,
    embed: bool = False,
    embed_limit: int | None = 500,
    report_gaps: bool = False,
) -> dict:
    """Incrementally refresh one registered index entry (and optionally embed/pack)."""
    t0 = time.perf_counter()
    if not entry.path.is_dir():
        return {
            "index": entry.id,
            "repo_root": str(entry.path),
            "error": f"directory not found: {entry.path}",
            "seconds": round(time.perf_counter() - t0, 3),
        }
    entry.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = db.connect(entry.db_path)
    try:
        log = _ensure_log()

        def progress(message: str) -> None:
            log.debug("REFRESH index=%s %s", entry.id, message)

        res = indexer.index(conn, root=entry.path, force=force, progress=progress)
        out: dict = {
            "index": entry.id,
            "repo_root": str(entry.path),
            "files": res.get("files", 0),
            "changed": res.get("changed", 0),
            "unchanged": res.get("unchanged", 0),
            "removed": res.get("removed", 0),
            "edges": res.get("edges", {}),
            "problems": res.get("problems", [])[:20],
            "gaps": res.get("gaps", {}),
        }
        if report_gaps:
            from .gap_reporter import report

            try:
                out["gap_reports"] = report(out["gaps"])
            except (ImportError, OSError, ValueError) as exc:
                out["gap_report_error"] = str(exc)
        if embed:
            try:
                embedder.preflight()
                emb_res = embedder.build(conn, progress=progress, limit=embed_limit, root=entry.path)
                out["embed"] = emb_res
                try:
                    out["pack"] = embedder.pack_vectors(conn)
                except Exception as pack_exc:
                    out["pack_error"] = str(pack_exc)
            except Exception as emb_exc:
                out["embed_skipped"] = str(emb_exc)
        cache_key = str(entry.path).lower()
        with _caches_lock:
            vcache = _vector_caches.get(cache_key)
            vlock = _vector_locks.get(cache_key)
            if vcache is not None and vlock is not None:
                with vlock:
                    vcache.clear()
        out["seconds"] = round(time.perf_counter() - t0, 3)
        return out
    finally:
        conn.close()


@mcp.tool()
async def refresh_index(
    index: str | None = None,
    force: bool = False,
    embed: bool = False,
    embed_limit: int | None = 500,
    report_gaps: bool = False,
) -> dict:
    """Incrementally re-scan and update modified files for one `index`, or all registered indexes when `index` is omitted (and optionally embed/pack)."""

    def _run() -> dict:
        with _trace_tool("refresh_index", index=index or "<all>", force=force, embed=embed) as span:
            if index is not None and str(index).strip():
                try:
                    entry = registry.resolve_index(index, extra_specs=_CLI_INDEX_SPECS)
                except registry.IndexResolutionError as exc:
                    span["error"] = "index_resolve"
                    return _index_error_payload(exc, getattr(exc, "available", None))
                out = _refresh_one_entry(
                    entry,
                    force=force,
                    embed=embed,
                    embed_limit=embed_limit,
                    report_gaps=report_gaps,
                )
                span["changed"] = out.get("changed", 0)
                span["removed"] = out.get("removed", 0)
                return out

            t0 = time.perf_counter()
            entries = registry.all_entries(extra_specs=_CLI_INDEX_SPECS)
            unique_entries: list[registry.IndexEntry] = []
            seen_paths: set[str] = set()
            for entry in sorted(entries.values(), key=lambda item: item.id):
                norm = os.path.normcase(str(entry.path.resolve()))
                if norm in seen_paths:
                    continue
                seen_paths.add(norm)
                unique_entries.append(entry)
            if not unique_entries:
                span["error"] = "no_indexes"
                return {
                    "all": True,
                    "count": 0,
                    "refreshed": 0,
                    "failed": 0,
                    "error": "No registered indexes found.",
                    "results": [],
                }
            results: list[dict] = []
            for entry in unique_entries:
                try:
                    results.append(
                        _refresh_one_entry(
                            entry,
                            force=force,
                            embed=embed,
                            embed_limit=embed_limit,
                            report_gaps=report_gaps,
                        )
                    )
                except Exception as exc:
                    results.append({
                        "index": entry.id,
                        "repo_root": str(entry.path),
                        "error": str(exc),
                    })
            failed = sum(1 for r in results if "error" in r)
            total_changed = sum(int(r.get("changed", 0)) for r in results)
            total_removed = sum(int(r.get("removed", 0)) for r in results)
            span["count"] = len(results)
            span["changed"] = total_changed
            span["removed"] = total_removed
            if failed:
                span["failed"] = failed
            return {
                "all": True,
                "count": len(results),
                "refreshed": len(results) - failed,
                "failed": failed,
                "total_changed": total_changed,
                "total_removed": total_removed,
                "seconds": round(time.perf_counter() - t0, 3),
                "results": results,
            }

    return await anyio.to_thread.run_sync(_run, limiter=_INDEX_LIMITER)


def _invalidate_vector_cache(entry: registry.IndexEntry) -> None:
    cache_key = str(entry.path).lower()
    with _caches_lock:
        vcache = _vector_caches.get(cache_key)
        vlock = _vector_locks.get(cache_key)
        if vcache is not None and vlock is not None:
            with vlock:
                vcache.clear()


@mcp.tool()
async def write_memory(
    index: str,
    title: str,
    observations: list[dict | str] | None = None,
    relations: list[dict | str] | None = None,
    body: str = "",
    tags: list[str] | None = None,
    folder: str = "",
    mode: str = "create",
    filename: str = "",
    embed: bool = True,
) -> dict:
    """Create, overwrite, or append an Obsidian-compatible Markdown memory note in a writable vault index and immediately re-index it."""

    def _run() -> dict:
        with _trace_tool("write_memory", index=index, title=title[:60], mode=mode) as span:
            try:
                entry = registry.require_writable_index(index, extra_specs=_CLI_INDEX_SPECS)
            except registry.IndexResolutionError as exc:
                span["error"] = "index_resolve"
                return _index_error_payload(exc, getattr(exc, "available", None))
            except PermissionError as exc:
                span["error"] = "read_only_index"
                return {"error": str(exc)}
            try:
                res = memory.write_memory(
                    entry.path,
                    entry.db_path,
                    title=title,
                    observations=observations,
                    relations=relations,
                    body=body,
                    tags=tags,
                    folder=folder,
                    mode=mode,
                    filename=filename,
                    embed=embed,
                    embed_timeout=1.5,
                )
                _invalidate_vector_cache(entry)
                res["index"] = entry.id
                span["path"] = res.get("path")
                return res
            except Exception as exc:
                span["error"] = str(exc)
                return {"index": entry.id, "error": str(exc)}

    return await anyio.to_thread.run_sync(_run, limiter=_MEMORY_WRITE_LIMITER)


@mcp.tool()
async def supersede_memory(
    index: str,
    old_note: str,
    new_title: str,
    observations: list[dict | str] | None = None,
    relations: list[dict | str] | None = None,
    body: str = "",
    tags: list[str] | None = None,
    folder: str = "",
    reason: str = "",
    embed: bool = True,
) -> dict:
    """Create a replacement note with `- supersedes [[old_stem]]` and atomically mark the old note `status: superseded`."""

    def _run() -> dict:
        with _trace_tool("supersede_memory", index=index, old_note=old_note[:60]) as span:
            try:
                entry = registry.require_writable_index(index, extra_specs=_CLI_INDEX_SPECS)
            except registry.IndexResolutionError as exc:
                span["error"] = "index_resolve"
                return _index_error_payload(exc, getattr(exc, "available", None))
            except PermissionError as exc:
                span["error"] = "read_only_index"
                return {"error": str(exc)}
            try:
                res = memory.supersede_memory(
                    entry.path,
                    entry.db_path,
                    old_note=old_note,
                    new_title=new_title,
                    observations=observations,
                    relations=relations,
                    body=body,
                    tags=tags,
                    folder=folder,
                    reason=reason,
                    embed=embed,
                    embed_timeout=1.5,
                )
                _invalidate_vector_cache(entry)
                res["index"] = entry.id
                span["new_path"] = res.get("new_path")
                return res
            except Exception as exc:
                span["error"] = str(exc)
                return {"index": entry.id, "error": str(exc)}

    return await anyio.to_thread.run_sync(_run, limiter=_MEMORY_WRITE_LIMITER)


@mcp.tool()
async def remember(
    index: str,
    title: str,
    action: str = "preview",
    target: str = "",
    query: str = "",
    folder: str = "",
    observations: list[dict | str] | None = None,
    relations: list[dict | str] | None = None,
    body: str = "",
    tags: list[str] | None = None,
    embed: bool = True,
) -> dict:
    """Preview related active memories before saving. Then choose create, reuse, append, or replace explicitly.

    For reuse, append, or replace, pass the selected candidate's vault-relative path as target.
    Preview uses title or query and can be scoped to a folder. Replace keeps the old note as history.
    """

    def _run() -> dict:
        with _trace_tool("remember", index=index, action=action) as span:
            try:
                entry = registry.require_writable_index(index, extra_specs=_CLI_INDEX_SPECS)
            except registry.IndexResolutionError as exc:
                return _index_error_payload(exc, getattr(exc, "available", None))
            except PermissionError as exc:
                return {"error": str(exc)}
            try:
                result = memory.remember(
                    entry.path, entry.db_path, title=title, action=action, target=target, query=query,
                    folder=folder, observations=observations, relations=relations, body=body, tags=tags, embed=embed,
                )
                if action in {"create", "append", "replace"}:
                    _invalidate_vector_cache(entry)
                return {"index": entry.id, **result}
            except Exception as exc:
                span["error"] = str(exc)
                return {"index": entry.id, "error": str(exc)}

    return await anyio.to_thread.run_sync(_run, limiter=_MEMORY_WRITE_LIMITER)


@mcp.tool()
async def maintain_memories(
    index: str,
    stale_days: int = 90,
    retire_path: str = "",
    replacement_path: str = "",
    embed: bool = True,
    folder: str = "",
    include_similar: bool = False,
    retirements: list[dict[str, str]] | None = None,
) -> dict:
    """Preview exact duplicates and stale active memories, or retire explicitly selected notes.

    Set include_similar for review-only lexical matches and possible conflicts. Scope review using folder.
    To prune stale notes, pass retirements with path, revision from stale_candidates, and optional replacement_path.
    The single-note retire_path and replacement_path workflow remains available.
    """

    def _run() -> dict:
        with _trace_tool("maintain_memories", index=index, retire_path=retire_path) as span:
            try:
                entry = registry.require_writable_index(index, extra_specs=_CLI_INDEX_SPECS)
            except registry.IndexResolutionError as exc:
                return _index_error_payload(exc, getattr(exc, "available", None))
            except PermissionError as exc:
                return {"error": str(exc)}
            try:
                result = memory.maintain_memories(
                    entry.path, entry.db_path, stale_days=stale_days, retire_path=retire_path,
                    replacement_path=replacement_path, embed=embed, folder=folder,
                    include_similar=include_similar, retirements=retirements,
                )
                if retire_path or retirements:
                    _invalidate_vector_cache(entry)
                return {"index": entry.id, **result}
            except Exception as exc:
                span["error"] = str(exc)
                return {"index": entry.id, "error": str(exc)}

    return await anyio.to_thread.run_sync(_run, limiter=_MEMORY_WRITE_LIMITER)


@mcp.tool()
async def build_context(
    index: str,
    target: str,
    depth: int = 2,
    compact: bool = False,
    include_superseded: bool = False,
    include_mentions: bool = True,
) -> dict:
    """Bundle a memory note, its observations, and 1..depth hops of incoming/outgoing typed wikilink relations (plus optional inferred MENTIONS) in one call."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict:
        try:
            res = memory.build_context(
                conn,
                entry.path,
                target=target,
                depth=depth,
                compact=compact,
                include_superseded=include_superseded,
                include_mentions=include_mentions,
            )
            res["index"] = entry.id
            span["related"] = len(res.get("related", []))
            return res
        except Exception as exc:
            span["error"] = str(exc)
            return {"index": entry.id, "error": str(exc)}

    return await _call_index_async(
        "build_context",
        index,
        _run,
        target=target,
        depth=depth,
        compact=compact,
        include_superseded=include_superseded,
        include_mentions=include_mentions,
    )


@mcp.tool()
async def recent_memories(
    index: str,
    days: int = 7,
    category: str | None = None,
    limit: int = 20,
    include_superseded: bool = False,
) -> dict:
    """Return recently updated active memory notes and matching observation bullets for cold-start session recall."""

    def _run(entry: registry.IndexEntry, conn, _searcher, span: dict) -> dict:
        res = memory.recent_memories(
            conn,
            days=days,
            category=category,
            limit=limit,
            include_superseded=include_superseded,
        )
        res["index"] = entry.id
        span["count"] = res.get("count", 0)
        return res

    return await _call_index_async(
        "recent_memories",
        index,
        _run,
        days=days,
        category=category,
        limit=limit,
        include_superseded=include_superseded,
    )


def _build_instructions(entries: dict[str, registry.IndexEntry]) -> str:
    if not entries:
        return MCP_INSTRUCTIONS
    lines = [MCP_INSTRUCTIONS.rstrip(), "", "Registered indexes (pass one as `index`):"]
    for item in registry.index_summary(entries):
        desc = f" - {item['description']}" if item.get("description") else ""
        status = "ready" if item["ready"] else "not indexed"
        lines.append(f"- {item['id']}: {item['path']} ({status}){desc}")
    return "\n".join(lines) + "\n"


def run(index_specs: list[str] | None = None) -> None:
    try:
        global _CLI_INDEX_SPECS
        _CLI_INDEX_SPECS = list(index_specs or [])
        log = _ensure_log()
        entries = registry.all_entries(extra_specs=_CLI_INDEX_SPECS)
        instr = _build_instructions(entries)
        mcp.instructions = instr
        if getattr(mcp, "_mcp_server", None) is not None:
            mcp._mcp_server.instructions = instr
        log.info(
            "MCP_BOOT pid=%d registry=%s indexes=%s log=%s",
            os.getpid(),
            registry.registry_path(),
            sorted(entries),
            diag.current_log_path(),
        )
        diag.flush()
        mcp.run()
    except BaseException as exc:
        if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            _log_boot_crash("MCP_BOOT_CRASH", exc)
        raise


if __name__ == "__main__":
    run()
