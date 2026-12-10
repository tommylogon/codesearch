"""Multi-part embedding: five vector indexes, one per question you can ask.

    filename       what file is this about            (path + file summary)
    function_name  what is this thing called          (qualified name, words split)
    function       what does it look like / do        (signature, decorators, summary)
    comment        what do the humans say about it    (docstrings, comments, doc prose)
    image          what does the picture look like    (the pixels themselves)

Text parts go to the code-text model (CODESEARCH_EMBED_ENDPOINT). The image part goes to
a multimodal model at CODESEARCH_IMAGE_EMBED_ENDPOINT, because a text embedder cannot see
pixels. The two spaces are never compared to each other: `search.py` fuses their ranked
lists with RRF, which only needs ranks.

Vectors live in the `vec_cache` table keyed by (part, content hash, model), so a file
that is re-indexed re-embeds only content that actually changed. `node_parts` maps each
node to the hash of its text (or bytes) per part. Vectors are L2-normalised: cosine ==
dot product.
"""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

from . import config, db, diag
from .db import split_words

_THREAD_LOCAL = threading.local()
_log = diag.get_logger("embedder")


def _session() -> requests.Session:
    """Return a per-thread Session so parallel embedders reuse keep-alive sockets."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


def text_hash(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def bytes_hash(data: bytes) -> int:
    """Identity for a binary part (an image file), same storage shape as text_hash."""
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def hex_to_i64(hex_hash: str) -> int:
    """The files table stores a 16-byte hex content hash; node_parts.hash is a signed
    64-bit int. Truncating the digest is deterministic, so the same bytes always map to
    the same key -- and it lets the embedder reuse the hash the indexer already computed
    instead of re-reading every image from disk."""
    v = int(hex_hash[:16], 16)
    return v - (1 << 64) if v >= (1 << 63) else v


def _clip(text: str) -> str:
    """Bound the text sent to the embedding model (its context window). The stored
    text is never shortened."""
    return text[: config.EMBED_MAX_CHARS]


class ContextLimitError(RuntimeError):
    """Raised when an embedding input exceeds the server's context window."""


def _detect_server_context_tokens(endpoint: str | None = None, model: str | None = None) -> int | None:
    """Query llama-server /props or OpenAI /models for the active model's n_ctx (tokens)."""
    ep = (endpoint or config.EMBED_ENDPOINT).rstrip("/")
    base = ep[:-3] if ep.endswith("/v1") else ep
    try:
        r = requests.get(f"{base}/props", timeout=2.0)
        if r.status_code == 200:
            data = r.json()
            n_ctx = (
                data.get("default_generation_settings", {}).get("n_ctx")
                or data.get("n_ctx")
                or data.get("n_ctx_train")
            )
            if isinstance(n_ctx, int) and n_ctx > 0:
                return n_ctx
    except Exception:
        pass
    try:
        r = requests.get(f"{ep}/models", timeout=2.0)
        if r.status_code == 200:
            target = model or config.EMBED_MODEL
            for m in r.json().get("data", []):
                if m.get("id") == target:
                    meta = m.get("meta") or {}
                    n_ctx = (
                        m.get("n_ctx")
                        or m.get("context_length")
                        or m.get("max_context_length")
                        or meta.get("n_ctx_train")
                    )
                    if isinstance(n_ctx, int) and n_ctx > 0:
                        return n_ctx
    except Exception:
        pass
    return None


def part_texts(node: sqlite3.Row) -> dict[str, str]:
    """The text each part embeds for one node. Absent part == nothing worth embedding."""
    kind = node["kind"]
    out: dict[str, str] = {}
    name, qname, sig, doc = node["name"], node["qualified_name"], node["signature"], node["docstring"]
    source = (node["source"] or "").strip() if "source" in node.keys() else ""
    if kind == "file":
        out["filename"] = f"{node['rel_path']}\n{doc}".strip()
        return out
    if kind == "comment":
        out["comment"] = doc
        return out
    if kind in ("record", "tag"):
        # Keyword-only kinds. A record's docstring is a bag of field names and a tag is a
        # one-word label: giving either a vector lets it outrank real prose.
        return out
    if kind in ("function", "method", "class", "variable", "element"):
        local = qname.split("::", 1)[1] if "::" in qname else name
        out["function_name"] = f"{local} {split_words(local)}".strip()
    if kind in ("function", "method", "class"):
        if source:
            # Embed the actual implementation body (with signature/docstring context).
            base = (f"{sig}\n{source}".strip()
                    if (sig and not source.lstrip().startswith(sig.strip()[:24]))
                    else source)
            if len(base) > config.EMBED_MAX_CHARS:
                # Preserve distinct split identifiers from the full body so late symbols
                # are not completely lost when _clip() trims to the context window.
                seen_toks: set[str] = set()
                uniq_toks: list[str] = []
                for tok in split_words(source).split():
                    if len(tok) > 2 and tok not in seen_toks:
                        seen_toks.add(tok)
                        uniq_toks.append(tok)
                        if len(uniq_toks) >= 80:
                            break
                footprint = " ".join(uniq_toks)
                budget = max(256, config.EMBED_MAX_CHARS - len(footprint) - 20)
                out["function"] = f"{base[:budget]}\n# tokens: {footprint}".strip()
            else:
                out["function"] = base
        else:
            out["function"] = f"{sig}\n{doc.splitlines()[0] if doc else ''}".strip()
    if kind == "observation":
        rel_path = ""
        try:
            rel_path = str(node["rel_path"] or "").strip()
        except (KeyError, IndexError, TypeError):
            rel_path = ""
        if not rel_path and "::" in qname:
            rel_path = qname.split("::", 1)[0].strip()
        prefix = f"{rel_path} > {sig}".strip() if rel_path else sig
        if doc:
            out["comment"] = f"{prefix} {doc}".strip()
        return {k: v for k, v in out.items() if v and v.strip()}
    if kind in ("section", config.CONVERSATION_KIND):
        local = qname.split("::", 1)[1] if "::" in qname else name
        breadcrumb = local.replace("::", " > ")
        rel_path = ""
        try:
            rel_path = str(node["rel_path"] or "").strip()
        except (KeyError, IndexError, TypeError):
            rel_path = ""
        if not rel_path and "::" in qname:
            rel_path = qname.split("::", 1)[0].strip()
        full_crumb = f"{rel_path} > {breadcrumb}" if (rel_path and breadcrumb) else (breadcrumb or rel_path or name)
        out["function_name"] = breadcrumb
        if doc:
            out["comment"] = f"{full_crumb}\n{doc}"
    elif doc:
        out["comment"] = doc
    if kind == "block" and source:
        if name:
            out["function_name"] = f"{name} {split_words(name)}".strip()
        out["function"] = f"{sig}\n{source}".strip()
    return {k: v for k, v in out.items() if v and v.strip()}


def _normalise(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vecs / norms).astype(np.float32)


def _is_context_limit_error(resp: requests.Response) -> bool:
    """Detect token/context/batch-size limit rejections from llama-server or OpenAI backends."""
    if resp.status_code not in (400, 413, 500):
        return False
    body = (resp.text or "").lower()
    return any(tok in body for tok in ("context", "too large", "n_ctx", "tokens", "batch size", "exceed"))


def embed_texts(texts: list[str], timeout: int | float | tuple[float, float] | None = None,
                endpoint: str | None = None, model: str | None = None,
                max_errors: int = 3) -> np.ndarray:
    """Embed a list of strings via an OpenAI-compatible /v1/embeddings endpoint.

    Uses per-thread HTTP keep-alive sessions, bisects failing multi-item batches to isolate
    outliers, and trims single-item context/ubatch overflows instead of aborting indexing.
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    url = f"{(endpoint or config.EMBED_ENDPOINT).rstrip('/')}/embeddings"
    payload_model = model or config.EMBED_MODEL
    clipped = [_clip(t) for t in texts]
    req_timeout = timeout or config.EMBED_TIMEOUT
    sess = _session()
    last_exc: Exception | None = None
    last_resp: requests.Response | None = None
    attempt = 0
    while attempt < 8:
        t0 = time.perf_counter()
        try:
            resp = sess.post(url, json={"model": payload_model, "input": clipped}, timeout=req_timeout)
        except requests.ConnectionError as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _log.warning("EMBED_CONN_ERR url=%s model=%s attempt=%d max=%d ms=%.1f err=%s",
                         url, payload_model, attempt + 1, max_errors, dt_ms, exc)
            if max_errors <= 1:
                raise
            last_exc = requests.ConnectionError(f"failed to connect to {url}")
            attempt += 1
            if attempt >= max_errors:
                raise
            time.sleep(0.5 * attempt)
            continue
        except requests.RequestException as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _log.warning("EMBED_REQ_ERR url=%s model=%s attempt=%d max=%d ms=%.1f err=%s",
                         url, payload_model, attempt + 1, max_errors, dt_ms, exc)
            last_exc = exc
            attempt += 1
            if attempt >= max_errors:
                raise
            time.sleep(0.5 * attempt)
            continue
        dt_ms = (time.perf_counter() - t0) * 1000.0
        last_resp = resp
        if resp.status_code == 200:
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vecs = _normalise(np.array([d["embedding"] for d in data], dtype=np.float32))
            _log.debug("EMBED_HTTP_OK url=%s model=%s batch=%d dim=%s ms=%.1f",
                       url, payload_model, len(clipped), vecs.shape[1] if vecs.ndim == 2 else 0, dt_ms)
            return vecs
        if (resp.status_code == 400 or resp.status_code >= 500) and len(clipped) > 1:
            mid = len(clipped) // 2
            _log.warning("EMBED_BISECT url=%s status=%d batch=%d split=(%d,%d) ms=%.1f",
                         url, resp.status_code, len(clipped), mid, len(clipped) - mid, dt_ms)
            return np.vstack([
                embed_texts(clipped[:mid], timeout=timeout, endpoint=endpoint, model=model, max_errors=max_errors),
                embed_texts(clipped[mid:], timeout=timeout, endpoint=endpoint, model=model, max_errors=max_errors),
            ])
        if len(clipped) == 1 and _is_context_limit_error(resp):
            snippet = clipped[0][:160].replace("\n", " ")
            detail = (resp.text or "").strip()[:240]
            _log.error(
                "EMBED_CONTEXT_LIMIT url=%s model=%s status=%d chars=%d detail=%s snippet=%r",
                url, payload_model, resp.status_code, len(clipped[0]), detail, snippet,
            )
            raise ContextLimitError(
                f"Embedding input exceeded server context size ({len(clipped[0])} chars, "
                f"HTTP {resp.status_code} from {url} model={payload_model}): {detail}. "
                f"Increase server --ctx-size / --ubatch-size or lower CODESEARCH_EMBED_MAX_CHARS "
                f"(currently {config.EMBED_MAX_CHARS}). Snippet: {snippet!r}"
            )
        _log.warning("EMBED_HTTP_ERR url=%s status=%d attempt=%d ms=%.1f body=%s",
                     url, resp.status_code, attempt + 1, dt_ms, (resp.text or "")[:160])
        attempt += 1
        if attempt >= max_errors:
            break
        time.sleep(0.5 * attempt)
    if last_resp is not None:
        last_resp.raise_for_status()
    if last_exc is not None:
        raise last_exc
    return np.empty((0, 0), dtype=np.float32)


def embed_query(query: str, model: str | None = None) -> np.ndarray:
    """Embed a search query, applying config.EMBED_QUERY_INSTRUCTION when configured."""
    prefix = config.EMBED_QUERY_INSTRUCTION
    if prefix:
        text = f"{prefix}{query}" if prefix.endswith((" ", "\n", "\t")) else f"{prefix} {query}"
    else:
        text = f"{query}"
    t0 = time.perf_counter()
    timeout = (config.EMBED_CONNECT_TIMEOUT, config.EMBED_QUERY_TIMEOUT)
    target_model = model or config.EMBED_MODEL
    try:
        vec = embed_texts([text], timeout=timeout, model=target_model, max_errors=1)[0]
        _log.debug("EMBED_QUERY ok ep=%s model=%s chars=%d dim=%d ms=%.1f q=%r",
                   config.EMBED_ENDPOINT, target_model, len(text), int(vec.shape[0]),
                   (time.perf_counter() - t0) * 1000.0, query[:80])
        return vec
    except Exception as exc:
        _log.warning("EMBED_QUERY_FAIL ep=%s model=%s chars=%d ms=%.1f q=%r err=%s",
                     config.EMBED_ENDPOINT, target_model, len(text),
                     (time.perf_counter() - t0) * 1000.0, query[:80], exc)
        raise


# --------------------------------------------------------------------------- images
def _image_uri(path: Path | str) -> str:
    """An image as a data URI: what the multimodal sidecar accepts as an input item."""
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _is_placeholder(path: Path | str) -> bool:
    """A Google Drive streaming placeholder is a file of the right size filled with zeros:
    the photo is in the cloud but was never downloaded locally. PIL cannot decode it, and
    sending it wastes a round trip, so it is recognised here and skipped."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return True
    if not head:
        return True
    return not any(head)


def _post_images(
    items: list,
    timeout: int | float | tuple[float, float] | None = None,
    max_attempts: int = 3,
) -> tuple[np.ndarray, list[int], list[dict]]:
    """Post a batch of items to the sidecar.

    Returns (vectors, original_indices, failures). Indices are the positions in `items`,
    so a partial success still lines up with the caller's file list.
    """
    url = f"{config.IMAGE_EMBED_ENDPOINT.rstrip('/')}/embeddings"
    last = ""
    sess = _session()
    req_timeout = timeout or config.IMAGE_TIMEOUT
    for attempt in range(max(1, int(max_attempts))):
        t0 = time.perf_counter()
        inputs = items
        if config.IMAGE_EMBED_PROTOCOL == "llama.cpp" and any(not isinstance(item, str) for item in items):
            props_url = url.removesuffix("/v1/embeddings") + "/props"
            props = sess.get(props_url, timeout=req_timeout)
            props.raise_for_status()
            marker = props.json().get("media_marker")
            if not isinstance(marker, str) or not marker:
                raise RuntimeError("llama.cpp /props did not provide a media marker")
            inputs = [
                item if isinstance(item, str) else {
                    "prompt_string": marker,
                    "multimodal_data": [item["image_url"]["url"].split(",", 1)[1]],
                }
                for item in items
            ]
        model = (config.IMAGE_EMBED_REQUEST_MODEL if config.IMAGE_EMBED_PROTOCOL == "llama.cpp"
                 else config.IMAGE_EMBED_MODEL)
        resp = sess.post(url, json={"model": model, "input": inputs}, timeout=req_timeout)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 200:
            body = resp.json()
            data = sorted(body.get("data", []), key=lambda d: d["index"])
            failures = body.get("errors", [])
            if not data:
                return np.empty((0, 0), dtype=np.float32), [], failures
            vecs = _normalise(np.array([d["embedding"] for d in data], dtype=np.float32))
            _log.debug("IMG_HTTP_OK url=%s batch=%d ms=%.1f", url, len(items), dt_ms)
            return vecs, [d["index"] for d in data], failures
        last = resp.text[:200]
        _log.warning("IMG_HTTP_ERR url=%s status=%d attempt=%d ms=%.1f body=%s",
                     url, resp.status_code, attempt + 1, dt_ms, last)
        if attempt + 1 < max_attempts:
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"image embedding request failed: {last}")


def _embed_chunk(paths: list[Path]) -> tuple[list[np.ndarray | None], list[dict]]:
    """Embed one batch, isolating failures instead of losing the whole batch.

    If the sidecar rejects the batch outright, the batch is halved and retried, so a
    single bad file (or an out-of-memory batch) costs one image, not eight.
    """
    if not paths:
        return [], []
    try:
        vecs, indices, failures = _post_images(
            [{"type": "image_url", "image_url": {"url": _image_uri(p)}} for p in paths])
    except Exception as exc:
        if len(paths) == 1:
            return [None], [{"path": str(paths[0]), "error": str(exc)}]
        mid = len(paths) // 2
        left, lfail = _embed_chunk(paths[:mid])
        right, rfail = _embed_chunk(paths[mid:])
        return left + right, lfail + rfail

    out: list[np.ndarray | None] = [None] * len(paths)
    for vec, idx in zip(vecs, indices):
        out[idx] = vec
    errors = [{"path": str(paths[f["index"]]), "error": f.get("error", "unknown")}
              for f in failures if 0 <= f["index"] < len(paths)]
    # Items the sidecar silently dropped (no vector, no error) count as failures too.
    for i, v in enumerate(out):
        if v is None and not any(i == f["index"] for f in failures):
            errors.append({"path": str(paths[i]), "error": "no vector returned"})
    return out, errors


def embed_images(paths: list[Path | str], timeout: int | None = None) -> np.ndarray:
    """One vector per image, in batches small enough to keep the sidecar's GPU busy
    without blowing its context (each image costs ~280 vision tokens)."""
    paths = [Path(p) for p in paths]
    chunks = [paths[i:i + config.IMAGE_BATCH] for i in range(0, len(paths), config.IMAGE_BATCH)]

    def run(chunk):
        return _embed_chunk(chunk)

    # Base64-encoding and JSON-serialising a photo is CPU work; the GPU work is on the
    # other side of the socket. Overlapping several requests keeps both busy instead of
    # alternating between them.
    if len(chunks) > 1:
        with ThreadPoolExecutor(max_workers=IMAGE_WORKERS) as pool:
            results = list(pool.map(run, chunks))
    else:
        results = [run(chunks[0])] if chunks else []

    rows: list[np.ndarray] = []
    for vecs, _errors in results:
        rows.extend(v for v in vecs if v is not None)
    return np.vstack(rows) if rows else np.empty((0, 0), dtype=np.float32)


def image_query(query: str) -> np.ndarray:
    """A text query in the image space. Same model, same 768d space, so this vector is
    directly comparable to the stored image vectors."""
    t0 = time.perf_counter()
    timeout = (config.EMBED_CONNECT_TIMEOUT, config.EMBED_QUERY_TIMEOUT)
    try:
        vecs, _idx, _fails = _post_images([query], timeout=timeout, max_attempts=1)
        _log.debug("IMAGE_QUERY ok ep=%s model=%s ms=%.1f q=%r",
                   config.IMAGE_EMBED_ENDPOINT, config.IMAGE_EMBED_MODEL,
                   (time.perf_counter() - t0) * 1000.0, query[:80])
        return vecs[0] if len(vecs) else np.empty((0,), dtype=np.float32)
    except Exception as exc:
        _log.warning("IMAGE_QUERY_FAIL ep=%s model=%s ms=%.1f q=%r err=%s",
                     config.IMAGE_EMBED_ENDPOINT, config.IMAGE_EMBED_MODEL,
                     (time.perf_counter() - t0) * 1000.0, query[:80], exc)
        raise


def preflight(endpoint: str | None = None, model: str | None = None, *, timeout: float = 300.0) -> None:
    endpoint = endpoint or config.EMBED_ENDPOINT
    model = model or config.EMBED_MODEL
    try:
        r = requests.get(f"{endpoint.rstrip('/')}/models", timeout=timeout)
        r.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"embedding endpoint {endpoint} unreachable: {exc}") from exc
    ids = [m["id"] for m in r.json().get("data", [])]
    if model not in ids:
        raise RuntimeError(f"model {model!r} not served at {endpoint}")


def preflight_images() -> None:
    model = (config.IMAGE_EMBED_REQUEST_MODEL if config.IMAGE_EMBED_PROTOCOL == "llama.cpp"
             else config.IMAGE_EMBED_MODEL)
    preflight(config.IMAGE_EMBED_ENDPOINT, model)


def _path_tier(rel_path: str) -> int:
    """Order embedding work so runtime code and architecture docs are embedded before
    test suites and historical task cards."""
    if rel_path.startswith(("engine/", "routes/", "static/", "templates/", "tools/codesearch/")):
        return 0
    if "/" not in rel_path:
        return 0
    if rel_path.startswith("docs/") and not rel_path.startswith("docs/virtualWorld/dev_tasks/"):
        return 1
    if rel_path.startswith("tools/"):
        return 1
    if rel_path.startswith(("tests/", "data/")):
        return 2
    return 3


def _default_progress(msg: str) -> None:
    print(msg, flush=True)


def embed_file_ids(
    conn: sqlite3.Connection,
    file_ids: list[int],
    *,
    timeout: float = 1.5,
) -> dict:
    """Embed only pending node_parts belonging to `file_ids`, failing soft when offline."""
    clean_ids = sorted({int(fid) for fid in file_ids if fid is not None})
    if not clean_ids:
        return {"embedded": 0, "cached": 0, "skipped": False}
    placeholders = ",".join("?" * len(clean_ids))
    rows = conn.execute(
        f"SELECT n.id, n.kind, n.name, n.qualified_name, n.signature, n.docstring, n.source, f.rel_path "
        f"FROM nodes n JOIN files f ON f.id = n.file_id "
        f"WHERE n.file_id IN ({placeholders}) AND n.kind NOT IN ('record', 'tag')",
        clean_ids,
    ).fetchall()
    pending: dict[tuple[str, int], str] = {}
    part_rows: list[tuple] = []
    for row in rows:
        for part, text in part_texts(row).items():
            h = text_hash(text)
            part_rows.append((row["id"], part, h))
            if (part, h) not in pending:
                pending[(part, h)] = text
    if part_rows:
        conn.executemany("INSERT OR REPLACE INTO node_parts(node_id, part, hash) VALUES (?,?,?)", part_rows)
        conn.commit()
    if not pending:
        return {"embedded": 0, "cached": 0, "skipped": False}
    cached: set[tuple[str, int]] = set()
    for part, h in pending:
        row = conn.execute(
            "SELECT 1 FROM vec_cache WHERE part = ? AND hash = ? AND model = ? LIMIT 1",
            (part, h, config.EMBED_MODEL),
        ).fetchone()
        if row is not None:
            cached.add((part, h))
    todo = [(k, t) for k, t in pending.items() if k not in cached]
    if not todo:
        return {"embedded": 0, "cached": len(cached), "skipped": False}
    try:
        preflight(timeout=timeout)
    except Exception as exc:
        return {"embedded": 0, "cached": len(cached), "skipped": True, "embed_skipped": str(exc)}
    try:
        vecs = embed_texts([t for _, t in todo], timeout=(min(timeout, 2.0), max(timeout * 4.0, 10.0)))
    except Exception as exc:
        return {"embedded": 0, "cached": len(cached), "skipped": True, "embed_skipped": str(exc)}
    conn.executemany(
        "INSERT OR REPLACE INTO vec_cache(part, hash, model, dim, vec) VALUES (?,?,?,?,?)",
        [
            (k[0], k[1], config.EMBED_MODEL, int(vecs.shape[1]), vecs[j].tobytes())
            for j, (k, _) in enumerate(todo)
        ],
    )
    db.bump_vec_generation(conn)
    db.set_meta(conn, "embed_model", config.EMBED_MODEL)
    conn.commit()
    return {"embedded": len(todo), "cached": len(cached), "skipped": False}


def build(conn: sqlite3.Connection, progress=_default_progress, limit: int | None = None,
          path_prefix: str | None = None, images: bool = True, *, root: Path | None = None) -> dict:
    """Compute node_parts for target nodes and embed any hash not already cached."""
    prefix = path_prefix.replace("\\", "/").rstrip("/") if path_prefix else None
    if prefix:
        rows = conn.execute(
            "SELECT n.id, n.kind, n.name, n.qualified_name, n.signature, n.docstring, n.source, f.rel_path "
            "FROM nodes n JOIN files f ON f.id = n.file_id "
            "WHERE (f.rel_path = ? OR f.rel_path LIKE ?) AND n.kind NOT IN ('record', 'tag')",
            (prefix, prefix + "/%")).fetchall()
    else:
        rows = conn.execute(
            "SELECT n.id, n.kind, n.name, n.qualified_name, n.signature, n.docstring, n.source, f.rel_path "
            "FROM nodes n JOIN files f ON f.id = n.file_id "
            "WHERE n.kind NOT IN ('record', 'tag')").fetchall()
    rows = sorted(rows, key=lambda r: (_path_tier(r["rel_path"]), r["rel_path"], r["id"]))
    pending: dict[tuple[str, int], str] = {}
    part_rows: list[tuple] = []
    for row in rows:
        for part, text in part_texts(row).items():
            h = text_hash(text)
            part_rows.append((row["id"], part, h))
            if (part, h) not in pending:
                pending[(part, h)] = text
    conn.executemany("INSERT OR REPLACE INTO node_parts(node_id, part, hash) VALUES (?,?,?)", part_rows)
    conn.commit()
    cached = {(r[0], r[1]) for r in conn.execute(
        "SELECT part, hash FROM vec_cache WHERE model = ?", (config.EMBED_MODEL,))}
    todo = [(k, t) for k, t in pending.items() if k not in cached]
    already = len(pending) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    progress(f"embedding: {len(pending)} distinct texts, {already} cached, {len(todo)} to embed"
             + (f" (limited from {len(pending) - already})" if limit is not None else ""))
    if todo:
        try:
            preflight()
            n_ctx = _detect_server_context_tokens()
            if n_ctx is not None:
                # Conservative ~2.5 chars/token budget for dense code so we warn up front if texts exceed n_ctx.
                est_max_chars = int(n_ctx * 2.5)
                if config.EMBED_MAX_CHARS > est_max_chars:
                    progress(
                        f"  [context] server n_ctx={n_ctx} tokens (~{est_max_chars:,} code chars); "
                        f"capping effective EMBED_MAX_CHARS from {config.EMBED_MAX_CHARS:,} -> {est_max_chars:,} for this run"
                    )
                    config.EMBED_MAX_CHARS = est_max_chars
                else:
                    progress(f"  [context] server n_ctx={n_ctx} tokens (EMBED_MAX_CHARS={config.EMBED_MAX_CHARS:,})")
                oversized = sum(1 for _, t in todo if len(t) > config.EMBED_MAX_CHARS)
                if oversized:
                    progress(
                        f"  [context] WARNING: {oversized} text(s) exceed {config.EMBED_MAX_CHARS:,} chars "
                        f"and will be clipped to fit n_ctx={n_ctx} tokens"
                    )
        except RuntimeError as exc:
            # The text model being down must not block the image index: they are separate
            # models in separate spaces, and the image sidecar can still be serving.
            progress(f"text embedding skipped: {exc}")
            todo = []
    start = time.time()
    done = 0
    batch_size = max(1, config.EMBED_BATCH)
    workers = max(1, config.EMBED_WORKERS)
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]

    def run(batch):
        return batch, embed_texts([t for _, t in batch])

    # Parallel requests overlap tokenisation and transfer with GPU work. Results are
    # committed from this thread only, in completion order, so a kill costs a few batches.
    wave_size = max(workers * 4, 16)
    n_done = 0
    context_error: str | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for wave_start in range(0, len(batches), wave_size):
            futures = [pool.submit(run, b) for b in batches[wave_start:wave_start + wave_size]]
            try:
                for fut in as_completed(futures):
                    batch, vecs = fut.result()
                    n_done += 1
                    conn.executemany(
                        "INSERT OR REPLACE INTO vec_cache(part, hash, model, dim, vec) VALUES (?,?,?,?,?)",
                        [(k[0], k[1], config.EMBED_MODEL, int(vecs.shape[1]), vecs[j].tobytes())
                         for j, (k, _) in enumerate(batch)],
                    )
                    conn.commit()
                    done += len(batch)
                    if n_done % 4 == 0 or n_done == len(batches):
                        elapsed = max(time.time() - start, 1e-6)
                        rate = done / elapsed
                        eta = (len(todo) - done) / max(rate, 1e-6)
                        progress(f"  text {done}/{len(todo)} embedded ({rate:.1f}/s, eta {eta/60:.1f}m)")
            except ContextLimitError as exc:
                for f in futures:
                    f.cancel()
                context_error = str(exc)
                progress(f"\n  [STOPPED - CONTEXT LIMIT] {context_error}\n")
                break
    if done:
        db.bump_vec_generation(conn)
        db.set_meta(conn, "embed_model", config.EMBED_MODEL)
    conn.commit()
    out = {"texts": len(pending), "embedded": done, "cached": already}
    if context_error:
        out["context_limit_error"] = context_error
        return out
    if images:
        out.update(_build_images(conn, progress, limit, prefix, root=root))
    packed = pack_vectors(conn, progress=progress)
    if packed:
        out["packed"] = packed
    return out


def _build_images(conn: sqlite3.Connection, progress, limit: int | None,
                  prefix: str | None, *, root: Path | None = None) -> dict:
    """Embed the pixels of every indexed image node. Failures are reported, never fatal:
    a missing sidecar must not stop the text indexes from being built."""
    root = root if root is not None else config.REPO_ROOT
    languages = ("image", "audio", "video") if config.IMAGE_EMBED_PROTOCOL == "llama.cpp" else ("image",)
    placeholders_sql = ", ".join("?" for _ in languages)
    sql = ("SELECT n.id, f.rel_path, f.hash, n.kind, n.line_start FROM nodes n "
           "JOIN files f ON f.id = n.file_id "
           f"WHERE ((n.kind = 'file' AND f.language IN ({placeholders_sql})) "
           "OR (n.kind = 'image_page' AND ?))")
    params: list = list(languages)
    params.append(config.PDF_PAGE_IMAGES)
    if prefix:
        sql += " AND (f.rel_path = ? OR f.rel_path LIKE ?)"
        params += [prefix, prefix + "/%"]
    rows = conn.execute(sql + " ORDER BY f.rel_path", params).fetchall()
    if not rows:
        return {"images": 0, "images_embedded": 0, "images_cached": 0}

    part_rows: list[tuple] = []
    pending: dict[int, tuple[str, int | None]] = {}
    for row in rows:
        # The indexer already hashed the file bytes and stored them in files.hash.
        # Reuse that key: no second pass over tens of gigabytes of photos.
        page = row["line_start"] if row["kind"] == "image_page" else None
        h = text_hash(f"pdf-page-v1:{row['hash']}:{page}") if page else hex_to_i64(row["hash"])
        part_rows.append((row["id"], config.IMAGE_PART, h))
        pending.setdefault(h, (row["rel_path"], page))
    conn.executemany("INSERT OR REPLACE INTO node_parts(node_id, part, hash) VALUES (?,?,?)", part_rows)
    conn.commit()

    cached = {r[0] for r in conn.execute(
        "SELECT hash FROM vec_cache WHERE part = ? AND model = ?",
        (config.IMAGE_PART, config.IMAGE_EMBED_MODEL))}
    todo = [(h, rel, page) for h, (rel, page) in pending.items() if h not in cached]
    already = len(pending) - len(todo)
    if limit is not None:
        todo = todo[:limit]

    # Google Drive streaming placeholders are files of the right size filled with zeros.
    # They are not images; they cannot be embedded and they are not the user's fault.
    placeholders: list[str] = []
    real: list[tuple[int, str, int | None]] = []
    for h, rel, page in todo:
        if _is_placeholder(root / rel):
            placeholders.append(rel)
        else:
            real.append((h, rel, page))

    progress(f"images: {len(pending)} distinct, {already} cached, {len(real)} to embed"
             + (f", {len(placeholders)} skipped (not downloaded from Drive)" if placeholders else ""))
    if not real:
        return {"images": len(pending), "images_embedded": 0, "images_cached": already,
                "images_skipped": len(placeholders)}
    try:
        preflight_images()
    except RuntimeError as exc:
        progress(f"image embedding skipped: {exc}")
        return {"images": len(pending), "images_embedded": 0, "images_cached": already,
                "images_skipped": len(placeholders)}

    start = time.time()
    done = 0
    failures: list[dict] = []
    chunks = [real[i:i + config.IMAGE_BATCH] for i in range(0, len(real), config.IMAGE_BATCH)]
    for n, chunk in enumerate(chunks, 1):
        with tempfile.TemporaryDirectory(prefix="codesearch-media-") as temp:
            paths, hashes = [], []
            for h, rel, page in chunk:
                path = root / rel
                if page:
                    target = Path(temp) / str(len(paths))
                    try:
                        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-scale-to", "1024",
                                        "-singlefile", "-png", str(path), str(target)],
                                       check=True, capture_output=True, timeout=60)
                    except (OSError, subprocess.SubprocessError) as exc:
                        failures.append({"path": f"{rel} page {page}", "error": str(exc)})
                        continue
                    path = target.with_suffix(".png")
                paths.append(path)
                hashes.append(h)
            vecs, errors = _embed_chunk(paths)
            failures.extend(errors)
        store = [(config.IMAGE_PART, h, config.IMAGE_EMBED_MODEL, int(v.shape[0]), v.tobytes())
                 for h, v in zip(hashes, vecs) if v is not None]
        if store:
            conn.executemany(
                "INSERT OR REPLACE INTO vec_cache(part, hash, model, dim, vec) VALUES (?,?,?,?,?)", store)
            db.bump_vec_generation(conn)
            conn.commit()
        done += len(store)
        elapsed = max(time.time() - start, 1e-6)
        rate = done / elapsed
        eta = (len(real) - done) / max(rate, 1e-6)
        progress(f"  images {done}/{len(real)} embedded ({rate:.1f}/s, eta {eta/60:.1f}m)")
        if len(failures) >= 25:
            progress(f"  {len(failures)} files failed so far; continuing")
            failures = failures[-25:]
    if failures:
        progress(f"  {len(failures)} image(s) could not be embedded:")
        for f in failures[:10]:
            progress(f"    {f['path']}: {f['error'][:90]}")
    if placeholders:
        progress(f"  {len(placeholders)} file(s) skipped: they are Drive placeholders, "
                 f"not downloaded locally. Make them available offline in Drive to index them.")
    return {"images": len(pending), "images_embedded": done, "images_cached": already,
            "images_skipped": len(placeholders), "images_failed": len(failures)}


def _db_pack_dir(conn: sqlite3.Connection) -> Path | None:
    """Return `<db_dir>/vecpacks` for file-backed SQLite connections, else None."""
    try:
        for row in conn.execute("PRAGMA database_list").fetchall():
            if row[1] == "main" and row[2] and row[2] != ":memory:":
                p = Path(row[2])
                if p.parent.exists():
                    return p.parent / "vecpacks"
    except sqlite3.Error:
        return None
    return None


def _model_slug(model: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")[:48] or "model"
    digest = hashlib.blake2b(model.encode("utf-8"), digest_size=4).hexdigest()
    return f"{clean}-{digest}"


def _pack_paths(pack_dir: Path, part: str, model: str) -> tuple[Path, Path, Path]:
    stem = f"{_model_slug(model)}__{part}"
    return (
        pack_dir / f"{stem}.meta.json",
        pack_dir / f"{stem}.ids.npy",
        pack_dir / f"{stem}.vecs.npy",
    )


def _part_signature(conn: sqlite3.Connection, part: str, model: str) -> dict:
    """O(1) invalidation signature using meta.vec_generation and B-tree MAX(rowid) lookups."""
    gen = db.get_meta(conn, "vec_generation", "")
    if not gen:
        gen = db.bump_vec_generation(conn)
        try:
            conn.commit()
        except sqlite3.Error:
            pass
    vc_max = conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM vec_cache").fetchone()[0]
    np_max = conn.execute("SELECT COALESCE(MAX(node_id), 0) FROM node_parts").fetchone()[0]
    return {
        "v": 2,
        "part": part,
        "model": model,
        "gen": str(gen),
        "vc_max": int(vc_max or 0),
        "np_max": int(np_max or 0),
    }


def _load_pack(pack_dir: Path, part: str, model: str, sig: dict) -> tuple[np.ndarray, np.ndarray] | None:
    meta_path, ids_path, vecs_path = _pack_paths(pack_dir, part, model)
    if not (meta_path.is_file() and ids_path.is_file() and vecs_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("v") == 1:
            # Accept legacy v1 pack when vec_generation was just initialized ("1") and part/model match.
            if (
                meta.get("part") != part
                or meta.get("model") != model
                or not meta.get("vc_cnt")
                or sig.get("gen") != "1"
            ):
                return None
        elif any(meta.get(k) != v for k, v in sig.items()):
            return None
        ids = np.load(ids_path, allow_pickle=False)
        mat = np.load(vecs_path, allow_pickle=False)
        if ids.ndim != 1 or mat.ndim != 2 or ids.shape[0] != mat.shape[0] or mat.dtype != np.float32:
            return None
        return ids, mat
    except Exception as exc:
        _log.warning("VEC_PACK_CORRUPT part=%s model=%s err=%s", part, model, exc)
        return None


def _incremental_pack_update(
    conn: sqlite3.Connection,
    pack_dir: Path,
    part: str,
    model: str,
    sig: dict,
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Reuse existing .npy pack on disk and fetch only newly added node_ids from SQLite."""
    meta_path, ids_path, vecs_path = _pack_paths(pack_dir, part, model)
    if not (meta_path.is_file() and ids_path.is_file() and vecs_path.is_file()):
        return None
    try:
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # If vec_cache itself grew/changed in place (not just new node_ids), fall back to full SQL reload
        # so overwritten vectors for existing node_ids are never kept stale.
        if old_meta.get("vc_max") != sig.get("vc_max") and old_meta.get("np_max") == sig.get("np_max"):
            return None
        old_ids = np.load(ids_path, allow_pickle=False)
        old_mat = np.load(vecs_path, allow_pickle=False)
        if (
            old_ids.ndim != 1
            or old_mat.ndim != 2
            or old_ids.shape[0] != old_mat.shape[0]
            or old_mat.shape[0] == 0
            or old_mat.dtype != np.float32
        ):
            return None
        dim = int(old_mat.shape[1])

        # Covering-index query: touches ONLY idx_node_parts_hash and idx_vec_cache_model, zero 4KB BLOB reads.
        active_rows = conn.execute(
            "SELECT p.node_id FROM node_parts p "
            "JOIN vec_cache c ON c.part = p.part AND c.hash = p.hash AND c.model = ? "
            "WHERE p.part = ?",
            (model, part),
        ).fetchall()
        if not active_rows:
            return None

        active_arr = np.array([int(r[0]) for r in active_rows], dtype=np.int64)
        keep_mask = np.isin(old_ids, active_arr)
        kept_ids = old_ids[keep_mask]
        kept_mat = old_mat[keep_mask]

        kept_set = {int(x) for x in kept_ids}
        missing_ids = [int(x) for x in active_arr if int(x) not in kept_set]
        if len(missing_ids) > 25_000:
            return None

        new_id_list: list[int] = []
        new_vecs: list[np.ndarray] = []
        for start in range(0, len(missing_ids), 500):
            chunk = missing_ids[start:start + 500]
            ph = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"SELECT p.node_id, c.vec, c.dim FROM node_parts p "
                f"JOIN vec_cache c ON c.part = p.part AND c.hash = p.hash AND c.model = ? "
                f"WHERE p.part = ? AND p.node_id IN ({ph})",
                [model, part, *chunk],
            ).fetchall()
            for r in rows:
                if int(r["dim"]) != dim:
                    return None
                new_id_list.append(int(r["node_id"]))
                new_vecs.append(np.frombuffer(r["vec"], dtype=np.float32, count=dim))

        if new_id_list:
            new_ids_arr = np.array(new_id_list, dtype=np.int64)
            new_mat_arr = np.vstack(new_vecs)
            ids = np.concatenate([kept_ids, new_ids_arr]) if kept_ids.shape[0] else new_ids_arr
            mat = np.vstack([kept_mat, new_mat_arr]) if kept_mat.shape[0] else new_mat_arr
        else:
            ids = kept_ids
            mat = kept_mat

        _save_pack(pack_dir, part, model, sig, ids, mat)
        return ids, mat, int(kept_ids.shape[0]), len(new_id_list)
    except Exception as exc:
        _log.debug("VEC_PACK_INCR_SKIP part=%s model=%s err=%s", part, model, exc)
        return None


def _save_pack(
    pack_dir: Path,
    part: str,
    model: str,
    sig: dict,
    ids: np.ndarray,
    mat: np.ndarray,
) -> bool:
    meta_path, ids_path, vecs_path = _pack_paths(pack_dir, part, model)
    suffix = f".tmp.{os.getpid()}.{threading.get_ident()}"
    tmp_ids = ids_path.with_name(ids_path.name + suffix)
    tmp_vecs = vecs_path.with_name(vecs_path.name + suffix)
    tmp_meta = meta_path.with_name(meta_path.name + suffix)
    try:
        pack_dir.mkdir(parents=True, exist_ok=True)
        with open(tmp_ids, "wb") as f:
            np.save(f, np.ascontiguousarray(ids, dtype=np.int64), allow_pickle=False)
        with open(tmp_vecs, "wb") as f:
            np.save(f, np.ascontiguousarray(mat, dtype=np.float32), allow_pickle=False)
        payload = {**sig, "rows": int(ids.shape[0]), "dim": int(mat.shape[1]) if mat.ndim == 2 else 0}
        tmp_meta.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_ids, ids_path)
        os.replace(tmp_vecs, vecs_path)
        os.replace(tmp_meta, meta_path)
        return True
    except OSError as exc:
        _log.debug("VEC_PACK_WRITE_SKIP part=%s model=%s err=%s", part, model, exc)
        for p in (tmp_ids, tmp_vecs, tmp_meta):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return False


_WARMUP_LOCK = threading.Lock()
_WARMUP_ACTIVE: set[tuple[str, str]] = set()
_DB_SQL_LOAD_LOCKS: dict[str, threading.Lock] = {}


def _get_db_sql_lock(db_key: str) -> threading.Lock:
    with _WARMUP_LOCK:
        lock = _DB_SQL_LOAD_LOCKS.get(db_key)
        if lock is None:
            lock = threading.Lock()
            _DB_SQL_LOAD_LOCKS[db_key] = lock
        return lock


def schedule_pack_warmup(db_path: Path, parts: tuple[str, ...], on_done: Any = None) -> bool:
    """Build missing .npy vector packs in a background thread without blocking MainThread."""
    db_key = str(db_path.resolve())
    with _WARMUP_LOCK:
        todo = tuple(dict.fromkeys(p for p in parts if (db_key, p) not in _WARMUP_ACTIVE))
        if not todo:
            return False
        for p in todo:
            _WARMUP_ACTIVE.add((db_key, p))

    def _worker() -> None:
        conn = None
        try:
            with _get_db_sql_lock(db_key):
                conn = db.connect(db_path)
                VectorIndex(conn, parts=todo, allow_sql_build=True)
            if on_done is not None:
                on_done()
        except Exception as exc:
            _log.warning("VEC_WARMUP_ERR db=%s parts=%s err=%s", db_path, todo, exc)
        finally:
            if conn is not None:
                conn.close()
            with _WARMUP_LOCK:
                for p in todo:
                    _WARMUP_ACTIVE.discard((db_key, p))

    threading.Thread(target=_worker, name=f"vec-warmup:{db_path.parent.parent.name}", daemon=True).start()
    return True


class VectorIndex:
    """In-memory matrices per part, loaded from contiguous packs or the database.

    Each part is loaded only for the model that built it. Parts from different models are
    separate ranked lists, never a shared matrix: their dimensions and their spaces differ.
    """

    def __init__(self, conn: sqlite3.Connection, parts: tuple[str, ...] | None = None, *, model: str | None = None, allow_sql_build: bool = True):
        self.parts: dict[str, dict] = {}
        self.load_stats: dict[str, dict] = {}
        self.missing_packs: list[str] = []
        target_parts = parts if parts is not None else config.ALL_PARTS
        pack_dir = _db_pack_dir(conn)
        total_t0 = time.perf_counter()

        text_model = model
        if text_model is None and "CODESEARCH_EMBED_MODEL" not in os.environ:
            meta_m = db.get_meta(conn, "embed_model", "")
            if meta_m:
                text_model = meta_m
            else:
                try:
                    r = conn.execute("SELECT model FROM vec_cache WHERE model != ? ORDER BY rowid DESC LIMIT 1",
                                     (config.IMAGE_EMBED_MODEL,)).fetchone()
                    if r and r[0]:
                        text_model = r[0]
                except sqlite3.Error:
                    pass

        for part in target_parts:
            model = config.IMAGE_EMBED_MODEL if part == config.IMAGE_PART else (text_model or config.model_for_part(part))
            sig_t0 = time.perf_counter()
            sig = _part_signature(conn, part, model)
            sig_ms = (time.perf_counter() - sig_t0) * 1000.0
            if sig["vc_max"] == 0 or sig["np_max"] == 0:
                self.load_stats[part] = {"source": "empty", "rows": 0, "ms": round(sig_ms, 2), "sig_ms": round(sig_ms, 2)}
                continue

            part_t0 = time.perf_counter()
            loaded = _load_pack(pack_dir, part, model, sig) if pack_dir is not None else None
            if loaded is not None:
                ids, mat = loaded
                dt_ms = (time.perf_counter() - part_t0) * 1000.0
                self.parts[part] = {"ids": ids, "vectors": mat}
                self.load_stats[part] = {
                    "source": "pack",
                    "rows": int(ids.shape[0]),
                    "dim": int(mat.shape[1]),
                    "ms": round(sig_ms + dt_ms, 2),
                    "sig_ms": round(sig_ms, 2),
                }
                _log.debug("VEC_LOAD part=%s model=%s source=pack rows=%d dim=%d sig_ms=%.1f load_ms=%.1f",
                           part, model, int(ids.shape[0]), int(mat.shape[1]), sig_ms, dt_ms)
                continue

            if not allow_sql_build:
                self.missing_packs.append(part)
                self.load_stats[part] = {"source": "deferred", "rows": 0, "ms": round(sig_ms, 2), "sig_ms": round(sig_ms, 2)}
                continue

            if pack_dir is not None:
                incr = _incremental_pack_update(conn, pack_dir, part, model, sig)
                if incr is not None:
                    ids, mat, n_kept, n_added = incr
                    dt_ms = (time.perf_counter() - part_t0) * 1000.0
                    self.parts[part] = {"ids": ids, "vectors": mat}
                    self.load_stats[part] = {
                        "source": "pack_incremental",
                        "rows": int(ids.shape[0]),
                        "reused": n_kept,
                        "added": n_added,
                        "dim": int(mat.shape[1]),
                        "ms": round(sig_ms + dt_ms, 2),
                        "sig_ms": round(sig_ms, 2),
                    }
                    _log.info(
                        "VEC_LOAD part=%s model=%s source=pack_incremental rows=%d reused=%d added=%d ms=%.1f",
                        part, model, int(ids.shape[0]), n_kept, n_added, sig_ms + dt_ms,
                    )
                    continue

            with diag.watch_slow(f"vector_sql_load:{part}", logger=_log):
                rows = conn.execute(
                    "SELECT p.node_id, c.vec, c.dim FROM node_parts p "
                    "JOIN vec_cache c ON c.part = p.part AND c.hash = p.hash AND c.model = ? "
                    "WHERE p.part = ?",
                    (model, part),
                ).fetchall()
            sql_ms = (time.perf_counter() - part_t0) * 1000.0
            if not rows:
                self.load_stats[part] = {"source": "sql_empty", "rows": 0, "ms": round(sig_ms + sql_ms, 2), "sig_ms": round(sig_ms, 2)}
                continue

            stack_t0 = time.perf_counter()
            dim = rows[0]["dim"]
            ids = np.array([r["node_id"] for r in rows], dtype=np.int64)
            mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32, count=dim) for r in rows])
            stack_ms = (time.perf_counter() - stack_t0) * 1000.0

            write_t0 = time.perf_counter()
            saved = _save_pack(pack_dir, part, model, sig, ids, mat) if pack_dir is not None else False
            write_ms = (time.perf_counter() - write_t0) * 1000.0 if saved else 0.0

            self.parts[part] = {"ids": ids, "vectors": mat}
            self.load_stats[part] = {
                "source": "sql",
                "rows": int(ids.shape[0]),
                "dim": int(dim),
                "packed": saved,
                "ms": round(sig_ms + sql_ms + stack_ms + write_ms, 2),
                "sig_ms": round(sig_ms, 2),
                "sql_ms": round(sql_ms, 2),
                "stack_ms": round(stack_ms, 2),
                "write_ms": round(write_ms, 2),
            }
            _log.info(
                "VEC_LOAD part=%s model=%s source=sql rows=%d dim=%d sig_ms=%.1f sql_ms=%.1f stack_ms=%.1f pack_saved=%s write_ms=%.1f",
                part, model, int(ids.shape[0]), int(dim), sig_ms, sql_ms, stack_ms, saved, write_ms,
            )
            diag.flush()

        total_ms = (time.perf_counter() - total_t0) * 1000.0
        _log.debug("VEC_INDEX_READY parts=%s total_ms=%.1f", list(self.parts), total_ms)

    def available(self) -> bool:
        return bool(self.parts)

    def top(self, part: str, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        p = self.parts.get(part)
        if p is None:
            return []
        scores = p["vectors"] @ qvec
        k = min(k, scores.shape[0])
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(p["ids"][i]), float(scores[i])) for i in idx]


def pack_vectors(
    conn: sqlite3.Connection,
    parts: tuple[str, ...] | None = None,
    progress=lambda msg: None,
) -> dict[str, dict]:
    """Ensure contiguous `.npy` vector packs exist beside the database for active parts."""
    if _db_pack_dir(conn) is None:
        return {}
    progress("[pack] refreshing contiguous .npy vector packs ...")
    vi = VectorIndex(conn, parts=parts)
    for part, st in vi.load_stats.items():
        src = st.get("source", "")
        rows = st.get("rows", 0)
        ms = st.get("ms", 0)
        if src == "pack_incremental":
            progress(f"  [pack] {part:14}: {rows:,} vectors (incremental: reused {st.get('reused', 0):,}, added {st.get('added', 0):,}, {ms:.0f}ms)")
        elif rows:
            progress(f"  [pack] {part:14}: {rows:,} vectors ({src}, {ms:.0f}ms)")
    return vi.load_stats
