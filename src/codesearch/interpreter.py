"""Opt-in local interpretation of text notes with source-line attribution."""

import hashlib
import ipaddress
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import requests

SCHEMA_VERSION = 1
_SECTION_KINDS = ("topic", "event", "character", "decision")


def _schema(line_count: int) -> dict:
    fields = {
        "title": {"type": "string", "minLength": 1},
        "content": {"type": "string", "minLength": 1},
        "kind": {"enum": list(_SECTION_KINDS)},
        "tags": {"type": "array", "items": {"type": "string"}},
        "source_lines": {"type": "array", "minItems": 2, "maxItems": 2,
                         "items": {"type": "integer", "minimum": 1, "maximum": line_count}},
    }
    return {
        "type": "object", "additionalProperties": False, "required": ["sections"],
        "properties": {"sections": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": list(fields), "properties": fields,
        }}},
    }


def sidecar_path(root: Path, rel: str) -> Path:
    return root / ".codesearch" / "interpreted" / (rel + ".json")


def source_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def validate(payload: dict, line_count: int) -> list[dict]:
    if not isinstance(payload, dict) or set(payload) != {"sections"} or not isinstance(payload["sections"], list):
        raise ValueError("expected an object containing a sections array")
    for section in payload["sections"]:
        if not isinstance(section, dict) or set(section) != {"source_lines", "title", "content", "kind", "tags"}:
            raise ValueError("invalid section fields")
        span = section["source_lines"]
        if (not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span)
                or not 1 <= span[0] <= span[1] <= line_count):
            raise ValueError("section source_lines are outside the source text")
        if any(not isinstance(section[k], str) or not section[k].strip() for k in ("title", "content")):
            raise ValueError("section title and content must be nonempty strings")
        if section["kind"] not in _SECTION_KINDS:
            raise ValueError("invalid section kind")
        tags = section["tags"]
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            raise ValueError("section tags must be strings")
    return payload["sections"]


def read_sections(path: Path, text: str, model: str | None = None) -> list[dict]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("source_hash") != source_hash(text)
            or record.get("schema_version") != SCHEMA_VERSION or (model and record.get("model") != model)):
        raise ValueError("sidecar source hash, schema version, or model changed")
    return validate(record.get("payload"), len(text.splitlines()))


def interpret(root: Path, rel: str, text: str, model: str) -> Path:
    path = sidecar_path(root, rel)
    try:
        read_sections(path, text, model)
        return path
    except (OSError, ValueError):
        pass
    endpoint = os.environ.get("CODESEARCH_LLM_ENDPOINT", "http://127.0.0.1:1234/v1")
    url = urlsplit(endpoint)
    try:
        loopback = ipaddress.ip_address(url.hostname or "").is_loopback
    except ValueError:
        loopback = url.hostname == "localhost"
    if url.scheme not in ("http", "https") or not loopback:
        raise ValueError("CODESEARCH_LLM_ENDPOINT must point to a local server")
    lines = text.splitlines()
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(endpoint.rstrip("/") + "/chat/completions", json={
            "model": model,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "interpreted_text", "strict": True, "schema": _schema(max(1, len(lines))),
            }},
            "messages": [
                {"role": "system", "content": "Summarize the supplied source data faithfully. Output only JSON "
                 "with a sections array. Each section must have title, content, kind (topic, event, character, "
                 "or decision), tags (string array), and source_lines (inclusive start and end line numbers)."},
                {"role": "user", "content": numbered},
            ],
        }, timeout=(5, 90), allow_redirects=False)
        response.raise_for_status()
        try:
            payload = json.loads(response.json()["choices"][0]["message"]["content"])
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("local model returned no JSON content") from exc
    validate(payload, len(text.splitlines()))
    record = {"source_hash": source_hash(text), "schema_version": SCHEMA_VERSION, "model": model, "payload": payload}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            json.dump(record, temp, ensure_ascii=False)
        except BaseException:
            temp.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def section_nodes(sections: list[dict]) -> list[dict]:
    return [{
        "qname": f"interpreted_{i}", "kind": "section", "name": section["title"], "parent": None,
        "signature": f"{section['kind']} {' '.join(section['tags'])}".strip(),
        "docstring": section["content"], "source": "",
        "line_start": section["source_lines"][0], "line_end": section["source_lines"][1],
    } for i, section in enumerate(sections, 1)]
