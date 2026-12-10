"""JSON document, scenario, library, and AI Studio transcript extractor.

Every JSON key path becomes a searchable row. Nothing is truncated.

Three node kinds, each with one job:

- `section` - a prose value (a description, a prompt, a message). Embedded in the
  `function_name` and `comment` vector indexes. A long prose value also gets
  sentence-level child nodes, so a semantic query can land on the exact sentence
  instead of a diluted blob.
- `tag` - a short scalar value (a tag, a label, a number, a boolean). Keyword only:
  it is in the FTS index and carries no vector, so a one-word vector can never
  outrank real prose.
- `record` - a dict or a list. Its docstring is the *shape* of the record (child keys
  and their types, never their values), so it answers "which record has a `scent`
  field?" without duplicating the text of its children and without polluting the
  vector index with a bag of field names.

References (`target`, `way_id`, `area_from`, ...) become `CONNECTS_TO` refs, resolved
against the records of the same file.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .. import config
from . import doc_structure

# Keys whose string value points at another entity in the same document.
REFERENCE_KEYS = {
    "target", "way_id", "return_dir", "area_from", "area_to", "to_area", "from_area",
    "destination", "source", "world_scope_id", "scope_id", "item_id", "character_id",
    "player_id", "parent_id", "owner_id",
}

# Abbreviations that end in a period but do not end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "fig", "no", "inc", "ltd", "co", "al", "approx", "dept", "est",
}

_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*")
_TRAILING_WORD = re.compile(r"([A-Za-z]+)$")
_SENTENCE_TAIL = re.compile(r"[.!?][\"')\]]*$")

# A prose value longer than this gets sentence-level children as well.
SENTENCE_SPLIT_MIN_CHARS = 120


def _find_line(lines: list[str], needle: str, start_idx: int = 0, max_lookahead: int = 500) -> int:
    """Locate 1-based line number of `needle` near `start_idx` without O(N^2) full-file scans."""
    n_lines = len(lines)
    if n_lines <= 1 or not needle:
        return max(1, min(max(1, n_lines), start_idx + 1))
    start = max(0, min(start_idx, n_lines - 1))
    end = min(n_lines, start + max_lookahead)
    for i in range(start, end):
        if needle in lines[i]:
            return i + 1
    return start + 1


def _split_sentences(text: str) -> list[str]:
    """Split prose into sentences.

    A boundary is sentence-ending punctuation followed by whitespace and a capital,
    digit or quote. Abbreviations, initials and decimals do not split.
    """
    stripped = text.strip()
    if not stripped:
        return []
    out: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(stripped):
        end = match.end()
        rest = stripped[end:]
        if not rest.strip():
            break
        nxt = rest.lstrip()
        if not (nxt[:1].isupper() or nxt[:1].isdigit() or nxt[:1] in "\"'([“‘"):
            continue
        before = stripped[start:match.start()]
        word_match = _TRAILING_WORD.search(before)
        if word_match:
            word = word_match.group(1)
            if word.lower() in _ABBREVIATIONS:
                continue
            if len(word) == 1 and word.isupper():
                continue
        chunk = stripped[start:end].strip()
        if chunk:
            out.append(chunk)
        start = end
    tail = stripped[start:].strip()
    if tail:
        out.append(tail)
    return out or [stripped]


def _summarize_dict(obj: dict[str, Any]) -> str:
    """Build a readable multi-line docstring from a JSON object. No value is cut."""
    parts: list[str] = []
    for key in ("title", "name", "id", "type", "kind", "species", "life_stage"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(f"{key}: {val.strip()}")
    for key in ("description", "base_description", "personality", "overview", "scent",
                "summary", "text", "content", "prompt", "G", "I", "M", "P",
                "actions", "success_message", "fail_message"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(f"{key}: {val.strip()}")
    props = obj.get("properties")
    if isinstance(props, dict):
        for key in ("description", "base_description", "personality", "actions"):
            val = props.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(f"{key}: {val.strip()}")
        tags = props.get("tags")
        if isinstance(tags, list) and tags:
            parts.append("tags: " + ", ".join(str(t) for t in tags))
    tags = obj.get("tags")
    if isinstance(tags, list) and tags:
        parts.append("tags: " + ", ".join(str(t) for t in tags))
    traits = obj.get("traits")
    if isinstance(traits, dict) and traits:
        parts.append("traits: " + ", ".join(f"{k}: {v}" for k, v in traits.items() if v))
    elif isinstance(traits, list) and traits:
        parts.append("traits: " + ", ".join(str(t) for t in traits))
    goals = obj.get("goals")
    if isinstance(goals, list) and goals:
        g_lines = []
        for g in goals:
            if isinstance(g, dict):
                t = g.get("title") or g.get("name") or g.get("G") or ""
                if t:
                    g_lines.append(f"- {t}")
            elif isinstance(g, str):
                g_lines.append(f"- {g}")
        if g_lines:
            parts.append("goals:\n" + "\n".join(g_lines))
    if not parts:
        # Fallback: every scalar field, in full.
        for k, v in obj.items():
            if isinstance(v, (str, int, float, bool)) and str(v).strip():
                parts.append(f"{k}: {v}")
    return "\n".join(parts).strip()


def _scalar_text(value: Any) -> str:
    """Text of a JSON scalar. `None` becomes the literal `null` so it stays visible."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    return str(value)


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, list):
        return "list"
    return "object"


def _is_prose(text: str) -> bool:
    """True for values worth a dedicated, embedded node.

    Prose is a sentence, a paragraph, or a phrase long enough to carry meaning.
    A label ("Left Arm"), a tag ("Love") or a number is not prose.
    """
    if _SENTENCE_TAIL.search(text):
        return True
    if len(text.split()) >= 5:
        return True
    return len(text) >= 40


def _identity(value: dict[str, Any], inherited: str) -> str:
    """The human name of a record: its own name/title/id, else the inherited one."""
    for key in ("name", "title", "id"):
        val = value.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return inherited


class _Walker:
    """Walks a JSON document, emitting one node per key path."""

    def __init__(self, lines: list[str], rel_path: str):
        self.lines = lines
        self.rel_path = rel_path
        self.nodes: list[dict] = []
        self.refs: list[dict] = []
        self.problems: list[str] = []
        self.cursor = 0
        self.capped = False

    # -- helpers
    def _line(self, probe: str) -> int:
        ls = _find_line(self.lines, probe, self.cursor)
        self.cursor = max(self.cursor, ls - 1)
        return ls

    def _add(self, kind: str, qname: str, name: str, signature: str, doc: str,
             parent: str | None, ls: int) -> None:
        self.nodes.append({
            "qname": qname,
            "kind": kind,
            "name": name,
            "parent": parent,
            "signature": signature,
            "docstring": doc,
            "source": "",
            "line_start": ls,
            "line_end": ls,
        })

    @staticmethod
    def _signature(key: str, owner: str) -> str:
        return f"{key} of {owner}" if owner else key

    def _check_cap(self) -> bool:
        if config.MAX_JSON_NODES is not None and len(self.nodes) >= config.MAX_JSON_NODES:
            if not self.capped:
                self.capped = True
                self.problems.append(
                    f"node cap reached ({config.MAX_JSON_NODES} nodes); "
                    "the rest of this document was not indexed")
            return True
        return False

    # -- walk
    def walk(self, value: Any, path: str, key: str, owner: str,
             parent: str | None, depth: int) -> None:
        if self._check_cap():
            return
        if depth > config.MAX_JSON_DEPTH:
            self.problems.append(f"depth cap reached at {path}")
            return
        if isinstance(value, dict):
            self._walk_dict(value, path, key, owner, parent, depth)
        elif isinstance(value, list):
            self._walk_list(value, path, key, owner, parent, depth)
        else:
            self._leaf(value, path, key, owner, parent)

    def _walk_dict(self, value: dict[str, Any], path: str, key: str, owner: str,
                   parent: str | None, depth: int) -> None:
        shape: list[str] = []
        for k, v in value.items():
            if isinstance(v, (dict, list)):
                unit = "items" if isinstance(v, list) else "fields"
                shape.append(f"{k}: {_type_name(v)} ({len(v)} {unit})")
            else:
                shape.append(f"{k}: {_type_name(v)}")
        ls = self._line(f'"{key}"')
        self._add("record", path, _identity(value, key), self._signature(key, owner),
                  "\n".join(shape), parent, ls)
        child_owner = _identity(value, owner)
        for k, v in value.items():
            child_path = f"{path}::{k}"
            if isinstance(v, (dict, list)):
                self.walk(v, child_path, k, child_owner, path, depth + 1)
            else:
                self._leaf(v, child_path, k, child_owner, path)
            if k in REFERENCE_KEYS and isinstance(v, str) and v.strip():
                self.refs.append({
                    "source": path,
                    "kind": "CONNECTS_TO",
                    "target": v.strip(),
                    "qualifier": k,
                    "meta": "",
                })

    def _walk_list(self, value: list[Any], path: str, key: str, owner: str,
                   parent: str | None, depth: int) -> None:
        shape = [f"{len(value)} items"]
        if value and isinstance(value[0], dict):
            shape.append("item fields: " + ", ".join(str(k) for k in value[0]))
        ls = self._line(f'"{key}"')
        # Fold pure scalar arrays (tags, files, wiki links, etc.) into the parent record node
        # instead of minting a standalone `tag` node per array element.
        is_scalar_array = bool(value) and all(not isinstance(item, (dict, list)) for item in value)
        has_prose_item = is_scalar_array and any(
            isinstance(item, str) and _is_prose(item) for item in value
        )
        if is_scalar_array and not has_prose_item:
            folded = ", ".join(_scalar_text(item) for item in value)
            if folded:
                shape.append(folded)
            self._add("record", path, key, self._signature(key, owner),
                      "\n".join(shape), parent, ls)
            return
        self._add("record", path, key, self._signature(key, owner),
                  "\n".join(shape), parent, ls)
        for i, item in enumerate(value, 1):
            child_path = f"{path}::{i}"
            if isinstance(item, (dict, list)):
                self.walk(item, child_path, str(i), owner, path, depth + 1)
            else:
                self._leaf(item, child_path, str(i), owner, path)

    def _leaf(self, value: Any, path: str, key: str, owner: str,
              parent: str | None) -> None:
        text = _scalar_text(value)
        signature = self._signature(key, owner)
        if value is None:
            ls = self._line(f'"{key}"')
            self._add("tag", path, f"{key}: null", signature, "null", parent, ls)
            return
        if value == "":
            ls = self._line(f'"{key}"')
            self._add("tag", path, f"{key}: (empty)", signature, "", parent, ls)
            return
        if not _is_prose(text):
            ls = self._line(json.dumps(text[:60], ensure_ascii=False)[1:-1])
            self._add("tag", path, f"{key}: {text}", signature, text, parent, ls)
            return
        ls = self._line(json.dumps(text[:60], ensure_ascii=False)[1:-1])
        self._add("section", path, key, signature, text, parent, ls)
        if len(text) >= SENTENCE_SPLIT_MIN_CHARS:
            sentences = _split_sentences(text)
            if len(sentences) > 1:
                for i, sentence in enumerate(sentences, 1):
                    self._add("section", f"{path}::s{i}", f"{key} sentence {i}",
                              signature, sentence, path, ls)


def _file_doc(data: Any) -> str:
    """The file-level summary: what this document is about."""
    parts: list[str] = []
    if isinstance(data, dict):
        for key in ("_scenario_name", "name", "title"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(f"{key}: {val.strip()}")
        for key in ("world_lore", "scene_context"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(f"{key}: {val.strip()}")
            elif isinstance(val, list):
                joined = "\n".join(str(x) for x in val if x is not None).strip()
                if joined:
                    parts.append(f"{key}: {joined}")
        nested = data.get("data")
        target = nested if isinstance(nested, dict) else data
        summary = _summarize_dict(target)
        if summary:
            parts.append(summary)
        for collection in ("areas", "rooms", "players", "items", "ways", "characters"):
            val = data.get(collection)
            if isinstance(val, dict) and val:
                parts.append(f"{collection}: " + ", ".join(str(k) for k in val))
    elif isinstance(data, list):
        parts.append(f"{len(data)} items")
    return "\n\n".join(p for p in parts if p).strip()


def _parse_chat_transcript(data: dict[str, Any], lines: list[str]) -> dict:
    """Parse an AI Studio / Gemini `chunkedPrompt` JSON export into turn sections."""
    from .chat_parser import path_refs

    nodes: list[dict] = []
    refs: list[dict] = []
    sys_inst = data.get("systemInstruction")
    cursor = 0
    if isinstance(sys_inst, dict):
        sys_text = sys_inst.get("text") or ""
        if not sys_text and isinstance(sys_inst.get("parts"), list):
            sys_text = "\n".join(
                p.get("text", "") for p in sys_inst["parts"] if isinstance(p, dict)
            ).strip()
        if sys_text:
            ls = _find_line(lines, '"systemInstruction"', 0)
            nodes.append({
                "qname": "systemInstruction",
                "kind": "section",
                "name": "systemInstruction",
                "parent": None,
                "signature": "systemInstruction",
                "docstring": sys_text,
                "source": "",
                "line_start": ls,
                "line_end": ls,
            })
            cursor = ls

    chunks = data.get("chunkedPrompt", {}).get("chunks", [])
    turn_idx = 0
    for ch in chunks:
        if not isinstance(ch, dict):
            continue
        if ch.get("isThought"):
            continue
        text = (ch.get("text") or "").strip()
        if not text and isinstance(ch.get("parts"), list):
            text = "\n".join(
                p.get("text", "") for p in ch["parts"]
                if isinstance(p, dict) and not p.get("thought")
            ).strip()
        if not text:
            continue
        role = ch.get("role") or "turn"
        if role not in ("user", "model", "assistant"):
            continue
        turn_idx += 1
        probe = json.dumps(text[:60], ensure_ascii=False)[1:-1]
        ls = _find_line(lines, probe, cursor)
        if ls >= cursor:
            cursor = ls
        nodes.append({
            "qname": f"turn_{turn_idx:03d}_{role}",
            "kind": config.CONVERSATION_KIND,
            "name": f"[{role} #{turn_idx}]",
            "parent": None,
            "signature": f"{role} turn {turn_idx}",
            "docstring": text,
            "source": "",
            "line_start": ls,
            "line_end": ls,
        })
        refs.extend(path_refs(nodes[-1]["qname"], text, ls))
    return {"file_doc": f"AI transcript ({turn_idx} turns)", "nodes": nodes,
            "refs": refs, "problems": []}




_CLEAN_QNAME = re.compile(r"[^a-zA-Z0-9_.-]+")


def _sanitize_qname(name: str) -> str:
    cleaned = _CLEAN_QNAME.sub("_", (name or "").strip()).strip("_")
    return cleaned or "item"


def _is_lorebook(data: Any) -> bool:
    """Check if a JSON document is a SillyTavern / TavernAI World Info / Lorebook."""
    if not isinstance(data, dict):
        return False
    entries = data.get("entries")
    if isinstance(entries, dict) and entries:
        first = next(iter(entries.values()))
        return isinstance(first, dict) and "content" in first
    if isinstance(entries, list) and entries:
        return any(isinstance(e, dict) and "content" in e for e in entries[:5])
    return False


def _parse_lorebook(data: dict, lines: list[str], rel_path: str) -> dict:
    """Extract SillyTavern Lorebook entries into discrete searchable knowledge sections."""
    raw_entries = data.get("entries")
    if isinstance(raw_entries, dict):
        entries = list(raw_entries.values())
    elif isinstance(raw_entries, list):
        entries = raw_entries
    else:
        entries = []

    nodes: list[dict] = []
    refs: list[dict] = []
    stem = rel_path.rsplit("/", 1)[-1].rsplit(".", 1)[0] if rel_path else "lorebook"

    for idx, e in enumerate(entries):
        if not isinstance(e, dict) or not e.get("content"):
            continue
        content = str(e["content"]).strip()
        comment = str(e.get("comment") or "").strip()
        keys_val = e.get("key") or e.get("keys") or []
        keys_list: list[str] = []
        if isinstance(keys_val, str):
            k_clean = keys_val.strip()
            if k_clean.startswith("[") and k_clean.endswith("]"):
                try:
                    import ast
                    evaled = ast.literal_eval(k_clean)
                    if isinstance(evaled, list):
                        keys_list = [str(x).strip() for x in evaled if str(x).strip()]
                except Exception:
                    keys_list = [k.strip() for k in k_clean.strip("[]'\"").split(",") if k.strip()]
            else:
                keys_list = [k.strip() for k in k_clean.split(",") if k.strip()]
        elif isinstance(keys_val, list):
            keys_list = [str(k).strip() for k in keys_val if str(k).strip()]

        title = comment or (keys_list[0] if keys_list else f"entry_{idx+1}")
        qname = f"lore_{idx+1:03d}_{_sanitize_qname(title)}"
        sig = f"keys: {', '.join(keys_list[:8])}" if keys_list else "lore entry"

        nodes.append({
            "qname": qname,
            "kind": "section",
            "name": f"[Lore] {title}",
            "parent": None,
            "signature": sig,
            "docstring": content,
            "source": "",
            "line_start": idx + 1,
            "line_end": idx + 1,
        })
        for k in keys_list:
            nodes.append({
                "qname": f"{qname}::tag_{_sanitize_qname(k)}",
                "kind": "tag",
                "name": k,
                "parent": qname,
                "signature": "activation_key",
                "docstring": k,
                "source": "",
                "line_start": idx + 1,
                "line_end": idx + 1,
            })
        doc_structure.extract_prose_refs(content, qname, refs)

    return {
        "file_doc": f"SillyTavern Lorebook: {stem} ({len(entries)} entries)",
        "nodes": nodes,
        "refs": refs,
        "problems": [],
    }


def _jsonl_records(lines: list[str]):
    for line_num, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        messages = record.get("messages")
        if isinstance(messages, list):
            for message in messages:
                if isinstance(message, dict):
                    yield line_num, message
        else:
            yield line_num, record


def _parse_jsonl(lines: list[str], rel_path: str = "") -> dict:
    """Extract searchable turns from a JSON Lines transcript or SillyTavern chat."""
    from .chat_parser import path_refs

    nodes: list[dict] = []
    refs: list[dict] = []
    problems: list[str] = []
    turn_idx = 0
    chat_user = ""
    chat_char = ""

    for line_num, record in _jsonl_records(lines):
        # Header line of SillyTavern chat
        if line_num == 1 and "user_name" in record and "character_name" in record:
            chat_user = str(record.get("user_name") or "").strip()
            chat_char = str(record.get("character_name") or "").strip()
            continue

        step_type = record.get("type") or ""
        content = record.get("content")

        text = ""
        role = ""
        sender = ""

        # SillyTavern message format: {"name": "...", "is_user": false, "mes": "...", ...}
        if "mes" in record:
            text = str(record.get("mes") or "").strip()
            is_u = bool(record.get("is_user"))
            sender = str(record.get("name") or (chat_user if is_u else chat_char) or ("user" if is_u else "character")).strip()
            role = "user" if is_u else "character"
        elif step_type == "USER_INPUT":
            role = "user"
            sender = "user"
            text = str(content or "").strip()
        elif step_type == "PLANNER_RESPONSE":
            role = "agent"
            sender = "agent"
            text = str(content or "").strip()
        elif step_type in ("SYSTEM_MESSAGE", "GENERIC"):
            role = "system"
            sender = "system"
            text = str(content or "").strip()
        elif isinstance(record.get("role"), str):
            role = sender = record["role"]
            if role not in ("user", "assistant", "system", "developer"):
                continue
            if isinstance(content, str):
                text = content.strip()
            elif isinstance(content, list):
                text = "\n".join(
                    block["text"] for block in content
                    if isinstance(block, dict) and block.get("type") in ("text", "input_text", "output_text")
                    and isinstance(block.get("text"), str)
                ).strip()
        else:
            for key in ("message", "msg", "event", "error"):
                value = record.get(key)
                if isinstance(value, (str, dict, list)) and value:
                    text = _scalar_text(value).strip()
                    if text:
                        role = sender = str(record.get("level") or "log")
                        break

        if not text:
            continue

        turn_idx += 1
        qname = f"turn_{turn_idx:04d}_{_sanitize_qname(sender or role)}"

        nodes.append({
            "qname": qname,
            "kind": config.CONVERSATION_KIND if record.get("role") in ("user", "assistant") else "section",
            "name": f"[{sender or role} #{turn_idx}]",
            "parent": None,
            "signature": f"{sender or role} step {record.get('step_index', turn_idx)}",
            "docstring": text,
            "source": "",
            "line_start": line_num,
            "line_end": line_num,
        })

        if chat_char and role == "character":
            refs.append({
                "source": qname,
                "target": chat_char,
                "kind": "REFERENCES",
                "line": line_num,
            })
        if nodes[-1]["kind"] == config.CONVERSATION_KIND:
            refs.extend(path_refs(qname, text, line_num))

        for tc in (record.get("tool_calls") or []):
            if isinstance(tc, dict) and tc.get("name"):
                tool_name = str(tc["name"])
                refs.append({
                    "source": qname,
                    "target": tool_name,
                    "kind": "CALLS",
                    "line": line_num,
                })

    doc_label = f"SillyTavern Chat ({chat_user} & {chat_char}, {turn_idx} turns)" if chat_char else f"JSONL transcript ({turn_idx} steps)"
    return {
        "file_doc": doc_label,
        "nodes": nodes,
        "refs": refs,
        "problems": problems,
    }


TASKWEAVE_RELATION_KEYS = (
    "blocks", "blocked_by", "depends_on", "related", "parent", "children",
    "supersedes", "superseded_by", "invalidates", "invalidated_by",
)


def _is_taskweave_task(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    return (
        isinstance(data.get("id"), str)
        and isinstance(data.get("status"), str)
        and isinstance(data.get("title"), str)
        and (isinstance(data.get("relations"), dict) or isinstance(data.get("sections"), dict))
    )


def _extract_taskweave_refs_and_metadata(
    data: dict[str, Any],
    nodes: list[dict],
    refs: list[dict],
    lines: list[str],
) -> None:
    """Attach status metadata to root record and emit cross-file CONNECTS_TO refs for taskweave relations."""
    if not nodes:
        return
    root_node = nodes[0]
    task_id = str(data.get("id") or "").strip()
    status = str(data.get("status") or "").strip().lower()
    priority = str(data.get("priority") or "").strip().lower()
    if task_id:
        root_node["name"] = task_id
    sig_bits = [f"task [{status}]"]
    if priority:
        sig_bits.append(priority)
    root_node["signature"] = " ".join(sig_bits)

    relations = data.get("relations")
    if not isinstance(relations, dict):
        return
    src_qname = root_node["qname"]
    for rel_key in TASKWEAVE_RELATION_KEYS:
        val = relations.get(rel_key)
        targets: list[str] = []
        if isinstance(val, str) and val.strip():
            targets.append(val.strip())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    targets.append(item.strip())
        for target_id in targets:
            refs.append({
                "source": src_qname,
                "target": target_id,
                "kind": "CONNECTS_TO",
                "qualifier": f"task:{rel_key}",
                "line": _find_line(lines, f'"{target_id}"', 0),
            })


def parse(src: str, rel_path: str = "") -> dict:
    """Parse a JSON or JSONL file into searchable rows."""
    lines = src.splitlines()
    if rel_path.endswith(".jsonl") or (lines and not src.strip().startswith("{") and not src.strip().startswith("[")):
        return _parse_jsonl(lines, rel_path)
    try:
        data = json.loads(src)
    except Exception as exc:
        if len(lines) > 1:
            try:
                first = json.loads(lines[0])
                if isinstance(first, dict):
                    return _parse_jsonl(lines, rel_path)
            except Exception:
                pass
        return {"file_doc": f"invalid json: {exc}", "nodes": [], "refs": [],
                "problems": [f"invalid json: {exc}"]}

    if isinstance(data, dict) and "chunkedPrompt" in data and isinstance(data["chunkedPrompt"], dict):
        return _parse_chat_transcript(data, lines)

    if (
        isinstance(data, dict)
        and data.get("spec") in ("chara_card_v2", "chara_card_v3")
        and isinstance(data.get("data"), dict)
    ):
        from .character_card import build_card_nodes

        return build_card_nodes(data["data"], rel_path)

    if _is_lorebook(data):
        return _parse_lorebook(data, lines, rel_path)

    from . import chat_parser

    chat = chat_parser.parse(data, lines)
    if chat is not None:
        return chat

    stem = rel_path.rsplit("/", 1)[-1].rsplit(".", 1)[0] if rel_path else "root"
    walker = _Walker(lines, rel_path)
    walker.walk(data, stem, stem, "", None, 0)
    if _is_taskweave_task(data):
        _extract_taskweave_refs_and_metadata(data, walker.nodes, walker.refs, lines)
    return {"file_doc": _file_doc(data), "nodes": walker.nodes, "refs": walker.refs,
            "problems": walker.problems}
