"""Normalize user and assistant text from conversation exports."""

import re

from ..config import CONVERSATION_KIND

_REPO_PATH = re.compile(r"(?<![\w/])(?:[\w.-]+[/\\])+[\w.-]+\.[\w]+")
_ROLES = {"user": "user", "human": "user", "assistant": "assistant", "model": "assistant", "bot": "assistant"}


def message_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part if isinstance(part, str) else part["text"]
            for part in content
            if isinstance(part, str) or isinstance(part, dict) and part.get("type") in
            ("text", "input_text", "output_text") and isinstance(part.get("text"), str)
        ).strip()
    return ""


def path_refs(qname: str, text: str, line: int) -> list[dict]:
    return [{
        "source": qname, "target": target.replace("\\", "/"), "kind": "REFERENCES",
        "qualifier": "repo_path", "line": line,
    } for target in dict.fromkeys(_REPO_PATH.findall(text))]


def build(messages) -> dict:
    nodes, refs = [], []
    for line, role, raw in messages:
        role = _ROLES.get(role)
        text = message_text(raw)
        if not role or not text:
            continue
        qname = f"conversation_{len(nodes) + 1:06d}_{role}"
        nodes.append({
            "qname": qname, "kind": CONVERSATION_KIND, "name": role, "parent": None,
            "signature": role, "docstring": text, "source": "",
            "line_start": line, "line_end": line,
        })
        refs.extend(path_refs(qname, text, line))
    return {"file_doc": "", "nodes": nodes, "refs": refs, "problems": []}


def _chatgpt_messages(session: dict) -> list:
    mapping = session["mapping"]
    current = session.get("current_node")
    visited, chain = set(), []
    while isinstance(current, str) and current in mapping and current not in visited:
        visited.add(current)
        item = mapping[current]
        if not isinstance(item, dict):
            break
        chain.append(item)
        current = item.get("parent")
    return [item["message"] for item in reversed(chain) if isinstance(item.get("message"), dict)]


def parse(data, lines: list[str]) -> dict | None:
    if isinstance(data, dict) and isinstance(data.get("conversations"), list):
        data = data["conversations"]
    sessions = data if isinstance(data, list) else [data]
    rows = []
    recognized = False
    if sessions and all(isinstance(item, dict) and (isinstance(item.get("role"), str)
                        or isinstance(item.get("sender"), str)) for item in sessions):
        sessions = [{"messages": sessions}]
    for session in sessions:
        if not isinstance(session, dict):
            continue
        if isinstance(session.get("mapping"), dict) and "current_node" in session:
            messages = _chatgpt_messages(session)
        else:
            messages = session.get("chat_messages", session.get("messages"))
            if not isinstance(messages, list) or not any(
                isinstance(item, dict) and (isinstance(item.get("role"), str)
                or isinstance(item.get("sender"), str)) for item in messages
            ):
                continue
        recognized = True
        cursor = 0
        for message in messages:
            if not isinstance(message, dict) or message.get("isThought"):
                continue
            author = message.get("author")
            role = author.get("role") if isinstance(author, dict) else message.get("role", message.get("sender"))
            if not isinstance(role, str) or role not in _ROLES:
                continue
            content = message.get("content", message.get("text"))
            if isinstance(content, dict):
                if content.get("content_type") not in ("text", "multimodal_text"):
                    continue
                content = content.get("parts")
            plain = message_text(content)
            if not plain:
                continue
            probe = plain.splitlines()[0]
            line = next((i + 1 for i in range(cursor, len(lines)) if probe in lines[i]), 1)
            cursor = line - 1
            rows.append((line, role, plain))
    return build(rows) if recognized else None
