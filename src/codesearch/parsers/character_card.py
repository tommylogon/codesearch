"""SillyTavern / TavernAI Character Card parser for PNG and JSON cards.

Extracts rich character lore, archetype, personality, scenario, greetings,
dialogue examples, and tags embedded in PNG tEXt/iTXt chunks (or JSON card files)
into dedicated codesearch nodes so character cards are 100% searchable by both
exact keywords and dense semantic vectors.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from . import doc_structure

_CLEAN_QNAME = re.compile(r"[^a-zA-Z0-9_.-]+")


def _sanitize(name: str) -> str:
    cleaned = _CLEAN_QNAME.sub("_", name).strip("_")
    return cleaned or "character"


def parse_png_card(path: Path | str, rel_path: str = "") -> dict | None:
    """Read a PNG file, inspect its metadata chunks for character cards, and return nodes."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            if not hasattr(im, "text") or not im.text:
                return None
            raw_b64 = im.text.get("chara") or im.text.get("ccv3")
            if not raw_b64:
                return None
            try:
                raw_json = base64.b64decode(raw_b64).decode("utf-8", "replace")
                data = json.loads(raw_json)
            except Exception:
                return None

            if isinstance(data, dict) and "data" in data and isinstance(data["data"], dict):
                card = data["data"]
            elif isinstance(data, dict):
                card = data
            else:
                return None

            return build_card_nodes(card, rel_path, im.width, im.height)
    except Exception:
        return None


def build_card_nodes(card: dict[str, Any], rel_path: str, width: int = 0, height: int = 0) -> dict:
    """Build codesearch nodes from parsed character card dictionary."""
    nodes: list[dict] = []
    refs: list[dict] = []

    name = str(card.get("name") or "").strip() or "Unnamed Character"
    creator = str(card.get("creator") or card.get("creator_notes") or "").strip()
    raw_tags = card.get("tags") or []
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    elif isinstance(raw_tags, list):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        tags = []

    description = str(card.get("description") or "").strip()
    personality = str(card.get("personality") or "").strip()
    scenario = str(card.get("scenario") or "").strip()
    first_mes = str(card.get("first_mes") or "").strip()
    mes_example = str(card.get("mes_example") or "").strip()
    system_prompt = str(card.get("system_prompt") or "").strip()
    alt_greetings = card.get("alternate_greetings") or []

    dims = f"{width}x{height}" if width and height else ""
    tag_str = ", ".join(tags)
    summary_parts = [f"Character Card: {name}"]
    if dims:
        summary_parts.append(f"({dims})")
    if tag_str:
        summary_parts.append(f"| Tags: {tag_str}")
    file_doc = " ".join(summary_parts)

    card_qname = "character"
    nodes.append({
        "qname": card_qname,
        "kind": "record",
        "name": name,
        "parent": None,
        "signature": f"character_card ({name})",
        "docstring": f"Character: {name}\nTags: {tag_str}\nCreator: {creator}".strip(),
        "source": "",
        "line_start": 1,
        "line_end": 1,
    })

    if description:
        q = f"{card_qname}::description"
        nodes.append({
            "qname": q,
            "kind": "section",
            "name": f"[{name}: Description]",
            "parent": card_qname,
            "signature": f"{name} description and personality",
            "docstring": description,
            "source": "",
            "line_start": 1,
            "line_end": 1,
        })
        doc_structure.extract_prose_refs(description, q, refs)

    if personality and personality != description:
        q = f"{card_qname}::personality"
        nodes.append({
            "qname": q,
            "kind": "section",
            "name": f"[{name}: Personality]",
            "parent": card_qname,
            "signature": f"{name} personality traits",
            "docstring": personality,
            "source": "",
            "line_start": 1,
            "line_end": 1,
        })
        doc_structure.extract_prose_refs(personality, q, refs)

    if scenario:
        q = f"{card_qname}::scenario"
        nodes.append({
            "qname": q,
            "kind": "section",
            "name": f"[{name}: Scenario]",
            "parent": card_qname,
            "signature": f"{name} scene setting",
            "docstring": scenario,
            "source": "",
            "line_start": 1,
            "line_end": 1,
        })
        doc_structure.extract_prose_refs(scenario, q, refs)

    if first_mes:
        q = f"{card_qname}::first_mes"
        nodes.append({
            "qname": q,
            "kind": "section",
            "name": f"[{name}: Greeting]",
            "parent": card_qname,
            "signature": f"{name} opening dialogue",
            "docstring": first_mes,
            "source": "",
            "line_start": 1,
            "line_end": 1,
        })
        doc_structure.extract_prose_refs(first_mes, q, refs)

    if mes_example:
        q = f"{card_qname}::mes_example"
        nodes.append({
            "qname": q,
            "kind": "section",
            "name": f"[{name}: Examples]",
            "parent": card_qname,
            "signature": f"{name} dialogue examples",
            "docstring": mes_example,
            "source": "",
            "line_start": 1,
            "line_end": 1,
        })

    if system_prompt:
        q = f"{card_qname}::system_prompt"
        nodes.append({
            "qname": q,
            "kind": "section",
            "name": f"[{name}: System Prompt]",
            "parent": card_qname,
            "signature": f"{name} prompt instructions",
            "docstring": system_prompt,
            "source": "",
            "line_start": 1,
            "line_end": 1,
        })

    if isinstance(alt_greetings, list):
        for i, alt in enumerate(alt_greetings, 1):
            alt_text = str(alt).strip()
            if alt_text:
                q = f"{card_qname}::alt_greeting_{i}"
                nodes.append({
                    "qname": q,
                    "kind": "section",
                    "name": f"[{name}: Alt Greeting #{i}]",
                    "parent": card_qname,
                    "signature": f"{name} alternate greeting #{i}",
                    "docstring": alt_text,
                    "source": "",
                    "line_start": 1,
                    "line_end": 1,
                })

    for tag in tags:
        t_clean = _sanitize(tag)
        nodes.append({
            "qname": f"{card_qname}::tag_{t_clean}",
            "kind": "tag",
            "name": tag,
            "parent": card_qname,
            "signature": "tag",
            "docstring": tag,
            "source": "",
            "line_start": 1,
            "line_end": 1,
        })

    return {
        "file_doc": file_doc,
        "nodes": nodes,
        "refs": refs,
        "problems": [],
    }
