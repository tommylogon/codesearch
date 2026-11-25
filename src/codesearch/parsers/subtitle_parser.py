"""Cue-aware subtitle parser for .srt and .vtt (WebVTT) files.

Strips WEBVTT headers, cue sequence numbers, and raw timestamp arrows so dialogue
embeddings stay clean while preserving exact timestamp spans in `signature` and
1-based source line ranges for `get_code`.
"""
from __future__ import annotations

import re

from codesearch.parsers import doc_structure

_TIME_RE = re.compile(
    r"^(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_VOICE_TAG_RE = re.compile(r"<v(?:\.[^>\s]+)*\s+([^>]+)>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[^>]+>")

WINDOW_MAX_CHARS = 1200
WINDOW_GAP_SECONDS = 30.0


def _to_seconds(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000.0


def _format_hms(total_seconds: float) -> str:
    whole = max(0, int(total_seconds))
    hrs, rem = divmod(whole, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def _clean_cue_text(raw_lines: list[str]) -> str:
    cleaned: list[str] = []
    for raw in raw_lines:
        line = raw.strip()
        if not line:
            continue
        speaker = ""
        voice_match = _VOICE_TAG_RE.search(line)
        if voice_match:
            speaker = voice_match.group(1).strip()
            line = _VOICE_TAG_RE.sub("", line)
        line = _HTML_TAG_RE.sub("", line).strip()
        if not line:
            continue
        if speaker and not line.lower().startswith(f"{speaker.lower()}:"):
            cleaned.append(f"{speaker}: {line}")
        else:
            cleaned.append(line)
    return " ".join(cleaned).strip()


def parse(src: str, rel_path: str = "") -> dict:
    """Parse an SRT or WebVTT subtitle file into grouped dialogue section nodes."""
    lines = src.splitlines()
    cues: list[dict] = []
    idx = 0
    total_lines = len(lines)

    while idx < total_lines:
        stripped = lines[idx].strip()
        # Skip WEBVTT header / STYLE / NOTE blocks and empty lines.
        if not stripped or stripped.startswith("WEBVTT") or stripped.startswith(("NOTE", "STYLE", "REGION")):
            if stripped.startswith(("NOTE", "STYLE", "REGION")):
                idx += 1
                while idx < total_lines and lines[idx].strip():
                    idx += 1
            else:
                idx += 1
            continue

        match = _TIME_RE.match(stripped)
        if not match:
            # Might be a numeric cue sequence index or identifier line right before a timestamp line.
            if idx + 1 < total_lines and _TIME_RE.match(lines[idx + 1].strip()):
                cue_start_line = idx + 1
                idx += 1
                match = _TIME_RE.match(lines[idx].strip())
            else:
                idx += 1
                continue
        else:
            cue_start_line = idx + 1

        assert match is not None
        start_sec = _to_seconds(match.group(1), match.group(2), match.group(3), match.group(4))
        end_sec = _to_seconds(match.group(5), match.group(6), match.group(7), match.group(8))
        idx += 1
        text_lines: list[str] = []
        cue_end_line = idx
        while idx < total_lines and lines[idx].strip():
            # Stop early if a malformed file omits blank lines between cues.
            if _TIME_RE.match(lines[idx].strip()):
                break
            text_lines.append(lines[idx])
            cue_end_line = idx + 1
            idx += 1

        text = _clean_cue_text(text_lines)
        if text:
            cues.append({
                "start_sec": start_sec,
                "end_sec": end_sec,
                "line_start": cue_start_line,
                "line_end": max(cue_start_line, cue_end_line),
                "text": text,
            })

    nodes: list[dict] = []
    refs: list[dict] = []

    windows: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0
    for cue in cues:
        if current:
            gap = cue["start_sec"] - current[-1]["end_sec"]
            if gap >= WINDOW_GAP_SECONDS or current_chars + len(cue["text"]) > WINDOW_MAX_CHARS:
                windows.append(current)
                current = []
                current_chars = 0
        current.append(cue)
        current_chars += len(cue["text"]) + 1
    if current:
        windows.append(current)

    for win_idx, win in enumerate(windows, 1):
        start_label = _format_hms(win[0]["start_sec"])
        end_label = _format_hms(win[-1]["end_sec"])
        sig = f"{start_label} -> {end_label}"
        qname = f"segment_{win_idx:03d}"
        body = "\n".join(c["text"] for c in win)
        nodes.append({
            "qname": qname,
            "kind": "section",
            "name": f"{start_label}..{end_label}",
            "parent": None,
            "signature": sig,
            "docstring": body,
            "source": "",
            "line_start": win[0]["line_start"],
            "line_end": win[-1]["line_end"],
        })
        doc_structure.extract_prose_refs(body, qname, refs)

    fmt = "WebVTT" if (rel_path.lower().endswith(".vtt") or src.lstrip().startswith("WEBVTT")) else "SRT"
    file_doc = f"{fmt} subtitles ({len(cues)} cues, {len(nodes)} segments)" if cues else f"{fmt} subtitles (0 cues)"
    return {"file_doc": file_doc, "nodes": nodes, "refs": refs}
