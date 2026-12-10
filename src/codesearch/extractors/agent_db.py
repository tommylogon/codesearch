"""Read user and assistant text from Kilo/OpenCode session databases."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ..parsers import chat_parser


def parse(path: Path) -> dict:
    sql = """
        SELECT message.data, part.data
        FROM message JOIN part ON part.message_id = message.id
        ORDER BY message.session_id, message.time_created, message.id, part.time_created, part.id
    """
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            turns = []
            for row_number, (raw_message, raw_part) in enumerate(conn.execute(sql), 1):
                try:
                    message = json.loads(raw_message)
                    part = json.loads(raw_part)
                except (ValueError, TypeError):
                    continue
                if (isinstance(message, dict) and isinstance(part, dict)
                        and message.get("role") in ("user", "assistant") and part.get("type") == "text"
                        and not part.get("synthetic") and not part.get("ignored")):
                    turns.append((row_number, message["role"], part.get("text")))
        return chat_parser.build(turns)
    except sqlite3.Error as exc:
        return {"file_doc": "", "nodes": [], "refs": [], "problems": [f"Agent session database: {exc}"]}
