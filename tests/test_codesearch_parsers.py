"""Parser tests for tools/codesearch: each extractor on a small fixture.

Run: python -m pytest tests/test_codesearch_parsers.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from codesearch import embedder                                   # noqa: E402
from codesearch.parsers import html_parser, js_bridge, md_parser, py_parser   # noqa: E402
from codesearch.parsers import csv_parser, doc_structure, json_parser, pdf_parser   # noqa: E402

PY = '''"""Module doc."""
import os
from .sibling import helper

LIMIT: int = 3

# explains the ledger
# second line
ledger = {}


class Base:
    pass


class World(Base):
    """World doc."""

    def __init__(self):
        self.presence = {}

    def record(self, who, where="x"):
        """Record someone."""
        self.presence[who] = where        # mutation through subscript
        self.helper_call()
        helper(who)
        total = LIMIT                      # reads module variable
        local = 1
        return total

    def helper_call(self):
        return self.presence.get("a")


def free(x):
    global ledger
    ledger = {}
    LIMIT = 9
    return LIMIT
'''


def kinds(res):
    return {(n["kind"], n["qname"]) for n in res["nodes"]}


def refs(res, **kw):
    return [r for r in res["refs"] if all(r[k] == v for k, v in kw.items())]


def test_python_structure():
    res = py_parser.parse(PY)
    k = kinds(res)
    assert res["file_doc"] == "Module doc."
    assert ("class", "World") in k and ("method", "World::record") in k and ("function", "free") in k
    assert ("variable", "LIMIT") in k and ("variable", "ledger") in k
    assert ("variable", "World::presence") in k          # instance attribute from self.presence = ...
    rec = next(n for n in res["nodes"] if n["qname"] == "World::record")
    assert rec["docstring"] == "Record someone."
    assert rec["signature"] == "def record(self, who, where = 'x')"


def test_python_calls_refs_and_modes():
    res = py_parser.parse(PY)
    assert refs(res, source="World::record", kind="CALLS", target="helper_call", qualifier="self")
    assert refs(res, source="World::record", kind="CALLS", target="helper", qualifier="")
    assert refs(res, source="World", kind="INHERITS", target="Base")
    # subscript store marks a WRITE of the attribute, not a read
    assert refs(res, source="World::record", kind="REFERENCES", target="presence", meta="w")
    assert not refs(res, source="World::record", kind="REFERENCES", target="presence", meta="r")
    # module variable read; a local of the same name is NOT a reference to the module variable
    assert refs(res, source="World::record", kind="REFERENCES", target="LIMIT", meta="r", qualifier="module")
    assert not refs(res, source="free", kind="REFERENCES", target="LIMIT")
    # `global` makes a write count
    assert refs(res, source="free", kind="REFERENCES", target="ledger", meta="w")
    imp = refs(res, kind="IMPORTS")
    assert {(r["target"], r["qualifier"]) for r in imp} == {("os", "0"), ("sibling", "1")}


def test_python_comment_blocks():
    res = py_parser.parse(PY)
    comments = [n for n in res["nodes"] if n["kind"] == "comment"]
    block = next(c for c in comments if "explains" in c["docstring"])
    assert block["docstring"] == "explains the ledger\nsecond line"
    assert block["line_end"] - block["line_start"] == 1
    assert any("mutation through subscript" in c["docstring"] for c in comments)


def test_markdown_sections_blocks_links():
    src = ("---\ntitle: x\n---\n# Top\nintro [file](./a.py) and [[World Building/Graph System]]\n"
           "## Sub\ntext\n```python\nprint(1)\n```\n## Sub\nagain\n")
    res = md_parser.parse(src)
    assert res["file_doc"] == "title: x"
    secs = [n for n in res["nodes"] if n["kind"] == "section"]
    assert [s["qname"] for s in secs][:2] == ["Top", "Top::Sub"]
    assert len({s["qname"] for s in secs}) == len(secs)          # repeated heading stays unique
    assert any(n["kind"] == "block" and n["source"] == "print(1)" for n in res["nodes"])
    links = refs(res, kind="LINKS_TO")
    assert {(r["target"], r["qualifier"]) for r in links} == {("./a.py", "path"), ("World Building/Graph System", "wiki")}


def test_markdown_keeps_full_section_text():
    body = "\n".join(f"line {i}" for i in range(500))
    res = md_parser.parse("# H\n" + body)
    assert res["nodes"][0]["docstring"].count("\n") == 499      # nothing silently cut


def test_parse_text_splits_large_text_by_paragraphs():
    para1 = "\n".join([f"alpha paragraph line {i}" for i in range(50)])
    para2 = "\n".join([f"beta paragraph line {i}" for i in range(50)])
    res = md_parser.parse_text(para1 + "\n\n" + para2)
    assert len(res["nodes"]) == 2
    assert "alpha paragraph line 0" in res["nodes"][0]["docstring"]
    assert "beta paragraph line 0" in res["nodes"][1]["docstring"]


# ----------------------------------------------------------------- json
JSON_DOC = {
    "_scenario_name": "pines",
    "world_lore": "The valley keeps its own counsel.",
    "scene_context": "Rain on the tin roof of the apartment block.",
    "areas": {
        "apartment 1a": {
            "description": "A cramped flat above the laundromat. The window sticks.",
            "environment": {"scent": "clove cigarettes", "light": 55},
            "exits": {"east": {"target": "hallway 1", "way_id": "way_hall_1"}},
        },
        "hallway 1": {
            "description": "A corridor lit by a single failing bulb.",
            "environment": {"scent": "wet wool", "light": 30},
        },
    },
    "tags": ["Love", "Wholesome"],
    "empty": "",
    "nothing": None,
}


def json_res():
    return json_parser.parse(json.dumps(JSON_DOC, indent=2), "world.json")


def test_json_one_row_per_key_path():
    k = kinds(json_res())
    assert ("record", "world::areas") in k
    assert ("record", "world::areas::apartment 1a") in k
    assert ("section", "world::areas::apartment 1a::description") in k
    assert ("tag", "world::areas::apartment 1a::environment::scent") in k
    assert ("tag", "world::areas::apartment 1a::environment::light") in k
    assert ("record", "world::areas::apartment 1a::exits::east") in k
    assert ("record", "world::tags") in k
    assert ("tag", "world::tags::1") not in k
    assert ("tag", "world::empty") in k
    assert ("tag", "world::nothing") in k


def test_json_record_docstring_is_shape_not_values():
    """A record says which fields it has. The values live in their own rows, so the
    record never becomes a bag of words that outranks prose."""
    rec = next(n for n in json_res()["nodes"] if n["qname"] == "world::areas::apartment 1a")
    assert "description: text" in rec["docstring"]
    assert "environment: object (2 fields)" in rec["docstring"]
    assert "A cramped flat" not in rec["docstring"]
    assert "clove cigarettes" not in rec["docstring"]


def test_json_short_values_are_tags_and_get_no_vector():
    res = json_res()
    scent = next(n for n in res["nodes"] if n["qname"].endswith("::scent"))
    assert scent["kind"] == "tag" and scent["docstring"] == "clove cigarettes"
    row = {"kind": scent["kind"], "name": scent["name"], "qualified_name": scent["qname"],
           "signature": scent["signature"], "docstring": scent["docstring"], "source": ""}
    assert embedder.part_texts(row) == {}          # keyword only: no vector pollution
    desc = next(n for n in res["nodes"] if n["qname"].endswith("::description"))
    row = {"kind": desc["kind"], "name": desc["name"], "qualified_name": desc["qname"],
           "signature": desc["signature"], "docstring": desc["docstring"], "source": ""}
    assert set(embedder.part_texts(row)) == {"function_name", "comment"}


def test_json_empty_and_null_values_stay_visible():
    res = json_res()
    empty = next(n for n in res["nodes"] if n["qname"] == "world::empty")
    nothing = next(n for n in res["nodes"] if n["qname"] == "world::nothing")
    assert empty["kind"] == "tag" and empty["name"] == "empty: (empty)"
    assert nothing["kind"] == "tag" and nothing["docstring"] == "null"


def test_json_reference_keys_become_connects_to_refs():
    res = json_res()
    got = {(r["target"], r["qualifier"]) for r in res["refs"] if r["kind"] == "CONNECTS_TO"}
    assert ("hallway 1", "target") in got
    assert ("way_hall_1", "way_id") in got
    assert all(r["source"] == "world::areas::apartment 1a::exits::east" for r in res["refs"])


def test_json_long_prose_gets_sentence_children():
    long_prose = ("The market district is a busy hub of trade. Vendors shout over one "
                   "another from every stall. The smell of bread and river mud mixes "
                   "with the smoke of the forge.")
    res = json_parser.parse(json.dumps({"lore": long_prose}), "world.json")
    parent = next(n for n in res["nodes"] if n["qname"] == "world::lore")
    assert parent["kind"] == "section" and parent["docstring"] == long_prose
    sentences = [n for n in res["nodes"] if n["qname"].startswith("world::lore::s")]
    assert len(sentences) == 3
    assert sentences[0]["docstring"].startswith("The market district")
    assert all(s["parent"] == "world::lore" for s in sentences)


def test_json_keeps_full_text():
    body = "\n".join(f"line {i} of the description" for i in range(200))
    res = json_parser.parse(json.dumps({"description": body}), "world.json")
    node = next(n for n in res["nodes"] if n["qname"] == "world::description")
    assert node["docstring"] == body          # nothing silently cut


def test_json_file_doc_carries_lore_and_scene():
    doc = json_res()["file_doc"]
    assert "world_lore: The valley keeps its own counsel." in doc
    assert "scene_context: Rain on the tin roof" in doc


def test_json_invalid_is_reported_not_raised():
    res = json_parser.parse("{not json", "world.json")
    assert res["nodes"] == [] and res["problems"]



def test_html_structure():
    src = ('<html><head><title>My Page</title><link rel="stylesheet" href="a.css"></head><body>'
           '<h1>Heading</h1><div id="panel" class="x"></div><script src="app.js"></script>'
           '<script>function boot() { return 1 }</script></body></html>')
    res = html_parser.parse(src)
    assert res["file_doc"] == "My Page"
    assert {r["target"] for r in refs(res, kind="IMPORTS")} == {"a.css", "app.js"}
    assert any(n["kind"] == "element" and n["name"] == "panel" for n in res["nodes"])
    assert any(n["kind"] == "section" and n["name"] == "Heading" for n in res["nodes"])
    assert len(res["scripts"]) == 1


needs_node = pytest.mark.skipif(not js_bridge.available(), reason="node not available")


@needs_node
@pytest.mark.parametrize("dispatch", [
    "switch (action) {\ncase 'start': return start();\ncase 'stop': return stop();\n}",
    "if (action === 'start') return start();\nelse if ('stop' === action) return stop();",
])
def test_ts_dispatch_blocks(dispatch):
    src = "function run(action: string) {\n" + "warmup();\n" * 120 + dispatch + "\n}"
    result = js_bridge.parse_batch([{"id": "t", "text": src, "ts": True, "offset": 5}])["t"]
    blocks = [node for node in result["nodes"] if node["kind"] == "block"]
    assert [node["qname"] for node in blocks] == ["run::branch_start", "run::branch_stop"]
    assert all(node["parent"] == "run" and node["line_start"] > 125 for node in blocks)


def test_python_match_dispatch_blocks():
    src = "def run(action):\n" + "    warmup()\n" * 120 + (
        "    match action:\n"
        "        case 'start': return start()\n"
        "        case 'stop': return stop()\n"
        "        case 'reset' | 'restart': return reset()\n"
    )
    blocks = [node for node in py_parser.parse(src)["nodes"] if node["kind"] == "block"]
    assert [node["qname"] for node in blocks] == [
        "run::branch_start", "run::branch_stop", "run::branch_reset",
    ]


@needs_node
def test_js_large_function_fallback_chunks():
    src = "function run() {\n" + "warmup();\n" * 120 + "}"
    result = js_bridge.parse_batch([{"id": "js", "text": src, "ts": False, "offset": 0}])["js"]
    blocks = [node for node in result["nodes"] if node["kind"] == "block"]
    assert [node["qname"] for node in blocks] == ["run::part_1", "run::part_2", "run::part_3"]
    assert [node["line_start"] for node in blocks] == [1, 61, 121]

TS = '''import { thing } from './thing.js';

/** Registry of widgets. */
const registry: Map<string, number> = new Map();

// batches the redraw
// so it runs once
export function sync(items: string[], flag = false): void {
  registry.set('a', 1);
  thing(items);
  helper();
}

class Net extends Base {
  private cache = {};
  constructor(name: string) { super(); this.total = 0; }
  /** Update in place. */
  update(x: number): number {
    this.total += x;
    this.cache.items.push(x);
    this.update2();
    return this.total;
  }
}

const arrow = (a: number) => a + 1;
'''


@needs_node
def test_typescript_extraction():
    out = js_bridge.parse_batch([{"id": "t", "text": TS, "ts": True, "offset": 0}])["t"]
    assert "error" not in out, out
    k = kinds(out)
    assert ("function", "sync") in k and ("class", "Net") in k and ("method", "Net::update") in k
    assert ("function", "arrow") in k and ("variable", "registry") in k
    assert ("variable", "Net::total") in k                       # this.total = ... in a method
    sync_node = next(n for n in out["nodes"] if n["qname"] == "sync")
    assert sync_node["signature"] == "function sync(items: string[], flag = false): void"
    assert sync_node["line_start"] == 8        # the `export function` line: stripping keeps 1:1 numbering
    upd = next(n for n in out["nodes"] if n["qname"] == "Net::update")
    assert upd["docstring"] == "Update in place."
    assert refs(out, source="Net", kind="INHERITS", target="Base")
    assert refs(out, source="sync", kind="CALLS", target="thing")
    # registry.set(...) mutates the Map it is called on: a write, not a read
    assert refs(out, source="sync", kind="REFERENCES", target="registry", meta="w")
    assert not refs(out, source="sync", kind="REFERENCES", target="registry", meta="r")
    assert refs(out, source="Net::update", kind="CALLS", target="update2", qualifier="self")
    # x.items.push(...) is a write of `items`; this.total += is read+write
    assert refs(out, source="Net::update", kind="REFERENCES", target="items", qualifier="attr", meta="w")
    assert refs(out, source="Net::update", kind="REFERENCES", target="total", meta="w")
    assert refs(out, kind="IMPORTS", target="./thing.js")
    comments = [n for n in out["nodes"] if n["kind"] == "comment"]
    assert any(c["docstring"] == "batches the redraw\nso it runs once" for c in comments)
    # JSDoc became a docstring, so it is not duplicated as a comment node
    assert not any("Registry of widgets" in c["docstring"] for c in comments)
    assert next(n for n in out["nodes"] if n["qname"] == "registry")["docstring"] == "Registry of widgets."


@needs_node
def test_ts_parameter_property_is_reported_not_silently_reformatted():
    """Node's strip mode cannot handle parameter properties. The extractor must report an
    error rather than fall back to `transform`, which would shift every line number."""
    out = js_bridge.parse_batch([{"id": "p", "ts": True, "offset": 0,
                                  "text": "class A {\n  constructor(public x: number) {}\n}\n"}])["p"]
    assert "error" in out and "strip-only" in out["error"]


@needs_node
def test_js_inline_script_offset_and_errors():
    out = js_bridge.parse_batch([
        {"id": "ok", "text": "function boot() {}\n", "ts": False, "offset": 10},
        {"id": "bad", "text": "function (", "ts": False, "offset": 0},
    ])
    assert out["ok"]["nodes"][0]["line_start"] == 11
    assert "error" in out["bad"]


@needs_node
def test_ts_object_module_and_iife_extraction():
    src = """
(window as unknown as { GraphNetwork: any }).GraphNetwork = {
  syncGraphData(next: any) {
    GraphNetwork._applyNodeLabelDecorations(next);
  },
  _applyNodeLabelDecorations(rows: any) { return rows; }
};
window.TurnQueue = (() => {
  function initialize() { return advance(); }
  function advance() { return 1; }
  return { initialize, advance };
})();
"""
    out = js_bridge.parse_batch([{"id": "m", "text": src, "ts": True, "offset": 0}])["m"]
    assert "error" not in out, out
    k = kinds(out)
    assert ("class", "GraphNetwork") in k
    assert ("method", "GraphNetwork::syncGraphData") in k
    assert ("method", "GraphNetwork::_applyNodeLabelDecorations") in k
    assert ("class", "TurnQueue") in k
    assert ("method", "TurnQueue::initialize") in k
    assert ("method", "TurnQueue::advance") in k
    assert refs(out, source="GraphNetwork::syncGraphData", kind="CALLS",
                target="_applyNodeLabelDecorations", qualifier="self")
    assert refs(out, source="TurnQueue::initialize", kind="CALLS", target="advance")


def test_csv_extraction():
    csv_data = '''dato,day,general mood,productivity,summary
2021-12-01,wednsday,6,6,Today marks the first day of my journal! Now I know I should have started this a while ago.
2021-12-02,thursday,5,4,Short entry today.
'''
    res = csv_parser.parse(csv_data, "journal.csv")
    k = kinds(res)
    assert any(kind == "record" and "2021-12-01" in qname for kind, qname in k)
    assert any(kind == "record" and "2021-12-02" in qname for kind, qname in k)
    
    # Check that short string column becomes a tag
    assert any(kind == "tag" and "day" in qname for kind, qname in k)
    
    # Check that summary becomes a prose section
    summary_nodes = [n for n in res["nodes"] if n["kind"] == "section" and n["name"] == "summary"]
    assert len(summary_nodes) >= 1
    assert "Today marks the first day" in summary_nodes[0]["docstring"]
    
    # Line numbers: header line 1, first row line 2, second row line 3
    rec1 = next(n for n in res["nodes"] if n["kind"] == "record" and "2021-12-01" in n["qname"])
    assert rec1["line_start"] == 2
    assert rec1["line_end"] == 2


def test_csv_multiline_cells():
    csv_data = '''Categories,Protocols,Execution,Rating
Panic,Snap-Step-Shield,"Step 1: Snap rubber band on wrist.
Step 2: Step backwards physically.
Step 3: Ground in the moment.",High
Dysregulation,Stimulation Menu,"Eat food and rest.",Medium
'''
    res = csv_parser.parse(csv_data, "protocols.csv")
    rec1 = next(n for n in res["nodes"] if n["kind"] == "record" and "Panic" in n["qname"])
    # Multiline cell spans lines 2 to 4
    assert rec1["line_start"] == 2
    assert rec1["line_end"] == 4
    
    # Execution section
    exec_node = next(n for n in res["nodes"] if n["kind"] == "section" and n["name"] == "Execution")
    assert "Snap rubber band" in exec_node["docstring"]
    assert exec_node["line_start"] == 2
    assert exec_node["line_end"] == 4


def _parts_for_parsed(parsed: dict, rel_path: str) -> dict[str, dict[str, str]]:
    """Mirror indexer._insert_file -> embedder.part_texts mapping for each extracted node."""
    out: dict[str, dict[str, str]] = {}
    file_row = {
        "kind": "file", "name": rel_path.rsplit("/", 1)[-1], "qualified_name": rel_path,
        "signature": "json", "docstring": parsed.get("file_doc", ""), "source": "", "rel_path": rel_path,
    }
    out[rel_path] = embedder.part_texts(file_row)
    for n in parsed["nodes"]:
        row = {
            "kind": n["kind"],
            "name": n["name"],
            "qualified_name": f"{rel_path}::{n['qname']}",
            "signature": n["signature"],
            "docstring": n["docstring"],
            "source": n.get("source", ""),
            "rel_path": rel_path,
        }
        out[n["qname"]] = embedder.part_texts(row)
    return out


def test_json_format_indexing_and_embedding_matrix():
    """Verify node kinds, edges, and vector-part routing across diverse JSON/JSONL structures."""
    # 1. Config manifest (package.json style): short scalars -> keyword-only record/tag, only file embeds
    pkg_src = json.dumps({
        "name": "codesearch-mcp",
        "version": "0.1.0",
        "scripts": {"test": "pytest -q", "lint": "ruff check"},
        "dependencies": ["fastmcp", "numpy"],
    }, indent=2)
    pkg_parsed = json_parser.parse(pkg_src, "package.json")
    pkg_parts = _parts_for_parsed(pkg_parsed, "package.json")
    assert all(n["kind"] in ("record", "tag") for n in pkg_parsed["nodes"])
    assert "filename" in pkg_parts["package.json"]
    assert all(pkg_parts[n["qname"]] == {} for n in pkg_parsed["nodes"])

    # 2. Entity / Character library JSON: short traits stay keyword tags; long descriptions become embedded sections + sentence splits
    char_src = json.dumps({
        "id": "npc_kayla",
        "name": "Kayla",
        "tags": ["observant", "cautious"],
        "personality": (
            "She watches everyone's hands before she trusts their smile. "
            "Even old friends catch her checking the lock twice after dark."
        ),
        "owner_id": "guild_archive",
    }, indent=2)
    char_parsed = json_parser.parse(char_src, "data/kayla.json")
    char_parts = _parts_for_parsed(char_parsed, "data/kayla.json")
    by_q = {n["qname"]: n for n in char_parsed["nodes"]}
    assert by_q["kayla::tags"]["kind"] == "record"
    assert "observant, cautious" in by_q["kayla::tags"]["docstring"]
    assert "kayla::tags::1" not in by_q
    assert char_parts["kayla::tags"] == {}
    assert by_q["kayla::personality"]["kind"] == "section"
    assert set(char_parts["kayla::personality"].keys()) == {"function_name", "comment"}
    assert by_q["kayla::personality::s1"]["kind"] == "section"
    assert by_q["kayla::personality::s2"]["kind"] == "section"
    assert any(r["kind"] == "CONNECTS_TO" and r["qualifier"] == "owner_id" and r["target"] == "guild_archive"
               for r in char_parsed["refs"])

    # 3. AI Studio chunkedPrompt transcript: skips isThought, embeds dialogue turns
    aistudio_src = json.dumps({
        "systemInstruction": {"text": "Maintain strict continuity across chapters."},
        "chunkedPrompt": {
            "chunks": [
                {"role": "user", "text": "Summarize the vault scene."},
                {"role": "model", "isThought": True, "text": "Hidden chain of thought"},
                {"role": "model", "text": "The bronze door unlatched with a cold hiss."},
            ]
        },
    }, indent=2)
    ai_parsed = json_parser.parse(aistudio_src, "chats/session.json")
    ai_parts = _parts_for_parsed(ai_parsed, "chats/session.json")
    assert [n["qname"] for n in ai_parsed["nodes"]] == ["systemInstruction", "turn_001_user", "turn_002_model"]
    assert [n["kind"] for n in ai_parsed["nodes"]] == ["section", "conversation", "conversation"]
    assert set(ai_parts["turn_002_model"].keys()) == {"function_name", "comment"}

    # 4. Antigravity JSONL transcript: extracts USER_INPUT/PLANNER_RESPONSE + CALLS edges
    agy_jsonl = "\n".join([
        json.dumps({"step_index": 1, "type": "USER_INPUT", "content": "Check date filtering."}),
        json.dumps({
            "step_index": 2, "type": "PLANNER_RESPONSE",
            "content": "Inspecting search filters and adding mtime support.",
            "tool_calls": [{"name": "search_code"}],
        }),
    ])
    agy_parsed = json_parser.parse(agy_jsonl, "logs/transcript.jsonl")
    assert [n["qname"] for n in agy_parsed["nodes"]] == ["turn_0001_user", "turn_0002_agent"]
    assert any(r["kind"] == "CALLS" and r["target"] == "search_code" for r in agy_parsed["refs"])

    # 5. Generic / OpenAI JSONL and application logs use physical line numbers.
    generic_jsonl = "\n".join([
        json.dumps({"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}]}),
        json.dumps({"timestamp": "2026-11-12T10:00:00Z", "level": "INFO", "message": "Server booted on port 8085."}),
    ])
    generic_parsed = json_parser.parse(generic_jsonl, "logs/openai_or_app.jsonl")
    assert [(n["docstring"], n["line_start"]) for n in generic_parsed["nodes"]] == [
        ("Hello", 1), ("Hi there", 1), ("Server booted on port 8085.", 2),
    ]


@pytest.mark.parametrize("spec", ["chara_card_v2", "chara_card_v3"])
def test_json_character_card(spec):
    parsed = json_parser.parse(json.dumps({
        "spec": spec, "data": {"name": "Kayla", "description": "An archivist."},
    }), "kayla.json")
    assert "Kayla" in parsed["file_doc"]
    assert any("An archivist." in node["docstring"] for node in parsed["nodes"])


def test_json_depth_limit(monkeypatch):
    from codesearch import config

    monkeypatch.setattr(config, "MAX_JSON_DEPTH", 1)
    parsed = json_parser.parse('{"outer":{"inner":{"deep":"hidden leaf"}}}', "test.json")
    assert all(not node["qname"].endswith("::deep") for node in parsed["nodes"])


def test_outline_parts(tmp_path, capsys):
    from argparse import Namespace
    from codesearch import cli, db, indexer

    (tmp_path / "outline.json").write_text(
        json.dumps({"tag": "test", "description": "A detailed description of the archive and the people who maintain it."}),
        encoding="utf-8",
    )
    with db.connect(":memory:") as conn:
        indexer.index(conn, root=tmp_path)
        assert cli.cmd_outline(Namespace(path="outline.json", comments=False, parts=True), conn) == 0
    output = capsys.readouterr().out
    assert "[keyword-only]" in output
    assert "[function_name, comment]" in output


def _write_test_pdf(path: Path, pages_lines: list[list[tuple[str, float, bool]]],
                    outlines: list[tuple[str, int, list[tuple[str, int]]]] | None = None) -> None:
    """Build a tiny valid multi-page PDF with real Type1 fonts and optional outline tree."""
    import pypdf
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    writer = pypdf.PdfWriter()
    font_dict = DictionaryObject({
        NameObject("/F1"): DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }),
        NameObject("/F2"): DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica-Bold"),
        }),
    })
    res_dict = DictionaryObject({NameObject("/Font"): font_dict})

    for lines in pages_lines:
        page = writer.add_blank_page(width=612, height=792)
        ops = ["BT"]
        y = 740
        for text, size, bold in lines:
            fname = "/F2" if bold else "/F1"
            ops.append(f"{fname} {size:g} Tf 1 0 0 1 72 {y} Tm ({esc(text)}) Tj")
            y -= max(14, int(size * 1.4))
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Resources")] = res_dict
        page[NameObject("/Contents")] = stream_ref

    for title, page_idx, children in (outlines or []):
        parent = writer.add_outline_item(title, page_idx)
        for c_title, c_idx in children:
            writer.add_outline_item(c_title, c_idx, parent=parent)

    with open(path, "wb") as fh:
        writer.write(fh)


def test_parse_structured_text_hierarchy():
    src = (
        "PART I: Foundations\n\n"
        "Chapter 1: Lore Basics\n"
        "Long before the Citadel fell, see Chapter 2 for the battle.\n\n"
        "1.1 Geography\n"
        "The northern ridge overlooks the harbour.\n\n"
        "Chapter 2: The Siege\n"
        "Ballistas lined the outer wall at dawn.\n"
    )
    res = md_parser.parse_text(src)
    by_q = {n["qname"]: n for n in res["nodes"]}
    assert "PART I: Foundations" in by_q
    part_q = "PART I: Foundations"
    chap1_q = f"{part_q}::Chapter 1: Lore Basics"
    sec11_q = f"{chap1_q}::1.1 Geography"
    chap2_q = f"{part_q}::Chapter 2: The Siege"
    assert by_q[chap1_q]["parent"] == part_q
    assert by_q[sec11_q]["parent"] == chap1_q
    assert by_q[chap2_q]["parent"] == part_q
    assert any(r["kind"] == "LINKS_TO" and r["qualifier"] == "section" and r["target"] == "Chapter 2"
               for r in res["refs"])


def test_pdf_hierarchical_outline_toc_and_read_pages(tmp_path):
    pdf_path = tmp_path / "manual.pdf"
    long_para = " ".join(["arcana"] * 80)
    pages = [
        [
            ("Table of Contents", 14, True),
            ("Chapter 1: Foundations ............. 2", 10, False),
            ("Chapter 2: Combat .................. 4", 10, False),
        ],
        [
            ("Chapter 1: Foundations", 14, True),
            ("Magic flows from ancient stone obelisks.", 10, False),
            ("See Chapter 2 for tactical combat details.", 10, False),
        ],
        [
            ("1.1 Mana Conduits", 12, True),
            (long_para, 10, False),
        ],
        [
            ("Chapter 2: Combat", 14, True),
            ("Initiative determines turn order across rounds.", 10, False),
        ],
        [],
    ]
    outlines = [
        ("Part I: Core Rules", 1, [
            ("Chapter 1: Foundations", 1),
            ("Chapter 2: Combat", 3),
        ]),
    ]
    _write_test_pdf(pdf_path, pages, outlines=outlines)

    res = pdf_parser.parse(pdf_path, chunk_chars=300)
    assert res["page_count"] == 5
    by_q = {n["qname"]: n for n in res["nodes"]}
    assert "Part I: Core Rules" in by_q
    chap1_q = "Part I: Core Rules::Chapter 1: Foundations"
    assert chap1_q in by_q
    assert by_q[chap1_q]["parent"] == "Part I: Core Rules"
    assert by_q[chap1_q]["line_start"] == 2
    assert by_q[chap1_q]["line_end"] == 3
    sub_q = f"{chap1_q}::1.1 Mana Conduits"
    assert sub_q in by_q
    assert by_q[sub_q]["parent"] == chap1_q
    # Dense page inside 1.1 Mana Conduits was chunked under chunk_chars=300, never dumped monolithically
    sub_chunks = [n for n in res["nodes"] if n["parent"] == sub_q]
    assert len(sub_chunks) >= 2
    assert all(len(n["docstring"]) <= 350 for n in res["nodes"] if n["docstring"])
    # Cross-references emitted for both dotted TOC and prose "See Chapter 2"
    sec_targets = {r["target"] for r in res["refs"] if r["kind"] == "LINKS_TO" and r["qualifier"] == "section"}
    assert "Chapter 1: Foundations" in sec_targets
    assert "Chapter 2" in sec_targets or "Chapter 2: Combat" in sec_targets

    paged = pdf_parser.read_pages(pdf_path, 1, 10, max_pages=3)
    assert paged["total_pages"] == 5
    assert (paged["start"], paged["end"], paged["clamped"]) == (1, 3, True)
    assert any("=== Page 1 of 5 ===" in ln for ln in paged["lines"])


def test_pdf_typography_headings_without_outline(tmp_path):
    pdf_path = tmp_path / "styled.pdf"
    pages = [
        [
            ("Academy Handbook", 20, True),
            ("Welcome to the northern academy grounds.", 10, False),
            ("House Dormitories", 14, True),
            ("Students lodge in the eastern tower.", 10, False),
        ],
        [
            ("Daily Schedule", 14, True),
            ("Curfew Bell", 14, True),
            ("All lanterns extinguish at ten.", 10, False),
        ],
    ]
    _write_test_pdf(pdf_path, pages, outlines=None)

    res = pdf_parser.parse(pdf_path)
    names = {n["name"]: n for n in res["nodes"]}
    assert "Academy Handbook" in names
    assert names["House Dormitories"]["parent"] == "Academy Handbook"
    assert names["Daily Schedule"]["parent"] == "Academy Handbook"
    assert names["Curfew Bell"]["parent"] == "Academy Handbook"


def test_markdown_story_entity_and_path_links(tmp_path):
    from codesearch import config, db, indexer

    orig_root = config.REPO_ROOT
    try:
        (tmp_path / "characters" / "jake_halloway").mkdir(parents=True)
        (tmp_path / "characters" / "kayla_jenkins").mkdir(parents=True)
        (tmp_path / "places").mkdir()
        (tmp_path / "scenes").mkdir()

        (tmp_path / "characters" / "jake_halloway" / "profile.md").write_text(
            "# Jake Halloway\n\n* **Age:** 17\n* **Kayla Jenkins:** Closest peer.\n",
            encoding="utf-8",
        )
        (tmp_path / "characters" / "jake_halloway" / "hobbies.md").write_text(
            "# Hobbies\n\nSkateboarding.\n",
            encoding="utf-8",
        )
        (tmp_path / "characters" / "kayla_jenkins" / "profile.md").write_text(
            "# Kayla Jenkins\n\nSharp banter.\n",
            encoding="utf-8",
        )
        (tmp_path / "places" / "millwood_high.md").write_text(
            "# Millwood High\n\nSchool campus.\n",
            encoding="utf-8",
        )
        scene_path = tmp_path / "scenes" / "2016-10-18_001_cafeteria.md"
        scene_path.write_text(
            "# Scene: Locker Collision\n\n"
            "[ 🗓️ Date: 2016-10-18 | 📍 Location: Millwood High - Cafeteria ]\n"
            "**Characters Present:** Jake Halloway, Kayla Jenkins, Unknown Extra\n\n"
            "See [hobbies](file:///characters/jake_halloway/hobbies.md).\n",
            encoding="utf-8",
        )
        (tmp_path / "active_state.md").write_text(
            "# Active State\n\n"
            "**Active Scene File:** `scenes/2016-10-18_001_cafeteria.md`\n"
            f"Jump to [scene](file:///{scene_path.as_posix().lstrip('/')}).\n",
            encoding="utf-8",
        )

        config.set_root(tmp_path)
        conn = db.connect()
        res = indexer.index(conn, tmp_path, force=True)
        assert res["edges"].get("LINKS_TO", 0) >= 5

        links = {
            (r["s"], r["t"], r["meta"])
            for r in conn.execute(
                "SELECT s.qualified_name AS s, t.qualified_name AS t, e.meta AS meta "
                "FROM edges e JOIN nodes s ON s.id = e.source_id JOIN nodes t ON t.id = e.target_id "
                "WHERE e.kind = 'LINKS_TO'"
            )
        }
        # Entity metadata: Characters Present + Location + bold relationship bullet
        assert ("scenes/2016-10-18_001_cafeteria.md::Scene: Locker Collision", "characters/jake_halloway/profile.md", "entity") in links
        assert ("scenes/2016-10-18_001_cafeteria.md::Scene: Locker Collision", "characters/kayla_jenkins/profile.md", "entity") in links
        assert ("scenes/2016-10-18_001_cafeteria.md::Scene: Locker Collision", "places/millwood_high.md", "entity") in links
        assert ("characters/jake_halloway/profile.md::Jake Halloway", "characters/kayla_jenkins/profile.md", "entity") in links
        # file:/// repo-relative and absolute repo URIs + backticked path
        assert ("scenes/2016-10-18_001_cafeteria.md::Scene: Locker Collision", "characters/jake_halloway/hobbies.md", "") in links
        assert ("active_state.md::Active State", "scenes/2016-10-18_001_cafeteria.md", "") in links
        # Non-entity bullet (**Age:**) and unknown character must not produce bogus targets
        assert all("age" not in t.lower() and "unknown" not in t.lower() for _, t, _ in links)
        conn.close()
    finally:
        config.set_root(orig_root)








def test_markdown_breadcrumb_and_thin_parent_coalescing():
    """Markdown sections include file + heading breadcrumbs in comment parts and coalesce thin parent subsections."""
    from codesearch import embedder
    from codesearch.parsers import md_parser

    src = (
        "# Auth Guide\n\n"
        "## OAuth2\n\n"
        "Brief overview.\n\n"
        "### Token Refresh\n\n"
        "Rotate refresh tokens every seven days to prevent replay.\n\n"
        "### Scopes\n\n"
        "Request only least-privilege read scopes.\n"
    )
    res = md_parser.parse(src, "docs/auth.md")
    by_name = {n["name"]: n for n in res["nodes"]}
    assert "Subsections:" in by_name["OAuth2"]["docstring"]
    assert "Token Refresh" in by_name["OAuth2"]["docstring"]
    assert "Scopes" in by_name["OAuth2"]["docstring"]

    leaf = by_name["Token Refresh"]
    parts = embedder.part_texts({
        "kind": leaf["kind"],
        "name": leaf["name"],
        "qualified_name": f"docs/auth.md::{leaf['qname']}",
        "rel_path": "docs/auth.md",
        "signature": leaf["signature"],
        "docstring": leaf["docstring"],
        "source": "",
    })
    assert parts["comment"].startswith("docs/auth.md > Auth Guide > OAuth2 > Token Refresh\n")


def test_srt_and_vtt_subtitle_parsing(tmp_path):
    """SRT and WebVTT subtitle files strip cue numbers/arrows, extract speakers, and record timestamp spans."""
    from codesearch import db, indexer
    from codesearch.parsers import subtitle_parser

    srt_src = (
        "1\n"
        "00:00:01,000 --> 00:00:04,500\n"
        "Alice: Welcome to the harbor.\n\n"
        "2\n"
        "00:00:05,000 --> 00:00:08,000\n"
        "Check the lantern oil before dusk.\n\n"
        "3\n"
        "00:02:10,000 --> 00:02:15,000\n"
        "Storm clouds are rolling in.\n"
    )
    vtt_src = (
        "WEBVTT\n\n"
        "NOTE intro commentary\n\n"
        "00:01:02.000 --> 00:01:05.500\n"
        "<v Bob><i>Stay clear of the pier.</i></v>\n"
    )
    srt_res = subtitle_parser.parse(srt_src, "clips/harbor.srt")
    assert len(srt_res["nodes"]) == 2
    assert srt_res["nodes"][0]["signature"] == "00:00:01 -> 00:00:08"
    assert "-->" not in srt_res["nodes"][0]["docstring"]
    assert "Alice: Welcome to the harbor." in srt_res["nodes"][0]["docstring"]
    assert srt_res["nodes"][1]["signature"] == "00:02:10 -> 00:02:15"

    vtt_res = subtitle_parser.parse(vtt_src, "clips/pier.vtt")
    assert len(vtt_res["nodes"]) == 1
    assert vtt_res["nodes"][0]["signature"] == "00:01:02 -> 00:01:05"
    assert "Bob: Stay clear of the pier." in vtt_res["nodes"][0]["docstring"]
    assert "<i>" not in vtt_res["nodes"][0]["docstring"]

    (tmp_path / "harbor.srt").write_text(srt_src, encoding="utf-8")
    conn = db.connect(":memory:")
    indexer.index(conn, root=tmp_path)
    sec_rows = conn.execute("SELECT signature, docstring FROM nodes WHERE kind = 'section'").fetchall()
    assert len(sec_rows) == 2
    assert sec_rows[0]["signature"] == "00:00:01 -> 00:00:08"
    conn.close()
