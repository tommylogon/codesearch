# codesearch MCP Protocol & Integration Guide

Complete reference for connecting any Model Context Protocol (MCP) compatible AI agent, IDE, or client to `codesearch`.

Includes universal configuration templates, parameter schemas, and full JSON request/response payloads for all native search, graph, indexing, and agentic memory tools.

---

## 1. Generic MCP Client Configuration

`codesearch` communicates via standard input/output (`stdio`) using the official FastMCP transport.

### Universal Client Configuration Schema

Add to your tool's MCP configuration file (e.g. `claude_desktop_config.json`, `.cursor/mcp.json`, `cline_mcp_settings.json`, or `antigravity.json`):

```json
{
  "mcpServers": {
    "codesearch": {
      "command": "python",
      "args": ["-m", "codesearch", "mcp"],
      "env": {
        "PYTHONIOENCODING": "utf-8",
        "CODESEARCH_ROOT": "/path/to/your/workspace",
        "CODESEARCH_EMBED_ENDPOINT": "http://localhost:1234/v1",
        "CODESEARCH_EMBED_MODEL": "text-embedding-qwen3-embedding-0.6b"
      }
    }
  }
}
```

### Multi-Workspace Setup
Call `list_indexes()` first to inspect registered aliases and paths. `search_code` accepts an optional `index` (omit it to search across all registered indexes, which is useful when a repo imports a sibling package from another workspace). All other index-scoped tools (`find_references`, `code_neighbors`, `file_outline`, `get_code`, `render_code_graph`, `codesearch_stats`, `refresh_index`, and memory vault tools) require an explicit `index` parameter.

Register workspaces persistently via CLI or pass them in `CODESEARCH_INDEXES` (`name=path;name2=path2` or JSON) or `--index name=path`:

```bash
python -m codesearch registry scan /path/to/projects
python -m codesearch registry add /path/to/lore --name lore
```

```json
{
  "mcpServers": {
    "codesearch": {
      "command": "python",
      "args": ["-m", "codesearch", "mcp"],
      "env": {
        "PYTHONIOENCODING": "utf-8",
        "CODESEARCH_INDEXES": "engine=/path/to/engine;lore=/path/to/lore"
      }
    }
  }
}
```

---

## 2. Tool Reference with Request & Response Payloads

### `list_indexes`
Lists all registered or discovered indexes (`id`, `path`, `ready`, `writable`, `db_mb`, `vecpacks`) so callers know which `index` value to pass (and which vaults accept `write_memory` / `supersede_memory`).

**Example Request:**
```json
{
  "name": "list_indexes",
  "arguments": {}
}
```

---

### `search_code`
Hybrid BM25 keyword search fused with 4-part semantic vectors via Reciprocal Rank Fusion (RRF).

By default, `search_code` searches all registered indexes, including registered memory and document indexes. It returns a single ranked `results` list with an `index` on each hit and an `indexes` summary with per-index match counts, errors, or fallback notes. Use a hit's `index` and `file` for follow-up calls such as `get_code`. Pass `index` to search one workspace. [CLI `search`](CLI.md#search-default-subcommand) uses a single database.

**All-index request**

```json
{
  "name": "search_code",
  "arguments": {"must_terms": ["maintain_memories"], "strict": true, "limit": 8}
}
```

**Parameters:**
- `index` *(string, optional)*: Registered index alias (from `list_indexes`) or indexed repository directory path. Omit to search across all registered indexes.
- `query` *(string, optional, default: "")*: Natural grammatical English sentence or question about one focused topic (longer natural sentences work well with the embedder) or a single symbol name. Do not stuff a space-separated keyword list / noun pile into `query` (put alternative terms in `should_terms` and required terms in `must_terms`; keyword-salad queries trigger a non-blocking `query_warning`). May be empty (`""`) when using `must_terms` or `should_terms` alone.
- `must_terms` *(string[], optional)*: Explicit `AND` list: every term must appear in keyword matches.
- `should_terms` *(string[], optional)*: Explicit `OR` list: any term boosts keyword matches (use this for synonym bags and candidate identifier lists).
- `not_terms` *(string[], optional)*: Explicit `NOT` list: excludes terms from both keyword and semantic results.
- `part` *(string, optional)*: Specific vector part (`"filename"`, `"function_name"`, `"function"`, `"comment"`, `"image"`).
- `kind` *(string, optional)*: Filter by node kind (`"file"`, `"class"`, `"function"`, `"method"`, `"variable"`, `"comment"`, `"section"`, `"observation"`, `"block"`, `"record"`, `"tag"`).
- `language` *(string, optional)*: Filter by language (`"python"`, `"typescript"`, `"javascript"`, `"markdown"`, `"json"`, `"csv"`, `"html"`, `"text"`, `"pdf"`, `"image"`).
- `path` *(string, optional)*: Repo-relative path prefix or glob (`engine/*.py`).
- `not_path` *(string | string[], optional)*: Repo-relative path prefix(es) or globs to exclude (`tests/`, `*.test.ts`).
- `strict` *(boolean, optional, default: false)*: Only return exact keyword/boolean hits; blocks semantic-only hits.
- `rerank` *(boolean, optional)*: Run optional stage-2 cross-encoder reranking on top candidates (falls back cleanly to RRF when offline).
- `limit` *(integer, optional, default: 8)*: Max results to return.
- `offset` *(integer, optional, default: 0)*: Result offset for pagination (responses also include `total_matched`).
- `after` / `before` *(string, optional)*: File modification time bounds (`YYYY-MM-DD`, ISO datetime, or Unix epoch).

> **Exact Lookup & Absence Checks (instead of falling back to `rg`):**
> `codesearch` is not fuzzy-only RAG. For exact identifier lookups or proving a term is absent, call `search_code(index=..., query="", should_terms=["termA", "termB"], strict=true)`. Omit `kind` for a full absence sweep (passing `kind="function"` excludes comments and module-level text). Note that gitignored or unindexed directories are outside the index.

**Example Request:**
```json
{
  "name": "search_code",
  "arguments": {
    "index": "lore",
    "query": "Florum rainbow rose",
    "kind": "section",
    "limit": 2
  }
}
```

**Example Response:**
```json
{
  "results": [
    {
      "id": 203714,
      "name": "4. Wands, The Living Rose (*Florum*), & The Viaduct Fireball",
      "qualified_name": "scenes/2006-09-01_the_hogwarts_express_expanded_journey.md::4. Wands, The Living Rose (*Florum*), & The Viaduct Fireball",
      "kind": "section",
      "file": "scenes/2006-09-01_the_hogwarts_express_expanded_journey.md",
      "language": "markdown",
      "lines": [259, 410],
      "signature": "",
      "doc": "Jake snapped the stem and handed the glowing iridescent flower to Saoirse...",
      "score": 0.0412,
      "matched": ["keyword", "vec:comment"],
      "ranks": {
        "keyword": {"rank": 1, "raw": 5.1204},
        "vec:comment": {"rank": 2, "raw": 0.8412}
      },
      "relations": {
        "links_to": {
          "count": 2,
          "items": ["wiki/Florum.md (wiki/Florum.md:1)", "wiki/Wyvern.md (wiki/Wyvern.md:1)"]
        },
        "linked_from": {
          "count": 1,
          "items": ["Act III: The Panic & The Cover-Up (scenes/2006-09-01_004_viaduct_blast.md:78)"]
        }
      }
    }
  ]
}
```

---

### `find_references`
Locates everything that references, imports, calls, links to (`linked_from`), or prose-mentions (`mentioned_in`) a symbol across the chosen index.

**Parameters:**
- `index` *(string, required)*: Registered index alias or indexed directory path.
- `symbol` *(string, required)*: Identifier, class name, method (`Class::method`), or section heading.

**Example Request:**
```json
{
  "name": "find_references",
  "arguments": {
    "index": "lore",
    "symbol": "Florum"
  }
}
```

**Example Response:**
```json
{
  "symbol": "wiki/spells.md::Florum",
  "kind": "section",
  "file": "wiki/spells.md",
  "line": 42,
  "linked_from": {
    "count": 2,
    "items": [
      "scenes/2006-09-01_the_hogwarts_express_expanded_journey.md:259",
      "scenes/2006-09-01_003_wand_show_and_tell_and_florum.md:92"
    ]
  },
  "referenced_by": {
    "count": 0,
    "items": []
  }
}
```

---

### `code_neighbors`
Walks callers, callees, wikilinks (`links_to`/`linked_from`), prose mentions (`mentions`/`mentioned_in`), record connections, and variable references transitively up to N hops.

**Parameters:**
- `index` *(string, required)*: Registered index alias or indexed directory path.
- `symbol` *(string, required)*: Function, class, method, or variable name.
- `direction` *(string, optional, default: "both")*: `"callers"`, `"callees"`, or `"both"`.
- `depth` *(integer, optional, default: 1)*: Traversal depth (1 to 4).

**Example Request:**
```json
{
  "name": "code_neighbors",
  "arguments": {
    "index": "engine",
    "symbol": "PlayerManager::add_player",
    "direction": "callers",
    "depth": 1
  }
}
```

**Example Response:**
```json
{
  "symbol": "engine/player_manager.py::PlayerManager::add_player",
  "file": "engine/player_manager.py",
  "line": 232,
  "other_matches": [],
  "callers": [
    {
      "name": "WorldEngine::initialize_characters",
      "file": "engine/engine.py",
      "line": 145
    },
    {
      "name": "register_routes",
      "file": "routes/player_ops.py",
      "line": 34
    }
  ]
}
```

---

### `file_outline`
Returns the structural skeleton of a file (classes, methods, functions, Markdown sections, PDF TOC) with exact line/page spans before reading code.

**Parameters:**
- `index` *(string, required)*: Registered index alias or indexed directory path.
- `path` *(string, required)*: Repo-relative file path.

**Example Request:**
```json
{
  "name": "file_outline",
  "arguments": {
    "index": "engine",
    "path": "engine/effect_handlers/memory.py"
  }
}
```

**Example Response:**
```json
{
  "file": "engine/effect_handlers/memory.py",
  "language": "python",
  "lines": 144,
  "items": [
    {"kind": "function", "name": "grant_memory", "lines": [22, 54], "signature": "def grant_memory(world, target_id, **kwargs)"},
    {"kind": "function", "name": "surface_memory", "lines": [56, 92], "signature": "def surface_memory(world, target_id, tags=None, keywords=None)"},
    {"kind": "function", "name": "suppress_memory", "lines": [94, 122], "signature": "def suppress_memory(world, target_id, duration=0)"},
    {"kind": "function", "name": "unblock_memory", "lines": [124, 138], "signature": "def unblock_memory(world, target_id)"}
  ]
}
```

---

### `get_code`
Reads exact numbered lines from disk (or 1-based page slices up to 20 pages per call for `.pdf` files).

**Parameters:**
- `index` *(string, required)*: Registered index alias or indexed directory path.
- `path` *(string, required)*: Repo-relative file path.
- `start` *(integer, required)*: First line (or page for PDF) to read (1-based).
- `end` *(integer, required)*: Last line (or page for PDF) to read.

**Example Request:**
```json
{
  "name": "get_code",
  "arguments": {
    "index": "engine",
    "path": "engine/effect_handlers/memory.py",
    "start": 22,
    "end": 35
  }
}
```

**Example Response:**
```json
{
  "path": "engine/effect_handlers/memory.py",
  "start": 22,
  "end": 35,
  "total": 144,
  "lines": [
    "def grant_memory(world, target_id, text, importance=5, memory_type='observation', tags=None, source='trigger'):",
    "    \"\"\"Adds a memory entry to a target player.\"\"\"",
    "    player = world.get_player(target_id)",
    "    if not player:",
    "        return False",
    "    if isinstance(tags, str):",
    "        tags = [t.strip() for t in tags.split(',') if t.strip()]",
    "    player.add_memory(text=text, tick=world.current_tick, importance=importance, memory_type=memory_type, tags=tags, source=source)",
    "    return True"
  ]
}
```

---

### `render_code_graph`
Renders an annotated Set-of-Mark (`#id`) dark-theme architecture diagram for multimodal vision models (Claude 3.7, GPT-4o, Gemini).

**Parameters:**
- `index` *(string, required)*: Registered index alias or indexed directory path.
- `symbol` *(string, required)*: Symbol name or `#node_id`.
- `depth` *(integer, optional, default: 1)*: Call graph depth.
- `expand` *(string, optional)*: Comma-separated list of `#id` values to expand in place on the canvas.
- `kinds` *(string, optional)*: Comma-separated edge filter (e.g. `"CALLS,IMPORTS"` or `"LINKS_TO,MENTIONS"`).
- `return_image` *(boolean, optional, default: false)*: If true, returns binary image payload; if false, returns local PNG file path.

**Example Request:**
```json
{
  "name": "render_code_graph",
  "arguments": {
    "index": "engine",
    "symbol": "PlayerManager",
    "depth": 1
  }
}
```

**Example Response:**
```json
{
  "index": "engine",
  "image_path": "C:/Users/Tommy/.gemini/antigravity/brain/.../graph_PlayerManager.png",
  "node_count": 8,
  "edge_count": 12,
  "roots": ["PlayerManager"],
  "tip": "Inspect the image to see visual badges (#1, #2). Call again with expand='1,2' to expand branches."
}
```

---

### `codesearch_stats`
Reports workspace index health, total files, AST nodes, relational edges, vector coverage, and active log path.

**Parameters:**
- `index` *(string, required)*: Registered index alias or indexed directory path.

**Example Request:**
```json
{
  "name": "codesearch_stats",
  "arguments": {
    "index": "lore"
  }
}
```

**Example Response:**
```json
{
  "index": "lore",
  "repo_root": "/path/to/lore",
  "files": 24955,
  "nodes": 202142,
  "edges": 48120,
  "files_by_language": {
    "markdown": 24910,
    "python": 35,
    "json": 10
  },
  "vecpacks": true,
  "status": "ready"
}
```

---

### `codesearch_logs`
Returns trailing lines from the rotating diagnostic log (stage timings, embedder timeouts/retries, vector pack loads, and stall watchdog stack traces).

**Parameters:**
- `lines` *(integer, optional, default: 80)*: Number of trailing lines (1 to 500).
- `index` *(string, optional)*: Target index alias/path when inspecting index-local logs (`cli`, `web`, `public_api`). Omit to read the active MCP server log.
- `component` *(string, optional, default: `"mcp"`)*: `"mcp"`, `"cli"`, `"web"`, or `"public_api"`.


---

### `refresh_index`
Incrementally re-scans modified files for a registered `index`, invalidates cached vector matrices, and optionally embeds/packs new text (failing soft if the embedder endpoint is offline).

**Parameters:**
- `index` *(string, required)*: Registered index alias or indexed repository path.
- `force` *(boolean, optional, default: false)*: Re-parse every file regardless of mtime/hash.
- `embed` *(boolean, optional, default: false)*: Also embed pending texts and refresh `.npy` packs.
- `embed_limit` *(integer | null, optional, default: 500)*: Cap new embeddings per call when `embed=true`.

```json
{
  "index": "codesearch",
  "force": false,
  "embed": false
}
```

---

## Agentic Memory Tools (`writable` Vault Indexes)

Register a dedicated writable Markdown vault (keeping code indexes read-only by default):

```bash
codesearch.bat registry add F:\AI\memory --name memory --writable --desc "Local Obsidian agent memory vault"
```

### `write_memory`
Create, overwrite, or append an Obsidian-compatible Markdown note (`YAML frontmatter`, `- [category]` observations, `## Relations` typed wikilinks) and incrementally re-index the touched file.

Repeated observation and relation entries are collapsed. When a generated filename would create a new dated copy of an identical note in the same folder, `create` reuses the existing dated note. Explicit filenames retain their existing behavior.

```json
{
  "index": "memory",
  "title": "Auth Architecture",
  "folder": "decisions",
  "tags": ["auth", "jwt"],
  "body": "## Context\nSwitched from long-lived JWTs to short-lived access tokens.",
  "observations": [{"category": "decision", "text": "Use short-lived access tokens."}],
  "relations": [{"type": "depends_on", "target": "2026-11-20-session-spec"}],
  "mode": "create"
}
```

### `supersede_memory`
Create a replacement note with `- supersedes [[old_stem]]` and atomically update the old note's frontmatter to `status: superseded` and `superseded_by: [[new_stem]]`, re-indexing both files immediately.

```json
{
  "index": "memory",
  "old_note": "2026-11-28-auth-architecture",
  "new_title": "OAuth2 Session Architecture",
  "reason": "Simpler token revocation",
  "observations": [{"category": "decision", "text": "Switch to opaque OAuth2 sessions."}]
}
```

### `remember`

Start with `{"index": "memory", "title": "Session retention policy", "folder": "decisions"}`. The default `preview` action returns up to 20 active candidates with their paths and matching text. `query` can supply a short claim when the title alone is too broad. Use `folder` to keep preview within a project or topic.

Choose `create` to save a distinct note, `reuse` to return an existing note's path, `append` to add new material, or `replace` when the new note supersedes the old one. The last three actions take the selected vault-relative path as `target`. Replacement links the new and superseded notes. A same-day title collision with different content gets its own filename.

### `maintain_memories`

Preview exact duplicates and stale candidates in a writable vault with `{"index": "memory", "stale_days": 90}`. The preview considers indexed Markdown notes with explicit `status: active`. Duplicate notes must be in the same folder with identical content and metadata apart from `created` and `updated`. Staleness uses file modification time. Review candidates before retiring them, since age alone says nothing about whether a memory is still correct.

To remove a reviewed note from default recent recall, call `maintain_memories` with its vault-relative Markdown path in `retire_path`. Optionally pass an existing active note in `replacement_path` to link the old note to the retained one. The old file stays in place with `status: superseded` and remains available with `include_superseded: true`.

Set `include_similar: true` to preview candidate pairs within the same folder. Each result includes paths and matching claims. The lexical comparison uses shared terms, negation, and differing numbers to flag possible conflicts for human review. `folder` scopes the preview to a subtree.

For selective pruning, copy the `path` and `revision` for each chosen note from `stale_candidates` into `retirements`. Each entry can also include `replacement_path`. Use the same `stale_days` as the preview. The tool returns a result per selection and sends changed or no-longer-stale notes back for review.

### `build_context`
Bundle a target note, its structured observations, and 1..4 hops of incoming/outgoing typed wikilink relations (`LINKS_TO`) plus optional inferred prose mentions (`MENTIONS`, prioritized after explicit links), excluding `status: superseded` notes by default.

```json
{
  "index": "memory",
  "target": "OAuth2 Session Architecture",
  "depth": 2,
  "compact": true,
  "include_superseded": false,
  "include_mentions": true
}
```

### `recent_memories`
Return recently updated active Markdown notes and matching observation bullets for cold-start session recall.

```json
{
  "index": "memory",
  "days": 7,
  "category": "decision",
  "limit": 20,
  "include_superseded": false
}
```
