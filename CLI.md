# codesearch CLI User Guide

Complete command-line reference for `codesearch` (`codesearch.bat` on Windows or `python -m codesearch`).

## Invocation & Global Flags

```powershell
# Windows headless wrapper (no pause, no sidecar auto-boot)
F:\AI\codesearch\codesearch.bat [-r <repo_root>] [--db <db_path>] <command> [options]

# Direct Python module invocation
python -m codesearch [-r <repo_root>] [--db <db_path>] <command> [options]
```

Global flags must appear **before** the subcommand:

| Flag | Description |
| :--- | :--- |
| `-r, --root <dir>` | Target repository directory (defaults to `CODESEARCH_ROOT` or current working directory). |
| `--db <path>` | Override SQLite database path (defaults to `<root>/.codesearch/codesearch.db`). |

> **Tip:** `search` is the default command. Running `codesearch.bat -r F:\AI\codesearch "write_memory"` automatically dispatches to `search`.

---

## 1. Indexing & Embeddings

### `index`
Incrementally scan, hash, parse changed files, resolve graph edges, and optionally embed new text.

A `.codesearchignore` file at the index root applies Git-style ignore rules to index refreshes. For example, `/vendor/` skips a root-level dependency tree. Git's own ignore files have no effect on CodeSearch, so generated media can remain searchable.

```powershell
codesearch.bat -r F:\AI\codesearch index [--all] [--force] [--embed | --no-embed] [--embed-limit N] [--images]
```

Key flags:
- `--all`: Refresh and index all registered indexes from the local registry (deduplicated by resolved path; launches `--llama` once for the batch).
- `--force`: Re-parse every file regardless of `mtime` / content hash.
- `--embed` / `--no-embed`: Run text embedding after indexing (default: on).
- `--embed-limit N`: Embed at most `N` new texts.
- `--images`: Also embed image files via the multimodal image sidecar.
- `--llama [preset_or_gguf]`, `--parallel N`, `--model ID`, `--endpoint URL`, `--workers N`, `--batch N`: Embedding runtime overrides.

### `embed`
Embed pending/uncached `node_parts` into `vec_cache` and rebuild `.npy` vector packs.

```powershell
codesearch.bat -r F:\AI\codesearch embed [--limit N] [--path <prefix>] [--images] [--prune-stale]
```

Key flags:
- `--prune-stale`: Delete orphaned `vec_cache` rows from inactive embedding models before embedding.
- `--path <prefix>`: Prioritize embedding files under a repo-relative prefix first.
- Supports the same `--llama`, `--parallel`, `--model`, `--endpoint`, `--workers`, and `--batch` flags as `index`.

### `pack`
Build contiguous `.npy` vector packs under `.codesearch/vecpacks/` for fast cold search loads.

```powershell
codesearch.bat -r F:\AI\codesearch pack [--part <part>] [--model <id>]
```

### `stats`
Print JSON index health: file/node/edge counts, breakdown by kind and language, active-model vector coverage %, stale-model warnings, DB path, and log file path.

```powershell
codesearch.bat -r F:\AI\codesearch stats
```

---

## 2. Search & Code/Doc Navigation

### `search` *(default subcommand)*
Hybrid FTS5 BM25 + 4-part semantic RRF search with boolean filters, path globs, date bounds, and optional stage-2 reranking.

CLI `search` queries one database selected by `-r` or `--db`. Without either flag it uses the database for `CODESEARCH_ROOT` or the current directory. For one ranked search across all registered indexes, use [MCP `search_code` with `index` omitted](MCP.md#search_code).

```powershell
codesearch.bat -r F:\AI\codesearch search "authentication flow" --path "src/*.py" --not-path "tests/" --must token --should jwt --not mock -n 10
```

Key flags:
- `-n, --limit N`: Maximum results to return (default `10`).
- `--part <part>`: Restrict to one vector space: `filename`, `function_name`, `function` (signatures + full bodies), `comment` (docstrings/prose/observations), or `image`.
- `--image`: Shorthand for `--part image`.
- `--kind <kind>` *(repeatable)*: `file`, `class`, `function` (`fn`/`func`), `method`, `variable` (`var`), `comment`, `section` (`doc`), `observation` (`obs`), `block`, `element`, `record`, `tag`.
- `--lang <lang>` *(repeatable)*: `python`, `typescript`, `javascript`, `markdown`, `json`, `csv`, `html`, `text`, `pdf`, `image`.
- `--path <prefix_or_glob>`: Repo-relative prefix or glob (`engine/`, `src/*.py`).
- `--not-path <prefix_or_glob>` *(repeatable)*: Exclude repo-relative paths or globs (`tests/`, `*.test.ts`).
- `--must <term>` *(repeatable)*: Required AND terms.
- `--should <term>` *(repeatable)*: Optional OR boost terms (put synonym bags here).
- `--not <term>` *(repeatable)*: Excluded NOT terms (filtered from both keyword and semantic hits).
- `--rerank` / `--no-rerank`: Enable or disable optional stage-2 cross-encoder reranking.
- `--after <date>` / `--before <date>`: Filter by file modification time (`YYYY-MM-DD`, ISO datetime, or Unix epoch).
- `--any`: Match any query word (OR) instead of all (AND).
- `--strict`: Keyword matches only (vectors only re-rank; disables quorum/OR relaxation).
- `--no-semantic` / `--no-keyword`: Disable one retrieval branch.
- `--full` / `--preview N`: Control docstring lines printed per result (default `4`).
- `--model <id>` / `--endpoint <url>`: Runtime embedding overrides.
- `--json`: Emit raw JSON payload.

### `callers` / `callees` / `refs`
Inspect resolved code graph edges for a symbol:

```powershell
codesearch.bat -r F:\AI\codesearch callers index_files
codesearch.bat -r F:\AI\codesearch callees write_memory
codesearch.bat -r F:\AI\codesearch refs PART_FTS_COLUMNS
```

### `outline`
Print the structural skeleton of one indexed file (classes, functions, variables, Markdown headings, observations, PDF sections) with line or page numbers. Supports leading `./`, case-insensitive paths, and unique basename matches.

```powershell
codesearch.bat -r F:\AI\codesearch outline src/codesearch/memory.py [--comments]
```

### `inspect`
Dump every indexed node, embedded vector part text, FTS words, resolved edge, and raw ref for one file (or omit `<path>` for the whole index).

```powershell
codesearch.bat -r F:\AI\codesearch inspect src/codesearch/reranker.py [--json]
```

### `render`
Render a Set-of-Mark (`#id`) dark-theme subgraph PNG around a symbol or `#node_id` for vision agents or human inspection.

```powershell
codesearch.bat -r F:\AI\codesearch render write_memory --depth 1 --expand "#12,#34" --kinds "CALLS,LINKS_TO" --out graph.png [--json]
```

---

## 3. Multi-Index Registry Management

Manage named indexes persisted in `~/.codesearch/indexes.json` (or `CODESEARCH_REGISTRY`).

| Command | Usage | Description |
| :--- | :--- | :--- |
| `registry list` | `codesearch.bat registry list` | List all registered/discovered indexes (`ready`, `writable`, `db_mb`, `vecpacks`). |
| `registry add` | `codesearch.bat registry add F:\AI\memory --name memory --writable --desc "Agent memory vault"` | Register a repository or writable Markdown vault. Use `--writable` only for dedicated memory vaults; code indexes stay read-only by default (`--read-only` resets it). |
| `registry scan` | `codesearch.bat registry scan F:\AI --depth 2` | Discover `.codesearch/codesearch.db` folders up to `--depth` and register them. |
| `registry remove` | `codesearch.bat registry remove memory` | Unregister an index by alias or path (does not delete files on disk). |

---

## 4. Servers & Sidecars

| Command | Usage | Description |
| :--- | :--- | :--- |
| `serve` | `codesearch.bat -r <repo> serve --port 5002 --bg-index [--no-embed]` | Launch the local Flask Web UI and visual graph workbench. |
| `mcp` | `codesearch.bat mcp [--index name=path]` | Run the FastMCP `stdio` server for AI agents (see [MCP.md](MCP.md)). |
| `image-server` | `codesearch.bat image-server --port 1235` | Start the multimodal image embedding sidecar (`embeddinggemma-2`). |
| `embed-server` | `codesearch.bat embed-server --model qwen3-0.6b --port 1236 [--parallel N]` | Start a local parallel `llama-server` text embedding server. |
