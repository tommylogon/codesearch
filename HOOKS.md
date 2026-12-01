# Agent Lifecycle Hooks & Dynamic Memory Vaults

`codesearch` pairs with agent lifecycle hooks to enforce research-before-edit discipline, automatic memory recall and persistence (SIM-style), and story-writing continuity across multiple AI coding agents.

---

## 1. The Four Core Hooks

| Hook | Trigger | What It Does |
| :--- | :--- | :--- |
| **`research-gate`** | `PreToolUse` / `PostToolUse` | Blocks workspace file edits until `codesearch` (and `taskweave` when configured) have been consulted in the current session. Exempts agent config folders (`.gemini/`, `.codex/`, `.claude/`, `.cursor/`, `.opencode/`, `.kilo/`), `.codesearchignore`, and `.bat` files. |
| **`memory-loop`** | `PreInvocation` / `UserPromptSubmit`, `PostToolUse`, `Stop` | Injects a memory-recall reminder (`recent_memories` / `search_code`) at turn start, tracks `write_memory` / `supersede_memory` calls, and prompts once on `Stop` to ALWAYS save a concise SIM-style memory summarizing changes, ideas/thoughts, or open questions (guarded against loops). |
| **`story-guard`** | `PreToolUse`, `PostToolUse`, `Stop` | Activates for files under `Documents/Books/`. Requires a `codesearch` lore/continuity lookup before editing, strips or blocks emdashes (`U+2014`) in story prose, and prompts a structured scene-delta memory on `Stop`. |
| **`taskweave-guard`** | `PreToolUse`, `PostToolUse`, `Stop` | Dynamically detects TaskWeave task `.json` files (by walking up for `taskweave.yaml`) and blocks direct edits, redirects legacy `move_task` (`inprogress`/`done`/`todo`) to atomic `start_task`/`complete_task`/`release_task`, and prompts on `Stop` if a started task has no progress/completion/release logged yet. |

---

## 2. Dynamic Memory Vault Routing (Zero Hardcoding)

By default, all project and coding memories are written to your global `memory` index (`writable: true` in `~/.codesearch/indexes.json`).

To prevent fictional story memories or isolated project notes from mixing into your global vault, the hooks use a **dynamic writable-index resolver** (`memory_resolver.py` in Python, `resolveMemoryIndex()` in JS):

1. Reads `~/.codesearch/indexes.json` at runtime.
2. Finds every index marked `"writable": true` (excluding the fallback `"memory"`).
3. Computes each vault's owner root: if the index path ends in `_memory` or `memory` (e.g. `Documents/Books/millwood/_memory`), its owner root is the parent folder (`Documents/Books/millwood`).
4. Matches the active workspace or target file path against all writable vaults and picks the **longest (most specific) match**.
5. If no project-specific writable vault matches, it falls back to `index='memory'`.

Both **recall** (`PreInvocation` / `UserPromptSubmit`) and **saving** (`Stop`) automatically route to the resolved index.

For a manual remember request, start with the read-only `codesearch/remember` preview in the resolved vault. Choose `append` for a matching active note, `replace` for an explicit supersession, or `create` for distinct material. The Codex Stop hook can use the same preview before saving its summary.

### Adding a New Isolated Vault (Any Future Story or Project)

No hook edits are required. Just create the folder and register it as writable in `~/.codesearch/indexes.json` (or via `codesearch registry add <path> --name <alias> --writable`):

```json
"millwood-memory": {
  "path": "C:\\Users\\Tommy\\Documents\\Books\\millwood\\_memory",
  "description": "Writable agent memory vault for Millwood story continuity and scene deltas",
  "writable": true
}
```

From that point on, any agent working inside `Documents/Books/millwood` automatically recalls from and writes to `millwood-memory`, while coding workspaces continue using `memory`.

---

## 3. Cross-Agent Setup

All CLI-hook agents share one Python engine and resolver, while plugin-based agents run a lightweight JS equivalent.

| Agent | Config / Plugin Path | Engine | Notes |
| :--- | :--- | :--- | :--- |
| **Antigravity** | `~/.gemini/config/hooks.json` | `research_gate.py`, `memory_loop.py`, `story_guard.py` + `memory_resolver.py` | Native `PreInvocation`, `PreToolUse` (`overwrite` emdash stripping), `PostToolUse`, `Stop`. |
| **Codex** | `~/.codex/hooks.json` | `universal_hooks.py` + `memory_resolver.py` | Uses exit code `2` + `stderr` to block. Approve hooks once via `/hooks`. |
| **Claude Code** | `~/.claude/settings.json` | `universal_hooks.py` + `memory_resolver.py` | Runs alongside existing hooks (e.g. `autoswarm`). |
| **Cursor** | `~/.cursor/hooks.json` | `universal_hooks.py` + `memory_resolver.py` | Uses JSON `permission: "deny"` / `followup_message` responses. |
| **Kilo** | `~/.config/kilo/plugins/sim-hooks.js` | Built-in JS plugin (`resolveMemoryIndex`) | Uses `tool.execute.before/after`, `chat.message`, `experimental.chat.system.transform`, and `session.idle` (guarded against `session.error` and self-prompt loops). |
| **OpenCode** | `~/.config/opencode/plugins/sim-hooks.js` | OpenCode v2 plugin API (`{ id, setup(ctx) }`) | OpenCode v2.3+ requires the `{ id, setup(ctx) }` plugin shape rather than legacy `{ id, server }` hooks. |
