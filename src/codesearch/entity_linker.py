"""Closed-vocabulary heuristic entity linker for Markdown and prose vaults.

Builds a canonical entity lexicon from existing dossier/wiki files (YAML frontmatter
`title` and `aliases`, first `# H1` heading, `profile.md`/`index.md` parent directory,
and filename stem) plus unambiguous capitalized first names for characters.

Matches prose sections in a single O(words) pass using a pure-Python word-token Trie
(zero external dependencies) with case-sensitive single-word matching and contextual
adjacency tie-breaking for names that collide with common English words. Pure codebases
produce an empty lexicon and skip the pass with zero overhead.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import posixpath
import re
import sqlite3

from . import config
from .parsers import md_parser

# --------------------------------------------------------------------------- vocabulary rules

ENTITY_DIR_SEGMENTS = frozenset({
    "characters", "character", "wiki", "lore", "world",
    "locations", "location", "places", "place",
    "factions", "faction", "orgs", "organizations",
    "items", "item", "people", "person", "entities", "entity",
    "npcs", "npc", "spells", "creatures", "bestiary",
})

CHARACTER_DIR_SEGMENTS = frozenset({
    "characters", "character", "people", "person", "npcs", "npc",
})

ENTITY_FRONTMATTER_TYPES = frozenset({
    "character", "person", "npc", "location", "place",
    "faction", "organization", "org", "item", "artifact",
    "prop", "spell", "creature", "concept", "entity",
})

CHARACTER_FRONTMATTER_TYPES = frozenset({
    "character", "person", "npc",
})

NON_ENTITY_DIR_SEGMENTS = frozenset({
    "scenes", "scene", "chapters", "chapter", "drafts", "draft",
    "tasks", "dev_tasks", "archive", "archives", "templates", "template",
    "_memory", "memory", "logs", "exports", "research", "tests",
    "docs", "doc",
})

META_STEMS = frozenset({
    "readme", "agents", "claude", "gemini", "index", "_index",
    "todo", "changelog", "notes", "summary", "overview", "timeline",
    "side_characters", "minor_characters", "characters", "locations",
    "items", "factions", "beliefs_assumptions_questions", "cast",
    "glossary", "world_bible", "master_index", "character_list",
    "character_sheet", "template", "wardrobe", "schedule", "inventory",
    "relationships", "memories", "history", "backstory", "scratch",
})

META_SUBSTRINGS = (
    "character index",
    "character guide",
    "character handbook",
    "character vault",
    "character test",
    "list of ",
    "index of ",
    "disambiguation",
    "(film)",
    "(book)",
    "(video game)",
    "(soundtrack)",
    "(real-world)",
    "(trading card)",
    "(chocolate frog card)",
    "(gba)",
    "(wrock band)",
    "(chapter)",
    "past mapping interview",
    "interview",
)

# Only strip parenthetical suffixes that explicitly denote an in-world lore entity type,
# never arbitrary disambiguators like "(occupation)", "(constellation)", or "(Trading Card)".
_LORE_PAREN_SUFFIX_RE = re.compile(
    r"\s*\((?:spell|potion|charm|curse|creature|character|person|location|place|item|artifact|faction|organization)\)\s*$",
    re.IGNORECASE,
)
_NUMERIC_LEADING_RE = re.compile(r"^\d")

# Words that must never trigger a standalone single-word mention match.
HARD_STOPWORDS = frozenset({
    # Function words, pronouns, determiners, common sentence-starters
    "the", "and", "but", "for", "not", "you", "all", "can", "her", "was",
    "one", "our", "out", "are", "has", "his", "how", "its", "new",
    "now", "old", "see", "way", "who", "did", "got", "let", "say", "she",
    "too", "use", "just", "then", "than", "them", "been", "have", "many",
    "some", "time", "very", "when", "come", "could", "make", "like", "back",
    "only", "long", "much", "after", "also", "made", "well", "before",
    "should", "still", "great", "while", "never", "where", "might", "every",
    "under", "right", "place", "think", "again", "small", "found", "those",
    "between", "thought", "looked", "seemed", "would", "there", "their",
    "about", "which", "other", "first", "being", "here", "with", "what",
    "this", "that", "from", "will", "more", "said", "each", "tell", "does",
    "three", "want", "into", "your", "know", "take", "over", "such", "look",
    "last", "point", "feel", "high", "left", "name", "good", "gave", "most",
    "away", "another", "need", "both", "nothing", "something", "everything",
    "anything", "everyone", "someone", "because", "through", "though",
    "really", "always", "yeah", "okay", "sure", "wait", "stop", "please",
    "sorry", "thank", "thanks", "hello", "goodbye", "maybe", "perhaps",
    "however", "meanwhile", "suddenly", "finally", "already", "almost",
    "enough", "without", "within", "around", "across", "behind", "beside",
    "beyond", "inside", "outside", "above", "below", "against", "during",
    "since", "until", "unless", "whether", "either", "neither", "nobody",
    "anybody", "everybody", "somebody", "himself", "herself", "itself",
    "themselves", "myself", "yourself", "ourselves",
    # Structural / doc / generic titles & roles
    "book", "books", "chapter", "chapters", "scene", "scenes", "part", "parts",
    "page", "pages", "section", "note", "notes", "index", "guide", "list",
    "profile", "character", "characters", "person", "people", "human", "humans",
    "man", "men", "woman", "women", "boy", "boys", "girl", "girls", "child",
    "children", "kid", "kids", "teen", "adult", "student", "students",
    "teacher", "teachers", "friend", "friends", "enemy", "enemies", "family",
    "mother", "father", "mom", "dad", "sister", "brother", "aunt", "uncle",
    "cousin", "grandpa", "grandma", "husband", "wife", "son", "daughter",
    "sir", "madam", "lord", "lady", "king", "queen", "prince", "princess",
    "duke", "baron", "master", "mistress", "professor", "doctor", "captain",
    "general", "major", "officer", "chief", "warden", "elder", "saint",
    "mister", "miss", "mrs",
    # Common fiction / world nouns & colors & calendar words
    "house", "room", "hall", "school", "class", "year", "years", "day", "days",
    "night", "nights", "morning", "evening", "afternoon", "midnight", "noon",
    "week", "month", "today", "tomorrow", "yesterday", "world", "earth",
    "life", "death", "war", "peace", "love", "hate", "fear", "truth", "secret",
    "plan", "dream", "memory", "story", "history", "future", "past", "present",
    "magic", "spell", "spells", "wand", "wands", "potion", "potions", "curse",
    "charm", "hex", "jinx", "wizard", "witch", "muggle", "ghost", "spirit",
    "owl", "cat", "dog", "rat", "toad", "bird", "horse", "snake", "dragon",
    "fire", "water", "wind", "air", "light", "dark", "darkness", "blood",
    "bone", "stone", "gold", "silver", "iron", "steel", "wood", "glass", "paper",
    "pen", "ink", "key", "keys", "door", "doors", "window", "table", "chair",
    "bed", "floor", "wall", "walls", "roof", "stairs", "tree", "trees",
    "forest", "woods", "lake", "river", "sea", "ocean", "mountain", "hill",
    "road", "street", "path", "bridge", "gate", "tower", "castle", "palace",
    "village", "town", "city", "park", "garden", "yard", "field", "shop",
    "store", "market", "inn", "tavern", "pub", "bar", "cafe", "office",
    "ministry", "department", "council", "court", "order", "guild", "clan",
    "army", "guard", "team", "club", "band", "group", "train", "car", "bus",
    "truck", "ship", "boat", "phone", "music", "song", "game", "party",
    "letter", "ring", "box", "bag", "trunk", "pocket", "cup", "bottle",
    "food", "bread", "tea", "coffee", "wine", "beer", "coat", "cloak", "robe",
    "hat", "shoes", "boots", "hand", "hands", "eyes", "head", "face", "voice",
    "heart", "mind", "soul", "body", "hair", "arm", "leg", "smile", "laugh",
    "north", "south", "east", "west", "second", "third", "fourth", "fifth",
    "black", "white", "red", "blue", "green", "yellow", "brown", "grey", "gray",
    "pink", "purple", "orange", "crimson", "golden", "pale", "bright",
    "true", "false", "real", "open", "close", "free", "full", "empty", "dead",
    "alive", "cold", "warm", "hot", "soft", "hard", "fast", "slow", "quiet",
    "loud", "deep", "short", "tall", "wide", "thin", "thick", "clean", "dirty",
    "test", "draft", "final", "none", "null", "unknown", "other", "misc",
    "shadow", "sun", "moon", "star", "sky", "rain", "snow", "frost", "storm",
    "spark", "blaze", "ember", "mark", "row", "cross", "bell", "marsh",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "july", "september", "october", "november", "december",
    "spring", "fall",
    "english", "british", "american", "french", "german", "spanish", "italian",
    "latin", "greek", "irish", "scottish", "welsh", "chinese", "japanese", "russian",
})

# Capitalized single-word given names that collide with common English words and
# therefore require direct contextual adjacency (verb, personal possessive, or vocative).
# Strictly disjoint from HARD_STOPWORDS.
CONTEXT_REQUIRED_WORDS = frozenset({
    "may", "june", "april", "august", "summer", "autumn", "winter", "dawn", "eve",
    "rose", "lily", "iris", "violet", "hazel", "ivy", "jade", "ruby", "pearl",
    "amber", "ash", "willow", "sage", "brook", "grace", "hope",
    "faith", "joy", "mercy", "charity", "patience", "prudence", "verity",
    "harmony", "melody", "destiny", "penny", "crystal", "angel", "raven",
    "robin", "wren", "finch", "jay", "fox", "wolf", "bear", "buck", "colt",
    "drake", "hawk", "scarlet", "scarlett", "sterling",
    "hunter", "chase", "mason", "carter", "parker", "cooper", "miller",
    "walker", "foster", "taylor", "baker", "cook", "smith", "grant", "reed",
    "dean", "wade", "cole", "drew", "clay", "flint", "cliff", "glenn", "dale",
    "heath", "lane", "chance", "pierce", "lance", "miles", "frank",
    "bill", "bob", "rob", "pat", "ray", "art", "max", "leo", "vic", "kit",
    "sue", "dot", "flo",
}) - HARD_STOPWORDS

# Compact contextual adjacency signals adapted from Lumiverse entity-extractor.ts.
_CHAR_VERBS = (
    "said|spoke|whispered|murmured|muttered|asked|replied|answered|shouted|yelled|"
    "snapped|laughed|chuckled|grinned|smiled|frowned|sighed|cried|gasped|groaned|"
    "walked|stood|sat|ran|stepped|turned|looked|glanced|stared|gazed|nodded|shook|"
    "shrugged|leaned|paused|hesitated|blinked|waved|winced|shivered|flinched|"
    "grabbed|handed|gave|held|dropped|pulled|pushed|pointed|called|told|watched|"
    "knew|thought|felt|wanted|needed|tried"
)
_INTERACTION_VERBS = (
    "ask|asked|tell|told|show|showed|give|gave|hand|handed|thank|thanked|"
    "greet|greeted|hug|hugged|kiss|kissed|punch|punched|grab|grabbed|help|helped|"
    "watch|watched|spot|spotted|follow|followed|call|called|text|texted|warn|warned|"
    "trust|trusted|blame|blamed|find|found|meet|met|saw|see"
)
_PERSONAL_POSSESSIVE_NOUNS = frozenset({
    "eye", "eyes", "ear", "ears", "voice", "hand", "hands", "finger", "fingers",
    "arm", "arms", "leg", "legs", "face", "lip", "lips", "mouth", "jaw", "brow",
    "hair", "head", "shoulder", "shoulders", "chest", "back", "heart", "gaze",
    "smile", "grin", "frown", "expression", "tone", "breath", "word", "words",
    "thought", "thoughts", "mind", "name", "attention", "hint", "note", "phone",
    "bag", "backpack", "locker", "room", "house", "car", "mom", "dad", "mother",
    "father", "sister", "brother", "friend", "friends", "family", "jacket", "shirt",
    "wand", "trunk", "owl", "scarf", "book", "notebook", "diary",
    "had", "been", "gone", "got", "done", "always", "never", "already", "just",
})
_PREPOSITIONS = frozenset({
    "from", "in", "at", "to", "toward", "through", "across", "near", "by", "of",
    "into", "onto", "within", "beyond", "outside", "inside", "between", "around",
    "along", "past", "over", "under", "above", "below",
})

_AFTER_VERB_RE = re.compile(rf"^\s+(?:{_CHAR_VERBS})\b", re.IGNORECASE)
_BEFORE_SPEECH_RE = re.compile(rf"\b(?:{_CHAR_VERBS}|{_INTERACTION_VERBS})\s+$", re.IGNORECASE)
_BEFORE_TO_RE = re.compile(r"\b(?:talk|speak|spoke|listen|whisper|shout|wave|nod|smile|glare)(?:s|ed|ing)?\s+(?:to|at)\s+$", re.IGNORECASE)
_AFTER_POSSESSIVE_RE = re.compile(r"^['’]s\s+([A-Za-z]+)")
_AFTER_COORD_RE = re.compile(r"^\s+and\s+(?:I|me|we|he|she|they|[A-Z][a-z]+)\b")
_BEFORE_WORD_RE = re.compile(r"([A-Za-z]+)\s+$")
_VOCATIVE_BEFORE_RE = re.compile(r'(?:,|[.!?]\s+|["“])\s*$')
_VOCATIVE_AFTER_RE = re.compile(
    r"^\s*,\s*(?:I|we|you|he|she|they|it|what|where|how|why|do|don't|please|listen|look|stop|wait|help|come|go|tell|no|yes)\b",
    re.IGNORECASE,
)

# Single-pass word tokenizer (keeps apostrophe possessives intact for lookup).
_WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*")
_POSSESSIVE_SUFFIX_RE = re.compile(r"(?:['’]s|['’])$")
_KEY_NORM_RE = re.compile(r"[^a-z0-9]+")
_PAREN_SUFFIX_RE = re.compile(r"\s*\([^)]{1,60}\)\s*$")

_MATCH_PRIORITY = {"exact": 3, "alias": 2, "first_name": 1}
MAX_PHRASE_TOKENS = 5


# --------------------------------------------------------------------------- data structures

@dataclass(frozen=True)
class LexiconEntry:
    """Resolved target files and matching policy for one surface phrase."""

    file_ids: tuple[int, ...]
    match_kind: str        # "exact" | "alias" | "first_name"
    case_sensitive: bool
    needs_context: bool = False
    canonical_key: str = ""


@dataclass(frozen=True)
class EntityMatch:
    """One deduplicated entity mention discovered in prose."""

    target_file_ids: tuple[int, ...]
    matched_text: str
    match_kind: str
    canonical_key: str


@dataclass
class EntityLexicon:
    """Closed-vocabulary entity index and compiled word-token Tries."""

    # Normalized phrase -> target file_ids (reusable by qualifier='entity' resolution)
    exact_lookup: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # file_id -> canonical key of that entity file (prevents sibling dossier self-mentions)
    file_canonical_key: dict[int, str] = field(default_factory=dict)
    # Case-insensitive multi-word trie: token_lower -> child dict; None key -> LexiconEntry
    trie_ci: dict = field(default_factory=dict)
    # Case-sensitive single-word trie: exact_token -> LexiconEntry
    single_cs: dict[str, LexiconEntry] = field(default_factory=dict)
    # Count of indexed entity files
    entity_file_count: int = 0
    # Count of unique surface keys compiled into matching structures
    phrase_count: int = 0

    @property
    def is_empty(self) -> bool:
        return self.entity_file_count == 0 or (not self.trie_ci and not self.single_cs)


# --------------------------------------------------------------------------- helpers

def normalize_entity_key(text: str) -> str:
    """Normalize an entity name for lookup ('Jake_Halloway' -> 'jake halloway')."""
    return _KEY_NORM_RE.sub(" ", (text or "").lower()).strip()


def _tokenize_phrase(text: str) -> list[str]:
    """Split a surface phrase into clean word tokens, stripping trailing possessives."""
    out: list[str] = []
    for m in _WORD_TOKEN_RE.finditer(text or ""):
        tok = _POSSESSIVE_SUFFIX_RE.sub("", m.group(0)).strip("-")
        if tok:
            out.append(tok)
    return out


def _alpha_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


def _is_meta_file(rel_path: str, stem_low: str, title_low: str) -> bool:
    if stem_low in META_STEMS or _NUMERIC_LEADING_RE.match(stem_low):
        return True
    norm_stem = normalize_entity_key(stem_low)
    norm_title = normalize_entity_key(title_low)
    rel_low = rel_path.lower()
    for sub in META_SUBSTRINGS:
        if sub in norm_stem or sub in norm_title or sub in rel_low:
            return True
    return False


def _classify_markdown_file(
    rel_path: str,
    fm_meta: dict[str, object],
) -> tuple[bool, bool, str]:
    """Return (is_entity_file, is_character_entity, default_surface_name).

    Enforces strict eligibility so pure codebases, scene files, and auxiliary
    subfiles (like characters/kyrie_johansen/wardrobe.md) are excluded.
    """
    rel_low = rel_path.replace("\\", "/").lower()
    parts = [p for p in rel_low.split("/") if p]
    if not parts:
        return False, False, ""

    dir_parts = parts[:-1]
    filename = parts[-1]
    stem = posixpath.splitext(filename)[0]
    raw_parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    raw_stem = posixpath.splitext(raw_parts[-1])[0]

    # Never treat files inside scene/draft/task/archive/memory folders as canonical entities
    # unless they explicitly declare an entity frontmatter `type:` or `aliases:`.
    fm_type = str(fm_meta.get("type") or "").strip().lower()
    raw_aliases = fm_meta.get("aliases")
    has_fm_aliases = bool(
        (isinstance(raw_aliases, list) and any(str(a).strip() for a in raw_aliases))
        or (isinstance(raw_aliases, str) and raw_aliases.strip())
    )
    has_entity_fm = (fm_type in ENTITY_FRONTMATTER_TYPES) or has_fm_aliases

    if any(seg in NON_ENTITY_DIR_SEGMENTS for seg in dir_parts) and not has_entity_fm:
        return False, False, ""

    entity_dir_idx = -1
    for i, seg in enumerate(dir_parts):
        if seg in ENTITY_DIR_SEGMENTS:
            entity_dir_idx = i
            break

    in_entity_dir = entity_dir_idx >= 0
    if not in_entity_dir and not has_entity_fm:
        return False, False, ""

    in_char_dir = any(seg in CHARACTER_DIR_SEGMENTS for seg in dir_parts)
    is_char = in_char_dir or (fm_type in CHARACTER_FRONTMATTER_TYPES)

    # Subfolder handling: inside characters/<slug>/, only profile.md, index.md, readme.md,
    # or <slug>.md (or files with explicit entity frontmatter) represent the canonical entity.
    # Auxiliary files like characters/kyrie_johansen/wardrobe.md are excluded.
    if in_entity_dir and len(dir_parts) > entity_dir_idx + 1:
        parent_raw = raw_parts[-2]
        parent_key = normalize_entity_key(parent_raw)
        stem_key = normalize_entity_key(stem)
        if stem in ("profile", "index", "readme"):
            return True, is_char, parent_raw
        if stem_key == parent_key:
            return True, is_char, raw_stem
        if in_char_dir and not has_entity_fm:
            return False, False, ""

    if stem in ("profile", "index", "readme"):
        if len(raw_parts) >= 2 and has_entity_fm:
            return True, is_char, raw_parts[-2]
        return False, False, ""

    return True, is_char, raw_stem


def _parse_aliases(fm_meta: dict[str, object]) -> list[str]:
    raw = fm_meta.get("aliases")
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    if isinstance(raw, str) and raw.strip():
        return [part.strip() for part in raw.split(",") if part.strip()]
    return []


def _format_title_case_token(token: str) -> str:
    """Return canonical capitalized form for single-word matching."""
    if not token:
        return ""
    if any(ch.isupper() for ch in token):
        return token
    return token[0].upper() + token[1:]


def has_character_context(text: str, start: int, end: int) -> bool:
    """Check tight local adjacency (+/-35 chars) for character-mention signals."""
    before = text[max(0, start - 35):start]
    after = text[end:min(len(text), end + 35)]

    # 1. Name followed by speech/action verb (guarded against preceding preposition).
    if _AFTER_VERB_RE.match(after):
        m_prev = _BEFORE_WORD_RE.search(before)
        prev_word = m_prev.group(1).lower() if m_prev else ""
        if prev_word not in _PREPOSITIONS:
            return True

    # 2. Speech or interaction verb immediately before name ("told Violet", "said May").
    if _BEFORE_SPEECH_RE.search(before) or _BEFORE_TO_RE.search(before):
        return True

    # 3. Possessive followed by a personal/body/agency noun ("Violet's hint", "May's eyes").
    m_poss = _AFTER_POSSESSIVE_RE.match(after)
    if m_poss and m_poss.group(1).lower() in _PERSONAL_POSSESSIVE_NOUNS:
        return True

    # 4. Coordinated agent ("Violet and I", "May and Sammy").
    if _AFTER_COORD_RE.match(after):
        return True

    # 5. Tight vocative (", May, listen" or '"May, wait').
    if _VOCATIVE_BEFORE_RE.search(before) and _VOCATIVE_AFTER_RE.match(after):
        return True

    return False


# --------------------------------------------------------------------------- lexicon builder

def _trie_insert(trie: dict, tokens: tuple[str, ...], entry: LexiconEntry) -> None:
    node = trie
    for tok in tokens:
        nxt = node.get(tok)
        if nxt is None:
            nxt = {}
            node[tok] = nxt
        node = nxt
    existing: LexiconEntry | None = node.get(None)
    if existing is None or _MATCH_PRIORITY[entry.match_kind] > _MATCH_PRIORITY[existing.match_kind]:
        node[None] = entry


def _fetch_file_frontmatter(conn: sqlite3.Connection, md_file_ids: list[int]) -> dict[int, str]:
    """Fetch frontmatter docstrings ONLY for markdown file nodes via idx_nodes_file."""
    fm_by_file: dict[int, str] = {}
    if not md_file_ids:
        return fm_by_file
    for i in range(0, len(md_file_ids), 500):
        chunk = md_file_ids[i:i + 500]
        ph = ",".join("?" * len(chunk))
        for r in conn.execute(
            f"SELECT file_id, docstring FROM nodes WHERE file_id IN ({ph}) AND kind = 'file' AND docstring != ''",
            chunk,
        ):
            fm_by_file[int(r["file_id"])] = str(r["docstring"])
    return fm_by_file


def _fetch_first_h1(conn: sqlite3.Connection, target_file_ids: list[int]) -> dict[int, str]:
    """Fetch first H1 heading ONLY for candidate entity files via idx_nodes_file."""
    first_h1: dict[int, str] = {}
    if not target_file_ids:
        return first_h1
    for i in range(0, len(target_file_ids), 500):
        chunk = target_file_ids[i:i + 500]
        ph = ",".join("?" * len(chunk))
        for r in conn.execute(
            f"SELECT file_id, name FROM nodes WHERE file_id IN ({ph}) "
            "AND kind = 'section' AND signature LIKE '# %' ORDER BY file_id, line_start",
            chunk,
        ):
            fid = int(r["file_id"])
            if fid not in first_h1:
                h1 = (r["name"] or "").strip()
                if h1:
                    first_h1[fid] = h1
    return first_h1


def build_entity_lexicon(
    conn: sqlite3.Connection,
    *,
    max_ambiguous: int | None = None,
) -> EntityLexicon:
    """Build a closed-vocabulary entity lexicon from indexed Markdown files."""
    cap = config.MAX_AMBIGUOUS_TARGETS if max_ambiguous is None else max(1, int(max_ambiguous))
    lexicon = EntityLexicon()

    md_rows = conn.execute(
        "SELECT id AS file_id, rel_path FROM files WHERE language = 'markdown'"
    ).fetchall()
    if not md_rows:
        return lexicon

    md_file_ids = [int(r["file_id"]) for r in md_rows]
    fm_by_file = _fetch_file_frontmatter(conn, md_file_ids)

    # First pass: cheap in-memory path + frontmatter eligibility filter before touching section rows.
    candidates: list[tuple[int, str, dict[str, object], bool, str]] = []
    for row in md_rows:
        fid = int(row["file_id"])
        rel_path = str(row["rel_path"])
        fm_raw = fm_by_file.get(fid, "")
        fm_meta = md_parser.parse_frontmatter_meta(fm_raw) if fm_raw else {}
        is_ent, is_char, default_surface = _classify_markdown_file(rel_path, fm_meta)
        if not is_ent:
            continue
        title_val = str(fm_meta.get("title") or "").strip()
        stem_low = posixpath.splitext(posixpath.basename(rel_path))[0].lower()
        if _is_meta_file(rel_path, stem_low, title_val):
            continue
        candidates.append((fid, rel_path, fm_meta, is_char, default_surface))

    if not candidates:
        return lexicon

    # Second pass: fetch first H1 only for candidate entity files lacking an explicit frontmatter title
    # (on giant 25k-file wikis, limit H1 fetches to character/small dossiers; wiki filenames already carry titles).
    h1_target_ids = [
        fid for fid, _, fm_meta, is_char, _ in candidates
        if not fm_meta.get("title") and (is_char or len(candidates) <= 1500)
    ]
    first_h1_by_file = _fetch_first_h1(conn, h1_target_ids)

    # Collect surface forms: key -> (set[canonical_keys], list[file_id], match_kind, is_char, raw_surface)
    # Separate exact/alias entries from derived first-name candidates so ambiguity is exact.
    phrase_files: dict[str, list[int]] = defaultdict(list)
    phrase_canon_keys: dict[str, set[str]] = defaultdict(set)
    phrase_kind: dict[str, str] = {}
    phrase_is_char: dict[str, bool] = defaultdict(bool)
    phrase_explicit_alias: dict[str, bool] = defaultdict(bool)
    phrase_raw_surface: dict[str, str] = {}

    first_name_canon_keys: dict[str, set[str]] = defaultdict(set)
    first_name_files: dict[str, list[int]] = defaultdict(list)
    first_name_raw: dict[str, str] = {}
    deferred_lore_parens: list[tuple[str, int, str, bool]] = []

    def _register_surface(
        surface: str,
        fid: int,
        canon_key: str,
        kind: str,
        is_char: bool,
        *,
        is_explicit_alias: bool = False,
    ) -> None:
        cleaned = (surface or "").strip()
        if not cleaned:
            return
        norm = normalize_entity_key(cleaned)
        if not norm or _alpha_count(norm) < 3:
            return
        if fid not in phrase_files[norm]:
            phrase_files[norm].append(fid)
        phrase_canon_keys[norm].add(canon_key)
        prev_kind = phrase_kind.get(norm)
        if prev_kind is None or _MATCH_PRIORITY[kind] > _MATCH_PRIORITY[prev_kind]:
            phrase_kind[norm] = kind
        if is_char:
            phrase_is_char[norm] = True
        if is_explicit_alias:
            phrase_explicit_alias[norm] = True
        # Prefer a surface with explicit capitalization over a lowercase slug.
        prev_raw = phrase_raw_surface.get(norm)
        if prev_raw is None or (any(c.isupper() for c in cleaned) and not any(c.isupper() for c in prev_raw)):
            phrase_raw_surface[norm] = cleaned

    for fid, rel_path, fm_meta, is_char, default_surface in candidates:
        title_val = str(fm_meta.get("title") or "").strip()
        h1_val = first_h1_by_file.get(fid, "")
        stem_low = posixpath.splitext(posixpath.basename(rel_path))[0].lower()
        if h1_val and _is_meta_file(rel_path, stem_low, h1_val):
            continue

        canon_surface = title_val or default_surface or h1_val
        canon_key = normalize_entity_key(canon_surface)
        if not canon_key or _alpha_count(canon_key) < 3:
            continue

        lexicon.entity_file_count += 1
        lexicon.file_canonical_key[fid] = canon_key

        # Register canonical names (stem/folder, frontmatter title, first H1)
        _register_surface(default_surface, fid, canon_key, "exact", is_char)
        if title_val:
            _register_surface(title_val, fid, canon_key, "exact", is_char)
        if h1_val and len(h1_val) <= 80:
            # Avoid registering verbose doc headings like "Full viwo Memory & Mind Mapping Interview: ..."
            if ":" not in h1_val and len(h1_val.split()) <= MAX_PHRASE_TOKENS:
                _register_surface(h1_val, fid, canon_key, "exact", is_char)

        # Register explicit YAML frontmatter aliases
        for alias in _parse_aliases(fm_meta):
            _register_surface(alias, fid, canon_key, "alias", is_char, is_explicit_alias=True)

        # Strip ONLY whitelisted in-world lore disambiguators (e.g. "Florum (spell)" -> "Florum")
        # and defer until after bare titles so "(location)" never duplicates an existing bare page.
        if "(" in default_surface and default_surface.endswith(")"):
            stripped = _LORE_PAREN_SUFFIX_RE.sub("", default_surface).strip()
            if stripped and stripped != default_surface:
                deferred_lore_parens.append((stripped, fid, canon_key, is_char))

        # Derive single-word first name for multi-word character names (e.g. "Sammy Lopez" -> "Sammy")
        if is_char:
            name_for_split = title_val or (h1_val if h1_val and ":" not in h1_val else "") or default_surface
            toks = _tokenize_phrase(name_for_split)
            if 2 <= len(toks) <= 4:
                first_tok = toks[0]
                first_low = first_tok.lower()
                if len(first_low) >= 3 and _alpha_count(first_low) >= 3 and first_low not in HARD_STOPWORDS:
                    first_name_canon_keys[first_low].add(canon_key)
                    if fid not in first_name_files[first_low]:
                        first_name_files[first_low].append(fid)
                    prev_fn = first_name_raw.get(first_low)
                    if prev_fn is None or any(c.isupper() for c in first_tok):
                        first_name_raw[first_low] = _format_title_case_token(first_tok)

    if lexicon.entity_file_count == 0:
        return lexicon

    # Only register stripped lore parentheticals when no bare-title page already owns that key.
    for stripped, fid, canon_key, is_char in deferred_lore_parens:
        if normalize_entity_key(stripped) not in phrase_files:
            _register_surface(stripped, fid, canon_key, "alias", is_char)

    # Populate exact_lookup (used by explicit qualifier='entity' refs) and matching Tries.
    for norm, fids in phrase_files.items():
        capped = tuple(fids[:cap])
        lexicon.exact_lookup[norm] = capped

        tokens = tuple(_tokenize_phrase(phrase_raw_surface.get(norm, norm)))
        if not tokens or len(tokens) > MAX_PHRASE_TOKENS:
            continue

        # Ambiguous surface keys pointing to > max_ambiguous distinct entities are dropped from prose matching.
        canon_set = phrase_canon_keys[norm]
        if len(canon_set) > cap:
            continue
        canon_key = sorted(canon_set)[0]
        kind = phrase_kind[norm]
        is_char = phrase_is_char[norm]
        is_explicit_alias = phrase_explicit_alias[norm]

        if len(tokens) == 1:
            tok_raw = tokens[0]
            tok_low = tok_raw.lower()
            if tok_low in HARD_STOPWORDS:
                continue
            # Require len >= 4 for non-character wiki stems unless explicitly declared as an alias.
            min_len = 3 if (is_char or is_explicit_alias) else 4
            if len(tok_low) < min_len or _alpha_count(tok_low) < min_len:
                continue
            cs_tok = _format_title_case_token(tok_raw)
            needs_ctx = tok_low in CONTEXT_REQUIRED_WORDS
            entry = LexiconEntry(
                file_ids=capped,
                match_kind=kind,
                case_sensitive=True,
                needs_context=needs_ctx,
                canonical_key=canon_key,
            )
            prev = lexicon.single_cs.get(cs_tok)
            if prev is None or _MATCH_PRIORITY[entry.match_kind] > _MATCH_PRIORITY[prev.match_kind]:
                lexicon.single_cs[cs_tok] = entry
        else:
            # Reject multi-word phrases composed entirely of stopwords (e.g. "The Order")
            lower_toks = tuple(t.lower() for t in tokens)
            if all(t in HARD_STOPWORDS for t in lower_toks):
                continue
            entry = LexiconEntry(
                file_ids=capped,
                match_kind=kind,
                case_sensitive=False,
                needs_context=False,
                canonical_key=canon_key,
            )
            _trie_insert(lexicon.trie_ci, lower_toks, entry)

    # Register derived first names ONLY when unambiguous (maps to exactly 1 canonical character)
    # and not already claimed by a higher-priority exact/alias entry.
    for first_low, canon_set in first_name_canon_keys.items():
        if len(canon_set) != 1:
            continue
        fids = tuple(first_name_files[first_low][:cap])
        if first_low not in lexicon.exact_lookup:
            lexicon.exact_lookup[first_low] = fids
        cs_tok = first_name_raw[first_low]
        if cs_tok in lexicon.single_cs:
            continue
        needs_ctx = first_low in CONTEXT_REQUIRED_WORDS
        lexicon.single_cs[cs_tok] = LexiconEntry(
            file_ids=fids,
            match_kind="first_name",
            case_sensitive=True,
            needs_context=needs_ctx,
            canonical_key=next(iter(canon_set)),
        )

    lexicon.phrase_count = len(lexicon.single_cs) + _count_trie_entries(lexicon.trie_ci)
    return lexicon


def _count_trie_entries(node: dict) -> int:
    total = 1 if None in node else 0
    for k, child in node.items():
        if k is not None:
            total += _count_trie_entries(child)
    return total


# --------------------------------------------------------------------------- matching & scanning

def resolve_entity_name(raw_name: str, lexicon: EntityLexicon) -> list[int]:
    """Resolve an explicit entity metadata string ('Jake Halloway - Protagonist') to file_ids."""
    if lexicon.is_empty:
        return []
    key = normalize_entity_key(raw_name)
    hits = lexicon.exact_lookup.get(key)
    if hits:
        return list(hits)
    if re.search(r"\s+-\s+|,", raw_name or ""):
        prefix = re.split(r"\s+-\s+|,", raw_name, 1)[0]
        hits = lexicon.exact_lookup.get(normalize_entity_key(prefix))
        if hits:
            return list(hits)
    return []


def find_mentions(
    text: str,
    lexicon: EntityLexicon,
    *,
    source_file_id: int | None = None,
) -> list[EntityMatch]:
    """Scan prose text in a single O(words) pass and return deduplicated entity matches."""
    if not text or lexicon.is_empty:
        return []

    src_canon = lexicon.file_canonical_key.get(source_file_id) if source_file_id is not None else None

    # Tokenize once: (raw_token, clean_token, clean_lower, start, end)
    tokens: list[tuple[str, str, str, int, int]] = []
    for m in _WORD_TOKEN_RE.finditer(text):
        raw_tok = m.group(0)
        clean_tok = _POSSESSIVE_SUFFIX_RE.sub("", raw_tok).strip("-")
        if not clean_tok:
            continue
        tokens.append((raw_tok, clean_tok, clean_tok.lower(), m.start(), m.end()))

    if not tokens:
        return []

    n_toks = len(tokens)
    trie_ci = lexicon.trie_ci
    single_cs = lexicon.single_cs

    # Deduplicate by target file_id tuple, keeping highest-priority match_kind.
    best_by_targets: dict[tuple[int, ...], EntityMatch] = {}

    i = 0
    while i < n_toks:
        matched_entry: LexiconEntry | None = None
        matched_len = 0

        # 1. Try longest multi-word match in case-insensitive Trie (1..MAX_PHRASE_TOKENS).
        if trie_ci:
            node = trie_ci
            max_j = min(n_toks, i + MAX_PHRASE_TOKENS)
            for j in range(i, max_j):
                nxt = node.get(tokens[j][2])
                if nxt is None:
                    break
                node = nxt
                cand = node.get(None)
                if cand is not None:
                    matched_entry = cand
                    matched_len = j - i + 1

        # 2. Fall back to case-sensitive single-word lookup if no multi-word hit.
        if matched_entry is None and single_cs:
            tok_clean = tokens[i][1]
            cand = single_cs.get(tok_clean)
            if cand is not None:
                if cand.needs_context:
                    span_start = tokens[i][3]
                    # Anchor end before any trailing "'s" so possessive patterns see "'s <noun>".
                    span_end = span_start + len(tok_clean)
                    if has_character_context(text, span_start, span_end):
                        matched_entry = cand
                        matched_len = 1
                else:
                    matched_entry = cand
                    matched_len = 1

        if matched_entry is not None:
            # Skip self-mentions and sibling dossier self-mentions (same canonical entity).
            if src_canon is None or matched_entry.canonical_key != src_canon:
                filtered_ids = tuple(
                    fid for fid in matched_entry.file_ids
                    if fid != source_file_id
                )
                if filtered_ids:
                    span_text = text[tokens[i][3]:tokens[i + matched_len - 1][4]]
                    prev = best_by_targets.get(filtered_ids)
                    if prev is None or _MATCH_PRIORITY[matched_entry.match_kind] > _MATCH_PRIORITY[prev.match_kind]:
                        best_by_targets[filtered_ids] = EntityMatch(
                            target_file_ids=filtered_ids,
                            matched_text=span_text,
                            match_kind=matched_entry.match_kind,
                            canonical_key=matched_entry.canonical_key,
                        )
            i += matched_len
        else:
            i += 1

    return list(best_by_targets.values())


def scan_prose_mentions(
    conn: sqlite3.Connection,
    lexicon: EntityLexicon,
    *,
    file_ids: list[int] | None = None,
    explicit_links: set[tuple[int, int]] | None = None,
    file_node_by_file: dict[int, int] | None = None,
) -> list[tuple[int, int, str, str]]:
    """Scan markdown/text section and observation nodes and return MENTIONS edge tuples.

    Returns list of `(source_node_id, target_file_node_id, 'MENTIONS', match_kind)`.
    Never scans code files or fenced `block` nodes. Skips self-links and pairs already
    present in `explicit_links`.
    """
    if lexicon.is_empty:
        return []

    if file_node_by_file is None:
        file_node_by_file = {
            int(r["file_id"]): int(r["id"])
            for r in conn.execute("SELECT id, file_id FROM nodes WHERE kind = 'file'")
        }

    if file_ids is None:
        target_fids = [
            int(r["id"])
            for r in conn.execute("SELECT id FROM files WHERE language IN ('markdown', 'text')")
        ]
    else:
        target_fids = [int(fid) for fid in file_ids]

    if not target_fids:
        return []

    edges_out: list[tuple[int, int, str, str]] = []
    skip_explicit = explicit_links or set()

    for i in range(0, len(target_fids), 500):
        chunk = target_fids[i:i + 500]
        ph = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"SELECT id AS node_id, file_id, docstring FROM nodes "
            f"WHERE file_id IN ({ph}) AND kind IN ('section', 'observation') AND docstring != ''",
            chunk,
        ).fetchall()
        for row in rows:
            src_nid = int(row["node_id"])
            src_fid = int(row["file_id"])
            prose = str(row["docstring"] or "")
            for match in find_mentions(prose, lexicon, source_file_id=src_fid):
                for dst_fid in match.target_file_ids:
                    dst_nid = file_node_by_file.get(dst_fid)
                    if dst_nid is None or dst_nid == src_nid:
                        continue
                    if (src_nid, dst_nid) in skip_explicit:
                        continue
                    edges_out.append((src_nid, dst_nid, "MENTIONS", match.match_kind))

    return edges_out
