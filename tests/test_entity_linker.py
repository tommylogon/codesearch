"""Unit tests for closed-vocabulary heuristic entity linking (entity_linker.py)."""
from __future__ import annotations

from pathlib import Path

from codesearch import db, entity_linker, indexer


def _build_repo(tmp_path: Path, files: dict[str, str]):
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    conn = db.connect(tmp_path / "test.db")
    indexer.index(conn, root=tmp_path)
    return conn


def _file_id_map(conn) -> dict[str, int]:
    return {r["rel_path"]: int(r["id"]) for r in conn.execute("SELECT id, rel_path FROM files")}


def test_code_only_repo_produces_empty_lexicon_and_skips_fast(tmp_path):
    conn = _build_repo(
        tmp_path,
        {
            "engine/state.py": "def run():\n    return 'Sammy'\n",
            "docs/architecture.md": "# Architecture\n\nSammy is mentioned in a design note.\n",
            "README.md": "# Project\n\nNothing here.\n",
        },
    )
    try:
        lex = entity_linker.build_entity_lexicon(conn)
        assert lex.is_empty
        assert lex.entity_file_count == 0
        assert entity_linker.scan_prose_mentions(conn, lex) == []
    finally:
        conn.close()


def test_lexicon_aliases_h1_duplicate_dossiers_and_meta_exclusions(tmp_path):
    conn = _build_repo(
        tmp_path,
        {
            "characters/jake_halloway.md": (
                "---\n"
                "title: Jake Halloway\n"
                "type: character\n"
                "aliases:\n"
                "  - Halloway\n"
                "  - Grabby Raccoon\n"
                "---\n"
                "# Jake Halloway\n\n"
                "Protagonist dossier.\n"
            ),
            "characters/jake_halloway/profile.md": "# Jake Halloway\n\nDetailed profile.\n",
            "characters/kyrie_johansen/profile.md": "# Kyrie Johansen\n\nTall swimmer.\n",
            "characters/kyrie_johansen/wardrobe.md": "# Wardrobe\n\nBlue hoodie.\n",
            "characters/sammy_lopez.md": "# Sammy Lopez\n\nSkater best friend.\n",
            "characters/side_characters.md": "# Side Characters\n\nMisc list.\n",
            "wiki/Florum (spell).md": "# Florum\n\nSummons a living rainbow rose.\n",
            "wiki/Harry Potter (character index).md": "# Character Index\n\nList of characters.\n",
            "scenes/ch01.md": (
                "# Chapter 1\n\n"
                "Sammy handed the Grabby Raccoon a note while Kyrie cast Florum.\n"
                "She checked her wardrobe later.\n"
            ),
        },
    )
    try:
        fids = _file_id_map(conn)
        lex = entity_linker.build_entity_lexicon(conn)

        # Both duplicate Jake dossier files resolve without shadowing each other
        jake_ids = set(entity_linker.resolve_entity_name("Jake Halloway", lex))
        assert jake_ids == {fids["characters/jake_halloway.md"], fids["characters/jake_halloway/profile.md"]}

        # Explicit alias resolves too
        assert set(entity_linker.resolve_entity_name("Grabby Raccoon", lex)) == {fids["characters/jake_halloway.md"]}

        # Auxiliary wardrobe.md and meta files are NOT in the lexicon
        assert fids["characters/kyrie_johansen/wardrobe.md"] not in lex.file_canonical_key
        assert fids["characters/side_characters.md"] not in lex.file_canonical_key
        assert fids["wiki/Harry Potter (character index).md"] not in lex.file_canonical_key

        # Prose matches in scene: Sammy (first_name), Grabby Raccoon (alias), Kyrie (first_name), Florum (exact)
        # "wardrobe" must NOT match!
        matches = entity_linker.find_mentions(
            "Sammy handed the Grabby Raccoon a note while Kyrie cast Florum. She checked her wardrobe later.",
            lex,
            source_file_id=fids["scenes/ch01.md"],
        )
        matched_fids = {fid for m in matches for fid in m.target_file_ids}
        assert fids["characters/sammy_lopez.md"] in matched_fids
        assert fids["characters/jake_halloway.md"] in matched_fids
        assert fids["characters/kyrie_johansen/profile.md"] in matched_fids
        assert fids["wiki/Florum (spell).md"] in matched_fids
        assert fids["characters/kyrie_johansen/wardrobe.md"] not in matched_fids

        # Sibling dossier self-mentions are suppressed (jake_halloway.md does not mention jake_halloway/profile.md)
        self_matches = entity_linker.find_mentions(
            "Jake Halloway lives next door to Sammy.",
            lex,
            source_file_id=fids["characters/jake_halloway.md"],
        )
        self_fids = {fid for m in self_matches for fid in m.target_file_ids}
        assert fids["characters/jake_halloway/profile.md"] not in self_fids
        assert fids["characters/sammy_lopez.md"] in self_fids
    finally:
        conn.close()


def test_ambiguous_first_names_rejected_while_full_names_match(tmp_path):
    conn = _build_repo(
        tmp_path,
        {
            "characters/john_smith.md": "# John Smith\n\nBlacksmith.\n",
            "characters/john_doe.md": "# John Doe\n\nMerchant.\n",
            "characters/zoe_mercer.md": "# Zoe Mercer\n\nArtist.\n",
        },
    )
    try:
        fids = _file_id_map(conn)
        lex = entity_linker.build_entity_lexicon(conn)

        # Bare "John" is ambiguous across 2 distinct characters -> must NOT match
        assert entity_linker.find_mentions("John walked down the street.", lex) == []

        # Full name "John Smith" and unique 3-letter character first name "Zoe" DO match
        matches = entity_linker.find_mentions("John Smith spoke to Zoe's cousin.", lex)
        by_target = {m.target_file_ids: m for m in matches}
        assert (fids["characters/john_smith.md"],) in by_target
        assert by_target[(fids["characters/john_smith.md"],)].match_kind == "exact"
        assert (fids["characters/zoe_mercer.md"],) in by_target
        assert by_target[(fids["characters/zoe_mercer.md"],)].match_kind == "first_name"
    finally:
        conn.close()


def test_common_word_names_require_capitalization_and_character_context(tmp_path):
    conn = _build_repo(
        tmp_path,
        {
            "characters/violet_chen.md": "# Violet Chen\n\nObservant classmate.\n",
            "characters/may_parker.md": "# May Parker\n\nAunt.\n",
            "wiki/Florum.md": "# Florum\n\nSpell.\n",
        },
    )
    try:
        fids = _file_id_map(conn)
        lex = entity_linker.build_entity_lexicon(conn)

        # Lowercase or non-character sentence-start uses must NOT trigger false mentions
        assert entity_linker.find_mentions("She wore a violet sweater in may.", lex) == []
        assert entity_linker.find_mentions("Violet flowers bloomed in May across the hill.", lex) == []

        # Possessive agency noun ("Violet's hint") and speech verb ("May whispered") DO match
        matches = entity_linker.find_mentions("After Violet's hint, May whispered the secret.", lex)
        matched_fids = {fid for m in matches for fid in m.target_file_ids}
        assert fids["characters/violet_chen.md"] in matched_fids
        assert fids["characters/may_parker.md"] in matched_fids
    finally:
        conn.close()


def test_longest_match_and_scan_prose_respects_explicit_links_and_blocks(tmp_path):
    conn = _build_repo(
        tmp_path,
        {
            "characters/jake_halloway.md": "# Jake Halloway\n\nProtagonist.\n",
            "characters/sammy_lopez.md": "# Sammy Lopez\n\nSkater.\n",
            "scenes/ch02.md": (
                "# Opening\n\n"
                "Jake Halloway talked to Sammy.\n\n"
                "```python\n"
                "# Code block should never be scanned for mentions\n"
                "name = 'Sammy'\n"
                "```\n"
            ),
            "scenes/ch03.md": "# Empty\n\nNothing relevant here.\n",
        },
    )
    try:
        fids = _file_id_map(conn)
        lex = entity_linker.build_entity_lexicon(conn)

        # Longest match wins: "Jake Halloway" produces exact match (not first_name)
        matches = entity_linker.find_mentions("Jake Halloway nodded.", lex)
        assert len(matches) == 1
        assert matches[0].match_kind == "exact"
        assert matches[0].matched_text == "Jake Halloway"

        # scan_prose_mentions emits edges for ch02 Opening section only, skips explicit_links
        opening_node = conn.execute(
            "SELECT id FROM nodes WHERE file_id = ? AND kind = 'section' AND name = 'Opening'",
            (fids["scenes/ch02.md"],),
        ).fetchone()
        jake_file_node = conn.execute(
            "SELECT id FROM nodes WHERE file_id = ? AND kind = 'file'",
            (fids["characters/jake_halloway.md"],),
        ).fetchone()
        sammy_file_node = conn.execute(
            "SELECT id FROM nodes WHERE file_id = ? AND kind = 'file'",
            (fids["characters/sammy_lopez.md"],),
        ).fetchone()

        edges = entity_linker.scan_prose_mentions(
            conn,
            lex,
            file_ids=[fids["scenes/ch02.md"]],
            explicit_links={(int(opening_node["id"]), int(jake_file_node["id"]))},
        )
        # Jake is skipped because (opening, jake_file) is already in explicit_links; Sammy is emitted
        assert edges == [(int(opening_node["id"]), int(sammy_file_node["id"]), "MENTIONS", "first_name")]
    finally:
        conn.close()


def test_resolve_entity_name_handles_suffixes_and_aliases(tmp_path):
    conn = _build_repo(
        tmp_path,
        {
            "characters/lulu_ashford.md": (
                "---\n"
                "aliases: [Lucille, The Crimson Note Author]\n"
                "---\n"
                "# Lulu Ashford\n\nRich heiress.\n"
            ),
        },
    )
    try:
        fids = _file_id_map(conn)
        lex = entity_linker.build_entity_lexicon(conn)
        assert entity_linker.resolve_entity_name("Lulu Ashford - Rival", lex) == [fids["characters/lulu_ashford.md"]]
        assert entity_linker.resolve_entity_name("Lucille", lex) == [fids["characters/lulu_ashford.md"]]
    finally:
        conn.close()


def test_fandom_disambiguators_numeric_stubs_and_docs_folders_excluded(tmp_path):
    conn = _build_repo(
        tmp_path,
        {
            "docs/virtualWorld/Characters/Interiority.md": "# Interiority\n\nDesign doc, not a character.\n",
            "wiki/Albus Dumbledore.md": "# Albus Dumbledore\n\nHeadmaster.\n",
            "wiki/Albus Dumbledore (Trading Card).md": "# Albus Dumbledore (Trading Card)\n\nCollectible.\n",
            "wiki/British Ministry of Magic.md": "# British Ministry of Magic\n\nGovernment.\n",
            "wiki/British Ministry of Magic (location).md": "# British Ministry of Magic (location)\n\nBuilding.\n",
            "wiki/Potter (occupation).md": "# Potter (occupation)\n\nClay craftsperson.\n",
            "wiki/Voldemort (Wrock band).md": "# Voldemort (Wrock band)\n\nBand.\n",
            "wiki/11th century.md": "# 11th century\n\nCentury stub.\n",
            "wiki/English.md": "# English\n\nLanguage.\n",
        },
    )
    try:
        fids = _file_id_map(conn)
        lex = entity_linker.build_entity_lexicon(conn)

        # docs/ folder design docs, trading cards, wrock bands, numeric century stubs are excluded
        assert fids["docs/virtualWorld/Characters/Interiority.md"] not in lex.file_canonical_key
        assert fids["wiki/Albus Dumbledore (Trading Card).md"] not in lex.file_canonical_key
        assert fids["wiki/Voldemort (Wrock band).md"] not in lex.file_canonical_key
        assert fids["wiki/11th century.md"] not in lex.file_canonical_key

        # Prose mentioning Albus Dumbledore, British Ministry of Magic, Potter, Voldemort, English, and 11th century
        # must ONLY link to the canonical bare pages (not Trading Card / (location) / (occupation) / (Wrock band))!
        matches = entity_linker.find_mentions(
            "Albus Dumbledore visited the British Ministry of Magic and warned Harry Potter about Voldemort in English during the 11th century.",
            lex,
        )
        matched_fids = {fid for m in matches for fid in m.target_file_ids}
        assert matched_fids == {
            fids["wiki/Albus Dumbledore.md"],
            fids["wiki/British Ministry of Magic.md"],
        }
    finally:
        conn.close()
