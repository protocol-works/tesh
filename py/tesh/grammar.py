from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GRAMMAR_PATH = os.path.join(ROOT, "spec", "grammar.json")
LEXICON_DIR = os.path.join(ROOT, "lexicon")
LEXICON_PATH = os.path.join(LEXICON_DIR, "lexicon.json")

with open(GRAMMAR_PATH, encoding="utf-8") as f:
    grammar = json.load(f)

with open(LEXICON_PATH, encoding="utf-8") as f:
    default_lexicon = json.load(f)

ROLE_ORDER: List[str] = [r["id"] for r in grammar["roles"]]
MAX_COMPOUND = 3
CONTENT = grammar["content"]


class BiMap:
    def __init__(self, entries):
        self.by_sym: Dict[str, str] = {e["sym"]: e["id"] for e in entries}
        self.by_id: Dict[str, str] = {e["id"]: e["sym"] for e in entries}


currents = BiMap(grammar["currents"])
roles = BiMap(grammar["roles"])
ops = BiMap(grammar["ops"])
pronouns = BiMap(grammar["pronouns"])
quantifiers = BiMap(grammar["quantifiers"])
determiners = BiMap(grammar["determiners"])
# octal digits (grammar 0.6): word, symbol and value
digits = BiMap(grammar["digits"])
digit_value: Dict[str, int] = {d["id"]: d["value"] for d in grammar["digits"]}
MAX_DIGITS = 12
# degree prefixes: the operators very and more, used inside a participant
DEGREES = set(grammar["degrees"])
determiner_hz: Dict[str, float] = {d["id"]: d["hz"] for d in grammar["determiners"] if "hz" in d}
links = BiMap(grammar["links"])
link_words: Dict[str, str] = {l["word"]: l["id"] for l in grammar["links"]}
link_word_by_id: Dict[str, str] = {l["id"]: l["word"] for l in grammar["links"]}
pronoun_hz: Dict[str, float] = {p["id"]: p["hz"] for p in grammar["pronouns"]}


def root_maps(lex):
    return (
        {r["sym"]: r["id"] for r in lex["roots"]},
        {r["id"]: r for r in lex["roots"]},
    )


class TeshError(ValueError):
    def __init__(self, message: str, pos: int, text: str):
        self.pos = pos
        self.text = text
        self.rule = message
        super().__init__(f"{message} at {pos}\n  {text}\n  {' ' * pos}^")


def mood_mark(mood: str) -> Optional[str]:
    for m in grammar["moods"]:
        if m["id"] == mood:
            return m["mark"]
    return None
