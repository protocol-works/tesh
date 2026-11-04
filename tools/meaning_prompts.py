"""Meaning-derived prompts: each root's Stable Audio prompt is assembled from
the root itself instead of written by hand.

  meaning  the lexicon gloss: "a sound that observes, attends" (processes) or
           "the sound of water, flow" (entities)
  form     the root's Strata glyph read as a sound shape: the five levels are
           registers from high to low; each bar's extent is its timing
  family   one shared phrase, so the vocabulary stays one sonic world

    python3 tools/meaning_prompts.py [--write]

Prints the prompts; --write sets them as `prompt` in lexicon.json (the
generator keeps the previous prompts in prompt_history).
"""
from __future__ import annotations

import argparse
import json
import os

TESH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILY = "organic, alien, breathing"
REGISTER = ["a high", "an upper", "a middle", "a lower", "a low"]  # Strata levels 0..4
TIMING = {
    "F": "held throughout",
    "L": "early",
    "R": "late",
    "C": "brief, in the middle",
    "S": "at the start and again at the end",
}


def verbs(gloss):
    out = []
    for g in gloss:
        w = g.split()
        v = w[0]
        v = v + "es" if v.endswith(("ch", "sh", "x")) else v if v.endswith("s") else v + "s"
        out.append(v + (" " + " ".join(w[1:]) if len(w) > 1 else ""))
    return ", ".join(out)


def form(pattern):
    parts = [f"{REGISTER[k]} tone {TIMING[st]}" for k, st in enumerate(pattern) if st != "."]
    return "; ".join(parts)


def prompt(root, pattern):
    if root.get("gloss_kind") == "state":
        meaning = f"a sound that is {', '.join(root['gloss'])}"
    elif root["class"] == "process":
        meaning = f"a sound that {verbs(root['gloss'])}"
    else:
        meaning = f"the sound of {', '.join(root['gloss'])}"
    return f"{meaning}: {form(pattern)}, {FAMILY}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    with open(os.path.join(TESH, "font", "glyphs.json"), encoding="utf-8") as f:
        patterns = json.load(f)["roots"]
    for r in lex["roots"]:
        p = prompt(r, patterns[r["id"]])
        print(f"{r['sym']} {r['id']:8s} {p}")
        if args.write:
            r["prompt"] = p
    if args.write:
        lex["prompt_suffix"] = "isolated, one shot, dry, mono, no reverb, no music, no voice"
        lex["prompt_method"] = "tools/meaning_prompts.py: gloss + Strata glyph form + shared family phrase"
        with open(os.path.join(TESH, "lexicon", "lexicon.json"), "w", encoding="utf-8") as f:
            f.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
