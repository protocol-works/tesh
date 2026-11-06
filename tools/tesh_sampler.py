"""Random valid Tesh: sentences drawn from the grammar and the lexicon, kept
only if they parse back to themselves and render. Training material for a
recognizer, so it covers every root, role, current, operator, quantifier,
determiner, digit, link and mood, not only the sentences people write.

    python3 tools/tesh_sampler.py N [seed]   # prints N sentences, one per line
"""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))

from tesh import format, parse  # noqa: E402
from tesh.grammar import default_lexicon  # noqa: E402

G = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spec", "grammar.json")))
ROOTS = default_lexicon["roots"]
PROCESSES = [r["id"] for r in ROOTS if r["class"] == "process"]
ENTITIES = [r["id"] for r in ROOTS if r["class"] == "entity"]
PRONOUNS = [p["id"] for p in G["pronouns"]]
ROLES = [r["id"] for r in G["roles"]]
CURRENTS = [c["id"] for c in G["currents"]]
OPS = [o["id"] for o in G["ops"] if o["id"] not in G["degrees"]]
QUANTS = [q["id"] for q in G["quantifiers"]]
DETS = [d["id"] for d in G["determiners"]]
DEGREES = list(G["degrees"])
DIGITS = [d["id"] for d in G["digits"]]
LINKS = [l["id"] for l in G["links"]]
MOODS = ["state"] + [m["id"] for m in G["moods"]]


def ref(rng: random.Random) -> list:
    r = rng.random()
    if r < 0.05:
        return ["that"]
    out = []
    if r < 0.15:
        out += [rng.choice(DIGITS[1:])] + [rng.choice(DIGITS) for _ in range(rng.randint(0, 2))]
    elif r < 0.35:
        if rng.random() < 0.2:
            out.append(rng.choice(DEGREES))
        out.append(rng.choice(QUANTS))
    if rng.random() < 0.2:
        out.append(rng.choice(DETS))
    if rng.random() < 0.1:
        out.append(rng.choice(DEGREES))
    head = rng.choice(PRONOUNS) if rng.random() < 0.4 else rng.choice(ENTITIES)
    out.append(head)
    if head in ENTITIES and rng.random() < 0.15:
        out.append(rng.choice(ENTITIES))
    return out


def clause(rng: random.Random, first: bool) -> dict:
    c = {}
    if not first:
        c["link"] = rng.choice(LINKS)
    c["ops"] = rng.sample(OPS, rng.choice([0, 0, 0, 1, 1, 2]))
    root = [rng.choice(PROCESSES)]
    if rng.random() < 0.25:
        root.append(rng.choice(PROCESSES + ENTITIES))
    c["root"] = root
    c["current"] = rng.choice(CURRENTS)
    n = rng.choice([1, 1, 2, 2, 2, 3])
    parts = [{"ref": ref(rng), "role": rng.choice(ROLES)} for _ in range(n)]
    c["participants"] = sorted(parts, key=lambda p: ROLES.index(p["role"]))  # roles stand in a fixed order
    return c


def sentence(rng: random.Random) -> dict:
    n = rng.choice([1, 1, 1, 2, 2, 3])
    return {"mood": rng.choice(MOODS + ["state"] * 3), "clauses": [clause(rng, i == 0) for i in range(n)]}


def sample(rng: random.Random, tries: int = 200) -> str:
    """One valid utterance (one or two sentences) in symbol form."""
    for _ in range(tries):
        ir = {"tesh": G["tesh"], "lexicon": default_lexicon["lexicon"],
              "sentences": [sentence(rng) for _ in range(rng.choice([1, 1, 1, 1, 2]))]}
        try:
            text = format(ir, "sym")
            if format(parse(text), "sym") == text:
                return text
        except Exception:  # noqa: BLE001 - invalid draws are simply redrawn
            continue
    raise RuntimeError("no valid sentence drawn")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    for _ in range(n):
        print(sample(rng))
