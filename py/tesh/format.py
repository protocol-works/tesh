"""IR to Tesh text. Mirrors js/src/format.ts."""
from __future__ import annotations

from .grammar import (
    CONTENT, DEGREES, currents, default_lexicon, determiners, digits, link_word_by_id, links, mood_mark,
    ops, pronouns, quantifiers, roles,
)


def format(ir: dict, form: str = "sym", lex=None) -> str:  # noqa: A001
    lex = lex or default_lexicon
    root_sym = {r["id"]: r["sym"] for r in lex["roots"]}

    def sym(i: str) -> str:
        if i == CONTENT["id"]:
            return CONTENT["sym"]
        return (quantifiers.by_id.get(i) or digits.by_id.get(i) or determiners.by_id.get(i)
                or (ops.by_id.get(i) if i in DEGREES else None)
                or pronouns.by_id.get(i) or root_sym.get(i) or "?")

    def participant(p) -> str:
        if form == "sym":
            return "".join(sym(r) for r in p["ref"]) + roles.by_id[p["role"]]
        return "+".join(p["ref"]) + "-" + p["role"]

    def clause(c) -> str:
        if form == "sym":
            head = "".join(ops.by_id[o] for o in c["ops"]) + "".join(sym(r) for r in c["root"]) + currents.by_id[c["current"]]
            if c["participants"]:
                return head + " : " + " ".join(participant(p) for p in c["participants"])
            return head
        head = " ".join(list(c["ops"]) + ["+".join(c["root"]) + "-" + c["current"]])
        if c["participants"]:
            return head + ": " + ", ".join(participant(p) for p in c["participants"])
        return head

    out = []
    for s in ir["sentences"]:
        text = ""
        for i, c in enumerate(s["clauses"]):
            if i > 0:
                l = c.get("link", "seq")
                text += " " + (links.by_id[l] if form == "sym" else link_word_by_id[l]) + " "
            text += clause(c)
        mark = mood_mark(s["mood"])
        out.append(f"{text} {mark}" if mark else text)
    return " . ".join(out)
