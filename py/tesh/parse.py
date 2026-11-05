"""Parses Tesh text (word form or symbol form) into IR, validating against the
grammar and lexicon. Mirrors js/src/parse.ts."""
from __future__ import annotations

import re
from typing import Callable, List, Optional

from .grammar import (
    CONTENT, DEGREES, MAX_COMPOUND, MAX_DIGITS, ROLE_ORDER, TeshError, currents, default_lexicon,
    determiners, digit_value, digits, grammar, link_words, links, ops, pronouns, quantifiers, roles, root_maps,
)


def parse(text: str, lex=None) -> dict:
    lex = lex or default_lexicon
    form = "word" if re.search(r"[a-z]", text) else "sym"
    return _Parser(text.strip(), lex, form).utterance()


class _Parser:
    def __init__(self, text: str, lex, form: str):
        self.text = text
        self.c = list(text)
        self.i = 0
        self.lex = lex
        self.form = form
        self.roots_by_sym, by_id = root_maps(lex)
        self.root_ids = set(by_id.keys())
        self.process_ids = {r["id"] for r in lex["roots"] if r["class"] == "process"}

    def fail(self, msg: str, at: Optional[int] = None):
        raise TeshError(msg, self.i if at is None else at, self.text)

    def peek(self, s: str) -> bool:
        return self.text.startswith(s, self.i)

    def eat(self, s: str) -> bool:
        if not self.peek(s):
            return False
        self.i += len(s)
        return True

    def expect(self, s: str, what: str):
        if not self.eat(s):
            self.fail(f'expected {what} "{s}"')

    @property
    def done(self) -> bool:
        return self.i >= len(self.c)

    def utterance(self) -> dict:
        if not self.c:
            self.fail("empty input", 0)
        sentences = []
        while True:
            sentences.append(self.sentence())
            if self.done:
                break
            if not self.eat(" . "):
                self.fail("expected link, mood mark or sentence break")
        return {"tesh": grammar["tesh"], "lexicon": self.lex["lexicon"], "sentences": sentences}

    def link_ahead(self) -> Optional[str]:
        table = links.by_sym if self.form == "sym" else link_words
        for key, lid in table.items():
            if self.eat(f" {key} "):
                return lid
        return None

    def sentence(self) -> dict:
        start = self.i
        clauses = [self.clause()]
        while True:
            link = self.link_ahead()
            if not link:
                break
            cl = self.clause()
            cl = {"link": link, **cl}
            clauses.append(cl)
        mood = "state"
        for m in grammar["moods"]:
            if self.eat(f" {m['mark']}"):
                mood = m["id"]
        _check_content(clauses, lambda msg: self.fail(msg, start))
        return {"mood": mood, "clauses": clauses}

    def clause(self) -> dict:
        start = self.i
        cl = self.word_clause() if self.form == "word" else self.sym_clause()
        last = -1
        for pt in cl["participants"]:
            k = ROLE_ORDER.index(pt["role"])
            if k < last:
                self.fail(
                    f'role "{pt["role"]}" is out of order ({", ".join(ROLE_ORDER)})',
                    start,
                )
            last = k
        return cl

    # ---------- word form ----------

    def word(self) -> str:
        s = self.i
        while not self.done and "a" <= self.c[self.i] <= "z":
            self.i += 1
        if s == self.i:
            self.fail("expected a word")
        return self.text[s:self.i]

    def word_clause(self) -> dict:
        op_list: List[str] = []
        root: List[str] = []
        while True:
            at = self.i
            w = self.word()
            if w in ops.by_id and self.peek(" "):
                if root:
                    self.fail("operator after root", at)
                self.eat(" ")
                op_list.append(w)
                continue
            self.check_root(w, at)
            root.append(w)
            if self.eat("+"):
                continue
            break
        self.check_compound(len(root), self.i)
        self.expect("-", "hyphen before current")
        at = self.i
        cur = self.word()
        if cur not in currents.by_id:
            self.fail(f'unknown current "{cur}"', at)
        participants = []
        if self.eat(": "):
            participants.append(self.word_participant())
            while self.eat(", "):
                participants.append(self.word_participant())
        return {"ops": op_list, "root": root, "current": cur, "participants": participants}

    def word_participant(self) -> dict:
        start = self.i
        ref = [self.word()]
        while self.eat("+"):
            ref.append(self.word())
        self.check_ref(ref, start)
        self.expect("-", "hyphen before role")
        at = self.i
        role = self.word()
        if role not in roles.by_id:
            self.fail(f'unknown role "{role}"', at)
        return {"ref": ref, "role": role}

    # ---------- symbol form ----------

    def sym_clause(self) -> dict:
        op_list: List[str] = []
        while not self.done and self.c[self.i] in ops.by_sym:
            op_list.append(ops.by_sym[self.c[self.i]])
            self.i += 1
        root: List[str] = []
        start = self.i
        while not self.done and self.c[self.i] not in currents.by_sym:
            s = self.c[self.i]
            rid = self.roots_by_sym.get(s)
            if not rid:
                self.fail(f'"{s}" is not a root symbol')
            root.append(rid)
            self.i += 1
        if not root:
            self.fail("expected a root symbol", start)
        if self.done:
            self.fail("expected a current symbol")
        self.check_compound(len(root), start)
        cur = currents.by_sym[self.c[self.i]]
        self.i += 1
        participants = []
        if self.eat(" : "):
            participants.append(self.sym_participant())
            while self.peek(" ") and not self.at_sym_boundary():
                self.eat(" ")
                participants.append(self.sym_participant())
        return {"ops": op_list, "root": root, "current": cur, "participants": participants}

    def at_sym_boundary(self) -> bool:
        if self.peek(" . "):
            return True
        for m in grammar["moods"]:
            if self.peek(f" {m['mark']}"):
                return True
        for sym in links.by_sym:
            if self.peek(f" {sym} "):
                return True
        return False

    def sym_participant(self) -> dict:
        start = self.i
        ref: List[str] = []
        while not self.done and self.c[self.i] not in roles.by_sym:
            s = self.c[self.i]
            if s == CONTENT["sym"]:
                rid = CONTENT["id"]
            else:
                rid = (quantifiers.by_sym.get(s) or digits.by_sym.get(s) or determiners.by_sym.get(s) or _degree_by_sym(s)
                       or pronouns.by_sym.get(s) or self.roots_by_sym.get(s))
            if not rid:
                self.fail(f'"{s}" cannot appear in a participant')
            ref.append(rid)
            self.i += 1
        if self.done:
            self.fail("expected a role symbol")
        self.check_ref(ref, start)
        role = roles.by_sym[self.c[self.i]]
        self.i += 1
        return {"ref": ref, "role": role}

    # ---------- checks ----------

    def check_root(self, rid: str, at: int):
        if rid not in self.root_ids:
            hint = " (pronouns cannot be processes)" if rid in pronouns.by_id else ""
            self.fail(f'"{rid}" is not a root in lexicon {self.lex["lexicon"]}{hint}', at)

    def check_compound(self, n: int, at: int):
        if n > MAX_COMPOUND:
            self.fail(f"compound has {n} elements, the limit is {MAX_COMPOUND}", at)

    # REF := "that" | [[DEG] QUANT] [DET] [DEG] head ; head := (pronoun | root)+
    def check_ref(self, ref: List[str], at: int):
        if not ref:
            self.fail("empty participant", at)
        if CONTENT["id"] in ref:
            if len(ref) != 1:
                self.fail(f'"{CONTENT["id"]}" takes no quantifier or compound', at)
            return
        s = ref_structure(ref)
        if s is None:
            self.fail("expected [degree] [quantifier or number] [determiner] [degree] before the participant's roots", at)
        if s["number"]:
            if len(s["number"]) > MAX_DIGITS:
                self.fail(f"a number has at most {MAX_DIGITS} digits", at)
            if len(s["number"]) > 1 and digit_value[s["number"][0]] == 0:
                self.fail("a number has no leading zero", at)
        # a number alone is a value (a year, an amount); anything else needs a head
        if not s["head"] and not (s["number"] and not s["det"] and not s["head_deg"]):
            self.fail("prefix without a participant", at)
        for e in s["head"]:
            if e in quantifiers.by_id:
                self.fail("a quantifier must begin the participant", at)
            if e in digits.by_id:
                self.fail("a number must begin the participant, in one run of digits", at)
            if e in determiners.by_id:
                self.fail("a determiner must precede the participant's roots", at)
            if e in DEGREES:
                self.fail(f'"{e}" must precede a quantifier or the participant\'s roots', at)
            if e not in pronouns.by_id and e not in self.root_ids:
                self.fail(f'"{e}" is not a root or pronoun', at)
        if s["head_deg"] == "very" and s["head"][0] not in self.process_ids:
            self.fail('"very" must precede a quantifier or a process root', at)
        self.check_compound(len(s["head"]), at)


def _degree_by_sym(s: str) -> Optional[str]:
    i = ops.by_sym.get(s)
    return i if i in DEGREES else None


def ref_structure(ref: List[str]) -> Optional[dict]:
    """Splits a participant ref into its prefixes and head. Mirrors refStructure
    in js/src/parse.ts. None if the prefixes are out of order."""
    out = {"quant_deg": None, "quant": None, "number": None, "det": None, "head_deg": None, "head": []}
    i = 0
    n = len(ref)
    if i + 1 < n and ref[i] in DEGREES and ref[i + 1] in quantifiers.by_id:
        out["quant_deg"] = ref[i]
        i += 1
    if i < n and ref[i] in quantifiers.by_id:
        out["quant"] = ref[i]
        i += 1
    elif out["quant_deg"]:
        return None
    elif i < n and ref[i] in digits.by_id:
        num = []
        while i < n and ref[i] in digits.by_id:
            num.append(ref[i])
            i += 1
        out["number"] = num
    if i < n and ref[i] in determiners.by_id:
        out["det"] = ref[i]
        i += 1
    if i < n and ref[i] in DEGREES:
        out["head_deg"] = ref[i]
        i += 1
    out["head"] = ref[i:]
    return out


def content_roles(clauses: List[dict]) -> List[Optional[str]]:
    out: List[Optional[str]] = [None] * len(clauses)
    claimed = set()
    for i, cl in enumerate(clauses):
        for pt in cl["participants"]:
            if pt["ref"][0] != CONTENT["id"]:
                continue
            j = i + 1
            while j in claimed:
                j += 1
            claimed.add(j)
            if j < len(clauses):
                out[j] = pt["role"]
            else:
                out.append(None)
    return out


def _check_content(clauses: List[dict], fail: Callable[[str], None]):
    r = content_roles(clauses)
    if len(r) > len(clauses):
        fail(f'"{CONTENT["id"]}" has no content clause after it')
    for j, role in enumerate(r):
        if role and clauses[j].get("link") != "seq":
            fail(f'content clause {j + 1} must follow with " ; "')
