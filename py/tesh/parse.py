"""Parses Tesh text (word form or symbol form) into IR, validating against the
grammar and lexicon. Mirrors js/src/parse.ts."""
from __future__ import annotations

import re
from typing import Callable, List, Optional

from .grammar import (
    CONTENT, MAX_COMPOUND, ROLE_ORDER, TeshError, currents, default_lexicon,
    grammar, link_words, links, ops, pronouns, quantifiers, roles, root_maps,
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
                    f'role "{pt["role"]}" is out of order (lead, with, through, toward, from, between, as, witness)',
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
                rid = quantifiers.by_sym.get(s) or pronouns.by_sym.get(s) or self.roots_by_sym.get(s)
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

    def check_ref(self, ref: List[str], at: int):
        if not ref:
            self.fail("empty participant", at)
        if CONTENT["id"] in ref:
            if len(ref) != 1:
                self.fail(f'"{CONTENT["id"]}" takes no quantifier or compound', at)
            return
        elems = ref[1:] if ref[0] in quantifiers.by_id else ref
        if not elems:
            self.fail("quantifier without a participant", at)
        for e in elems:
            if e in quantifiers.by_id:
                self.fail("a quantifier must begin the participant", at)
            if e not in pronouns.by_id and e not in self.root_ids:
                self.fail(f'"{e}" is not a root or pronoun', at)
        self.check_compound(len(elems), at)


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
