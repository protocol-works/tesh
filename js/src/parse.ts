import {
  type Clause, type Current, type Ir, type Lexicon, type Link, type Mood, type Op,
  type Participant, type Role, type Sentence,
  CONTENT, DEGREES, MAX_COMPOUND, MAX_DIGITS, ROLE_ORDER, TeshError, currents, defaultLexicon,
  determiners, digits, digitValue,
  grammar, linkWords, links, ops, pronouns, quantifiers, roles, rootMaps,
} from "./grammar";

// Parses Tesh text in word form or symbol form into IR. Validates against the
// grammar and the lexicon; throws TeshError with a code-point position.
export function parse(text: string, lex: Lexicon = defaultLexicon): Ir {
  const form = /[a-z]/.test(text) ? "word" : "sym";
  const p = new Parser(text.trim(), lex, form);
  return p.utterance();
}

class Parser {
  private c: string[];
  private i = 0;
  private rootsBySym: Map<string, string>;
  private rootIds: Set<string>;
  private processIds: Set<string>;

  constructor(
    private text: string,
    private lex: Lexicon,
    private form: "word" | "sym",
  ) {
    this.c = [...text];
    const m = rootMaps(lex);
    this.rootsBySym = m.bySym;
    this.rootIds = new Set(m.byId.keys());
    this.processIds = new Set(lex.roots.filter((r) => r.class === "process").map((r) => r.id));
  }

  private fail(msg: string, at = this.i): never {
    throw new TeshError(msg, at, this.text);
  }
  private peek(s: string): boolean {
    const t = [...s];
    for (let k = 0; k < t.length; k++) if (this.c[this.i + k] !== t[k]) return false;
    return true;
  }
  private eat(s: string): boolean {
    if (!this.peek(s)) return false;
    this.i += [...s].length;
    return true;
  }
  private expect(s: string, what: string) {
    if (!this.eat(s)) this.fail(`expected ${what} "${s}"`);
  }
  private get done() {
    return this.i >= this.c.length;
  }

  utterance(): Ir {
    if (this.c.length === 0) this.fail("empty input", 0);
    const sentences: Sentence[] = [];
    for (;;) {
      sentences.push(this.sentence());
      if (this.done) break;
      if (!this.eat(" . ")) this.fail("expected link, mood mark or sentence break");
    }
    return { tesh: grammar.tesh, lexicon: this.lex.lexicon, sentences };
  }

  private linkAhead(): Link | undefined {
    if (this.form === "sym") {
      for (const [sym, id] of links.bySym) if (this.peek(` ${sym} `)) return this.eat(` ${sym} `), id as Link;
    } else {
      for (const [word, id] of linkWords) if (this.peek(` ${word} `)) return this.eat(` ${word} `), id as Link;
    }
    return undefined;
  }

  private sentence(): Sentence {
    const start = this.i;
    const clauses: Clause[] = [this.clause()];
    for (;;) {
      const at = this.i;
      const link = this.linkAhead();
      if (!link) break;
      const cl = this.clause();
      cl.link = link;
      clauses.push(cl);
    }
    let mood: Mood = "state";
    for (const m of grammar.moods) if (this.eat(` ${m.mark}`)) mood = m.id as Mood;
    checkContent(clauses, (msg) => this.fail(msg, start));
    return { mood, clauses };
  }

  private clause(): Clause {
    const start = this.i;
    const cl = this.form === "word" ? this.wordClause() : this.symClause();
    // role order
    let last = -1;
    for (const pt of cl.participants) {
      const k = ROLE_ORDER.indexOf(pt.role);
      if (k < last) this.fail(`role "${pt.role}" is out of order (${ROLE_ORDER.join(", ")})`, start);
      last = k;
    }
    return cl;
  }

  // ---------- word form ----------

  private word(): string {
    const s = this.i;
    while (!this.done && /[a-z]/.test(this.c[this.i])) this.i++;
    if (s === this.i) this.fail("expected a word");
    return this.c.slice(s, this.i).join("");
  }

  private wordClause(): Clause {
    const opsList: Op[] = [];
    const root: string[] = [];
    for (;;) {
      const at = this.i;
      const w = this.word();
      if (ops.byId.has(w) && this.peek(" ")) {
        if (root.length) this.fail("operator after root", at);
        this.eat(" ");
        opsList.push(w as Op);
        continue;
      }
      this.checkRoot(w, at);
      root.push(w);
      if (this.eat("+")) continue;
      break;
    }
    this.checkCompound(root.length, this.i);
    this.expect("-", "hyphen before current");
    const at = this.i;
    const cur = this.word();
    if (!currents.byId.has(cur)) this.fail(`unknown current "${cur}"`, at);
    const participants: Participant[] = [];
    if (this.eat(": ")) {
      do participants.push(this.wordParticipant());
      while (this.eat(", "));
    }
    return { ops: opsList, root, current: cur as Current, participants };
  }

  private wordParticipant(): Participant {
    const start = this.i;
    const ref: string[] = [];
    for (;;) {
      const at = this.i;
      const w = this.word();
      ref.push(w);
      if (!this.eat("+")) break;
    }
    this.checkRef(ref, start);
    this.expect("-", "hyphen before role");
    const at = this.i;
    const role = this.word();
    if (!roles.byId.has(role)) this.fail(`unknown role "${role}"`, at);
    return { ref, role: role as Role };
  }

  // ---------- symbol form ----------

  private symClause(): Clause {
    const opsList: Op[] = [];
    while (!this.done && ops.bySym.has(this.c[this.i])) opsList.push(ops.bySym.get(this.c[this.i++]) as Op);
    const root: string[] = [];
    const start = this.i;
    while (!this.done && !currents.bySym.has(this.c[this.i])) {
      const s = this.c[this.i];
      const id = this.rootsBySym.get(s);
      if (!id) this.fail(`"${s}" is not a root symbol`);
      root.push(id);
      this.i++;
    }
    if (!root.length) this.fail("expected a root symbol", start);
    if (this.done) this.fail("expected a current symbol");
    this.checkCompound(root.length, start);
    const cur = currents.bySym.get(this.c[this.i++]) as Current;
    const participants: Participant[] = [];
    if (this.eat(" : ")) {
      participants.push(this.symParticipant());
      while (this.peek(" ") && !this.atSymBoundary()) {
        this.eat(" ");
        participants.push(this.symParticipant());
      }
    }
    return { ops: opsList, root, current: cur, participants };
  }

  private atSymBoundary(): boolean {
    if (this.peek(" . ")) return true;
    for (const m of grammar.moods) if (this.peek(` ${m.mark}`)) return true;
    for (const sym of links.bySym.keys()) if (this.peek(` ${sym} `)) return true;
    return false;
  }

  private symParticipant(): Participant {
    const start = this.i;
    const ref: string[] = [];
    while (!this.done && !roles.bySym.has(this.c[this.i])) {
      const s = this.c[this.i];
      const id =
        s === CONTENT.sym ? CONTENT.id
        : quantifiers.bySym.get(s) ?? digits.bySym.get(s) ?? determiners.bySym.get(s) ?? degreeBySym(s)
          ?? pronouns.bySym.get(s) ?? this.rootsBySym.get(s);
      if (!id) this.fail(`"${s}" cannot appear in a participant`);
      ref.push(id);
      this.i++;
    }
    if (this.done) this.fail("expected a role symbol");
    this.checkRef(ref, start);
    const role = roles.bySym.get(this.c[this.i++]) as Role;
    return { ref, role };
  }

  // ---------- checks ----------

  private checkRoot(id: string, at: number) {
    if (!this.rootIds.has(id)) {
      const hint = pronouns.byId.has(id) ? " (pronouns cannot be processes)" : "";
      this.fail(`"${id}" is not a root in lexicon ${this.lex.lexicon}${hint}`, at);
    }
  }

  private checkCompound(n: number, at: number) {
    if (n > MAX_COMPOUND) this.fail(`compound has ${n} elements, the limit is ${MAX_COMPOUND}`, at);
  }

  // REF := "that" | [[DEG] QUANT] [DET] [DEG] head ; head := (pronoun | root)+
  private checkRef(ref: string[], at: number) {
    if (ref.length === 0) this.fail("empty participant", at);
    if (ref.includes(CONTENT.id)) {
      if (ref.length !== 1) this.fail(`"${CONTENT.id}" takes no quantifier or compound`, at);
      return;
    }
    const s = refStructure(ref);
    if (!s) this.fail("expected [degree] [quantifier or number] [determiner] [degree] before the participant's roots", at);
    if (s.number) {
      if (s.number.length > MAX_DIGITS) this.fail(`a number has at most ${MAX_DIGITS} digits`, at);
      if (s.number.length > 1 && digitValue.get(s.number[0]) === 0) this.fail("a number has no leading zero", at);
    }
    // a number alone is a value (a year, an amount); anything else needs a head
    if (s.head.length === 0 && !(s.number && !s.det && !s.headDeg)) this.fail("prefix without a participant", at);
    for (const e of s.head) {
      if (quantifiers.byId.has(e)) this.fail("a quantifier must begin the participant", at);
      if (digits.byId.has(e)) this.fail("a number must begin the participant, in one run of digits", at);
      if (determiners.byId.has(e)) this.fail("a determiner must precede the participant's roots", at);
      if (DEGREES.has(e)) this.fail(`"${e}" must precede a quantifier or the participant's roots`, at);
      if (!pronouns.byId.has(e) && !this.rootIds.has(e)) this.fail(`"${e}" is not a root or pronoun`, at);
    }
    if (s.headDeg === "very" && !this.processIds.has(s.head[0]))
      this.fail(`"very" must precede a quantifier or a process root`, at);
    this.checkCompound(s.head.length, at);
  }
}

const degreeBySym = (s: string) => {
  const id = ops.bySym.get(s);
  return id && DEGREES.has(id) ? id : undefined;
};

export type RefStructure = {
  quantDeg?: string; quant?: string; number?: string[]; det?: string; headDeg?: string; head: string[];
};

// Splits a participant ref into its prefixes and head. Returns undefined if the
// prefixes are out of order (the head check then names the misplaced element).
export function refStructure(ref: string[]): RefStructure | undefined {
  const out: RefStructure = { head: [] };
  let i = 0;
  if (DEGREES.has(ref[i]) && quantifiers.byId.has(ref[i + 1])) out.quantDeg = ref[i++];
  if (quantifiers.byId.has(ref[i])) out.quant = ref[i++];
  else if (out.quantDeg) return undefined;
  else if (digits.byId.has(ref[i])) {
    const n: string[] = [];
    while (digits.byId.has(ref[i])) n.push(ref[i++]);
    out.number = n;
  }
  if (determiners.byId.has(ref[i])) out.det = ref[i++];
  if (DEGREES.has(ref[i])) out.headDeg = ref[i++];
  out.head = ref.slice(i);
  return out;
}

// Assigns each `that` participant to a content clause: the next clause after
// its own that no earlier `that` has claimed. Returns, per clause index, the
// role of the slot it fills, if it is content.
export function contentRoles(clauses: Clause[]): (Role | undefined)[] {
  const out: (Role | undefined)[] = clauses.map(() => undefined);
  const claimed = new Set<number>();
  clauses.forEach((cl, i) => {
    for (const pt of cl.participants) {
      if (pt.ref[0] !== CONTENT.id) continue;
      let j = i + 1;
      while (claimed.has(j)) j++;
      claimed.add(j);
      if (j < clauses.length) out[j] = pt.role;
      else out.push(undefined); // marks a missing content clause
    }
  });
  return out;
}

function checkContent(clauses: Clause[], fail: (msg: string) => never) {
  const r = contentRoles(clauses);
  if (r.length > clauses.length) fail(`"${CONTENT.id}" has no content clause after it`);
  r.forEach((role, j) => {
    if (role && clauses[j].link !== "seq") fail(`content clause ${j + 1} must follow with " ; "`);
  });
}
