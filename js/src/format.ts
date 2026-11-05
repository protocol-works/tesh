import {
  type Clause, type Ir, type Lexicon, type Participant,
  CONTENT, DEGREES, currents, defaultLexicon, determiners, digits, grammar, linkWordById, links, ops,
  pronouns, quantifiers, roles,
} from "./grammar";

export type Form = "sym" | "word";

export function format(ir: Ir, form: Form = "sym", lex: Lexicon = defaultLexicon): string {
  const rootSym = new Map(lex.roots.map((r) => [r.id, r.sym]));
  const sym = (id: string) =>
    id === CONTENT.id ? CONTENT.sym
    : quantifiers.byId.get(id) ?? digits.byId.get(id) ?? determiners.byId.get(id) ?? (DEGREES.has(id) ? ops.byId.get(id) : undefined)
      ?? pronouns.byId.get(id) ?? rootSym.get(id) ?? "?";

  const participant = (p: Participant) =>
    form === "sym"
      ? p.ref.map(sym).join("") + roles.byId.get(p.role)
      : `${p.ref.join("+")}-${p.role}`;

  const clause = (c: Clause) => {
    if (form === "sym") {
      const head = c.ops.map((o) => ops.byId.get(o)).join("") + c.root.map(sym).join("") + currents.byId.get(c.current);
      return c.participants.length ? `${head} : ${c.participants.map(participant).join(" ")}` : head;
    }
    const head = [...c.ops, `${c.root.join("+")}-${c.current}`].join(" ");
    return c.participants.length ? `${head}: ${c.participants.map(participant).join(", ")}` : head;
  };

  return ir.sentences
    .map((s) => {
      let out = "";
      s.clauses.forEach((c, i) => {
        if (i > 0) {
          const l = c.link ?? "seq";
          out += ` ${form === "sym" ? links.byId.get(l) : linkWordById.get(l)} `;
        }
        out += clause(c);
      });
      const mark = grammar.moods.find((m) => m.id === s.mood)?.mark;
      return mark ? `${out} ${mark}` : out;
    })
    .join(" . ");
}
