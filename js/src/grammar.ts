import grammarJson from "../../spec/grammar.json" with { type: "json" };
import lexiconJson from "../../lexicon/lexicon.json" with { type: "json" };

export type Current = "bud" | "go" | "hold" | "settle" | "echo" | "fade" | "lean";
export type Role =
  | "lead" | "with" | "through" | "toward" | "from" | "between" | "about" | "as" | "like" | "witness";
export type Op = "not" | "return" | "very" | "more" | "can" | "maybe";
export type Link = "seq" | "cond" | "cause" | "so" | "but" | "before" | "after";
export type Mood = "state" | "ask" | "urge";

export type Participant = { ref: string[]; role: Role };
export type Clause = {
  link?: Link;
  ops: Op[];
  root: string[];
  current: Current;
  participants: Participant[];
};
export type Sentence = { mood: Mood; clauses: Clause[] };
export type Ir = { tesh: string; lexicon: string; sentences: Sentence[] };

export type RootEntry = {
  id: string;
  sym: string;
  class: "process" | "entity";
  gloss: string[];
  note?: string;
  f0_hz?: number;
  file: string;
  [k: string]: unknown;
};
export type Lexicon = {
  lexicon: string;
  sample_rate: number;
  roots: RootEntry[];
  [k: string]: unknown;
};

export const grammar = grammarJson;
export const defaultLexicon = lexiconJson as Lexicon;

export const ROLE_ORDER = grammar.roles.map((r) => r.id) as Role[];
export const MAX_COMPOUND = 3;

type Entry = { id: string; sym: string };
const bimap = (entries: Entry[]) => ({
  bySym: new Map(entries.map((e) => [e.sym, e.id])),
  byId: new Map(entries.map((e) => [e.id, e.sym])),
});

export const currents = bimap(grammar.currents);
export const roles = bimap(grammar.roles);
export const ops = bimap(grammar.ops);
export const pronouns = bimap(grammar.pronouns);
export const quantifiers = bimap(grammar.quantifiers);
export const determiners = bimap(grammar.determiners);
// octal digits (grammar 0.6): word, symbol and value
export const digits = bimap(grammar.digits);
export const digitValue = new Map(grammar.digits.map((d) => [d.id, d.value]));
export const MAX_DIGITS = 12;
// degree prefixes: the operators very and more, used inside a participant
export const DEGREES = new Set<string>(grammar.degrees);
export const determinerHz = new Map(
  grammar.determiners.filter((d) => "hz" in d).map((d) => [d.id, (d as { hz: number }).hz]),
);
export const links = bimap(grammar.links);
export const linkWords = new Map(grammar.links.map((l) => [l.word, l.id]));
export const linkWordById = new Map(grammar.links.map((l) => [l.id, l.word]));
export const pronounHz = new Map(grammar.pronouns.map((p) => [p.id, p.hz]));
export const CONTENT = grammar.content;

export function rootMaps(lex: Lexicon) {
  return {
    bySym: new Map(lex.roots.map((r) => [r.sym, r.id])),
    byId: new Map(lex.roots.map((r) => [r.id, r])),
  };
}

export class TeshError extends Error {
  constructor(
    message: string,
    readonly pos: number,
    readonly text: string,
  ) {
    const chars = [...text];
    const caret = " ".repeat(pos) + "^";
    super(`${message} at ${pos}\n  ${chars.join("")}\n  ${caret}`);
    this.name = "TeshError";
  }
}
