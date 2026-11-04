// Node/Bun loader for the root bank. Browser code builds a Bank itself from
// fetched files with decodeWav + toMono.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Lexicon } from "./grammar";
import { defaultLexicon } from "./grammar";
import type { Bank } from "./render";
import { decodeWav, toMono } from "./wav";

export const defaultLexiconDir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "lexicon");

export function loadBank(lex: Lexicon = defaultLexicon, dir = defaultLexiconDir): Bank {
  const bank: Bank = new Map();
  for (const r of lex.roots) {
    const w = decodeWav(readFileSync(join(dir, r.file)));
    if (w.sampleRate !== lex.sample_rate) {
      throw new Error(`${r.file}: sample rate ${w.sampleRate}, lexicon expects ${lex.sample_rate}`);
    }
    bank.set(r.id, Float64Array.from(toMono(w)));
  }
  return bank;
}
