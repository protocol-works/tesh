// Freezes the root bank: records sha256 and duration of every root file in
// lexicon.json and checks format. Run after replacing or adding root audio.
//
//   bun tools/freeze.ts

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { decodeWav } from "../js/src/wav";

const root = join(import.meta.dir, "..");
const lexPath = join(root, "lexicon", "lexicon.json");
const lex = JSON.parse(readFileSync(lexPath, "utf8"));

let problems = 0;
for (const r of lex.roots) {
  const bytes = readFileSync(join(root, "lexicon", r.file));
  const w = decodeWav(bytes);
  if (w.sampleRate !== lex.sample_rate) {
    console.error(`${r.id}: sample rate ${w.sampleRate}, expected ${lex.sample_rate}`);
    problems++;
  }
  const n = w.channels[0].length;
  r.duration_ms = Math.round((n / w.sampleRate) * 1000);
  if (r.duration_ms < 150 || r.duration_ms > 1200) {
    console.error(`${r.id}: duration ${r.duration_ms} ms is outside 150 to 1200 ms`);
    problems++;
  }
  r.sha256 = createHash("sha256").update(bytes).digest("hex");
}
writeFileSync(lexPath, JSON.stringify(lex, null, 2) + "\n");
console.log(`froze ${lex.roots.length} roots${problems ? `, ${problems} problem(s)` : ""}`);
process.exit(problems ? 1 : 0);
