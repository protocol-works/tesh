// Renders the golden vectors with the TypeScript synthesizer. The Python
// synthesizer must reproduce each within the residual in vectors/cases.json.
// Stored as 16-bit PCM to keep the repository small; quantization sits near
// -90 dB, well below the -60 dB tolerance.
//
//   bun tools/gen-vectors.ts

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parse, format, render, SR } from "../js/src/index";
import { encodeWav } from "../js/src/wav";
import { loadBank } from "../js/src/bank";

const dir = join(import.meta.dir, "..", "vectors");
const bank = loadBank();
const lines = readFileSync(join(dir, "cases.txt"), "utf8").split("\n").map((l) => l.trim()).filter(Boolean);
const cases = lines.map((text, k) => {
  const ir = parse(text);
  const id = String(k + 1).padStart(2, "0");
  for (const ch of [2, 1] as const) {
    writeFileSync(join(dir, `${id}-${ch === 2 ? "stereo" : "mono"}.wav`), encodeWav(render(text, { bank, channels: ch }), SR, 16));
  }
  return { id, text, word: format(ir, "word"), ir };
});
writeFileSync(join(dir, "cases.json"), JSON.stringify({ max_residual_db: -60, cases }, null, 2) + "\n");
console.log(`wrote ${cases.length} vectors`);
