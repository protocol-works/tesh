// Generates deterministic placeholder roots so the synthesizer works end to end
// before the Stable Audio bank exists. Pitched processes are additive tones at
// their assigned note; entities are filtered noise. Replace each file with the
// curated Stable Audio sample and rerun `bun tools/freeze.ts`.
//
//   bun tools/gen-placeholders.ts

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  SR, ms, zeros, prng, hash32, envelope, biquad, fixed, peak, gain,
} from "../js/src/dsp";
import { encodeWav } from "../js/src/wav";

const root = join(import.meta.dir, "..");
const lexPath = join(root, "lexicon", "lexicon.json");
const lex = JSON.parse(readFileSync(lexPath, "utf8"));

type Noise = { center: number; q: number; decay: number; tick?: number; len?: number };
const entities: Record<string, Noise> = {
  light: { center: 7000, q: 2, decay: 2 },
  water: { center: 1100, q: 9, decay: 9, len: 300 },
  ground: { center: 90, q: 0.9, decay: 3 },
  pattern: { center: 3200, q: 3, decay: 1, tick: 28 },
  body: { center: 320, q: 2.5, decay: 10, len: 300 },
  time: { center: 4200, q: 1, decay: 0.8 },
  other: { center: 1800, q: 1.5, decay: 2.5 },
};

function processTone(id: string, f0: number): Float64Array {
  const len = ms(420);
  const rnd = prng(hash32(id));
  const weights = Array.from({ length: 6 }, (_, k) => (0.2 + 0.8 * rnd()) / (k + 1));
  const y = zeros(len);
  for (let i = 0; i < len; i++) {
    let s = 0;
    for (let k = 0; k < weights.length; k++) {
      s += weights[k] * Math.sin((2 * Math.PI * f0 * (k + 1) * i) / SR);
    }
    y[i] = s;
  }
  const a = ms(12);
  return envelope(y, (i, n) => (i < a ? i / a : Math.exp((-3 * (i - a)) / (n - a))) * (i > n - ms(10) ? (n - i) / ms(10) : 1));
}

function entityNoise(id: string, p: Noise): Float64Array {
  const len = ms(p.len ?? 420);
  const rnd = prng(hash32(id));
  let y = zeros(len);
  for (let i = 0; i < len; i++) y[i] = rnd() * 2 - 1;
  y = biquad(y, "bandpass", fixed(p.center), p.q);
  const a = ms(4);
  return envelope(y, (i, n) => {
    const env = i < a ? i / a : Math.exp((-p.decay * (i - a)) / (n - a));
    const tick = p.tick ? (Math.floor((i * p.tick) / SR) % 2 === 0 ? 1 : 0.05) : 1;
    const out = i > n - ms(10) ? (n - i) / ms(10) : 1;
    return env * tick * out;
  });
}

for (const r of lex.roots) {
  let y = r.class === "process" ? processTone(r.id, r.f0_hz) : entityNoise(r.id, entities[r.id]);
  y = gain(y, 0.7079457843841379 / peak(y)); // -3 dBFS
  const bytes = encodeWav([Float32Array.from(y)], SR);
  writeFileSync(join(root, "lexicon", r.file), bytes);
  r.seed = hash32(r.id);
  r.status = "placeholder";
}
writeFileSync(lexPath, JSON.stringify(lex, null, 2) + "\n");
console.log(`wrote ${lex.roots.length} placeholder roots`);
