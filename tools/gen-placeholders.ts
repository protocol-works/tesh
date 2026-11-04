// Generates deterministic placeholder roots so the synthesizer works end to end
// before the Stable Audio bank exists. Processes are saturated FM tones with
// inharmonic modulators at their assigned note; entities are noise textures.
// Replace each file with the curated Stable Audio sample and rerun
// `bun tools/freeze.ts`.
//
//   bun tools/gen-placeholders.ts

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  SR, ms, zeros, prng, hash32, envelope, biquad, onePole, fixed, sweep, peak,
  gain, saturate, mixInto,
} from "../js/src/dsp";
import { encodeWav } from "../js/src/wav";

const root = join(import.meta.dir, "..");
const lexPath = join(root, "lexicon", "lexicon.json");
const lex = JSON.parse(readFileSync(lexPath, "utf8"));

const noise = (len: number, rnd: () => number) => {
  const y = zeros(len);
  for (let i = 0; i < len; i++) y[i] = rnd() * 2 - 1;
  return y;
};
const decay = (rate: number, attack = ms(3)) => (i: number, n: number) =>
  (i < attack ? i / attack : Math.exp((-rate * (i - attack)) / (n - attack))) *
  (i > n - ms(8) ? (n - i) / ms(8) : 1);

// Processes: FM with an inharmonic modulator, decaying index, a short noise
// transient for bite, then saturation.
function processTone(id: string, f0: number): Float64Array {
  const rnd = prng(hash32(id));
  const len = ms(380 + Math.floor(rnd() * 120));
  const ratio = 1.37 + rnd() * 2.4;
  const index0 = 3 + rnd() * 6;
  const drive = 2 + rnd() * 3;
  let y = zeros(len);
  for (let i = 0; i < len; i++) {
    const t = i / SR;
    const idx = index0 * Math.exp((-6 * i) / len);
    y[i] = Math.sin(2 * Math.PI * f0 * t + idx * Math.sin(2 * Math.PI * f0 * ratio * t));
  }
  const tr = biquad(noise(ms(12), rnd), "bandpass", fixed(2500 + rnd() * 4000), 1.2);
  mixInto(y, envelope(tr, decay(4, 1)), 0, 1.5);
  y = saturate(y, drive);
  return envelope(y, decay(2.5 + rnd() * 2));
}

type Texture = (rnd: () => number) => Float64Array;
const textures: Record<string, Texture> = {
  // bitcrushed high hiss
  light: (rnd) => {
    const len = ms(420);
    const x = noise(len, rnd);
    for (let i = 0; i < len; i++) x[i] = x[i - (i % 7)];
    return envelope(saturate(biquad(x, "bandpass", fixed(6500), 0.8), 3), decay(2));
  },
  // dense crackle through a resonant filter
  water: (rnd) => {
    const len = ms(420);
    const x = zeros(len);
    for (let i = 0; i < len; i++) if (rnd() < 0.012) x[i] = rnd() * 2 - 1;
    return envelope(saturate(biquad(x, "bandpass", sweep(1800, 500), 6), 4), decay(2.5));
  },
  // distorted rumble
  ground: (rnd) => {
    const len = ms(460);
    const x = onePole(onePole(noise(len, rnd), fixed(140)), fixed(140));
    return envelope(saturate(gain(x, 12), 5), decay(2.5, ms(6)));
  },
  // hard-gated ticks
  pattern: (rnd) => {
    const len = ms(420);
    const x = biquad(noise(len, rnd), "bandpass", fixed(3200), 2);
    return envelope(saturate(x, 4), (i, n) => (Math.floor((i * 31) / SR) % 2 === 0 ? 1 : 0) * decay(1)(i, n));
  },
  // short distorted resonant thud
  body: (rnd) => {
    const len = ms(300);
    const x = biquad(noise(len, rnd), "bandpass", fixed(210), 9);
    return envelope(saturate(gain(x, 6), 4), decay(9, ms(2)));
  },
  // granular sand: short bursts at random times and bands
  time: (rnd) => {
    const len = ms(460);
    const y = zeros(len);
    for (let g = 0; g < 40; g++) {
      const at = Math.floor(rnd() * (len - ms(10)));
      const grain = biquad(noise(ms(8), rnd), "bandpass", fixed(1500 + rnd() * 6000), 3);
      mixInto(y, envelope(grain, (i, n) => Math.sin((Math.PI * i) / n)), at, 2);
    }
    return envelope(saturate(y, 3), decay(0.8));
  },
  // metallic comb ring
  other: (rnd) => {
    const len = ms(440);
    const x = noise(ms(20), rnd);
    const y = zeros(len);
    const d = Math.round(SR / 437);
    for (let i = 0; i < len; i++) y[i] = (i < x.length ? x[i] : 0) + (i >= d ? 0.92 * y[i - d] : 0);
    return envelope(saturate(biquad(y, "bandpass", fixed(2600), 1.5), 3), decay(3));
  },
};

for (const r of lex.roots) {
  const rnd = prng(hash32(r.id) ^ 0x5eed);
  let y = r.class === "process" ? processTone(r.id, r.f0_hz) : textures[r.id](rnd);
  y = gain(y, 0.7079457843841379 / peak(y)); // -3 dBFS
  writeFileSync(join(root, "lexicon", r.file), encodeWav([Float32Array.from(y)], SR));
  r.seed = hash32(r.id);
  r.status = "placeholder";
}
writeFileSync(lexPath, JSON.stringify(lex, null, 2) + "\n");
console.log(`wrote ${lex.roots.length} placeholder roots`);
