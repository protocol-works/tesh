// Spectral script: writes the Tesh Strata glyphs into the spectrogram of the
// rendered audio. Glyph height maps onto one octave (9 to 18 kHz, log
// frequency); glyph width maps onto the time span of the element it spells.
// Each bar is a block of evenly spaced sines with seeded phases, so its edges
// stay sharp in frequency.

import glyphsJson from "../../spec/glyphs.json" with { type: "json" };
import { type Signal, SR, ms, zeros, prng, hash32 } from "./dsp";

type Glyph = { id: string; class: string; advance: number; rects: number[][] };
const GLYPHS = glyphsJson.glyphs as Record<string, Glyph>;
const CAP = glyphsJson.cap;

export const SCRIPT_LOW_HZ = 9000; // baseline
export const SCRIPT_OCTAVES = 1; // glyph height in octaves
export const SCRIPT_GAIN = 0.06309573444801933; // -24 dB per bar
const SPACING_HZ = 60; // sine spacing inside a bar
const RAMP = ms(4);

// A span of time, in samples from the start of the utterance, spelled by a
// sequence of symbols.
export type Span = { at: number; len: number; syms: string[] };

const freq = (y: number) => SCRIPT_LOW_HZ * Math.pow(2, (SCRIPT_OCTAVES * y) / CAP);

function bar(f0: number, f1: number, len: number, seed: number): Signal {
  const y = zeros(len);
  const n = Math.max(1, Math.floor((f1 - f0) / SPACING_HZ));
  const a = SCRIPT_GAIN / Math.sqrt(n);
  const rnd = prng(seed);
  for (let j = 0; j < n; j++) {
    const f = f0 + (j + 0.5) * ((f1 - f0) / n);
    const ph = 2 * Math.PI * rnd();
    for (let i = 0; i < len; i++) y[i] += a * Math.sin((2 * Math.PI * f * i) / SR + ph);
  }
  const r = Math.min(RAMP, Math.floor(len / 2));
  for (let i = 0; i < r; i++) {
    y[i] *= i / r;
    y[len - 1 - i] *= i / r;
  }
  return y;
}

// Adds the script for all spans into `out` (in place).
export function writeScript(out: Signal, spans: Span[]): void {
  for (const span of spans) {
    const syms = span.syms.filter((s) => GLYPHS[s]);
    const total = syms.reduce((t, s) => t + GLYPHS[s].advance, 0);
    if (!total || span.len <= 0) continue;
    let x = 0;
    for (const s of syms) {
      const g = GLYPHS[s];
      const slot0 = span.at + (x / total) * span.len;
      const slotLen = (g.advance / total) * span.len;
      g.rects.forEach(([x0, y0, x1, y1], k) => {
        const t0 = Math.round(slot0 + (x0 / g.advance) * slotLen);
        const t1 = Math.round(slot0 + (x1 / g.advance) * slotLen);
        if (t1 <= t0) return;
        const b = bar(freq(y0), freq(y1), t1 - t0, hash32(`${g.id}:${k}`));
        for (let i = 0; i < b.length; i++) {
          const j = t0 + i;
          if (j >= 0 && j < out.length) out[j] += b[i];
        }
      });
      x += g.advance;
    }
  }
}
