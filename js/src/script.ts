// Spectral script: writes the Tesh Strata glyphs into the spectrogram of the
// rendered audio, twice: in the sound (250 Hz to 8 kHz) and above it (8 to
// 16 kHz, for machines). Glyph height maps onto each band (log
// frequency); glyph width maps onto the time span of the element it spells.
// Each bar is a block of sines 20 Hz apart with seeded phases, so its edges
// stay sharp. Before the glyphs are written, the sound is carved: inside each
// glyph's cell (its time slot, the whole script band) it drops by CARVE_DB
// wherever none of the glyph's bars sound, so the glyph stands out of the
// sound it is written on.

import glyphsJson from "../../spec/glyphs.json" with { type: "json" };
import { type Signal, SR, ms, zeros, prng, hash32 } from "./dsp";

type Glyph = { id: string; class: string; advance: number; rects: number[][] };
const GLYPHS = glyphsJson.glyphs as Record<string, Glyph>;
const CAP = glyphsJson.cap;

// Two copies of the script, at the same times: the visual script in the sound
// (250 Hz to 8 kHz, carved into it) and a condensed machine script above it
// (8 to 16 kHz, where the band-limited roots leave nothing else).
export const BANDS: [number, number][] = [[250, 5], [8000, 1]]; // [low Hz, octaves]
export const SCRIPT_LOW_HZ = BANDS[0][0];
export const SCRIPT_HIGH_HZ = BANDS[BANDS.length - 1][0] * Math.pow(2, BANDS[BANDS.length - 1][1]);
export const SCRIPT_GAIN = 0.12589254117941673; // -18 dB
const SPACING_HZ = 20; // sine spacing inside a bar
const RAMP = ms(4);
export const CARVE_DB = -30;
const CARVE = Math.pow(10, CARVE_DB / 20);
const N_FFT = 2048;

// The script needs time to be written: at least MIN_SCALE samples per design
// unit of the glyphs' advances, so a short sound still gets readable glyphs.
export const MIN_SCALE = 10;
export function scriptLength(syms: string[]): number {
  return MIN_SCALE * syms.reduce((t, s) => t + (GLYPHS[s]?.advance ?? 0), 0);
}

// A span of time, in samples from the start of the utterance, spelled by a
// sequence of symbols.
export type Span = { at: number; len: number; syms: string[] };

const freq = (y: number, band = 0) => BANDS[band][0] * Math.pow(2, (BANDS[band][1] * y) / CAP);

function bar(f0: number, f1: number, len: number, seed: number): Signal {
  const y = zeros(len);
  const n = Math.max(1, Math.floor((f1 - f0) / SPACING_HZ));
  const a = SCRIPT_GAIN * Math.sqrt(SPACING_HZ / 1000);
  const rnd = prng(seed);
  for (let j = 0; j < n; j++) {
    const f = f0 + (j + 0.5) * ((f1 - f0) / n);
    const ph = 2 * Math.PI * rnd();
    // rotating phasor: (c, s) = (cos, sin) of the phase, advanced per sample;
    // re-anchored every 1024 samples so rounding cannot accumulate
    const dc = Math.cos((2 * Math.PI * f) / SR);
    const ds = Math.sin((2 * Math.PI * f) / SR);
    let c = 0;
    let sn = 0;
    for (let i = 0; i < len; i++) {
      if ((i & 1023) === 0) {
        const p = (2 * Math.PI * f * i) / SR + ph;
        c = Math.cos(p);
        sn = Math.sin(p);
      }
      y[i] += a * sn;
      const c2 = c * dc - sn * ds;
      sn = sn * dc + c * ds;
      c = c2;
    }
  }
  const r = Math.min(RAMP, Math.floor(len / 2));
  for (let i = 0; i < r; i++) {
    y[i] *= i / r;
    y[len - 1 - i] *= i / r;
  }
  return y;
}

// Every glyph bar: its time range, frequency range, seed, and its glyph's cell.
type Bar = { t0: number; t1: number; f0: number; f1: number; seed: number; c0: number; c1: number };

function layout(spans: Span[]): Bar[] {
  const out: Bar[] = [];
  for (const span of spans) {
    const syms = span.syms.filter((s) => GLYPHS[s]);
    const total = syms.reduce((t, s) => t + GLYPHS[s].advance, 0);
    if (!total || span.len <= 0) continue;
    let x = 0;
    for (const s of syms) {
      const g = GLYPHS[s];
      const slot0 = span.at + (x / total) * span.len;
      const slotLen = (g.advance / total) * span.len;
      const c0 = Math.round(slot0);
      const c1 = Math.round(slot0 + slotLen);
      g.rects.forEach(([x0, y0, x1, y1], k) => {
        const t0 = Math.round(slot0 + (x0 / g.advance) * slotLen);
        const t1 = Math.round(slot0 + (x1 / g.advance) * slotLen);
        if (t1 > t0) {
          for (let band = 0; band < BANDS.length; band++) {
            const seed = hash32(`${g.id}:${k}` + (band ? `:${band}` : ""));
            out.push({ t0, t1, f0: freq(y0, band), f1: freq(y1, band), seed, c0, c1 });
          }
        }
      });
      x += g.advance;
    }
  }
  return out;
}

// Adds the script for all spans into `out` (in place).
export function writeScript(out: Signal, spans: Span[]): void {
  for (const b of layout(spans)) {
    const y = bar(b.f0, b.f1, b.t1 - b.t0, b.seed);
    for (let i = 0; i < y.length; i++) {
      const j = b.t0 + i;
      if (j >= 0 && j < out.length) out[j] += y[i];
    }
  }
}

const TW_RE = new Float64Array(N_FFT / 2);
const TW_IM = new Float64Array(N_FFT / 2);
for (let k = 0; k < N_FFT / 2; k++) {
  TW_RE[k] = Math.cos((2 * Math.PI * k) / N_FFT);
  TW_IM[k] = Math.sin((2 * Math.PI * k) / N_FFT);
}

// In-place iterative radix-2 complex FFT of length N_FFT; inverse without
// the 1/n scale.
function fft(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const step = n / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = TW_RE[k * step];
        const wi = inverse ? TW_IM[k * step] : -TW_IM[k * step];
        const a = i + k;
        const b = a + len / 2;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

// Carves the sound around the glyphs (returns a new signal). STFT mask, Hann
// windows, hop N_FFT/4; frames without a cut add nothing (difference form of
// the overlap-add, which reconstructs exactly).
export function carve(x: Signal, spans: Span[]): Signal {
  const bars = layout(spans);
  if (!bars.length) return x;
  const n = N_FFT;
  const hop = n / 4;
  const lo = SCRIPT_LOW_HZ;
  const hi = SCRIPT_HIGH_HZ;
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  const pad = new Float64Array(x.length + 2 * n);
  pad.set(x, n);
  const y = pad.slice();
  const g = new Float64Array(n / 2 + 1);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const frames = Math.floor((pad.length - n) / hop) + 1;
  for (let m = 0; m < frames; m++) {
    const s = m * hop;
    const c = s + n / 2 - n;
    const cells = bars.filter((b) => b.c0 <= c && c < b.c1);
    if (!cells.length) continue;
    let any = false;
    for (let k = 0; k <= n / 2; k++) {
      const f = (k * SR) / n;
      let keep = false;
      for (const b of cells) if (b.t0 <= c && c < b.t1 && f >= b.f0 && f <= b.f1) keep = true;
      g[k] = f >= lo && f <= hi && !keep ? CARVE - 1 : 0;
      if (g[k]) any = true;
    }
    if (!any) continue;
    for (let i = 0; i < n; i++) {
      re[i] = pad[s + i] * w[i];
      im[i] = 0;
    }
    fft(re, im, false);
    for (let k = 0; k <= n / 2; k++) {
      re[k] *= g[k];
      im[k] *= g[k];
      if (k > 0 && k < n / 2) {
        re[n - k] = re[k];
        im[n - k] = -im[k];
      }
    }
    fft(re, im, true);
    for (let i = 0; i < n; i++) y[s + i] += (w[i] * re[i]) / n / 1.5;
  }
  return y.slice(n, n + x.length);
}
