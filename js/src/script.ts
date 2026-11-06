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
export const BANDS: [number, number][] = [[250, 5], [8000, 1 / 3]]; // drawn shapes: [low Hz, octaves]
export const SCRIPT_LOW_HZ = BANDS[0][0];
// The chord channel: above the drawn machine script, each glyph is held as a
// steady chord, one tone per cell of its shape (9 zones by CHORD_COLS
// columns), for the first 1 - CHORD_GUARD of its slot. A room smears time,
// not pitch, so chords survive reverb that blurs drawn shapes.
export const CHORD_LOW_HZ = BANDS[BANDS.length - 1][0] * Math.pow(2, BANDS[BANDS.length - 1][1]);
export const CHORD_HIGH_HZ = 16000;
export const SCRIPT_HIGH_HZ = CHORD_HIGH_HZ;
export const CHORD_COLS = 10; // the roots' own grid: every pair of roots differs in 4 cells
export const CHORD_GUARD = 0.45; // silence after each chord, so a room's tail can fade
const CHORD_GAIN = 0.036; // per tone
const ZONES: [number, number][] = [
  [0, 120], [120, 200], [200, 320], [320, 400], [400, 520], [520, 600], [600, 720], [720, 800], [800, 920],
];
export const N_TONES = ZONES.length * CHORD_COLS;
const CHORD_BIN_HZ = SR / 2048; // tones sit on exact bins of a 2048-point analysis

// Tone k (zone-major), on an exact analysis bin, at least two bins from its
// neighbors, so a steady tone leaks nothing into the next tone's bin.
export function chordHz(k: number): number {
  const lo = Math.ceil(CHORD_LOW_HZ / CHORD_BIN_HZ) + 1;
  const hi = Math.floor(CHORD_HIGH_HZ / CHORD_BIN_HZ) - 1;
  return (lo + Math.floor((k * (hi - lo)) / (N_TONES - 1))) * CHORD_BIN_HZ;
}

// The glyph's ink box as cells: zone centers by column centers.
export function glyphCells(g: { rects: number[][] }): number[] {
  const x0 = Math.min(...g.rects.map((r) => r[0]));
  const x1 = Math.max(...g.rects.map((r) => r[2]));
  const out: number[] = [];
  ZONES.forEach(([a, b], z) => {
    const yc = (a + b) / 2;
    for (let c = 0; c < CHORD_COLS; c++) {
      const xc = x0 + ((c + 0.5) * (x1 - x0)) / CHORD_COLS;
      if (g.rects.some(([rx0, ry0, rx1, ry1]) => rx0 <= xc && xc <= rx1 && ry0 <= yc && yc <= ry1)) out.push(z * CHORD_COLS + c);
    }
  });
  return out;
}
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
  writeChords(out, spans);
}

// every glyph slot: [start, length, symbol]
function slots(spans: Span[]): [number, number, string][] {
  const out: [number, number, string][] = [];
  for (const span of spans) {
    const syms = span.syms.filter((s) => GLYPHS[s]);
    const total = syms.reduce((t, s) => t + GLYPHS[s].advance, 0);
    if (!total || span.len <= 0) continue;
    let x = 0;
    for (const s of syms) {
      const g = GLYPHS[s];
      const c0 = Math.round(span.at + (x / total) * span.len);
      const c1 = Math.round(span.at + ((x + g.advance) / total) * span.len);
      out.push([c0, c1 - c0, s]);
      x += g.advance;
    }
  }
  return out;
}

// Each glyph's cells as a steady chord over its slot, then silence.
// The check chord: after the last glyph, a 24-bit hash of every glyph in
// spoken order. Each bit is a pair of tones, exactly one of which sounds, so a
// reader compares the two and needs no level threshold. A decoder keeps the
// reading whose hash matches: a glyph a room or a codec turned into another
// valid glyph no longer passes.
export const CHECK_BITS = 24; // 12 let a long search find a wrong reading that matched by chance
const CHECK_GAP_S = 0.03;
const CHECK_HOLD_S = 0.12;

/** (tone for 0, tone for 1) per bit, spread over the chord band. */
export function checkTones(): [number, number][] {
  const k = Array.from({ length: 2 * CHECK_BITS }, (_, i) => Math.round((i * (N_TONES - 1)) / (2 * CHECK_BITS - 1)));
  return Array.from({ length: CHECK_BITS }, (_, b) => [k[2 * b], k[2 * b + 1]] as [number, number]);
}

/** Advance the hash by one glyph: rotate by 5 bits, mix in the glyph. */
export function checkStep(h: number, sym: string): number {
  const m = (1 << CHECK_BITS) - 1;
  h = ((h << 5) | (h >> (CHECK_BITS - 5))) & m;
  return (h ^ (hash32(GLYPHS[sym].id) & m)) >>> 0;
}

export function checkHash(syms: string[]): number {
  let h = 0;
  for (const s of syms) h = checkStep(h, s);
  return h;
}

// The envelope: every utterance opens and closes with a marker chord, the
// chord band as a checkerboard of tones (zone + column even to open, odd to
// close). No glyph comes near either, and they share no tone, so together they
// also show a reader how loud each of the 90 tones arrives through this
// speaker, room and microphone. A reader takes only what lies between them.
const MARK_HOLD_S = 0.1;
const MARK_GAP_S = 0.12; // long enough for a far room to swallow the marker's tail
export const LEAD_S = MARK_HOLD_S + MARK_GAP_S; // room before the first glyph for the opening marker

export function markTones(parity: number): number[] {
  return Array.from({ length: N_TONES }, (_, k) => k).filter((k) => (Math.floor(k / CHORD_COLS) + (k % CHORD_COLS)) % 2 === parity);
}

/** A steady chord of the given tones at c0, held for `held` samples. */
function holdChord(out: Signal, c0: number, held: number, tones: number[], rnd: () => number): void {
  const y = zeros(held);
  for (const k of tones) {
    const ph = 2 * Math.PI * rnd();
    const f = chordHz(k);
    // rotating phasor, re-anchored every 1024 samples (as in bar())
    const dc = Math.cos((2 * Math.PI * f) / SR), ds = Math.sin((2 * Math.PI * f) / SR);
    let c = 0, sn = 0;
    for (let i = 0; i < held; i++) {
      if ((i & 1023) === 0) {
        const p = (2 * Math.PI * f * i) / SR + ph;
        c = Math.cos(p); sn = Math.sin(p);
      }
      y[i] += CHORD_GAIN * sn;
      const c2 = c * dc - sn * ds;
      sn = sn * dc + c * ds;
      c = c2;
    }
  }
  const r = Math.min(RAMP, Math.floor(held / 2));
  for (let i = 0; i < r; i++) {
    y[i] *= i / r;
    y[held - 1 - i] *= i / r;
  }
  for (let i = 0; i < held; i++) {
    const j = c0 + i;
    if (j >= 0 && j < out.length) out[j] += y[i];
  }
}

export function writeChords(out: Signal, spans: Span[]): void {
  const all = slots(spans);
  for (const [c0, n, s] of all) {
    const held = Math.floor(n * (1 - CHORD_GUARD));
    if (held <= 0) continue;
    holdChord(out, c0, held, glyphCells(GLYPHS[s]), prng(hash32(GLYPHS[s].id + ":chord")));
  }
  if (!all.length) return;
  const start = Math.min(...all.map(([c0]) => c0));
  const end = Math.max(...all.map(([c0, n]) => c0 + n));
  const hold = ms(MARK_HOLD_S * 1000), gap = ms(MARK_GAP_S * 1000);
  holdChord(out, start - gap - hold, hold, markTones(0), prng(hash32("open")));
  const h = checkHash(all.map(([, , s]) => s));
  const tones = checkTones().map(([t0, t1], b) => ((h >> b) & 1 ? t1 : t0));
  const c0 = end + ms(CHECK_GAP_S * 1000), held = ms(CHECK_HOLD_S * 1000);
  holdChord(out, c0, held, tones, prng(hash32("check")));
  holdChord(out, c0 + held + gap, hold, markTones(1), prng(hash32("close")));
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
