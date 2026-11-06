// Decoder: Tesh audio back to Tesh text, by reading the machine script.
// Mirrors py/tesh/decode.py.
//
// Every element of a Tesh utterance carries its Strata glyphs twice: in the
// sound, for the eye, and condensed above it in 8 to 16 kHz, where the
// band-limited roots leave nothing else. The decoder reads the machine band:
//   1. image   STFT power per Strata zone (five levels and four gaps)
//   2. ink     zones within THRESH_DB of the script's level
//   3. blobs   runs of frames that carry ink; a glyph is one to four blobs
//   4. glyphs  beam search over blob groups: shape match, shared time scale
//              and predicted gaps within an element, valid Tesh in spoken order
//   5. text    spoken order back to written Tesh

// Self-contained for the browser: reads the grammar and glyph geometry
// directly, so a web bundle does not carry the lexicon.
import glyphsJson from "../../spec/glyphs.json" with { type: "json" };
import grammarJson from "../../spec/grammar.json" with { type: "json" };

const SR = 48000;
export const DECODER_BANDS: [number, number][] = [[250, 5], [8000, 1 / 3]]; // must equal script.ts
const BANDS = DECODER_BANDS;
const DEGREES = new Set<string>(grammarJson.degrees);
const roles = { bySym: new Map(grammarJson.roles.map((r) => [r.sym, r.id])) };
const LINK_WORD = new Map<string, string>(grammarJson.links.map((l) => [l.sym, l.word]));

type Glyph = { id: string; class: string; advance: number; rects: number[][] };
const GLYPHS = glyphsJson.glyphs as Record<string, Glyph>;
const CAP = glyphsJson.cap;

const [LOW_HZ, OCTAVES] = BANDS[BANDS.length - 1];
const N_FFT = 1024; // the drawn band is a third of an octave: about 4 bins per zone
const HOP = 64;
const ZONES: [number, number][] = [
  [0, 120], [120, 200], [200, 320], [320, 400], [400, 520], [520, 600], [600, 720], [720, 800], [800, 920],
];
const ROWS = ZONES.map(([a, b]) => (a + b) / 2);
const NZ = ZONES.length;
const NX = 24;
const THRESH_DB = 15;
const MIN_FRAMES = 3;
const TOP_K = 12;
const MAX_BLOBS = 4;
const BEAM = 400;

const freq = (y: number) => LOW_HZ * Math.pow(2, (OCTAVES * y) / CAP);

// ---------- FFT ----------

function fftReal(re: Float64Array, im: Float64Array): void {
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
    const ang = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        const a = i + k, b = a + len / 2;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

// ---------- image and ink ----------

// dB power per Strata zone of the machine band: [zone][frame]
export function image(x: Float64Array): Float64Array[] {
  const n = 1 + Math.max(0, Math.floor((x.length - N_FFT) / HOP));
  const w = new Float64Array(N_FFT);
  // numpy.hanning: symmetric
  for (let i = 0; i < N_FFT; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N_FFT - 1));
  const bins = ZONES.map(([a, b]) => {
    const lo = freq(a), hi = freq(b);
    const out: number[] = [];
    for (let k = 0; k <= N_FFT / 2; k++) {
      const f = (k * SR) / N_FFT;
      if (f >= lo + 0.1 * (hi - lo) && f <= hi - 0.1 * (hi - lo)) out.push(k);
    }
    return out;
  });
  const img = ZONES.map(() => new Float64Array(n));
  const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
  for (let m = 0; m < n; m++) {
    const s = m * HOP;
    for (let i = 0; i < N_FFT; i++) {
      re[i] = (s + i < x.length ? x[s + i] : 0) * w[i];
      im[i] = 0;
    }
    fftReal(re, im);
    for (let z = 0; z < NZ; z++) {
      let p = 0;
      for (const k of bins[z]) p += re[k] * re[k] + im[k] * im[k];
      img[z][m] = 10 * Math.log10(p / Math.max(1, bins[z].length) + 1e-24);
    }
  }
  return img;
}

function percentile(values: Float64Array, q: number): number {
  const v = Array.from(values).sort((a, b) => a - b);
  const pos = (q / 100) * (v.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

export function ink(img: Float64Array[]): Uint8Array[] {
  const n = img[0].length;
  const all = new Float64Array(NZ * n);
  img.forEach((r, z) => all.set(r, z * n));
  const ref = percentile(all, 99);
  const b = img.map((r) => Uint8Array.from(r, (v) => (v > ref - THRESH_DB ? 1 : 0)));
  // a gap zone holds ink only as a post joining the levels on both sides
  for (let g = 1; g < NZ - 1; g += 2) for (let i = 0; i < n; i++) b[g][i] &= b[g - 1][i] & b[g + 1][i];
  // keep runs of at least MIN_FRAMES
  return b.map((row) => {
    const out = new Uint8Array(n);
    let i = 0;
    while (i < n) {
      if (row[i]) {
        let j = i;
        while (j < n && row[j]) j++;
        if (j - i >= MIN_FRAMES) out.fill(1, i, j);
        i = j;
      } else i++;
    }
    return out;
  });
}

// ---------- glyph shapes ----------

type Template = { cells: Uint8Array; x0: number; x1: number };

function template(g: Glyph): Template {
  const x0 = Math.min(...g.rects.map((r) => r[0]));
  const x1 = Math.max(...g.rects.map((r) => r[2]));
  const cells = new Uint8Array(NZ * NX);
  for (const [rx0, ry0, rx1, ry1] of g.rects) {
    for (let z = 0; z < NZ; z++) {
      if (!(ROWS[z] >= ry0 && ROWS[z] <= ry1)) continue;
      for (let c = 0; c < NX; c++) {
        const xc = x0 + ((c + 0.5) * (x1 - x0)) / NX;
        if (xc >= rx0 && xc <= rx1) cells[z * NX + c] = 1;
      }
    }
  }
  return { cells, x0, x1 };
}

const SYMS = Object.keys(GLYPHS);
const TEMPLATES = new Map(SYMS.map((s) => [s, template(GLYPHS[s])]));

function raster(b: Uint8Array[], a: number, e: number): Uint8Array {
  const out = new Uint8Array(NZ * NX);
  const len = e - a;
  for (let c = 0; c < NX; c++) {
    const lo = Math.floor((c * len) / NX);
    const hi = Math.max(lo + 1, Math.ceil(((c + 1) * len) / NX));
    for (let z = 0; z < NZ; z++) {
      let s = 0;
      for (let k = lo; k < hi; k++) s += b[z][a + k];
      if (s / (hi - lo) > 0.5) out[z * NX + c] = 1;
    }
  }
  return out;
}

function iou(a: Uint8Array, b: Uint8Array): number {
  let i = 0, u = 0;
  for (let k = 0; k < a.length; k++) {
    i += a[k] & b[k];
    u += a[k] | b[k];
  }
  return u ? i / u : 0;
}

// ---------- grammar of spoken units ----------

const cls = (s: string) => GLYPHS[s].class;
type Unit = [number, boolean, boolean, boolean, boolean, boolean, number, boolean, boolean];
// ops, degree_only, quant, num, det, hdeg, heads, pron, content
const EMPTY: Unit = [0, true, false, false, false, false, 0, false, false];
// in_unit, unit, clause_has_root, mood_done
type State = [boolean, Unit, boolean, boolean];

function step(state: State, sym: string): State | null {
  const [inUnit, u, root, mood] = state;
  const [ops, degOnly, q, num, det, hdeg, heads, pron, content] = u;
  const c = cls(sym);
  const gid = GLYPHS[sym].id;
  if (mood && c !== "break") return null;
  if (c === "link") return !inUnit && root ? [false, EMPTY, false, false] : null;
  if (c === "mood") return !inUnit && root ? [false, EMPTY, false, true] : null;
  if (c === "break") return !inUnit && (root || mood) ? [false, EMPTY, false, false] : null;
  if (content) return c === "role" ? [false, EMPTY, root, false] : null;
  if (c === "op") {
    if (heads) return null;
    if (!(q || num || det)) return [true, [ops + 1, degOnly && DEGREES.has(gid), q, num, det, hdeg, heads, pron, content], root, false];
    if (DEGREES.has(gid) && !hdeg) return [true, [ops, degOnly, q, num, det, true, heads, pron, content], root, false];
    return null;
  }
  if (c === "quantifier") {
    if (heads || q || num || det || hdeg || ops > 1 || (ops && !degOnly)) return null;
    return [true, [ops, degOnly, true, num, det, hdeg, heads, pron, content], root, false];
  }
  if (c === "numeral") {
    if (heads || q || det || hdeg || ops) return null;
    return [true, [ops, degOnly, q, true, det, hdeg, heads, pron, content], root, false];
  }
  if (c === "determiner") {
    if (heads || det || hdeg || (ops && !q)) return null;
    return [true, [ops, degOnly, q, num, true, hdeg, heads, pron, content], root, false];
  }
  if (c === "root" || c === "pronoun") {
    if (heads >= 3) return null;
    return [true, [ops, degOnly, q, num, det, hdeg, heads + 1, pron || c === "pronoun", content], root, false];
  }
  if (c === "content") {
    return u.every((v, k) => v === EMPTY[k]) ? [true, [0, true, false, false, false, false, 0, false, true], root, false] : null;
  }
  if (c === "role") {
    const participant = heads || num;
    const prefixOk = ops === 0 || (degOnly && ops === 1 && (q || hdeg || heads));
    if (participant && prefixOk && !(det && !heads)) return [false, EMPTY, root, false];
    return null;
  }
  if (c === "current") {
    if (heads && !(pron || q || num || det || hdeg)) return [false, EMPTY, true, false];
    return null;
  }
  return null;
}

const stateKey = (s: State) => JSON.stringify(s);

// ---------- search ----------

type Cand = { s0: number; s1: number; sym: string; score: number; scale: number };
type Hyp = { v: number; st: State; c: Cand | null; back: Hyp | null };

export function glyphSequence(b: Uint8Array[]): string[] {
  const n = b[0].length;
  const blobs: [number, number][] = [];
  for (let i = 0; i < n; ) {
    let any = 0;
    for (let z = 0; z < NZ; z++) any |= b[z][i];
    if (!any) { i++; continue; }
    let j = i;
    for (;;) {
      let a = 0;
      if (j < n) for (let z = 0; z < NZ; z++) a |= b[z][j];
      if (!a) break;
      j++;
    }
    blobs.push([i, j]);
    i = j;
  }
  const nb = blobs.length;
  const cands: Cand[][] = Array.from({ length: nb + 1 }, () => []);
  for (let s0 = 0; s0 < nb; s0++) {
    for (let s1 = s0 + 1; s1 <= Math.min(nb, s0 + MAX_BLOBS); s1++) {
      const a = blobs[s0][0], e = blobs[s1 - 1][1];
      const obs = raster(b, a, e);
      const scored = SYMS.map((sym) => ({ sym, sc: iou(obs, TEMPLATES.get(sym)!.cells) }));
      // stable descending sort, as numpy argsort(-sc) keeps index order for ties
      scored.sort((p, q2) => q2.sc - p.sc);
      for (const { sym, sc } of scored.slice(0, TOP_K)) {
        const t = TEMPLATES.get(sym)!;
        cands[s1].push({ s0, s1, sym, score: sc, scale: ((e - a) * HOP) / Math.max(1, t.x1 - t.x0) });
      }
    }
  }
  const beams: Hyp[][] = Array.from({ length: nb + 1 }, () => []);
  beams[0] = [{ v: 0, st: [false, EMPTY, false, false], c: null, back: null }];
  for (let end = 1; end <= nb; end++) {
    const hyps: Hyp[] = [];
    for (const c of cands[end]) {
      for (const h of beams[c.s0]) {
        const st = step(h.st, c.sym);
        if (!st) continue;
        let cost = 0;
        const pc = h.c;
        if (pc && !["role", "current", "link", "break", "mood"].includes(cls(pc.sym))) {
          cost += 1.5 * Math.abs(Math.log(c.scale / pc.scale));
          const pg = GLYPHS[pc.sym];
          const gapUnits = pg.advance - TEMPLATES.get(pc.sym)!.x1 + TEMPLATES.get(c.sym)!.x0;
          const gapObs = (blobs[c.s0][0] - blobs[pc.s1 - 1][1]) * HOP;
          const sm = Math.sqrt(c.scale * pc.scale);
          cost += 0.7 * Math.abs(Math.log((gapObs + HOP) / (gapUnits * sm + HOP)));
        }
        hyps.push({ v: h.v + c.score - cost, st, c, back: h });
      }
    }
    hyps.sort((p, q2) => q2.v - p.v);
    const seen = new Set<string>();
    const kept: Hyp[] = [];
    for (const hp of hyps) {
      const key = stateKey(hp.st) + hp.c!.sym;
      if (seen.has(key)) continue;
      seen.add(key);
      kept.push(hp);
      if (kept.length >= BEAM) break;
    }
    beams[end] = kept;
  }
  let finals = beams[nb].filter((h) => !h.st[0] && (h.st[2] || h.st[3]));
  if (!finals.length) finals = beams[nb];
  if (!finals.length) return [];
  let h: Hyp | null = finals.reduce((a, b2) => (b2.v > a.v ? b2 : a));
  const out: string[] = [];
  while (h && h.c) {
    out.push(h.c.sym);
    h = h.back;
  }
  return out.reverse();
}

// ---------- spoken order to written text ----------

function units(syms: string[]): string[][] {
  const out: string[][] = [];
  let buf: string[] = [];
  for (const s of syms) {
    if (["link", "break", "mood"].includes(cls(s))) {
      if (buf.length) { out.push(buf); buf = []; }
      out.push([s]);
      continue;
    }
    buf.push(s);
    if (cls(s) === "role" || cls(s) === "current") { out.push(buf); buf = []; }
  }
  if (buf.length) out.push(buf);
  return out;
}

const word = (s: string) => GLYPHS[s].id;

// one spoken unit in word form: ops and roots-current, or a participant
function unitWords(u: string[]): string {
  const last = u[u.length - 1];
  if (cls(last) === "current") {
    const ops = u.filter((s) => cls(s) === "op").map(word);
    const roots = u.filter((s) => cls(s) !== "op" && cls(s) !== "current").map(word);
    return [...ops, `${roots.join("+")}-${word(last)}`].join(" ");
  }
  return `${u.slice(0, -1).map(word).join("+")}-${word(last)}`;
}

export function reassembleWords(syms: string[]): string {
  const out: string[] = [];
  let leads: string[][] = [];
  let head: string[] | null = null;
  let rest: string[][] = [];
  let link: string | null = null;
  const flush = () => {
    if (!head) return;
    const withs = rest.filter((u) => roles.bySym.get(u[u.length - 1]) === "with");
    const others = rest.filter((u) => roles.bySym.get(u[u.length - 1]) !== "with");
    const parts = [...leads, ...withs, ...others];
    const text = unitWords(head) + (parts.length ? ": " + parts.map(unitWords).join(", ") : "");
    if (out.length) out.push(link ? ` ${LINK_WORD.get(link) ?? link} ` : " ; ");
    out.push(text);
    leads = []; head = null; rest = []; link = null;
  };
  for (const u of units(syms)) {
    const last = u[u.length - 1];
    const c = cls(last);
    if (c === "link" || c === "break") { flush(); link = last; }
    else if (c === "mood") { flush(); out.push(` ${last}`); }
    else if (c === "current") { if (head) flush(); head = u; }
    else if (roles.bySym.get(last) === "lead" && head) { flush(); leads = [u]; }
    else if (!head) leads.push(u);
    else rest.push(u);
  }
  flush();
  return out.join("");
}

export function reassemble(syms: string[]): string {
  const out: string[] = [];
  let leads: string[][] = [];
  let head: string[] | null = null;
  let rest: string[][] = [];
  let link: string | null = null;
  const flush = () => {
    if (!head) return;
    const withs = rest.filter((u) => roles.bySym.get(u[u.length - 1]) === "with");
    const others = rest.filter((u) => roles.bySym.get(u[u.length - 1]) !== "with");
    const parts = [...leads, ...withs, ...others];
    const text = head.join("") + (parts.length ? " : " + parts.map((p) => p.join("")).join(" ") : "");
    if (out.length) out.push(link ? ` ${link} ` : " ; ");
    out.push(text);
    leads = []; head = null; rest = []; link = null;
  };
  for (const u of units(syms)) {
    const last = u[u.length - 1];
    const c = cls(last);
    if (c === "link" || c === "break") {
      flush();
      link = last;
    } else if (c === "mood") {
      flush();
      out.push(` ${last}`);
    } else if (c === "current") {
      if (head) flush();
      head = u;
    } else if (roles.bySym.get(last) === "lead" && head) {
      flush();
      leads = [u];
    } else if (!head) leads.push(u);
    else rest.push(u);
  }
  flush();
  return out.join("");
}

// ---------- chord channel (mirrors script.ts chordHz, glyphCells) ----------

const CHORD_LOW_HZ = BANDS[BANDS.length - 1][0] * Math.pow(2, BANDS[BANDS.length - 1][1]);
const CHORD_HIGH_HZ = 16000;
const CHORD_COLS = 10;
const N_TONES = NZ * CHORD_COLS;
const C_FFT = 2048;
const C_HOP = 256;
const CHORD_TOP_K = 8;
const CHORD_DIP_DB = 6;
const CHORD_FLOOR_DB = 15;
const CHORD_MIN_S = 0.035;
const CHORD_TONE_DB = 10;
const CHORD_READ: [number, number] = [0.2, 0.8];
const CHORD_BRIDGE_S = 0.03; // a dip this short inside a chord is a codec dropout, not a gap
const CHECK_BITS = 24; // mirrors script.ts checkTones, checkStep
const CHECK_COST = 1; // per bit the reading's hash differs from the check chord

function fnv32(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193) >>> 0;
  return h >>> 0;
}

const CHECK_TONES: [number, number][] = (() => {
  const k = Array.from({ length: 2 * CHECK_BITS }, (_, i) => Math.round((i * (N_TONES - 1)) / (2 * CHECK_BITS - 1)));
  return Array.from({ length: CHECK_BITS }, (_, b) => [k[2 * b], k[2 * b + 1]] as [number, number]);
})();

function checkStep(h: number, sym: string): number {
  const m = (1 << CHECK_BITS) - 1;
  h = ((h << 5) | (h >> (CHECK_BITS - 5))) & m;
  return (h ^ (fnv32(GLYPHS[sym].id) & m)) >>> 0;
}

function chordBin(k: number): number {
  const bw = SR / C_FFT;
  const lo = Math.ceil(CHORD_LOW_HZ / bw) + 1;
  const hi = Math.floor(CHORD_HIGH_HZ / bw) - 1;
  return lo + Math.floor((k * (hi - lo)) / (N_TONES - 1));
}

function glyphCells(g: Glyph): number[] {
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

const CHORD_T = SYMS.map((s) => {
  const t = new Uint8Array(N_TONES);
  for (const k of glyphCells(GLYPHS[s])) t[k] = 1;
  return t;
});

// dB power per chord tone: [tone][frame]
function chordImage(x: Float64Array): Float64Array[] {
  const n = 1 + Math.max(0, Math.floor((x.length - C_FFT) / C_HOP));
  const w = new Float64Array(C_FFT);
  for (let i = 0; i < C_FFT; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (C_FFT - 1));
  const bins = Array.from({ length: N_TONES }, (_, k) => chordBin(k));
  const img = bins.map(() => new Float64Array(n));
  const re = new Float64Array(C_FFT), im = new Float64Array(C_FFT);
  for (let m = 0; m < n; m++) {
    const s = m * C_HOP;
    for (let i = 0; i < C_FFT; i++) {
      re[i] = (s + i < x.length ? x[s + i] : 0) * w[i];
      im[i] = 0;
    }
    fftReal(re, im);
    bins.forEach((k, t) => (img[t][m] = 10 * Math.log10(re[k] * re[k] + im[k] * im[k] + 1e-24)));
  }
  return img;
}

// chords: runs of frames whose total chord-band energy stays within
// CHORD_DIP_DB of the local peak
function chordSegments(img: Float64Array[]): [number, number][] {
  const n = img[0].length;
  const E = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    let p = 0;
    for (const row of img) p += Math.pow(10, row[t] / 10);
    E[t] = 10 * Math.log10(p + 1e-24);
  }
  const w = Math.max(1, Math.floor((0.06 * SR) / C_HOP));
  const ref = percentile(E, 99);
  const act = new Uint8Array(n);
  for (let t = 0; t < n; t++) {
    let L = -Infinity;
    for (let u = Math.max(0, t - w); u <= Math.min(n - 1, t + w); u++) L = Math.max(L, E[u]);
    act[t] = E[t] > L - CHORD_DIP_DB && E[t] > ref - CHORD_FLOOR_DB ? 1 : 0;
  }
  const runs: [number, number][] = [];
  for (let t = 0; t < n; ) {
    if (!act[t]) { t++; continue; }
    let u = t;
    while (u < n && act[u]) u++;
    runs.push([t, u]);
    t = u;
  }
  return runs;
}

// dB level per tone in a run's settled middle
function chordLevels(img: Float64Array[], a: number, e: number): number[] {
  const n = e - a;
  const lo = a + Math.floor(CHORD_READ[0] * n);
  const hi = Math.max(lo + 1, a + Math.floor(CHORD_READ[1] * n));
  return img.map((row) => {
    let p = 0;
    for (let t = lo; t < hi; t++) p += Math.pow(10, row[t] / 10);
    return 10 * Math.log10(p / (hi - lo) + 1e-24);
  });
}

// IoU of the tones that sound (within CHORD_TONE_DB of the loudest) with every glyph
function iouAll(v: number[]): number[] {
  const vmax = Math.max(...v);
  const pat = Uint8Array.from(v, (d) => (d > vmax - CHORD_TONE_DB ? 1 : 0));
  return SYMS.map((_, i) => iou(pat, CHORD_T[i]));
}

const sub = (v: number[], cal: number[]) => v.map((d, k) => d - cal[k]);

function chordScores(img: Float64Array[], a: number, e: number): number[] {
  return iouAll(chordLevels(img, a, e));
}

const argmax = (xs: number[]) => xs.reduce((b, x, i) => (x > xs[b] ? i : b), 0);

// A codec can drop the chord band for a moment and cut one chord in two. Two
// runs a short dip apart that read as the same glyph are one chord; two
// different chords keep their gap, however much a room has filled it.
function joinDropouts(img: Float64Array[], runs: [number, number][]): [number, number][] {
  const bridge = Math.floor((CHORD_BRIDGE_S * SR) / C_HOP);
  const out: [number, number][] = [];
  for (const r of runs) {
    const p = out[out.length - 1];
    if (p && r[0] - p[1] <= bridge && argmax(chordScores(img, p[0], p[1])) === argmax(chordScores(img, r[0], r[1]))) {
      out[out.length - 1] = [p[0], r[1]];
      continue;
    }
    out.push(r);
  }
  return out;
}

// ---------- envelope (mirrors script.ts markTones) ----------

const MARK_AGREE = 0.85; // share of tones that must follow the checkerboard
const MARK_ZONE_DB = 20; // zones this far below the loudest hold only a room's tail
const PARITY = Array.from({ length: N_TONES }, (_, k) => (Math.floor(k / CHORD_COLS) + (k % CHORD_COLS)) % 2);

// +1 for the opening marker, -1 for the closing one, 0 for anything else.
// Zone by zone, a tone sounds if it is near its zone's loudest; a marker's
// sounding tones follow the checkerboard almost everywhere, a glyph's blocks
// and noise about half the time.
function marker(v: number[]): number {
  const vmax = Math.max(...v);
  let n = 0, agree = 0;
  for (let z = 0; z < N_TONES / CHORD_COLS; z++) {
    const seg = v.slice(z * CHORD_COLS, (z + 1) * CHORD_COLS);
    const zmax = Math.max(...seg);
    if (zmax < vmax - MARK_ZONE_DB) continue;
    seg.forEach((d, c) => {
      n++;
      if ((d > zmax - CHORD_TONE_DB) === (PARITY[z * CHORD_COLS + c] === 0)) agree++;
    });
  }
  if (n < 3 * CHORD_COLS) return 0;
  const a0 = agree / n;
  return a0 > MARK_AGREE ? 1 : 1 - a0 > MARK_AGREE ? -1 : 0;
}

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

// How loud each tone arrives, relative to the others, from the markers: the
// opening one sounds half the tones, the closing one the other half. A tone
// neither marker sounded takes its neighbours' level.
function calibration(img: Float64Array[], opening: [number, number] | null, closing: [number, number] | null): number[] {
  const ref: number[] = new Array(N_TONES).fill(NaN);
  for (const [run, parity] of [[opening, 0], [closing, 1]] as const) {
    if (!run) continue;
    const v = chordLevels(img, run[0], run[1]);
    for (let k = 0; k < N_TONES; k++) if (PARITY[k] === parity) ref[k] = v[k];
  }
  if (ref.every((d) => Number.isNaN(d))) return new Array(N_TONES).fill(0);
  const filled = ref.map((d, k) => {
    if (!Number.isNaN(d)) return d;
    const near = [k - 1, k + 1].filter(
      (j) => j >= 0 && j < N_TONES && Math.floor(j / CHORD_COLS) === Math.floor(k / CHORD_COLS) && !Number.isNaN(ref[j]),
    );
    return near.length ? near.reduce((t, j) => t + ref[j], 0) / near.length : NaN;
  });
  const known = filled.filter((d) => !Number.isNaN(d));
  const mk = median(known);
  const full = filled.map((d) => (Number.isNaN(d) ? mk : d));
  // a speaker's response changes slowly across the band; a codec's errors
  // change from tone to tone: keep one level per zone
  const zones = Array.from({ length: N_TONES / CHORD_COLS }, (_, z) => median(full.slice(z * CHORD_COLS, (z + 1) * CHORD_COLS)));
  const zone = full.map((_, k) => zones[Math.floor(k / CHORD_COLS)]);
  const m = median(zone);
  return zone.map((d) => d - m);
}

function chordRuns(img: Float64Array[]): [number, number][] {
  const minLen = Math.max(1, Math.floor((CHORD_MIN_S * SR) / C_HOP));
  return joinDropouts(img, chordSegments(img)).filter(([a, e]) => e - a >= minLen);
}

type Run = [number, number];
type Frame = { opening: Run | null; body: Run[]; closing: Run | null };

// (opening, body, closing) for every marked utterance. A missing marker is
// tolerated on one side; runs outside any envelope are not Tesh.
function frames(img: Float64Array[], runs: Run[]): Frame[] {
  const out: Frame[] = [];
  let opening: Run | null = null;
  let body: Run[] = [];
  for (const r of runs) {
    const k = marker(chordLevels(img, r[0], r[1]));
    if (k === 1) {
      if (opening && body.length) out.push({ opening, body, closing: null });
      opening = r;
      body = [];
    } else if (k === -1) {
      if (opening || body.length) out.push({ opening, body, closing: r });
      opening = null;
      body = [];
    } else body.push(r);
  }
  if (opening && body.length) out.push({ opening, body, closing: null });
  return out;
}

const SKIP_SCORE = -0.5; // a run read as noise, not a glyph
const DENSE = 0.6; // share of sounding tones above which a run is buried in noise

// Glyphs from chord runs whose last run is the check chord, and whether the
// check confirms them.
function readRuns(img: Float64Array[], runs: Run[], cal: number[], partial = false): { glyphs: string[]; checked: boolean } {
  if (runs.length < 2) return { glyphs: [], checked: false };
  const cv = sub(chordLevels(img, ...runs[runs.length - 1]), cal);
  const bits = CHECK_TONES.map(([t0, t1]) => (cv[t1] > cv[t0] ? 1 : 0));
  const segs: { sym: string | null; sc: number }[][] = runs.slice(0, -1).map(([a, e]) => {
    const lv = sub(chordLevels(img, a, e), cal);
    const sc = iouAll(lv);
    // a run where nearly every tone sounds is a chord buried in noise: it may
    // be any glyph, and the check chord decides
    const vmax = Math.max(...lv);
    const dense = lv.filter((d) => d > vmax - CHORD_TONE_DB).length / lv.length > DENSE;
    const scored = SYMS.map((sym, i) => ({ sym: sym as string | null, sc: sc[i] }));
    scored.sort((p, q) => q.sc - p.sc);
    // null: the run is noise between chords, not a glyph
    return [...scored.slice(0, dense ? SYMS.length : CHORD_TOP_K), { sym: null, sc: SKIP_SCORE }];
  });
  // beam over segments, one glyph each, valid Tesh in spoken order; readings
  // that differ only in their hash are all kept, so the check can choose
  type B = { v: number; st: State; h: number; path: string[] };
  let beams: B[] = [{ v: 0, st: [false, EMPTY, false, false], h: 0, path: [] }];
  for (const cands of segs) {
    const next: B[] = [];
    for (const b of beams) {
      for (const { sym, sc } of cands) {
        if (sym === null) {
          next.push({ ...b, v: b.v + sc });
          continue;
        }
        const ns = step(b.st, sym);
        if (ns) next.push({ v: b.v + sc, st: ns, h: checkStep(b.h, sym), path: [...b.path, sym] });
      }
    }
    next.sort((p, q) => q.v - p.v);
    const seen = new Set<string>();
    const kept: B[] = [];
    for (const q of next) {
      const key = stateKey(q.st) + (q.path.length ? q.path[q.path.length - 1] : "") + "#" + q.h;
      if (seen.has(key)) continue;
      seen.add(key);
      kept.push(q);
      if (kept.length >= BEAM) break;
    }
    if (!kept.length) {
      if (partial) break;
      return { glyphs: [], checked: false };
    }
    beams = kept;
  }
  const miss = (h: number) => bits.reduce((m, bit, b) => m + (((h >> b) & 1) !== bit ? 1 : 0), 0);
  const finals = beams.filter((q) => !q.st[0] && (q.st[2] || q.st[3]));
  if (!finals.length) {
    if (partial && beams.length) return { glyphs: beams.reduce((a, b) => (b.v > a.v ? b : a)).path, checked: false };
    return { glyphs: [], checked: false };
  }
  const best = finals.reduce((a, b) => (b.v - CHECK_COST * miss(b.h) > a.v - CHECK_COST * miss(a.h) ? b : a));
  return { glyphs: best.path, checked: miss(best.h) === 0 };
}

export type Decoded = {
  symbol: string;
  word: string;
  glyphs: string[];
  channel: string;
  complete: boolean;
  checked: boolean;
};

const result = (glyphs: string[], channel: string, complete: boolean, checked: boolean): Decoded => ({
  symbol: reassemble(glyphs),
  word: reassembleWords(glyphs),
  glyphs,
  channel,
  complete,
  checked,
});

// the chords first: they survive rooms; the drawn shapes if they fail
function decodeSpan(x: Float64Array, img: Float64Array[], body: Run[], cal: number[]): Decoded {
  const r = readRuns(img, body, cal);
  if (r.glyphs.length) return result(r.glyphs, "chords", true, r.checked);
  const a = body.length ? Math.max(0, body[0][0] * C_HOP - C_FFT) : 0;
  const e = body.length ? Math.min(x.length, body[body.length - 1][1] * C_HOP + C_FFT) : x.length;
  const shapes = glyphSequence(ink(image(x.subarray(a, e))));
  if (shapes.length) return result(shapes, "shapes", true, false);
  return result(readRuns(img, body, cal, true).glyphs, "chords (partial)", false, false);
}

const toF64 = (x: Float64Array | Float32Array) => (x instanceof Float64Array ? x : Float64Array.from(x));

// Every utterance in a capture, one result each, in order. Only what an
// envelope frames is read: noise, and anything else, yields nothing.
export function decodeAll(x: Float64Array | Float32Array): Decoded[] {
  const xd = toF64(x);
  const img = chordImage(xd);
  return frames(img, chordRuns(img))
    .filter((f) => f.body.length)
    .map((f) => decodeSpan(xd, img, f.body, calibration(img, f.opening, f.closing)));
}

// x: mono audio at 48 kHz holding one utterance.
export function decode(x: Float64Array | Float32Array): Decoded {
  const xd = toF64(x);
  const found = decodeAll(xd);
  if (found.length) return found[0];
  const img = chordImage(xd);
  return decodeSpan(xd, img, chordRuns(img), new Array(N_TONES).fill(0));
}

// What the learned reader (recognizer.ts) shares with this one: the chord
// image, the envelope's markers and calibration, the grammar and the check.
export const internals = {
  SYMS, EMPTY, N_TONES, CHECK_BITS, CHECK_TONES, C_HOP,
  step, stateKey, checkStep, chordImage, chordLevels, iouAll, calibration, marker, result, toF64,
};
export type { State };

/** FFT bin (2048-point, 48 kHz) of each of the 90 chord tones. */
export function chordBins(): number[] {
  return Array.from({ length: N_TONES }, (_, k) => chordBin(k));
}

/** +1 for the opening marker, -1 for the closing one, 0 otherwise: the
 * checkerboard test on 90 tone levels in dB. A listener uses it to tell Tesh
 * from noise before decoding anything. */
export function markerOf(levelsDb: number[]): number {
  return marker(levelsDb);
}
