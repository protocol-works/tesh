// Learned reading of the chord channel, combined with the deterministic one.
// Mirrors py/tesh/recognizer.py.
//
// A small network gives, for every frame of the chord image, the probability
// of each glyph, of the opening and closing marker, of the check chord, and
// of nothing. Its segments replace the energy runs, its probabilities rank
// the glyphs, and the rest is the deterministic decoder: the envelope, valid
// Tesh in spoken order, and the check chord's hash. A reading counts only if
// the check confirms it or the checkerboard test confirms one of its markers.
//
// The weights are a separate file (tools/recognizer_export_web.py): a JSON
// manifest and half-precision floats, loaded once with loadRecognizer().

import { internals as D, type Decoded, type State } from "./decode";

const DB_RANGE = 80;
const SMOOTH = 5;
const MIN_FRAMES = 4;
const SHORT_FRAMES = 2;
const SHORT_PROB = 0.8;
const TOP_K = 8;
const SKIP_LOGP = -4;
const CHECK_COST = 2;
const CHECK_MARGIN = 8;
const BEAM = 400;
const GROUPS = 8;

export type Manifest = {
  classes: string[];
  dilations: number[];
  tensors: Record<string, { shape: number[]; offset: number; length: number }>;
};

export type Recognizer = { classes: string[]; dilations: number[]; t: Record<string, Float32Array>; shape: Record<string, number[]> };

function f16(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/** The network from its manifest and half-precision weights. */
export function loadRecognizer(manifest: Manifest, weights: ArrayBuffer): Recognizer {
  const all = new Uint16Array(weights);
  const t: Record<string, Float32Array> = {};
  const shape: Record<string, number[]> = {};
  for (const [name, d] of Object.entries(manifest.tensors)) {
    const out = new Float32Array(d.length);
    for (let i = 0; i < d.length; i++) out[i] = f16(all[d.offset + i]);
    t[name] = out;
    shape[name] = d.shape;
  }
  return { classes: manifest.classes, dilations: manifest.dilations, t, shape };
}

// ---------- the network ----------

function erf(x: number): number {
  // Abramowitz and Stegun 7.1.26, |error| < 1.5e-7
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

function gelu(x: Float32Array): void {
  for (let i = 0; i < x.length; i++) x[i] = 0.5 * x[i] * (1 + erf(x[i] / Math.SQRT2));
}

// x [cin, T] to [cout, T], 'same' padding, kernel k with dilation d. Four
// output channels per pass, so each input value is loaded once for four.
function conv1d(x: Float32Array, cin: number, T: number, w: Float32Array, b: Float32Array, cout: number, k: number, d = 1): Float32Array {
  const out = new Float32Array(cout * T);
  const half = (k - 1) >> 1;
  let o = 0;
  for (; o + 4 <= cout; o += 4) {
    const r0 = o * T, r1 = r0 + T, r2 = r1 + T, r3 = r2 + T;
    out.fill(b[o], r0, r1); out.fill(b[o + 1], r1, r2); out.fill(b[o + 2], r2, r3); out.fill(b[o + 3], r3, r3 + T);
    for (let c = 0; c < cin; c++) {
      const rc = c * T;
      for (let j = 0; j < k; j++) {
        const w0 = w[(o * cin + c) * k + j], w1 = w[((o + 1) * cin + c) * k + j];
        const w2 = w[((o + 2) * cin + c) * k + j], w3 = w[((o + 3) * cin + c) * k + j];
        const off = (j - half) * d;
        const t0 = Math.max(0, -off), t1 = Math.min(T, T - off);
        for (let t = t0; t < t1; t++) {
          const xv = x[rc + t + off];
          out[r0 + t] += w0 * xv; out[r1 + t] += w1 * xv; out[r2 + t] += w2 * xv; out[r3 + t] += w3 * xv;
        }
      }
    }
  }
  for (; o < cout; o++) {
    const ro = o * T;
    out.fill(b[o], ro, ro + T);
    for (let c = 0; c < cin; c++) {
      const rc = c * T;
      for (let j = 0; j < k; j++) {
        const wv = w[(o * cin + c) * k + j];
        const off = (j - half) * d;
        const t0 = Math.max(0, -off), t1 = Math.min(T, T - off);
        for (let t = t0; t < t1; t++) out[ro + t] += wv * x[rc + t + off];
      }
    }
  }
  return out;
}

// x [cin, H, T] to [cout, Ho, T]; kernel 5 over H (pad 2, stride sh), 3 over T
// (pad 1). Four output channels per pass.
function conv2d(x: Float32Array, cin: number, H: number, T: number, w: Float32Array, b: Float32Array, cout: number, sh: number): [Float32Array, number] {
  const Ho = Math.floor((H + 4 - 5) / sh) + 1;
  const out = new Float32Array(cout * Ho * T);
  const W = (o: number, c: number, i: number, j: number) => w[((o * cin + c) * 5 + i) * 3 + j];
  for (let o = 0; o < cout; o++) for (let h = 0; h < Ho; h++) out.fill(b[o], (o * Ho + h) * T, (o * Ho + h + 1) * T);
  for (let o = 0; o < cout; o += 4) {
    const n = Math.min(4, cout - o);
    for (let c = 0; c < cin; c++) {
      for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 3; j++) {
          const w0 = W(o, c, i, j), w1 = n > 1 ? W(o + 1, c, i, j) : 0, w2 = n > 2 ? W(o + 2, c, i, j) : 0, w3 = n > 3 ? W(o + 3, c, i, j) : 0;
          const off = j - 1;
          const t0 = Math.max(0, -off), t1 = Math.min(T, T - off);
          for (let h = 0; h < Ho; h++) {
            const hh = h * sh + i - 2;
            if (hh < 0 || hh >= H) continue;
            const ri = (c * H + hh) * T;
            const r0 = (o * Ho + h) * T, st = Ho * T;
            for (let t = t0; t < t1; t++) {
              const xv = x[ri + t + off];
              out[r0 + t] += w0 * xv;
              if (n > 1) out[r0 + st + t] += w1 * xv;
              if (n > 2) out[r0 + 2 * st + t] += w2 * xv;
              if (n > 3) out[r0 + 3 * st + t] += w3 * xv;
            }
          }
        }
      }
    }
  }
  return [out, Ho];
}

function groupnorm(x: Float32Array, C: number, T: number, g: Float32Array, b: Float32Array): void {
  const per = C / GROUPS;
  for (let k = 0; k < GROUPS; k++) {
    const a = k * per * T, e = (k + 1) * per * T;
    let m = 0;
    for (let i = a; i < e; i++) m += x[i];
    m /= e - a;
    let v = 0;
    for (let i = a; i < e; i++) v += (x[i] - m) * (x[i] - m);
    const inv = 1 / Math.sqrt(v / (e - a) + 1e-5);
    for (let c = k * per; c < (k + 1) * per; c++) {
      for (let t = 0; t < T; t++) {
        const i = c * T + t;
        x[i] = (x[i] - m) * inv * g[c] + b[c];
      }
    }
  }
}

/** Logits [classes][T] for a feature image [90][T] scaled to 0..1. */
export function logits(net: Recognizer, feat: Float32Array, T: number): Float32Array {
  const { t, shape } = net;
  const f0 = shape["front.0.weight"][0];
  let [h, H] = conv2d(feat, 1, D.N_TONES, T, t["front.0.weight"], t["front.0.bias"], f0, 1);
  gelu(h);
  [h, H] = conv2d(h, f0, H, T, t["front.2.weight"], t["front.2.bias"], f0, 2);
  gelu(h);
  const width = shape["proj.weight"][0];
  let x = conv1d(h, f0 * H, T, t["proj.weight"], t["proj.bias"], width, 1);
  net.dilations.forEach((d, i) => {
    const q = `blocks.${i}.`;
    const u = conv1d(x, width, T, t[q + "0.weight"], t[q + "0.bias"], width, 3, d);
    groupnorm(u, width, T, t[q + "1.weight"], t[q + "1.bias"]);
    gelu(u);
    const v = conv1d(u, width, T, t[q + "3.weight"], t[q + "3.bias"], width, 1);
    for (let k = 0; k < x.length; k++) x[k] += v[k];
  });
  return conv1d(x, width, T, t["head.weight"], t["head.bias"], net.classes.length, 1);
}

// ---------- segments and envelope ----------

type Seg = [number, number, number]; // start, end (frames), class

function logSoftmax(z: Float32Array, C: number, T: number): Float32Array[] {
  const out: Float32Array[] = [];
  for (let s = 0; s < T; s++) {
    const r = new Float32Array(C);
    let m = -Infinity;
    for (let c = 0; c < C; c++) m = Math.max(m, z[c * T + s]);
    let sum = 0;
    for (let c = 0; c < C; c++) sum += Math.exp(z[c * T + s] - m);
    const l = Math.log(sum) + m;
    for (let c = 0; c < C; c++) r[c] = z[c * T + s] - l;
    out.push(r);
  }
  return out;
}

function segments(logp: Float32Array[], C: number): Seg[] {
  const T = logp.length;
  const half = SMOOTH >> 1;
  const p = logp.map((r) => r.map(Math.exp));
  const cls = new Int32Array(T);
  for (let s = 0; s < T; s++) {
    let best = -1, bi = 0;
    for (let c = 0; c < C; c++) {
      let v = 0;
      for (let k = -half; k <= half; k++) if (s + k >= 0 && s + k < T) v += p[s + k][c];
      if (v > best) { best = v; bi = c; }
    }
    cls[s] = bi;
  }
  const out: Seg[] = [];
  for (let s = 0; s < T; ) {
    let u = s;
    while (u < T && cls[u] === cls[s]) u++;
    let peak = 0;
    for (let k = s; k < u; k++) peak = Math.max(peak, p[k][cls[s]]);
    // a short chord the network is sure of still counts; the search may skip it
    if (cls[s] !== 0 && (u - s >= MIN_FRAMES || (u - s >= SHORT_FRAMES && peak >= SHORT_PROB))) out.push([s, u, cls[s]]);
    s = u;
  }
  return out;
}

type Frame = { opening: Seg | null; body: Seg[]; closing: Seg | null };

function frames(segs: Seg[], classes: string[]): Frame[] {
  const o = classes.indexOf("<open>"), c = classes.indexOf("<close>");
  const out: Frame[] = [];
  let opening: Seg | null = null;
  let body: Seg[] = [];
  for (const s of segs) {
    if (s[2] === o) {
      if (opening && body.length) out.push({ opening, body, closing: null });
      opening = s;
      body = [];
    } else if (s[2] === c) {
      if (opening || body.length) out.push({ opening, body, closing: s });
      opening = null;
      body = [];
    } else body.push(s);
  }
  if (opening && body.length) out.push({ opening, body, closing: null });
  return out;
}

// ---------- reading ----------

function read(img: Float64Array[], logp: Float32Array[], classes: string[], f: Frame): { glyphs: string[]; checked: boolean } {
  const ck = classes.indexOf("<check>");
  let last = -1;
  f.body.forEach((s, i) => { if (s[2] === ck) last = i; });
  if (last < 0) return { glyphs: [], checked: false };
  const check = f.body[last];
  const glyphSegs = f.body.slice(0, last).filter((s) => s[2] !== ck);
  const cal = D.calibration(img, f.opening ? [f.opening[0], f.opening[1]] : null, f.closing ? [f.closing[0], f.closing[1]] : null);
  const cv = D.chordLevels(img, check[0], check[1]).map((v, k) => v - cal[k]);
  const bits = D.CHECK_TONES.map(([t0, t1]) => (cv[t1] > cv[t0] ? 1 : 0));
  const ids = D.SYMS.map((s) => classes.indexOf(s));
  const cands = glyphSegs.map(([a, e]) => {
    const n = e - a;
    const lo = a + Math.floor(0.2 * n), hi = Math.max(lo + 1, a + Math.floor(0.8 * n));
    const sc = ids.map((id) => {
      let m = 0;
      for (let t = lo; t < hi; t++) m += logp[t][id];
      return m / (hi - lo);
    });
    const order = sc.map((_, i) => i).sort((p, q) => sc[q] - sc[p]).slice(0, TOP_K);
    return [...order.map((i) => ({ syms: [D.SYMS[i]], sc: sc[i] })), { syms: [] as string[], sc: SKIP_LOGP }];
  });
  type B = { v: number; st: State; h: number; path: string[] };
  let beams: B[] = [{ v: 0, st: [false, D.EMPTY, false, false], h: 0, path: [] }];
  for (const cs of cands) {
    const next: B[] = [];
    for (const b of beams) {
      for (const { syms, sc } of cs) {
        let st: State | null = b.st, h = b.h;
        for (const sym of syms) {
          st = D.step(st, sym);
          if (!st) break;
          h = D.checkStep(h, sym);
        }
        if (st) next.push({ v: b.v + sc, st, h, path: [...b.path, ...syms] });
      }
    }
    next.sort((p, q) => q.v - p.v);
    const seen = new Set<string>();
    const kept: B[] = [];
    for (const q of next) {
      const key = D.stateKey(q.st) + (q.path.length ? q.path[q.path.length - 1] : "") + "#" + q.h;
      if (seen.has(key)) continue;
      seen.add(key);
      kept.push(q);
      if (kept.length >= BEAM) break;
    }
    if (!kept.length) return { glyphs: [], checked: false };
    beams = kept;
  }
  const miss = (h: number) => bits.reduce((m, bit, b) => m + (((h >> b) & 1) !== bit ? 1 : 0), 0);
  const finals = beams.filter((q) => !q.st[0] && (q.st[2] || q.st[3]));
  if (!finals.length) return { glyphs: [], checked: false };
  const best = finals.reduce((a, b) => (b.v - CHECK_COST * miss(b.h) > a.v - CHECK_COST * miss(a.h) ? b : a));
  const top = finals.reduce((a, b) => (b.v > a.v ? b : a));
  // a hash match far below the network's own best reading is likely a collision
  return { glyphs: best.path, checked: miss(best.h) === 0 && top.v - best.v <= CHECK_MARGIN };
}

/** Every utterance in a capture (mono, 48 kHz), read with the network and the grammar. */
export function recognizeAll(net: Recognizer, x: Float32Array | Float64Array): Decoded[] {
  const img = D.chordImage(D.toF64(x));
  const T = img[0].length;
  let mx = -Infinity;
  for (const row of img) for (let t = 0; t < T; t++) mx = Math.max(mx, row[t]);
  // the features the network was trained on: dB below the loudest tone, as uint8
  const feat = new Float32Array(D.N_TONES * T);
  img.forEach((row, k) => {
    for (let t = 0; t < T; t++) {
      const v = Math.min(DB_RANGE, Math.max(0, row[t] - mx + DB_RANGE));
      feat[k * T + t] = Math.round(v * (255 / DB_RANGE)) / 255;
    }
  });
  const C = net.classes.length;
  const logp = logSoftmax(logits(net, feat, T), C, T);
  const out: Decoded[] = [];
  for (const f of frames(segments(logp, C), net.classes)) {
    const r = read(img, logp, net.classes, f);
    // Tesh only if the check confirms it, or the checkerboard test confirms a marker
    const marked =
      (f.opening !== null && D.marker(D.chordLevels(img, f.opening[0], f.opening[1])) === 1) ||
      (f.closing !== null && D.marker(D.chordLevels(img, f.closing[0], f.closing[1])) === -1);
    if (r.glyphs.length && (r.checked || marked)) out.push(D.result(r.glyphs, "network", true, r.checked));
  }
  return out;
}
