// DSP primitives. Every operation is a plain per-sample loop in float64 so the
// Python implementation can reproduce it exactly. Do not add operations here
// that are not in the spec.

export type Signal = Float64Array;

export const SR = 48000;

export const ms = (t: number) => Math.round((t / 1000) * SR);

export function zeros(n: number): Signal {
  return new Float64Array(Math.max(0, n));
}

// mulberry32, uint32 arithmetic
export function prng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a) >>> 0;
    t = ((t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// FNV-1a, 32 bit, over UTF-16 code units of ASCII ids
export function hash32(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h = Math.imul(h ^ s.charCodeAt(i), 0x01000193) >>> 0;
  }
  return h >>> 0;
}

export function gain(x: Signal, g: number): Signal {
  const y = zeros(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] * g;
  return y;
}

// multiply by a per-sample envelope function env(i, n)
export function envelope(x: Signal, env: (i: number, n: number) => number): Signal {
  const n = x.length;
  const y = zeros(n);
  for (let i = 0; i < n; i++) y[i] = x[i] * env(i, n);
  return y;
}

// linear fade in and out, f samples each
export function fades(x: Signal, f: number): Signal {
  const n = x.length;
  const k = Math.min(f, Math.floor(n / 2));
  return envelope(x, (i) => {
    if (k === 0) return 1;
    if (i < k) return i / k;
    if (i >= n - k) return (n - 1 - i) / k;
    return 1;
  });
}

export function reverse(x: Signal): Signal {
  const n = x.length;
  const y = zeros(n);
  for (let i = 0; i < n; i++) y[i] = x[n - 1 - i];
  return y;
}

export function concat(...xs: Signal[]): Signal {
  let n = 0;
  for (const x of xs) n += x.length;
  const y = zeros(n);
  let o = 0;
  for (const x of xs) {
    y.set(x, o);
    o += x.length;
  }
  return y;
}

// add src into dst at offset (in place), scaled by g
export function mixInto(dst: Signal, src: Signal, offset: number, g = 1): void {
  for (let i = 0; i < src.length; i++) {
    const j = offset + i;
    if (j >= 0 && j < dst.length) dst[j] += src[i] * g;
  }
}

// join a and b with a linear crossfade of f samples
export function crossfade(a: Signal, b: Signal, f: number): Signal {
  const k = Math.min(f, a.length, b.length);
  const y = zeros(a.length + b.length - k);
  for (let i = 0; i < a.length - k; i++) y[i] = a[i];
  for (let i = 0; i < k; i++) {
    const t = k === 1 ? 1 : i / (k - 1);
    y[a.length - k + i] = a[a.length - k + i] * (1 - t) + b[i] * t;
  }
  for (let i = k; i < b.length; i++) y[a.length - k + i] = b[i];
  return y;
}

// variable-rate playback with linear interpolation. rate(i, n) is the read
// speed at output sample i, where n is the input length. Changes pitch and
// duration together.
export function varispeed(x: Signal, rate: (p: number, n: number) => number): Signal {
  const n = x.length;
  const out: number[] = [];
  let p = 0;
  while (p <= n - 1) {
    const i = Math.floor(p);
    const f = p - i;
    const a = x[i];
    const b = i + 1 < n ? x[i + 1] : 0;
    out.push(a + (b - a) * f);
    p += rate(p, n);
  }
  return Float64Array.from(out);
}

export const semitones = (st: number) => Math.pow(2, st / 12);

// RBJ biquad coefficients, normalized by a0
function biquadCoefs(type: "lowpass" | "bandpass", fc: number, q: number) {
  const w = (2 * Math.PI * fc) / SR;
  const cw = Math.cos(w);
  const alpha = Math.sin(w) / (2 * q);
  const a0 = 1 + alpha;
  if (type === "lowpass") {
    return [
      (1 - cw) / 2 / a0,
      (1 - cw) / a0,
      (1 - cw) / 2 / a0,
      (-2 * cw) / a0,
      (1 - alpha) / a0,
    ];
  }
  // constant 0 dB peak gain
  return [alpha / a0, 0, -alpha / a0, (-2 * cw) / a0, (1 - alpha) / a0];
}

// biquad with per-sample cutoff fc(i, n). Direct form I.
export function biquad(
  x: Signal,
  type: "lowpass" | "bandpass",
  fc: (i: number, n: number) => number,
  q: number,
): Signal {
  const n = x.length;
  const y = zeros(n);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < n; i++) {
    const [b0, b1, b2, a1, a2] = biquadCoefs(type, fc(i, n), q);
    const v = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x[i];
    y2 = y1; y1 = v;
    y[i] = v;
  }
  return y;
}

// one-pole lowpass with per-sample cutoff
export function onePole(x: Signal, fc: (i: number, n: number) => number): Signal {
  const n = x.length;
  const y = zeros(n);
  let s = 0;
  for (let i = 0; i < n; i++) {
    const a = 1 - Math.exp((-2 * Math.PI * fc(i, n)) / SR);
    s += a * (x[i] - s);
    y[i] = s;
  }
  return y;
}

// exponential sweep from f0 to f1 over the signal
export const sweep = (f0: number, f1: number) => (i: number, n: number) =>
  f0 * Math.pow(f1 / f0, n <= 1 ? 0 : i / (n - 1));

export const fixed = (f: number) => () => f;

// Schroeder reverb: 4 parallel combs, 2 series allpasses. Fixed parameters.
// Returns a tail-extended wet signal.
const COMBS = [
  [1557, 1617, 1491, 1422],
  [1577, 1637, 1511, 1442],
];
const ALLPASS = [
  [225, 556],
  [245, 576],
];

export function reverb(x: Signal, channel: 0 | 1, tail = ms(900)): Signal {
  const n = x.length + tail;
  const wet = zeros(n);
  for (const d of COMBS[channel]) {
    const buf = new Float64Array(d);
    let k = 0;
    for (let i = 0; i < n; i++) {
      const inp = i < x.length ? x[i] : 0;
      const out = buf[k];
      buf[k] = inp + out * 0.82;
      k = (k + 1) % d;
      wet[i] += out * 0.25;
    }
  }
  let y = wet;
  for (const d of ALLPASS[channel]) {
    const buf = new Float64Array(d);
    const z = zeros(n);
    let k = 0;
    for (let i = 0; i < n; i++) {
      const b = buf[k];
      const v = y[i] + b * 0.5;
      buf[k] = v;
      z[i] = b - v * 0.5;
      k = (k + 1) % d;
    }
    y = z;
  }
  return y;
}

export function sine(hz: number, len: number, g = 1): Signal {
  const y = zeros(len);
  for (let i = 0; i < len; i++) y[i] = g * Math.sin((2 * Math.PI * hz * i) / SR);
  return y;
}

export function peak(x: Signal): number {
  let m = 0;
  for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i]));
  return m;
}

// tanh waveshaper, normalized so that full scale stays full scale
export function saturate(x: Signal, drive: number): Signal {
  const n = x.length;
  const y = zeros(n);
  const k = Math.tanh(drive);
  for (let i = 0; i < n; i++) y[i] = Math.tanh(drive * x[i]) / k;
  return y;
}

// ring modulation: sample-wise product over the shorter length
export function ringmod(a: Signal, b: Signal, g = 1): Signal {
  const n = Math.min(a.length, b.length);
  const y = zeros(n);
  for (let i = 0; i < n; i++) y[i] = a[i] * b[i] * g;
  return y;
}

// band-limited square-like buzz: odd harmonics below 8 kHz (the script layer
// owns 9 to 18 kHz), 1/k amplitude
export function buzz(hz: number, len: number, g = 1): Signal {
  const y = zeros(len);
  for (let k = 1; k * hz < 8000; k += 2) {
    const w = (2 * Math.PI * hz * k) / SR;
    for (let i = 0; i < len; i++) y[i] += (g * Math.sin(w * i)) / k;
  }
  return y;
}

// Whale-like call: a tone with a slow vibrato and a glide over its length,
// with soft second and third harmonics. Phase is accumulated per sample.
export function call(
  hz: number, len: number, glideSt: number, vibHz: number, vibSt: number, g = 1,
): Signal {
  const y = zeros(len);
  let ph = 0;
  const att = Math.min(ms(40), Math.floor(len / 3));
  const rel = Math.min(ms(80), Math.floor(len / 2));
  for (let i = 0; i < len; i++) {
    const st = (glideSt * i) / Math.max(1, len - 1) + vibSt * Math.sin((2 * Math.PI * vibHz * i) / SR);
    ph += (2 * Math.PI * hz * Math.pow(2, st / 12)) / SR;
    let env = 1;
    if (i < att) env = i / att;
    if (i >= len - rel) env = Math.min(env, (len - 1 - i) / rel);
    y[i] = g * env * (Math.sin(ph) + 0.3 * Math.sin(2 * ph) + 0.1 * Math.sin(3 * ph));
  }
  return y;
}

// Hyperspace reverb: 4-line feedback delay network with a Householder
// matrix, one-pole damping in the loop, 30 ms pre-delay. Different line
// lengths per channel decorrelate left and right. Returns the wet signal,
// tail-extended.
const FDN = [
  [1931, 2477, 3037, 3517],
  [2011, 2591, 3119, 3637],
];
const FDN_FEEDBACK = 0.86;
const FDN_DAMP_HZ = 4500;

export function spaceReverb(x: Signal, channel: 0 | 1, tail = ms(3500)): Signal {
  const D = FDN[channel];
  const n = x.length + tail;
  const pre = ms(30);
  const bufs = D.map((d) => new Float64Array(d));
  const pos = [0, 0, 0, 0];
  const lp = [0, 0, 0, 0];
  const a = 1 - Math.exp((-2 * Math.PI * FDN_DAMP_HZ) / SR);
  const y = zeros(n);
  const o = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) {
    const j = i - pre;
    const inp = j >= 0 && j < x.length ? x[j] : 0;
    let s = 0;
    for (let k = 0; k < 4; k++) {
      o[k] = bufs[k][pos[k]];
      s += o[k];
    }
    y[i] = s * 0.25;
    const m = s * 0.5;
    for (let k = 0; k < 4; k++) {
      lp[k] += a * (o[k] - m - lp[k]);
      bufs[k][pos[k]] = inp * 0.5 + FDN_FEEDBACK * lp[k];
      pos[k] = (pos[k] + 1) % D[k];
    }
  }
  return y;
}
