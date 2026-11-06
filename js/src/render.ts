import {
  type Clause, type Current, type Ir, type Lexicon, type Participant, type Role,
  CONTENT, DEGREES, defaultLexicon, determinerHz, determiners, digitValue, digits, pronounHz, quantifiers, currents,
  roles, ops, pronouns, links, grammar,
} from "./grammar";
import { type Span, LEAD_S, carve, scriptLength, writeScript } from "./script";
import { parse, contentRoles, refStructure } from "./parse";
import {
  type Signal, SR, ms, zeros, gain, envelope, fades, reverse, concat, mixInto,
  crossfade, varispeed, semitones, biquad, onePole, sweep, fixed, reverb,
  peak, prng, hash32, saturate, ringmod, call, spaceReverb, sine,
} from "./dsp";

// Root audio, by root id, as float64 mono at the lexicon sample rate.
export type Bank = Map<string, Signal>;

export type RenderOptions = {
  bank: Bank;
  lexicon?: Lexicon;
  channels?: 1 | 2;
  script?: boolean; // write the Strata glyphs into the spectrogram (default true)
};

// ---- timing constants (spec section 2) ----
const GAP_PARTICIPANT = ms(30);
const GAP_CLAUSE = ms(220);
const GAP_SENTENCE = ms(600);
const LEAN_OVERLAP = ms(120);
const AS_OVERLAP = ms(100);
const PRE_ROLL = ms(50);
const TAIL = ms(300);
const PEAK = 0.8912509381337456; // -1 dBFS
const STAGGER = ms(15); // compound modifiers enter one after another
const RING_GAIN = 0.7; // head x modifier cross-product layer
const DRIVE = 1.3; // master saturation, gentle
const SPACE_WET = 0.35; // hyperspace reverb send
const DOPPLER = 0.015; // toward/from pitch deviation as a participant passes

const HALO_GAIN = 0.25; // current halos relative to the root
const RESPONSE_OVERLAP = ms(100); // responses begin this long before the clause ends
const RESPONSE_STAGGER = ms(140); // between successive responses
const RESPONSE_LENGTH = 0.45; // fraction of the neighbor's sound
const RESPONSE_GAIN = 1.2; // times chorus_mix times the neighbor's weight
const RESPONSE_PAN = [-0.5, 0.5, 0];
const TONIC_HZ = 220; // A3, tonic of A minor pentatonic; halo base for unpitched roots

// Meaning style (lexicon `style`, from tools/style_vectors.py): shapes a root's
// sound by its meaning. a1 brightness, a2 tremolo, a3 room, a4 halo detune.
function applyStyle(x: Signal, style: number[] | undefined): Signal {
  if (!style) return x;
  const [a1, a2, a3] = style;
  const n = x.length;
  const lo = onePole(x, fixed(1200));
  const y = zeros(n);
  const rate = 2 + 2 * (a2 + 1);
  const depth = 0.15 * (a2 + 1);
  for (let i = 0; i < n; i++) {
    const tilt = lo[i] * (1 - 0.4 * a1) + (x[i] - lo[i]) * (1 + 0.8 * a1);
    const trem = 1 - depth * (0.5 - 0.5 * Math.cos((2 * Math.PI * rate * i) / SR));
    y[i] = tilt * trem;
  }
  const send = 0.225 * (a3 + 1);
  if (send > 0) {
    const wet = reverb(y, 0, 0);
    const f = Math.min(ms(30), n);
    for (let i = 0; i < n; i++) {
      const g = i >= n - f ? (n - 1 - i) / f : 1;
      y[i] += send * wet[i] * g;
    }
  }
  return y;
}

// Halo: quiet whale-call tones around the base note, composed by the current.
function halo(cur: Current, base: number, len: number, detuneCents: number): Signal {
  const det = Math.pow(2, detuneCents / 1200);
  const hz = (st: number) => base * Math.pow(2, st / 12) * (st === 0 ? 1 : det);
  const out = zeros(len + ms(360));
  const tone = (st: number, at: number, l: number, glide: number, g: number, vhz = 4.5, vst = 0.12) => {
    if (l > 0) mixInto(out, call(hz(st), l, glide, vhz, vst, g), at);
  };
  switch (cur) {
    case "go":
      tone(0, 0, len, 0, 0.5);
      if (detuneCents > 0) mixInto(out, call(base * det, len, 0, 4.5, 0.12, 0.3), 0);
      break;
    case "bud":
      [0, 7, 12].forEach((st, k) => {
        const at = Math.floor((k * len) / 3);
        tone(st, at, len - at, 0.5, 0.6);
      });
      break;
    case "hold":
      tone(0, 0, len, 0, 0.6, 3, 0.08);
      tone(7, 0, len, 0, 0.5, 3, 0.08);
      tone(-12, 0, len, 0, 0.35, 3, 0.08);
      break;
    case "settle": {
      const h = Math.floor(len / 2);
      tone(7, 0, h, 0, 0.6);
      tone(0, h, len - h, 0, 0.7);
      break;
    }
    case "echo": {
      const l = Math.floor(len * 0.5);
      tone(0, 0, l, 0, 0.6);
      tone(5, ms(180), l, 0, 0.45);
      tone(12, ms(360), l, 0, 0.3);
      break;
    }
    case "fade": {
      const a = call(base * Math.pow(2, 0.05 / 12) * det, len, 0.35, 4.5, 0.05, 0.6);
      const b = call(base * Math.pow(2, -0.05 / 12), len, -0.35, 4.5, 0.05, 0.6);
      mixInto(out, envelope(a, (i, n) => Math.exp((-4 * i) / n)), 0);
      mixInto(out, envelope(b, (i, n) => Math.exp((-4 * i) / n)), 0);
      break;
    }
    case "lean":
      tone(0, 0, len, 0, 0.5);
      tone(5, 0, len, 0, 0.45);
      tone(7, 0, len, 0, 0.4);
      break;
  }
  return gain(out, HALO_GAIN);
}

// semitones from a note to the nearest tonic A, in [-6, 6); a gentle fall if already there
function toTonic(hz: number): number {
  let st = 12 * Math.log2(TONIC_HZ / hz);
  st -= 12 * Math.round(st / 12);
  return Math.abs(st) < 0.5 ? -2 : st;
}

// pronoun calls: [glide in semitones, vibrato Hz, vibrato depth in semitones]
const PRONOUN_CALL: Record<string, [number, number, number]> = {
  mi: [1.5, 5.5, 0.25],
  yu: [-1.5, 5.5, 0.25],
  they: [0, 8, 0.4],
};

type Stereo = { L: Signal; R: Signal };

const NOTE_SEMIS: Record<string, number> = { C: -9, D: -7, E: -5, F: -4, G: -2, A: 0, B: 2 };
export function noteHz(note: string): number {
  const oct = Number(note.slice(1));
  return 440 * Math.pow(2, (NOTE_SEMIS[note[0]] + 12 * (oct - 4)) / 12);
}

// ---- stereo helpers ----

function pan(x: Signal, p: number): Stereo {
  const th = ((p + 1) * Math.PI) / 4;
  return { L: gain(x, Math.cos(th)), R: gain(x, Math.sin(th)) };
}

function panSweep(x: Signal, p0: number, p1: number): Stereo {
  const n = x.length;
  const L = zeros(n), R = zeros(n);
  for (let i = 0; i < n; i++) {
    const p = p0 + (p1 - p0) * (n <= 1 ? 0 : i / (n - 1));
    const th = ((p + 1) * Math.PI) / 4;
    L[i] = x[i] * Math.cos(th);
    R[i] = x[i] * Math.sin(th);
  }
  return { L, R };
}

function delay(x: Signal, d: number): Signal {
  return concat(zeros(d), x);
}

// Spatial character of a root, from the lexicon. Applies only where the root
// is the process of a clause; participants take the space of their role.
export type Space =
  | { type: "center" }
  | { type: "at"; pan: number }
  | { type: "wide"; ms: number }
  | { type: "drift"; from: number; to: number }
  | { type: "orbit"; hz: number; depth: number }
  | { type: "split"; hz: number };

function spatialize(x: Signal, sp: Space): Stereo {
  switch (sp.type) {
    case "center":
      return pan(x, 0);
    case "at":
      return pan(x, sp.pan);
    case "wide": {
      const d = ms(sp.ms);
      return { L: concat(x, zeros(d)), R: delay(x, d) };
    }
    case "drift":
      return panSweep(x, sp.from, sp.to);
    case "orbit": {
      const n = x.length;
      const L = zeros(n), R = zeros(n);
      for (let i = 0; i < n; i++) {
        const p = sp.depth * Math.sin((2 * Math.PI * sp.hz * i) / SR);
        const th = ((p + 1) * Math.PI) / 4;
        L[i] = x[i] * Math.cos(th);
        R[i] = x[i] * Math.sin(th);
      }
      return { L, R };
    }
    case "split": {
      const lo = onePole(x, fixed(sp.hz));
      const n = x.length;
      const L = zeros(n), R = zeros(n);
      for (let i = 0; i < n; i++) {
        L[i] = lo[i] * Math.SQRT2;
        R[i] = (x[i] - lo[i]) * Math.SQRT2;
      }
      return { L, R };
    }
  }
}

function stereoLength(s: Stereo) {
  return Math.max(s.L.length, s.R.length);
}

// pads both channels to the same length
function even(s: Stereo): Stereo {
  const n = stereoLength(s);
  const L = zeros(n), R = zeros(n);
  L.set(s.L); R.set(s.R);
  return { L, R };
}

const MOD_PAN = 0.6; // compound modifiers alternate left and right

class Track {
  L: Signal = zeros(0);
  R: Signal = zeros(0);
  get length() {
    return Math.max(this.L.length, this.R.length);
  }
  add(s: Stereo, at: number) {
    const end = at + Math.max(s.L.length, s.R.length);
    if (end > this.L.length) {
      const L = zeros(end), R = zeros(end);
      L.set(this.L); R.set(this.R);
      this.L = L; this.R = R;
    }
    mixInto(this.L, s.L, at);
    mixInto(this.R, s.R, at);
  }
}

// ---- grammar 0.5: degree, quantity, determiners (spec section 2) ----

const db = (d: number) => Math.pow(10, d / 20);

// very: louder and thickened; more: a level ramp from -6 to +3 dB
function degree(x: Signal, d: string): Signal {
  if (d === "very") {
    const y = zeros(x.length + ms(30));
    mixInto(y, x, 0, db(4));
    mixInto(y, x, ms(30), db(4) * db(-6));
    return y;
  }
  return envelope(x, (i, n) => db(-6 + (9 * i) / n));
}

// can: the act's first 120 ms heard once before it, at -12 dB
function foreshadow(x: Signal): Signal {
  return concat(gain(fades(x.slice(0, ms(120)), ms(5)), db(-12)), x);
}

// maybe: 4 Hz tremolo, depth 0.5
function tremolo(x: Signal): Signal {
  return envelope(x, (i) => 1 - 0.5 * (0.5 - 0.5 * Math.cos((2 * Math.PI * 4 * i) / SR)));
}

// a short bandpassed noise burst, seeded by its name
function burst(name: string, f: number, len: number): Signal {
  const rnd = prng(hash32(name));
  let x = zeros(len);
  for (let i = 0; i < len; i++) x[i] = rnd() * 2 - 1;
  x = envelope(x, (i, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)));
  return gain(biquad(x, "bandpass", fixed(f), 4), 0.5);
}

function quantify(x: Signal, q: string): Signal {
  switch (q) {
    case "all": {
      const y = zeros(x.length + ms(50));
      for (let k = 0; k < 3; k++) mixInto(y, x, k * ms(25), 0.6);
      return y;
    }
    case "none":
      return fades(x.slice(0, ms(40)), ms(5));
    case "one": {
      const y = x.slice();
      mixInto(y, burst("one", 3000, ms(10)), 0);
      return y;
    }
    case "two": {
      const y = zeros(x.length + ms(120));
      mixInto(y, x, 0, 0.7);
      mixInto(y, x, ms(120), 0.7);
      return y;
    }
    case "some": {
      const y = zeros(x.length + ms(25));
      mixInto(y, x, 0, 0.7);
      mixInto(y, x, ms(25), 0.7 * db(-9));
      return y;
    }
    case "many": {
      const y = zeros(x.length + ms(80));
      for (let k = 0; k < 5; k++) mixInto(y, x, k * ms(20), 0.5 * db(-2 * k));
      return y;
    }
    case "few":
      return concat(fades(x.slice(0, ms(80)), ms(5)), zeros(ms(60)), fades(x.slice(ms(80), ms(140)), ms(5)));
  }
  return x;
}

function determine(x: Signal, d: string): Signal {
  if (d === "this") {
    const y = zeros(Math.max(x.length, ms(60)));
    mixInto(y, x, 0);
    mixInto(y, call(determinerHz.get("this") as number, ms(60), 0, 0, 0, 0.3), 0);
    return y;
  }
  if (d === "same") return concat(x, fades(x.slice(0, ms(60)), ms(5)));
  // else: the second half a semitone up
  const h = Math.floor(x.length / 2);
  return crossfade(x.slice(0, h), varispeed(x.slice(h), () => semitones(1)), ms(5));
}

// ---- grammar 0.6: octal numbers ----

const DIGIT_LEN = ms(80);
const DIGIT_GAP = ms(20);
const BIT_HZ = [1760, 1318.5102276514797, 880]; // bits 1, 2, 4: A6, E6, A5

// one digit: a tick that marks it, and one tone per set bit (a 3-bit chord)
function digitSignal(v: number): Signal {
  const y = zeros(DIGIT_LEN);
  mixInto(y, burst("digit", 4000, ms(10)), 0);
  BIT_HZ.forEach((hz, b) => {
    if (v & (1 << b)) mixInto(y, fades(sine(hz, DIGIT_LEN, 0.25), ms(5)), 0);
  });
  return y;
}

// a number: its digits, most significant first, 20 ms apart
function numberSignal(ids: string[]): Signal {
  const parts: Signal[] = [];
  ids.forEach((id, k) => {
    if (k > 0) parts.push(zeros(DIGIT_GAP));
    parts.push(digitSignal(digitValue.get(id) ?? 0));
  });
  return concat(...parts);
}

// ---- synthesis ----

class Renderer {
  private byId: Map<string, Lexicon["roots"][number]>;
  private symOf: Map<string, string>;
  spans: Span[] = [];
  private clauseSpans: Span[] = [];
  private chorusMix: number;
  constructor(private bank: Bank, lex: Lexicon) {
    this.byId = new Map(lex.roots.map((r) => [r.id, r]));
    this.chorusMix = (lex as { style_basis?: { chorus_mix?: number } }).style_basis?.chorus_mix ?? 0;
    this.symOf = new Map<string, string>([
      ...lex.roots.map((r) => [r.id, r.sym] as [string, string]),
      ...[pronouns, quantifiers, determiners, digits].flatMap((m) => [...m.byId]),
      ...[...DEGREES].map((d) => [d, ops.byId.get(d) ?? ""] as [string, string]),
      [CONTENT.id, CONTENT.sym],
    ]);
  }

  private refSyms(p: Participant): string[] {
    return [...p.ref.map((id) => this.symOf.get(id) ?? ""), roles.byId.get(p.role) ?? ""];
  }

  // A root sounds as itself; its meaning chorus answers after the clause
  // (see response()), so the root and its glyph stay clean.
  private element(id: string): Signal {
    return this.ownElement(id);
  }

  // Meaning chorus as a response: the head root's nearest neighbors in meaning
  // (lexicon `chorus`) answer after the clause, one after another, shortened,
  // quiet in proportion to their closeness, damped and far away.
  private response(t: Track, headId: string): void {
    const entry = this.byId.get(headId) as { chorus?: [string, number][] } | undefined;
    if (!entry?.chorus?.length || !this.chorusMix) return;
    const start = Math.max(0, t.length - RESPONSE_OVERLAP);
    entry.chorus.forEach(([j, w], k) => {
      const own = this.ownElement(j);
      const len = Math.max(ms(60), Math.floor(own.length * RESPONSE_LENGTH));
      let x = fades(own.slice(0, len), ms(30));
      x = onePole(gain(x, RESPONSE_GAIN * this.chorusMix * w), fixed(2500));
      const dry = pan(x, RESPONSE_PAN[k % RESPONSE_PAN.length]);
      const wl = reverb(x, 0, ms(400)), wr = reverb(x, 1, ms(400));
      const n = wl.length;
      const L = zeros(n), R = zeros(n);
      mixInto(L, dry.L, 0); mixInto(R, dry.R, 0);
      mixInto(L, wl, 0, 0.7); mixInto(R, wr, 0, 0.7);
      t.add({ L, R }, start + k * RESPONSE_STAGGER);
    });
  }

  private ownElement(id: string): Signal {
    const hz = pronounHz.get(id);
    if (hz !== undefined) {
      const [glide, vhz, vst] = PRONOUN_CALL[id];
      return call(hz, ms(260), glide, vhz, vst, 0.45);
    }
    const entry = this.byId.get(id);
    const x = this.bank.get(id);
    if (!entry || !x) throw new Error(`no audio for root "${id}"`);
    const style = (entry as { style?: number[] }).style;
    if (entry.class === "process" && entry.note && entry.f0_hz) {
      const ratio = noteHz(entry.note) / entry.f0_hz;
      if (Math.abs(ratio - 1) > 1e-9) return applyStyle(varispeed(x, () => ratio), style);
    }
    return applyStyle(x, style);
  }

  // compound: the last element is the head at full level. Each modifier adds
  // two layers: itself at -6 dB, entering STAGGER after the previous one, and
  // its ring-modulated product with the head.
  private compound(ids: string[]): Signal {
    const parts = ids.map((id) => this.element(id));
    const head = parts[parts.length - 1];
    const mods = parts.slice(0, -1);
    let n = head.length;
    mods.forEach((m, k) => (n = Math.max(n, m.length + (k + 1) * STAGGER)));
    const y = zeros(n);
    mixInto(y, head, 0);
    mods.forEach((m, k) => {
      mixInto(y, m, (k + 1) * STAGGER, 0.5);
      mixInto(y, ringmod(head, m, RING_GAIN), 0);
    });
    return y;
  }

  private space(id: string): Space {
    return ((this.byId.get(id) as { space?: Space } | undefined)?.space) ?? { type: "center" };
  }

  // the clause's process: the head in its own space, modifiers alternating
  // left and right, each ring-mod layer on the side opposite its modifier
  private processRoot(ids: string[]): Stereo {
    const parts = ids.map((id) => this.element(id));
    const head = parts[parts.length - 1];
    const out = new Track();
    out.add(spatialize(head, this.space(ids[ids.length - 1])), 0);
    parts.slice(0, -1).forEach((m, k) => {
      const p = k % 2 === 0 ? -MOD_PAN : MOD_PAN;
      out.add(pan(gain(m, 0.5), p), (k + 1) * STAGGER);
      out.add(pan(ringmod(head, m, RING_GAIN), -p), 0);
    });
    return even({ L: out.L, R: out.R });
  }

  private pitched(ids: string[]): boolean {
    return this.byId.get(ids[ids.length - 1])?.class === "process";
  }

  private applyCurrent(x: Signal, cur: Current, pitched: boolean, tonic = -3): Signal {
    const n0 = x.length;
    switch (cur) {
      case "go":
        return x;
      case "bud": {
        const y = pitched ? varispeed(x, (p, n) => semitones(2 * (p / n))) : x;
        return envelope(y, (i, n) => Math.min(1, i / (0.7 * n)));
      }
      case "hold": {
        const a = Math.floor(0.25 * n0), b = Math.floor(0.75 * n0);
        return crossfade(crossfade(x.slice(0, b), x.slice(a, b), ms(10)), x.slice(b), ms(10));
      }
      case "settle": {
        const y = pitched ? varispeed(x, (p, n) => semitones(tonic * (p / n))) : x;
        return envelope(y, (i, n) => (i < n / 2 ? 1 : (2 * (n - i)) / n));
      }
      case "echo": {
        const y = zeros(n0 + 3 * ms(180));
        [1, 0.5, 0.25, 0.125].forEach((g, k) => mixInto(y, x, k * ms(180), g));
        return y;
      }
      case "fade": {
        const y = envelope(x, (i, n) => Math.exp((-5 * i) / n));
        return onePole(y, sweep(12000, 400));
      }
      case "lean":
        return pitched
          ? varispeed(x, (p, n) => (p / n < 0.7 ? 1 : semitones(((p / n - 0.7) / 0.3) * 1)))
          : x;
    }
  }

  // the head, then its degree, determiner, quantifier and the quantifier's degree
  private participantSignal(pt: Participant): Signal {
    const s = refStructure(pt.ref);
    if (!s) throw new Error(`invalid participant ${pt.ref.join("+")}`);
    // a number alone is a value; before a head it is a count, heard first
    if (s.number && !s.head.length) return numberSignal(s.number);
    let x = this.compound(s.head);
    if (s.headDeg) x = degree(x, s.headDeg);
    if (s.det) x = determine(x, s.det);
    if (s.quant) x = quantify(x, s.quant);
    if (s.quantDeg) x = degree(x, s.quantDeg);
    if (s.number) x = concat(numberSignal(s.number), zeros(DIGIT_GAP), x);
    return x;
  }

  // role treatment: mono participant signal to stereo
  role(x: Signal, role: Role): Stereo {
    switch (role) {
      case "lead":
        return pan(x, 0);
      case "with":
        return pan(gain(x, 0.7), 0.3);
      case "through":
        return pan(biquad(x, "bandpass", fixed(1414), 0.7), 0);
      case "toward": {
        // approaches and passes: Doppler from above to below the true pitch
        const d = varispeed(x, (p, n) => 1 + DOPPLER - 2 * DOPPLER * (p / n));
        return panSweep(biquad(d, "lowpass", sweep(500, 16000), 0.7071), -1, 1);
      }
      case "from": {
        const d = varispeed(x, () => 1 - DOPPLER);
        return panSweep(biquad(d, "lowpass", sweep(16000, 500), 0.7071), 1, -1);
      }
      case "between":
        return { L: concat(x, zeros(ms(12))), R: delay(x, ms(12)) };
      case "as":
        return pan(envelope(x, (i) => Math.min(1, i / AS_OVERLAP)), 0);
      case "about":
        return pan(concat(zeros(ms(30)), gain(x, db(-3))), 0);
      case "like": {
        const y = zeros(x.length + ms(8));
        mixInto(y, x, 0);
        mixInto(y, x, ms(8), 0.5);
        return pan(y, 0);
      }
      case "witness": {
        const dry = onePole(gain(x, 0.25), fixed(3000));
        const c = pan(dry, 0);
        const wl = reverb(dry, 0), wr = reverb(dry, 1);
        const n = wl.length;
        const L = zeros(n), R = zeros(n);
        mixInto(L, c.L, 0); mixInto(R, c.R, 0);
        mixInto(L, wl, 0, 0.6); mixInto(R, wr, 0, 0.6);
        return { L, R };
      }
    }
  }

  clause(cl: Clause): Track {
    const t = new Track();
    const pitched = this.pitched(cl.root);
    const head = this.byId.get(cl.root[cl.root.length - 1]);
    const headHz = pitched && head?.note ? noteHz(head.note) : TONIC_HZ;
    const headStyle = (head as { style?: number[] } | undefined)?.style;
    const shape = (x: Signal) => {
      for (const op of cl.ops) {
        if (op === "not") x = reverse(x);
        else if (op === "return") x = concat(x, fades(reverse(x.slice(Math.max(0, x.length - ms(80)))), ms(5)));
        else if (op === "very" || op === "more") x = degree(x, op);
        else if (op === "can") x = foreshadow(x);
        else if (op === "maybe") x = tremolo(x);
      }
      return this.applyCurrent(x, cl.current, pitched, toTonic(headHz));
    };
    const st = this.processRoot(cl.root);
    const r = even({ L: shape(st.L), R: shape(st.R) });
    const rLen = stereoLength(r);

    // `that` makes no sound but is written: its script takes its own time
    const isContent = (p: Participant) => p.ref[0] === CONTENT.id;
    const parts = cl.participants;
    const spans: Span[] = [];
    let at = 0;
    for (const p of parts.filter((p) => p.role === "lead")) {
      const x = isContent(p) ? zeros(0) : this.participantSignal(p);
      if (x.length) t.add(this.role(x, "lead"), at);
      const syms = this.refSyms(p);
      const len = Math.max(x.length, scriptLength(syms));
      spans.push({ at, len, syms });
      at += len + GAP_PARTICIPANT;
    }
    const rootAt = at;
    t.add(r, rootAt);
    t.add(pan(halo(cl.current, headHz, rLen, 35 * ((headStyle?.[3] ?? -1) + 1) / 2), 0), rootAt);
    const withs = parts.filter((p) => p.role === "with" && !isContent(p));
    for (const p of withs) {
      t.add(this.role(this.participantSignal(p), "with"), rootAt);
    }
    // the root span spells operators, root, current, then any with-participants,
    // which sound at the same time
    const rootSyms = [
      ...cl.ops.map((o) => ops.byId.get(o) ?? ""),
      ...cl.root.map((id) => this.symOf.get(id) ?? ""),
      currents.byId.get(cl.current) ?? "",
      ...withs.flatMap((p) => this.refSyms(p)),
    ];
    const rSpan = Math.max(rLen, scriptLength(rootSyms));
    spans.push({ at: rootAt, len: rSpan, syms: rootSyms });
    at = rootAt + rSpan + GAP_PARTICIPANT;
    for (const p of parts.filter((p) => p.role !== "lead" && (p.role !== "with" || isContent(p)))) {
      const x = isContent(p) ? zeros(0) : this.participantSignal(p);
      // as: the sound fades in over the end of the element before it; the
      // script still starts after the script before it
      const start = p.role === "as" ? Math.max(0, at - GAP_PARTICIPANT - AS_OVERLAP) : at;
      if (x.length) t.add(this.role(x, p.role), start);
      const syms = this.refSyms(p);
      const len = Math.max(start + x.length - at, scriptLength(syms));
      spans.push({ at, len, syms });
      at += len + GAP_PARTICIPANT;
    }
    // the clause lasts at least as long as its script
    const spanEnd = Math.max(0, ...spans.map((sp) => sp.at + sp.len));
    t.add({ L: zeros(0), R: zeros(0) }, spanEnd);
    this.response(t, cl.root[cl.root.length - 1]);
    this.clauseSpans = spans;
    return t;
  }

  click(link: string): Signal {
    if (link === "seq") return zeros(0);
    const len = ms(20);
    const pair = { but: [1000, 1000], before: [2000, 1000], after: [1000, 2000] }[link];
    if (pair) {
      const y = zeros(len + ms(40));
      mixInto(y, burst(link, pair[0], len), 0);
      mixInto(y, burst(link, pair[1], len), ms(40));
      return y;
    }
    const f = { cond: 2000, cause: 500, so: 1000 }[link] ?? 1000;
    return burst(link, f, len);
  }

  mood(m: string): Signal {
    if (m === "ask") return call(880, ms(240), 5, 6, 0.2, 0.3);
    if (m === "urge") return call(220, ms(260), -3, 4, 0.15, 0.4);
    return zeros(0);
  }

  utterance(ir: Ir): Track {
    const out = new Track();
    let at = PRE_ROLL;
    ir.sentences.forEach((s, si) => {
      if (si > 0) {
        // the sentence break is written in the gap between sentences
        this.spans.push({ at, len: GAP_SENTENCE, syms: ["."] });
        at += GAP_SENTENCE;
      }
      const content = contentRoles(s.clauses);
      let prevLean = false;
      let scriptEnd = 0; // where the last clause's script ends
      s.clauses.forEach((cl, ci) => {
        let track = this.clause(cl);
        const cr = content[ci];
        if (cr) {
          const mono = zeros(track.length);
          for (let i = 0; i < mono.length; i++) mono[i] = ((track.L[i] ?? 0) + (track.R[i] ?? 0)) * Math.SQRT1_2;
          const st = this.role(mono, cr);
          track = new Track();
          track.add(st, 0);
        }
        const clauseSpans = this.clauseSpans;
        if (ci > 0) {
          const link = cl.link ?? "seq";
          const click = this.click(link);
          const linkSym = [links.byId.get(link) ?? ""]; // ";" is written too
          if (prevLean) {
            // lean: the next clause starts LEAN_OVERLAP early, over the sound's
            // tail, but never over script: the link's glyph needs its own time
            const linkLen = linkSym.length ? Math.max(LEAN_OVERLAP, scriptLength(linkSym)) : 0;
            const next = Math.max(at - LEAN_OVERLAP, scriptEnd + linkLen);
            out.add(pan(click, 0), next - Math.floor((LEAN_OVERLAP + click.length) / 2));
            if (linkLen) this.spans.push({ at: next - linkLen, len: linkLen, syms: linkSym });
            at = next;
          } else {
            out.add(pan(click, 0), at + Math.floor((GAP_CLAUSE - click.length) / 2));
            this.spans.push({ at, len: GAP_CLAUSE, syms: linkSym });
            at += GAP_CLAUSE;
          }
        }
        for (const sp of clauseSpans) {
          this.spans.push({ at: sp.at + at, len: sp.len, syms: sp.syms });
          scriptEnd = Math.max(scriptEnd, sp.at + at + sp.len);
        }
        out.add({ L: track.L, R: track.R }, at);
        at += track.length;
        prevLean = cl.current === "lean";
      });
      const m = this.mood(s.mood);
      if (m.length) {
        at += ms(120);
        out.add(pan(m, 0), at);
        // the mood mark is written over its call
        const mark = grammar.moods.find((x) => x.id === s.mood)?.mark ?? "";
        const len = Math.max(m.length, scriptLength([mark]));
        this.spans.push({ at, len, syms: [mark] });
        at += len;
      }
    });
    out.add({ L: zeros(0), R: zeros(0) }, at + TAIL);
    return out;
  }
}

export function render(input: string | Ir, opts: RenderOptions): Float32Array[] {
  const lex = opts.lexicon ?? defaultLexicon;
  const ir = typeof input === "string" ? parse(input, lex) : input;
  const renderer = new Renderer(opts.bank, lex);
  const t = renderer.utterance(ir);
  const n0 = t.length;
  let L = zeros(n0), R = zeros(n0);
  L.set(t.L); R.set(t.R);
  L = saturate(L, DRIVE);
  R = saturate(R, DRIVE);
  // hyperspace: the whole utterance sits in one vast, damped space
  const wl = spaceReverb(L, 0), wr = spaceReverb(R, 1);
  const N = wl.length;
  const L2 = zeros(N), R2 = zeros(N);
  mixInto(L2, L, 0); mixInto(R2, R, 0);
  mixInto(L2, wl, 0, SPACE_WET); mixInto(R2, wr, 0, SPACE_WET);
  L = L2; R = R2;
  if (opts.script ?? true) {
    // room before the first glyph for the envelope's opening marker
    const lead = ms(LEAD_S * 1000);
    const pad = (x: Signal) => {
      const y = zeros(x.length + lead);
      y.set(x, lead);
      return y;
    };
    L = pad(L);
    R = pad(R);
    const spans: Span[] = renderer.spans.map((sp) => ({ ...sp, at: sp.at + lead }));
    L = carve(L, spans);
    R = carve(R, spans);
    writeScript(L, spans);
    writeScript(R, spans);
  }
  // trim the room's tail once it falls below -60 dB of the peak
  {
    const pk = Math.max(peak(L), peak(R));
    const thr = pk * 0.001;
    let last = 0;
    for (let i = L.length - 1; i >= 0; i--) {
      if (Math.abs(L[i]) > thr || Math.abs(R[i]) > thr) { last = i; break; }
    }
    const keep = Math.min(L.length, last + ms(150));
    L = L.slice(0, keep);
    R = R.slice(0, keep);
    const f = Math.min(ms(150), keep);
    for (let i = 0; i < f; i++) {
      const g = i / f;
      L[keep - 1 - i] *= g;
      R[keep - 1 - i] *= g;
    }
  }
  const n = L.length;
  if ((opts.channels ?? 2) === 1) {
    const m = zeros(n);
    for (let i = 0; i < n; i++) m[i] = (L[i] + R[i]) * Math.SQRT1_2;
    const g = peak(m) > 0 ? PEAK / peak(m) : 1;
    return [Float32Array.from(gain(m, g))];
  }
  const p = Math.max(peak(L), peak(R));
  const g = p > 0 ? PEAK / p : 1;
  return [Float32Array.from(gain(L, g)), Float32Array.from(gain(R, g))];
}
