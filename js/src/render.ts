import {
  type Clause, type Current, type Ir, type Lexicon, type Participant, type Role,
  CONTENT, defaultLexicon, pronounHz, quantifiers,
} from "./grammar";
import { parse, contentRoles } from "./parse";
import {
  type Signal, SR, ms, zeros, gain, envelope, fades, reverse, concat, mixInto,
  crossfade, varispeed, semitones, biquad, onePole, sweep, fixed, reverb, sine,
  peak, prng, hash32,
} from "./dsp";

// Root audio, by root id, as float64 mono at the lexicon sample rate.
export type Bank = Map<string, Signal>;

export type RenderOptions = {
  bank: Bank;
  lexicon?: Lexicon;
  channels?: 1 | 2;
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

// ---- synthesis ----

class Renderer {
  private byId: Map<string, Lexicon["roots"][number]>;
  constructor(private bank: Bank, lex: Lexicon) {
    this.byId = new Map(lex.roots.map((r) => [r.id, r]));
  }

  private element(id: string): Signal {
    const hz = pronounHz.get(id);
    if (hz !== undefined) return fades(sine(hz, ms(150), 0.5), ms(5));
    const entry = this.byId.get(id);
    const x = this.bank.get(id);
    if (!entry || !x) throw new Error(`no audio for root "${id}"`);
    if (entry.class === "process" && entry.note && entry.f0_hz) {
      const ratio = noteHz(entry.note) / entry.f0_hz;
      if (Math.abs(ratio - 1) > 1e-9) return varispeed(x, () => ratio);
    }
    return x;
  }

  // compound: last element is the head at full level, modifiers at -6 dB
  private compound(ids: string[]): Signal {
    const parts = ids.map((id) => this.element(id));
    const n = Math.max(...parts.map((p) => p.length));
    const y = zeros(n);
    parts.forEach((p, k) => mixInto(y, p, 0, k === parts.length - 1 ? 1 : 0.5));
    return y;
  }

  private pitched(ids: string[]): boolean {
    return this.byId.get(ids[ids.length - 1])?.class === "process";
  }

  private applyCurrent(x: Signal, cur: Current, pitched: boolean): Signal {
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
        const y = pitched ? varispeed(x, (p, n) => semitones(-3 * (p / n))) : x;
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

  private participantSignal(pt: Participant): Signal {
    let ref = pt.ref;
    const q = quantifiers.byId.has(ref[0]) ? ref[0] : undefined;
    if (q) ref = ref.slice(1);
    let x = this.compound(ref);
    if (q === "all") {
      const y = zeros(x.length + ms(50));
      for (let k = 0; k < 3; k++) mixInto(y, x, k * ms(25), 0.6);
      x = y;
    } else if (q === "none") {
      x = fades(x.slice(0, ms(40)), ms(5));
    }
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
      case "toward":
        return panSweep(biquad(x, "lowpass", sweep(500, 16000), 0.7071), -1, 1);
      case "from":
        return panSweep(biquad(x, "lowpass", sweep(16000, 500), 0.7071), 1, -1);
      case "between":
        return { L: concat(x, zeros(ms(12))), R: delay(x, ms(12)) };
      case "as":
        return pan(envelope(x, (i) => Math.min(1, i / AS_OVERLAP)), 0);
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
    let r = this.compound(cl.root);
    for (const op of cl.ops) {
      if (op === "not") r = reverse(r);
      else r = concat(r, fades(reverse(r.slice(Math.max(0, r.length - ms(80)))), ms(5)));
    }
    r = this.applyCurrent(r, cl.current, this.pitched(cl.root));

    const parts = cl.participants.filter((p) => p.ref[0] !== CONTENT.id);
    let at = 0;
    for (const p of parts.filter((p) => p.role === "lead")) {
      const x = this.participantSignal(p);
      t.add(this.role(x, "lead"), at);
      at += x.length + GAP_PARTICIPANT;
    }
    const rootAt = at;
    t.add(pan(r, 0), rootAt);
    for (const p of parts.filter((p) => p.role === "with")) {
      t.add(this.role(this.participantSignal(p), "with"), rootAt);
    }
    at = rootAt + r.length + GAP_PARTICIPANT;
    for (const p of parts.filter((p) => p.role !== "lead" && p.role !== "with")) {
      const x = this.participantSignal(p);
      const start = p.role === "as" ? Math.max(0, at - GAP_PARTICIPANT - AS_OVERLAP) : at;
      t.add(this.role(x, p.role), start);
      at = start + x.length + GAP_PARTICIPANT;
    }
    return t;
  }

  click(link: string): Signal {
    if (link === "seq") return zeros(0);
    const f = { cond: 2000, cause: 500, so: 1000, but: 1000 }[link] ?? 1000;
    const rnd = prng(hash32(link));
    const len = ms(20);
    let x = zeros(len);
    for (let i = 0; i < len; i++) x[i] = rnd() * 2 - 1;
    x = envelope(x, (i, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)));
    x = gain(biquad(x, "bandpass", fixed(f), 4), 0.5);
    if (link === "but") {
      const y = zeros(len + ms(40));
      mixInto(y, x, 0); mixInto(y, x, ms(40));
      return y;
    }
    return x;
  }

  mood(m: string): Signal {
    if (m === "ask") return concat(fades(sine(880, ms(60), 0.3), ms(5)), fades(sine(1318.5102276514797, ms(60), 0.3), ms(5)));
    if (m === "urge") return fades(sine(220, ms(100), 0.4), ms(5));
    return zeros(0);
  }

  utterance(ir: Ir): Track {
    const out = new Track();
    let at = PRE_ROLL;
    ir.sentences.forEach((s, si) => {
      if (si > 0) at += GAP_SENTENCE;
      const content = contentRoles(s.clauses);
      let prevLean = false;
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
        if (ci > 0) {
          const click = this.click(cl.link ?? "seq");
          if (prevLean) {
            at -= LEAN_OVERLAP;
            out.add(pan(click, 0), at + Math.floor((LEAN_OVERLAP - click.length) / 2));
          } else {
            out.add(pan(click, 0), at + Math.floor((GAP_CLAUSE - click.length) / 2));
            at += GAP_CLAUSE;
          }
        }
        out.add({ L: track.L, R: track.R }, at);
        at += track.length;
        prevLean = cl.current === "lean";
      });
      const m = this.mood(s.mood);
      if (m.length) {
        at += ms(120);
        out.add(pan(m, 0), at);
        at += m.length;
      }
    });
    out.add({ L: zeros(0), R: zeros(0) }, at + TAIL);
    return out;
  }
}

export function render(input: string | Ir, opts: RenderOptions): Float32Array[] {
  const lex = opts.lexicon ?? defaultLexicon;
  const ir = typeof input === "string" ? parse(input, lex) : input;
  const t = new Renderer(opts.bank, lex).utterance(ir);
  const n = t.length;
  const L = zeros(n), R = zeros(n);
  L.set(t.L); R.set(t.R);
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
