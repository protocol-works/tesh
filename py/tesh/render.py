"""IR to audio. Mirrors js/src/render.ts."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dsp import (
    SR, biquad, call, concat, crossfade, fades, fixed, gain, hash32, idx, mix_into,
    ms, one_pole, peak, prng, reverb, reverse, ringmod, saturate, semitones,
    sine, space_reverb, sweep, varispeed, zeros,
)
from .grammar import (
    CONTENT, DEGREES, currents, default_lexicon, determiner_hz, determiners, digit_value, digits, links,
    ops, pronoun_hz,
    pronouns, quantifiers, roles, grammar,
)
from .script import LEAD_S, carve, script_length, write_script
from .parse import content_roles, parse, ref_structure

Bank = Dict[str, np.ndarray]


# ---- grammar 0.5: degree, quantity, determiners (mirrors js/src/render.ts) ----

def _db(d: float) -> float:
    return math.pow(10, d / 20)


def degree(x: np.ndarray, d: str) -> np.ndarray:
    """very: louder and thickened; more: a level ramp from -6 to +3 dB."""
    if d == "very":
        y = zeros(len(x) + ms(30))
        mix_into(y, x, 0, _db(4))
        mix_into(y, x, ms(30), _db(4) * _db(-6))
        return y
    n = len(x)
    return x * np.power(10, (-6 + (9 * idx(n)) / n) / 20) if n else x


def foreshadow(x: np.ndarray) -> np.ndarray:
    """can: the act's first 120 ms heard once before it, at -12 dB."""
    return concat(gain(fades(x[: ms(120)], ms(5)), _db(-12)), x)


def tremolo(x: np.ndarray) -> np.ndarray:
    """maybe: 4 Hz tremolo, depth 0.5."""
    return x * (1 - 0.5 * (0.5 - 0.5 * np.cos((2 * math.pi * 4 * idx(len(x))) / SR)))


def burst(name: str, f: float, n: int) -> np.ndarray:
    """A short bandpassed noise burst, seeded by its name."""
    rnd = prng(hash32(name))
    x = np.array([rnd() * 2 - 1 for _ in range(n)], dtype=np.float64)
    x = x * (0.5 - 0.5 * np.cos((2 * math.pi * idx(n)) / (n - 1)))
    return gain(biquad(x, "bandpass", fixed(f), 4), 0.5)


def quantify(x: np.ndarray, q: str) -> np.ndarray:
    if q == "all":
        y = zeros(len(x) + ms(50))
        for k in range(3):
            mix_into(y, x, k * ms(25), 0.6)
        return y
    if q == "none":
        return fades(x[: ms(40)], ms(5))
    if q == "one":
        y = x.copy()
        mix_into(y, burst("one", 3000, ms(10)), 0)
        return y
    if q == "two":
        y = zeros(len(x) + ms(120))
        mix_into(y, x, 0, 0.7)
        mix_into(y, x, ms(120), 0.7)
        return y
    if q == "some":
        y = zeros(len(x) + ms(25))
        mix_into(y, x, 0, 0.7)
        mix_into(y, x, ms(25), 0.7 * _db(-9))
        return y
    if q == "many":
        y = zeros(len(x) + ms(80))
        for k in range(5):
            mix_into(y, x, k * ms(20), 0.5 * _db(-2 * k))
        return y
    if q == "few":
        return concat(fades(x[: ms(80)], ms(5)), zeros(ms(60)), fades(x[ms(80): ms(140)], ms(5)))
    return x


# ---- grammar 0.6: octal numbers ----

DIGIT_LEN = ms(80)
DIGIT_GAP = ms(20)
BIT_HZ = [1760, 1318.5102276514797, 880]  # bits 1, 2, 4: A6, E6, A5


def digit_signal(v: int) -> np.ndarray:
    """One digit: a tick that marks it, and one tone per set bit (a 3-bit chord)."""
    y = zeros(DIGIT_LEN)
    mix_into(y, burst("digit", 4000, ms(10)), 0)
    for b, hz in enumerate(BIT_HZ):
        if v & (1 << b):
            mix_into(y, fades(sine(hz, DIGIT_LEN, 0.25), ms(5)), 0)
    return y


def number_signal(ids) -> np.ndarray:
    """A number: its digits, most significant first, 20 ms apart."""
    parts = []
    for k, i in enumerate(ids):
        if k > 0:
            parts.append(zeros(DIGIT_GAP))
        parts.append(digit_signal(digit_value.get(i, 0)))
    return concat(*parts)


def determine(x: np.ndarray, d: str) -> np.ndarray:
    if d == "this":
        y = zeros(max(len(x), ms(60)))
        mix_into(y, x, 0)
        mix_into(y, call(determiner_hz["this"], ms(60), 0, 0, 0, 0.3), 0)
        return y
    if d == "same":
        return concat(x, fades(x[: ms(60)], ms(5)))
    h = len(x) // 2
    return crossfade(x[:h], varispeed(x[h:], lambda p, n: semitones(1)), ms(5))

Stereo = Tuple[np.ndarray, np.ndarray]

GAP_PARTICIPANT = ms(30)
GAP_CLAUSE = ms(220)
GAP_SENTENCE = ms(600)
LEAN_OVERLAP = ms(120)
AS_OVERLAP = ms(100)
PRE_ROLL = ms(50)
TAIL = ms(300)
PEAK = 0.8912509381337456
STAGGER = ms(15)
RING_GAIN = 0.7
DRIVE = 1.3
SPACE_WET = 0.35
DOPPLER = 0.015
PRONOUN_CALL = {"mi": (1.5, 5.5, 0.25), "yu": (-1.5, 5.5, 0.25), "they": (0, 8, 0.4)}
HALO_GAIN = 0.25
RESPONSE_OVERLAP = ms(100)
RESPONSE_STAGGER = ms(140)
RESPONSE_LENGTH = 0.45
RESPONSE_GAIN = 1.2
RESPONSE_PAN = [-0.5, 0.5, 0]
TONIC_HZ = 220


def apply_style(x: np.ndarray, style) -> np.ndarray:
    """Meaning style: a1 brightness, a2 tremolo, a3 room, (a4 halo detune)."""
    if not style:
        return x
    a1, a2, a3 = style[0], style[1], style[2]
    n = len(x)
    lo = one_pole(x, fixed(1200))
    rate = 2 + 2 * (a2 + 1)
    depth = 0.15 * (a2 + 1)
    i = idx(n)
    tilt = lo * (1 - 0.4 * a1) + (x - lo) * (1 + 0.8 * a1)
    trem = 1 - depth * (0.5 - 0.5 * np.cos((2 * math.pi * rate * i) / SR))
    y = tilt * trem
    send = 0.225 * (a3 + 1)
    if send > 0:
        wet = reverb(y, 0, 0)
        f = min(ms(30), n)
        g = np.ones(n)
        if f:
            g[n - f:] = (n - 1 - i[n - f:]) / f
        y = y + send * wet[:n] * g
    return y


def halo(cur: str, base: float, length: int, detune_cents: float) -> np.ndarray:
    det = math.pow(2, detune_cents / 1200)

    def hz(st):
        return base * math.pow(2, st / 12) * (1 if st == 0 else det)

    out = zeros(length + ms(360))

    def tone(st, at, ln, glide, g, vhz=4.5, vst=0.12):
        if ln > 0:
            mix_into(out, call(hz(st), ln, glide, vhz, vst, g), at)

    if cur == "go":
        tone(0, 0, length, 0, 0.5)
        if detune_cents > 0:
            mix_into(out, call(base * det, length, 0, 4.5, 0.12, 0.3), 0)
    elif cur == "bud":
        for k, st in enumerate((0, 7, 12)):
            at = (k * length) // 3
            tone(st, at, length - at, 0.5, 0.6)
    elif cur == "hold":
        tone(0, 0, length, 0, 0.6, 3, 0.08)
        tone(7, 0, length, 0, 0.5, 3, 0.08)
        tone(-12, 0, length, 0, 0.35, 3, 0.08)
    elif cur == "settle":
        h = length // 2
        tone(7, 0, h, 0, 0.6)
        tone(0, h, length - h, 0, 0.7)
    elif cur == "echo":
        ln = int(math.floor(length * 0.5))
        tone(0, 0, ln, 0, 0.6)
        tone(5, ms(180), ln, 0, 0.45)
        tone(12, ms(360), ln, 0, 0.3)
    elif cur == "fade":
        a = call(base * math.pow(2, 0.05 / 12) * det, length, 0.35, 4.5, 0.05, 0.6)
        b = call(base * math.pow(2, -0.05 / 12), length, -0.35, 4.5, 0.05, 0.6)
        e = np.exp((-4 * idx(length)) / length)
        mix_into(out, a * e, 0)
        mix_into(out, b * e, 0)
    elif cur == "lean":
        tone(0, 0, length, 0, 0.5)
        tone(5, 0, length, 0, 0.45)
        tone(7, 0, length, 0, 0.4)
    return gain(out, HALO_GAIN)


def to_tonic(hz: float) -> float:
    st = 12 * math.log2(TONIC_HZ / hz)
    st -= 12 * _js_round(st / 12)
    return -2 if abs(st) < 0.5 else st


def _js_round(v: float) -> float:
    return math.floor(v + 0.5)

_NOTE_SEMIS = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}


def note_hz(note: str) -> float:
    octave = int(note[1:])
    return 440 * math.pow(2, (_NOTE_SEMIS[note[0]] + 12 * (octave - 4)) / 12)


def pan(x: np.ndarray, p: float) -> Stereo:
    th = ((p + 1) * math.pi) / 4
    return gain(x, math.cos(th)), gain(x, math.sin(th))


def pan_sweep(x: np.ndarray, p0: float, p1: float) -> Stereo:
    n = len(x)
    t = zeros(n) if n <= 1 else idx(n) / (n - 1)
    p = p0 + (p1 - p0) * t
    th = ((p + 1) * math.pi) / 4
    return x * np.cos(th), x * np.sin(th)


MOD_PAN = 0.6


def spatialize(x: np.ndarray, sp) -> Stereo:
    """Spatial character of a root (lexicon `space`). Process position only."""
    t = sp["type"]
    if t == "center":
        return pan(x, 0)
    if t == "at":
        return pan(x, sp["pan"])
    if t == "wide":
        d = ms(sp["ms"])
        return concat(x, zeros(d)), concat(zeros(d), x)
    if t == "drift":
        return pan_sweep(x, sp["from"], sp["to"])
    if t == "orbit":
        p = sp["depth"] * np.sin((2 * math.pi * sp["hz"] * idx(len(x))) / SR)
        th = ((p + 1) * math.pi) / 4
        return x * np.cos(th), x * np.sin(th)
    if t == "split":
        lo = one_pole(x, fixed(sp["hz"]))
        return lo * math.sqrt(2), (x - lo) * math.sqrt(2)
    raise ValueError(t)


def even(s: Stereo) -> Stereo:
    L, R = s
    n = max(len(L), len(R))
    a, b = zeros(n), zeros(n)
    a[: len(L)] = L
    b[: len(R)] = R
    return a, b


class Track:
    def __init__(self):
        self.L = zeros(0)
        self.R = zeros(0)

    def __len__(self):
        return max(len(self.L), len(self.R))

    def add(self, s: Stereo, at: int):
        L, R = s
        end = at + max(len(L), len(R))
        if end > len(self.L):
            nl, nr = zeros(end), zeros(end)
            nl[: len(self.L)] = self.L
            nr[: len(self.R)] = self.R
            self.L, self.R = nl, nr
        mix_into(self.L, L, at)
        mix_into(self.R, R, at)


class _Renderer:
    def __init__(self, bank: Bank, lex):
        self.bank = bank
        self.by_id = {r["id"]: r for r in lex["roots"]}
        self.chorus_mix = (lex.get("style_basis") or {}).get("chorus_mix", 0)
        self.sym_of = {r["id"]: r["sym"] for r in lex["roots"]}
        self.sym_of.update(pronouns.by_id)
        self.sym_of.update(quantifiers.by_id)
        self.sym_of.update(determiners.by_id)
        self.sym_of.update(digits.by_id)
        self.sym_of[CONTENT["id"]] = CONTENT["sym"]
        self.sym_of.update({d: ops.by_id[d] for d in DEGREES})
        self.spans = []
        self.clause_spans = []

    def ref_syms(self, p):
        return [self.sym_of.get(i, "") for i in p["ref"]] + [roles.by_id.get(p["role"], "")]

    def element(self, rid: str) -> np.ndarray:
        """A root sounds as itself; its chorus answers after the clause."""
        return self.own_element(rid)

    def response(self, t, head_id: str) -> None:
        chorus = (self.by_id.get(head_id) or {}).get("chorus")
        if not chorus or not self.chorus_mix:
            return
        start = max(0, len(t) - RESPONSE_OVERLAP)
        for k, (j, w) in enumerate(chorus):
            own = self.own_element(j)
            ln = max(ms(60), int(math.floor(len(own) * RESPONSE_LENGTH)))
            x = fades(own[:ln], ms(30))
            x = one_pole(gain(x, RESPONSE_GAIN * self.chorus_mix * w), fixed(2500))
            dl, dr = pan(x, RESPONSE_PAN[k % len(RESPONSE_PAN)])
            wl, wr = reverb(x, 0, ms(400)), reverb(x, 1, ms(400))
            L, R = zeros(len(wl)), zeros(len(wl))
            mix_into(L, dl, 0)
            mix_into(R, dr, 0)
            mix_into(L, wl, 0, 0.7)
            mix_into(R, wr, 0, 0.7)
            t.add((L, R), start + k * RESPONSE_STAGGER)

    def own_element(self, rid: str) -> np.ndarray:
        if rid in pronoun_hz:
            glide, vhz, vst = PRONOUN_CALL[rid]
            return call(pronoun_hz[rid], ms(260), glide, vhz, vst, 0.45)
        entry = self.by_id.get(rid)
        x = self.bank.get(rid)
        if entry is None or x is None:
            raise KeyError(f'no audio for root "{rid}"')
        if entry["class"] == "process" and entry.get("note") and entry.get("f0_hz"):
            ratio = note_hz(entry["note"]) / entry["f0_hz"]
            if abs(ratio - 1) > 1e-9:
                return apply_style(varispeed(x, lambda p, n: ratio), entry.get("style"))
        return apply_style(x, entry.get("style"))

    def compound(self, ids: List[str]) -> np.ndarray:
        parts = [self.element(i) for i in ids]
        head, mods = parts[-1], parts[:-1]
        n = len(head)
        for k, m in enumerate(mods):
            n = max(n, len(m) + (k + 1) * STAGGER)
        y = zeros(n)
        mix_into(y, head, 0)
        for k, m in enumerate(mods):
            mix_into(y, m, (k + 1) * STAGGER, 0.5)
            mix_into(y, ringmod(head, m, RING_GAIN), 0)
        return y

    def space(self, rid: str):
        return self.by_id.get(rid, {}).get("space") or {"type": "center"}

    def process_root(self, ids: List[str]) -> Stereo:
        parts = [self.element(i) for i in ids]
        head = parts[-1]
        out = Track()
        out.add(spatialize(head, self.space(ids[-1])), 0)
        for k, m in enumerate(parts[:-1]):
            p = -MOD_PAN if k % 2 == 0 else MOD_PAN
            out.add(pan(gain(m, 0.5), p), (k + 1) * STAGGER)
            out.add(pan(ringmod(head, m, RING_GAIN), -p), 0)
        return even((out.L, out.R))

    def pitched(self, ids: List[str]) -> bool:
        e = self.by_id.get(ids[-1])
        return bool(e and e["class"] == "process")

    def apply_current(self, x: np.ndarray, cur: str, pitched: bool, tonic: float = -3) -> np.ndarray:
        n0 = len(x)
        if cur == "go":
            return x
        if cur == "bud":
            y = varispeed(x, lambda p, n: semitones(2 * (p / n))) if pitched else x
            n = len(y)
            return y * np.minimum(1, idx(n) / (0.7 * n))
        if cur == "hold":
            a, b = int(math.floor(0.25 * n0)), int(math.floor(0.75 * n0))
            return crossfade(crossfade(x[:b], x[a:b], ms(10)), x[b:], ms(10))
        if cur == "settle":
            y = varispeed(x, lambda p, n: semitones(tonic * (p / n))) if pitched else x
            n = len(y)
            i = idx(n)
            return y * np.where(i < n / 2, 1.0, (2 * (n - i)) / n)
        if cur == "echo":
            y = zeros(n0 + 3 * ms(180))
            for k, g in enumerate([1, 0.5, 0.25, 0.125]):
                mix_into(y, x, k * ms(180), g)
            return y
        if cur == "fade":
            n = n0
            y = x * np.exp((-5 * idx(n)) / n)
            return one_pole(y, sweep(12000, 400))
        if cur == "lean":
            if not pitched:
                return x
            return varispeed(x, lambda p, n: 1 if p / n < 0.7 else semitones(((p / n - 0.7) / 0.3) * 1))
        raise ValueError(cur)

    def participant_signal(self, pt) -> np.ndarray:
        """The head, then its degree, determiner, quantifier and the quantifier's degree."""
        s = ref_structure(pt["ref"])
        if s is None:
            raise ValueError("invalid participant " + "+".join(pt["ref"]))
        # a number alone is a value; before a head it is a count, heard first
        if s["number"] and not s["head"]:
            return number_signal(s["number"])
        x = self.compound(s["head"])
        if s["head_deg"]:
            x = degree(x, s["head_deg"])
        if s["det"]:
            x = determine(x, s["det"])
        if s["quant"]:
            x = quantify(x, s["quant"])
        if s["quant_deg"]:
            x = degree(x, s["quant_deg"])
        if s["number"]:
            x = concat(number_signal(s["number"]), zeros(DIGIT_GAP), x)
        return x

    def role(self, x: np.ndarray, role: str) -> Stereo:
        if role == "lead":
            return pan(x, 0)
        if role == "with":
            return pan(gain(x, 0.7), 0.3)
        if role == "through":
            return pan(biquad(x, "bandpass", fixed(1414), 0.7), 0)
        if role == "toward":
            d = varispeed(x, lambda p, n: 1 + DOPPLER - 2 * DOPPLER * (p / n))
            return pan_sweep(biquad(d, "lowpass", sweep(500, 16000), 0.7071), -1, 1)
        if role == "from":
            d = varispeed(x, lambda p, n: 1 - DOPPLER)
            return pan_sweep(biquad(d, "lowpass", sweep(16000, 500), 0.7071), 1, -1)
        if role == "between":
            return concat(x, zeros(ms(12))), concat(zeros(ms(12)), x)
        if role == "as":
            return pan(x * np.minimum(1, idx(len(x)) / AS_OVERLAP), 0)
        if role == "about":
            return pan(concat(zeros(ms(30)), gain(x, _db(-3))), 0)
        if role == "like":
            y = zeros(len(x) + ms(8))
            mix_into(y, x, 0)
            mix_into(y, x, ms(8), 0.5)
            return pan(y, 0)
        if role == "witness":
            dry = one_pole(gain(x, 0.25), fixed(3000))
            cl, cr = pan(dry, 0)
            wl, wr = reverb(dry, 0), reverb(dry, 1)
            L, R = zeros(len(wl)), zeros(len(wl))
            mix_into(L, cl, 0)
            mix_into(R, cr, 0)
            mix_into(L, wl, 0, 0.6)
            mix_into(R, wr, 0, 0.6)
            return L, R
        raise ValueError(role)

    def clause(self, cl) -> Track:
        t = Track()
        pitched = self.pitched(cl["root"])
        head = self.by_id.get(cl["root"][-1])
        head_hz = note_hz(head["note"]) if pitched and head and head.get("note") else TONIC_HZ
        head_style = (head or {}).get("style")

        def shape(x):
            for op in cl["ops"]:
                if op == "not":
                    x = reverse(x)
                elif op == "return":
                    x = concat(x, fades(reverse(x[max(0, len(x) - ms(80)):]), ms(5)))
                elif op in ("very", "more"):
                    x = degree(x, op)
                elif op == "can":
                    x = foreshadow(x)
                elif op == "maybe":
                    x = tremolo(x)
            return self.apply_current(x, cl["current"], pitched, to_tonic(head_hz))

        sl, sr = self.process_root(cl["root"])
        r = even((shape(sl), shape(sr)))
        r_len = len(r[0])
        # `that` makes no sound but is written: its script takes its own time
        def is_content(p):
            return p["ref"][0] == CONTENT["id"]

        parts = cl["participants"]
        spans = []
        at = 0
        for p in [p for p in parts if p["role"] == "lead"]:
            x = zeros(0) if is_content(p) else self.participant_signal(p)
            if len(x):
                t.add(self.role(x, "lead"), at)
            syms = self.ref_syms(p)
            ln = max(len(x), script_length(syms))
            spans.append((at, ln, syms))
            at += ln + GAP_PARTICIPANT
        root_at = at
        t.add(r, root_at)
        a4 = head_style[3] if head_style else -1
        t.add(pan(halo(cl["current"], head_hz, r_len, 35 * (a4 + 1) / 2), 0), root_at)
        withs = [p for p in parts if p["role"] == "with" and not is_content(p)]
        for p in withs:
            t.add(self.role(self.participant_signal(p), "with"), root_at)
        syms = [ops.by_id.get(o, "") for o in cl["ops"]] + [self.sym_of.get(i, "") for i in cl["root"]]
        syms += [currents.by_id.get(cl["current"], "")] + [s for p in withs for s in self.ref_syms(p)]
        r_span = max(r_len, script_length(syms))
        spans.append((root_at, r_span, syms))
        at = root_at + r_span + GAP_PARTICIPANT
        for p in [p for p in parts if p["role"] != "lead" and (p["role"] != "with" or is_content(p))]:
            x = zeros(0) if is_content(p) else self.participant_signal(p)
            start = max(0, at - GAP_PARTICIPANT - AS_OVERLAP) if p["role"] == "as" else at
            # as: the sound fades in over the end of the element before it; the
            # script still starts after the script before it
            if len(x):
                t.add(self.role(x, p["role"]), start)
            syms = self.ref_syms(p)
            ln = max(start + len(x) - at, script_length(syms))
            spans.append((at, ln, syms))
            at += ln + GAP_PARTICIPANT
        # the clause lasts at least as long as its script
        span_end = max([0] + [a + n for a, n, _ in spans])
        t.add((zeros(0), zeros(0)), span_end)
        self.response(t, cl["root"][-1])
        self.clause_spans = spans
        return t

    def click(self, link: str) -> np.ndarray:
        if link == "seq":
            return zeros(0)
        n = ms(20)
        pair = {"but": (1000, 1000), "before": (2000, 1000), "after": (1000, 2000)}.get(link)
        if pair:
            y = zeros(n + ms(40))
            mix_into(y, burst(link, pair[0], n), 0)
            mix_into(y, burst(link, pair[1], n), ms(40))
            return y
        f = {"cond": 2000, "cause": 500, "so": 1000}.get(link, 1000)
        return burst(link, f, n)

    def mood(self, m: str) -> np.ndarray:
        if m == "ask":
            return call(880, ms(240), 5, 6, 0.2, 0.3)
        if m == "urge":
            return call(220, ms(260), -3, 4, 0.15, 0.4)
        return zeros(0)

    def utterance(self, ir) -> Track:
        out = Track()
        at = PRE_ROLL
        for si, s in enumerate(ir["sentences"]):
            if si > 0:
                # the sentence break is written in the gap between sentences
                self.spans.append((at, GAP_SENTENCE, ["."]))
                at += GAP_SENTENCE
            content = content_roles(s["clauses"])
            prev_lean = False
            script_end = 0  # where the last clause's script ends
            for ci, cl in enumerate(s["clauses"]):
                track = self.clause(cl)
                cr = content[ci]
                if cr:
                    mono = (track.L + track.R) * math.sqrt(0.5)
                    track = Track()
                    track.add(self.role(mono, cr), 0)
                clause_spans = self.clause_spans
                if ci > 0:
                    link = cl.get("link", "seq")
                    click = self.click(link)
                    link_sym = [links.by_id.get(link, "")]  # ";" is written too
                    if prev_lean:
                        # lean: the next clause starts LEAN_OVERLAP early, over the
                        # sound's tail, but never over script
                        link_len = max(LEAN_OVERLAP, script_length(link_sym)) if link_sym else 0
                        nxt = max(at - LEAN_OVERLAP, script_end + link_len)
                        out.add(pan(click, 0), nxt - (LEAN_OVERLAP + len(click)) // 2)
                        if link_len:
                            self.spans.append((nxt - link_len, link_len, link_sym))
                        at = nxt
                    else:
                        out.add(pan(click, 0), at + (GAP_CLAUSE - len(click)) // 2)
                        self.spans.append((at, GAP_CLAUSE, link_sym))
                        at += GAP_CLAUSE
                for a0, ln, sy in clause_spans:
                    self.spans.append((a0 + at, ln, sy))
                    script_end = max(script_end, a0 + at + ln)
                out.add((track.L, track.R), at)
                at += len(track)
                prev_lean = cl["current"] == "lean"
            m = self.mood(s["mood"])
            if len(m):
                at += ms(120)
                out.add(pan(m, 0), at)
                # the mood mark is written over its call
                mark = next(x["mark"] for x in grammar["moods"] if x["id"] == s["mood"])
                ln = max(len(m), script_length([mark]))
                self.spans.append((at, ln, [mark]))
                at += ln
        out.add((zeros(0), zeros(0)), at + TAIL)
        return out


def render(text_or_ir, bank: Bank, lexicon=None, channels: int = 2, script: bool = True) -> List[np.ndarray]:
    lex = lexicon or default_lexicon
    ir = parse(text_or_ir, lex) if isinstance(text_or_ir, str) else text_or_ir
    renderer = _Renderer(bank, lex)
    t = renderer.utterance(ir)
    L, R = saturate(t.L, DRIVE), saturate(t.R, DRIVE)
    wl, wr = space_reverb(L, 0), space_reverb(R, 1)
    L2, R2 = zeros(len(wl)), zeros(len(wl))
    mix_into(L2, L, 0)
    mix_into(R2, R, 0)
    mix_into(L2, wl, 0, SPACE_WET)
    mix_into(R2, wr, 0, SPACE_WET)
    L, R = L2, R2
    if script:
        # room before the first glyph for the envelope's opening marker
        lead = ms(LEAD_S * 1000)
        L, R = np.concatenate([zeros(lead), L]), np.concatenate([zeros(lead), R])
        spans = [(at + lead, ln, syms) for at, ln, syms in renderer.spans]
        L, R = carve(L, spans), carve(R, spans)
        write_script(L, spans)
        write_script(R, spans)
    pk = max(peak(L), peak(R))
    thr = pk * 0.001
    loud = np.nonzero((np.abs(L) > thr) | (np.abs(R) > thr))[0]
    last = int(loud[-1]) if len(loud) else 0
    keep = min(len(L), last + ms(150))
    L, R = L[:keep].copy(), R[:keep].copy()
    f = min(ms(150), keep)
    for i in range(f):
        g_ = i / f
        L[keep - 1 - i] *= g_
        R[keep - 1 - i] *= g_
    if channels == 1:
        m = (L + R) * math.sqrt(0.5)
        g = PEAK / peak(m) if peak(m) > 0 else 1
        return [gain(m, g).astype(np.float32)]
    p = max(peak(L), peak(R))
    g = PEAK / p if p > 0 else 1
    return [gain(L, g).astype(np.float32), gain(R, g).astype(np.float32)]
