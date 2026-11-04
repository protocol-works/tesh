"""IR to audio. Mirrors js/src/render.ts."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dsp import (
    SR, biquad, concat, crossfade, fades, fixed, gain, hash32, idx, mix_into, ms,
    one_pole, peak, prng, reverb, reverse, semitones, sine, sweep, varispeed, zeros,
)
from .grammar import CONTENT, default_lexicon, pronoun_hz, quantifiers
from .parse import content_roles, parse

Bank = Dict[str, np.ndarray]
Stereo = Tuple[np.ndarray, np.ndarray]

GAP_PARTICIPANT = ms(30)
GAP_CLAUSE = ms(220)
GAP_SENTENCE = ms(600)
LEAN_OVERLAP = ms(120)
AS_OVERLAP = ms(100)
PRE_ROLL = ms(50)
TAIL = ms(300)
PEAK = 0.8912509381337456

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

    def element(self, rid: str) -> np.ndarray:
        if rid in pronoun_hz:
            return fades(sine(pronoun_hz[rid], ms(150), 0.5), ms(5))
        entry = self.by_id.get(rid)
        x = self.bank.get(rid)
        if entry is None or x is None:
            raise KeyError(f'no audio for root "{rid}"')
        if entry["class"] == "process" and entry.get("note") and entry.get("f0_hz"):
            ratio = note_hz(entry["note"]) / entry["f0_hz"]
            if abs(ratio - 1) > 1e-9:
                return varispeed(x, lambda p, n: ratio)
        return x

    def compound(self, ids: List[str]) -> np.ndarray:
        parts = [self.element(i) for i in ids]
        y = zeros(max(len(p) for p in parts))
        for k, p in enumerate(parts):
            mix_into(y, p, 0, 1 if k == len(parts) - 1 else 0.5)
        return y

    def pitched(self, ids: List[str]) -> bool:
        e = self.by_id.get(ids[-1])
        return bool(e and e["class"] == "process")

    def apply_current(self, x: np.ndarray, cur: str, pitched: bool) -> np.ndarray:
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
            y = varispeed(x, lambda p, n: semitones(-3 * (p / n))) if pitched else x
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
        ref = pt["ref"]
        q = ref[0] if ref[0] in quantifiers.by_id else None
        if q:
            ref = ref[1:]
        x = self.compound(ref)
        if q == "all":
            y = zeros(len(x) + ms(50))
            for k in range(3):
                mix_into(y, x, k * ms(25), 0.6)
            x = y
        elif q == "none":
            x = fades(x[: ms(40)], ms(5))
        return x

    def role(self, x: np.ndarray, role: str) -> Stereo:
        if role == "lead":
            return pan(x, 0)
        if role == "with":
            return pan(gain(x, 0.7), 0.3)
        if role == "through":
            return pan(biquad(x, "bandpass", fixed(1414), 0.7), 0)
        if role == "toward":
            return pan_sweep(biquad(x, "lowpass", sweep(500, 16000), 0.7071), -1, 1)
        if role == "from":
            return pan_sweep(biquad(x, "lowpass", sweep(16000, 500), 0.7071), 1, -1)
        if role == "between":
            return concat(x, zeros(ms(12))), concat(zeros(ms(12)), x)
        if role == "as":
            return pan(x * np.minimum(1, idx(len(x)) / AS_OVERLAP), 0)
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
        r = self.compound(cl["root"])
        for op in cl["ops"]:
            if op == "not":
                r = reverse(r)
            else:
                r = concat(r, fades(reverse(r[max(0, len(r) - ms(80)):]), ms(5)))
        r = self.apply_current(r, cl["current"], self.pitched(cl["root"]))
        parts = [p for p in cl["participants"] if p["ref"][0] != CONTENT["id"]]
        at = 0
        for p in [p for p in parts if p["role"] == "lead"]:
            x = self.participant_signal(p)
            t.add(self.role(x, "lead"), at)
            at += len(x) + GAP_PARTICIPANT
        root_at = at
        t.add(pan(r, 0), root_at)
        for p in [p for p in parts if p["role"] == "with"]:
            t.add(self.role(self.participant_signal(p), "with"), root_at)
        at = root_at + len(r) + GAP_PARTICIPANT
        for p in [p for p in parts if p["role"] not in ("lead", "with")]:
            x = self.participant_signal(p)
            start = max(0, at - GAP_PARTICIPANT - AS_OVERLAP) if p["role"] == "as" else at
            t.add(self.role(x, p["role"]), start)
            at = start + len(x) + GAP_PARTICIPANT
        return t

    def click(self, link: str) -> np.ndarray:
        if link == "seq":
            return zeros(0)
        f = {"cond": 2000, "cause": 500, "so": 1000, "but": 1000}.get(link, 1000)
        rnd = prng(hash32(link))
        n = ms(20)
        x = np.array([rnd() * 2 - 1 for _ in range(n)], dtype=np.float64)
        x = x * (0.5 - 0.5 * np.cos((2 * math.pi * idx(n)) / (n - 1)))
        x = gain(biquad(x, "bandpass", fixed(f), 4), 0.5)
        if link == "but":
            y = zeros(n + ms(40))
            mix_into(y, x, 0)
            mix_into(y, x, ms(40))
            return y
        return x

    def mood(self, m: str) -> np.ndarray:
        if m == "ask":
            return concat(fades(sine(880, ms(60), 0.3), ms(5)), fades(sine(1318.5102276514797, ms(60), 0.3), ms(5)))
        if m == "urge":
            return fades(sine(220, ms(100), 0.4), ms(5))
        return zeros(0)

    def utterance(self, ir) -> Track:
        out = Track()
        at = PRE_ROLL
        for si, s in enumerate(ir["sentences"]):
            if si > 0:
                at += GAP_SENTENCE
            content = content_roles(s["clauses"])
            prev_lean = False
            for ci, cl in enumerate(s["clauses"]):
                track = self.clause(cl)
                cr = content[ci]
                if cr:
                    mono = (track.L + track.R) * math.sqrt(0.5)
                    track = Track()
                    track.add(self.role(mono, cr), 0)
                if ci > 0:
                    click = self.click(cl.get("link", "seq"))
                    if prev_lean:
                        at -= LEAN_OVERLAP
                        out.add(pan(click, 0), at + (LEAN_OVERLAP - len(click)) // 2)
                    else:
                        out.add(pan(click, 0), at + (GAP_CLAUSE - len(click)) // 2)
                        at += GAP_CLAUSE
                out.add((track.L, track.R), at)
                at += len(track)
                prev_lean = cl["current"] == "lean"
            m = self.mood(s["mood"])
            if len(m):
                at += ms(120)
                out.add(pan(m, 0), at)
                at += len(m)
        out.add((zeros(0), zeros(0)), at + TAIL)
        return out


def render(text_or_ir, bank: Bank, lexicon=None, channels: int = 2) -> List[np.ndarray]:
    lex = lexicon or default_lexicon
    ir = parse(text_or_ir, lex) if isinstance(text_or_ir, str) else text_or_ir
    t = _Renderer(bank, lex).utterance(ir)
    L, R = t.L, t.R
    if channels == 1:
        m = (L + R) * math.sqrt(0.5)
        g = PEAK / peak(m) if peak(m) > 0 else 1
        return [gain(m, g).astype(np.float32)]
    p = max(peak(L), peak(R))
    g = PEAK / p if p > 0 else 1
    return [gain(L, g).astype(np.float32), gain(R, g).astype(np.float32)]
