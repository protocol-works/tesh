"""Spectral script: writes the Tesh Strata glyphs into the spectrogram.
Mirrors js/src/script.ts."""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .dsp import SR, hash32, idx, ms, prng, zeros
from .grammar import ROOT

with open(os.path.join(ROOT, "spec", "glyphs.json"), encoding="utf-8") as f:
    _G = json.load(f)
GLYPHS = _G["glyphs"]
CAP = _G["cap"]

SCRIPT_LOW_HZ = 9000
SCRIPT_OCTAVES = 1
SCRIPT_GAIN = 0.06309573444801933
SPACING_HZ = 60
RAMP = ms(4)


def _freq(y: float) -> float:
    return SCRIPT_LOW_HZ * math.pow(2, (SCRIPT_OCTAVES * y) / CAP)


def _bar(f0: float, f1: float, length: int, seed: int) -> np.ndarray:
    y = zeros(length)
    n = max(1, int(math.floor((f1 - f0) / SPACING_HZ)))
    a = SCRIPT_GAIN / math.sqrt(n)
    rnd = prng(seed)
    i = idx(length)
    for j in range(n):
        f = f0 + (j + 0.5) * ((f1 - f0) / n)
        ph = 2 * math.pi * rnd()
        y = y + a * np.sin((2 * math.pi * f * i) / SR + ph)
    r = min(RAMP, length // 2)
    for k in range(r):
        y[k] *= k / r
        y[length - 1 - k] *= k / r
    return y


def write_script(out: np.ndarray, spans) -> None:
    """spans: list of (at, length, [symbols]); adds into out in place."""
    for at, length, syms in spans:
        syms = [s for s in syms if s in GLYPHS]
        total = sum(GLYPHS[s]["advance"] for s in syms)
        if not total or length <= 0:
            continue
        x = 0
        for s in syms:
            g = GLYPHS[s]
            slot0 = at + (x / total) * length
            slot_len = (g["advance"] / total) * length
            for k, (x0, y0, x1, y1) in enumerate(g["rects"]):
                t0 = _round(slot0 + (x0 / g["advance"]) * slot_len)
                t1 = _round(slot0 + (x1 / g["advance"]) * slot_len)
                if t1 <= t0:
                    continue
                b = _bar(_freq(y0), _freq(y1), t1 - t0, hash32(f'{g["id"]}:{k}'))
                a, e = max(0, t0), min(len(out), t1)
                if e > a:
                    out[a:e] += b[a - t0: e - t0]
            x += g["advance"]


def _round(v: float) -> int:
    """JavaScript Math.round (half up)."""
    return int(math.floor(v + 0.5))
