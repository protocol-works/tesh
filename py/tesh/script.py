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

# Two copies of the script, at the same times: the visual script in the sound
# (250 Hz to 8 kHz, carved into it) and a condensed machine script above it
# (8 to 16 kHz, where the band-limited roots leave nothing else).
BANDS = [(250, 5), (8000, 1)]  # (low Hz, octaves)
SCRIPT_LOW_HZ = BANDS[0][0]
SCRIPT_HIGH_HZ = BANDS[-1][0] * 2 ** BANDS[-1][1]
SCRIPT_GAIN = 0.12589254117941673
SPACING_HZ = 20
RAMP = ms(4)
CARVE_DB = -30
CARVE = 10 ** (CARVE_DB / 20)
N_FFT = 2048


# The script needs time to be written: at least MIN_SCALE samples per design
# unit of the glyphs' advances, so a short sound still gets readable glyphs.
MIN_SCALE = 10


def script_length(syms) -> int:
    return MIN_SCALE * sum(GLYPHS[s]["advance"] for s in syms if s in GLYPHS)


def _freq(y: float, band: int = 0) -> float:
    low, octaves = BANDS[band]
    return low * math.pow(2, (octaves * y) / CAP)


def _bar(f0: float, f1: float, length: int, seed: int) -> np.ndarray:
    y = zeros(length)
    n = max(1, int(math.floor((f1 - f0) / SPACING_HZ)))
    a = SCRIPT_GAIN * math.sqrt(SPACING_HZ / 1000)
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


def _layout(spans):
    """Yields (t0, t1, f0, f1, seed, cell_start, cell_end) for every glyph bar."""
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
            c0, c1 = _round(slot0), _round(slot0 + slot_len)
            for k, (x0, y0, x1, y1) in enumerate(g["rects"]):
                t0 = _round(slot0 + (x0 / g["advance"]) * slot_len)
                t1 = _round(slot0 + (x1 / g["advance"]) * slot_len)
                if t1 > t0:
                    for band in range(len(BANDS)):
                        seed = hash32(f'{g["id"]}:{k}' + (f":{band}" if band else ""))
                        yield t0, t1, _freq(y0, band), _freq(y1, band), seed, c0, c1
            x += g["advance"]


def write_script(out: np.ndarray, spans) -> None:
    """spans: list of (at, length, [symbols]); adds into out in place."""
    for t0, t1, f0, f1, seed, _c0, _c1 in _layout(spans):
        b = _bar(f0, f1, t1 - t0, seed)
        a, e = max(0, t0), min(len(out), t1)
        if e > a:
            out[a:e] += b[a - t0: e - t0]


def carve(x: np.ndarray, spans) -> np.ndarray:
    """Cuts the sound by CARVE_DB inside each glyph's cell (its time slot, the
    script band) wherever none of its bars sound, so the glyph stands out of
    the sound it is written on. STFT mask, Hann windows, hop N_FFT/4; frames
    without a cut add nothing (difference form of the overlap-add)."""
    bars = list(_layout(spans))
    if not bars:
        return x
    n, hop = N_FFT, N_FFT // 4
    lo, hi = SCRIPT_LOW_HZ, SCRIPT_HIGH_HZ
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    fk = np.arange(n // 2 + 1) * SR / n
    band = (fk >= lo) & (fk <= hi)
    pad = np.concatenate([np.zeros(n), x, np.zeros(n)])
    y = pad.copy()
    for m in range((len(pad) - n) // hop + 1):
        s = m * hop
        c = s + n // 2 - n
        cells = [b for b in bars if b[5] <= c < b[6]]
        if not cells:
            continue
        keep = np.zeros(len(fk), dtype=bool)
        for t0, t1, f0, f1, _seed, _c0, _c1 in cells:
            if t0 <= c < t1:
                keep |= (fk >= f0) & (fk <= f1)
        g = np.where(band & ~keep, CARVE - 1.0, 0.0)
        if not g.any():
            continue
        X = np.fft.rfft(pad[s: s + n] * w)
        y[s: s + n] += w * np.fft.irfft(X * g, n) / 1.5
    return y[n: n + len(x)]


def _round(v: float) -> int:
    """JavaScript Math.round (half up)."""
    return int(math.floor(v + 0.5))
