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
BANDS = [(250, 5), (8000, 1 / 3)]  # drawn shapes: (low Hz, octaves)
SCRIPT_LOW_HZ = BANDS[0][0]
# The chord channel: above the drawn machine script, each glyph is held as a
# steady chord, one tone per cell of its shape (9 zones by CHORD_COLS
# columns), for the first 1 - CHORD_GUARD of its slot. A room smears time,
# not pitch, so chords survive reverb that blurs drawn shapes.
CHORD_LOW_HZ = BANDS[-1][0] * 2 ** BANDS[-1][1]
CHORD_HIGH_HZ = 16000
SCRIPT_HIGH_HZ = CHORD_HIGH_HZ
CHORD_COLS = 10  # the roots' own grid: every pair of roots differs in 4 cells
CHORD_GUARD = 0.45  # silence after each chord, so a room's tail can fade
ZONES = [(0, 120), (120, 200), (200, 320), (320, 400), (400, 520), (520, 600), (600, 720), (720, 800), (800, 920)]
N_TONES = len(ZONES) * CHORD_COLS


CHORD_BIN_HZ = SR / 2048  # tones sit on exact bins of a 2048-point analysis


def chord_hz(k: int) -> float:
    """Tone k (zone-major: zone k // CHORD_COLS, column k % CHORD_COLS), on
    an exact analysis bin, at least two bins from its neighbors, so a steady
    tone leaks nothing into the next tone's bin."""
    lo = math.ceil(CHORD_LOW_HZ / CHORD_BIN_HZ) + 1
    hi = math.floor(CHORD_HIGH_HZ / CHORD_BIN_HZ) - 1
    return (lo + math.floor(k * (hi - lo) / (N_TONES - 1))) * CHORD_BIN_HZ


def glyph_cells(g) -> list:
    """The glyph's ink box as cells: zone centers by column centers."""
    rects = g["rects"]
    x0 = min(r[0] for r in rects)
    x1 = max(r[2] for r in rects)
    cells = []
    for z, (a, b) in enumerate(ZONES):
        yc = (a + b) / 2
        for c in range(CHORD_COLS):
            xc = x0 + (c + 0.5) * (x1 - x0) / CHORD_COLS
            if any(rx0 <= xc <= rx1 and ry0 <= yc <= ry1 for rx0, ry0, rx1, ry1 in rects):
                cells.append(z * CHORD_COLS + c)
    return cells
SCRIPT_GAIN = 0.12589254117941673
SPACING_HZ = 20
RAMP = ms(4)
CARVE_DB = -30
CHORD_GAIN = 0.036  # per tone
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
    write_chords(out, spans)


def _slots(spans):
    """Yields (start, length, symbol) for every glyph slot."""
    for at, length, syms in spans:
        syms = [s for s in syms if s in GLYPHS]
        total = sum(GLYPHS[s]["advance"] for s in syms)
        if not total or length <= 0:
            continue
        x = 0
        for s in syms:
            g = GLYPHS[s]
            c0 = _round(at + (x / total) * length)
            c1 = _round(at + ((x + g["advance"]) / total) * length)
            yield c0, c1 - c0, s
            x += g["advance"]


# The check chord: after the last glyph, a 24-bit hash of every glyph in
# spoken order. Each bit is a pair of tones, exactly one of which sounds, so a
# reader compares the two and needs no level threshold. A decoder keeps the
# reading whose hash matches: a glyph a room or a codec turned into another
# valid glyph no longer passes.
CHECK_BITS = 24  # 12 let a long search find a wrong reading that matched by chance
CHECK_GAP_S = 0.03
CHECK_HOLD_S = 0.12


def check_tones() -> list:
    """(tone for 0, tone for 1) per bit, spread over the chord band."""
    k = [round(i * (N_TONES - 1) / (2 * CHECK_BITS - 1)) for i in range(2 * CHECK_BITS)]
    return [(k[2 * b], k[2 * b + 1]) for b in range(CHECK_BITS)]


def check_step(h: int, sym: str) -> int:
    """Advance the hash by one glyph: rotate by 5 bits, mix in the glyph."""
    m = (1 << CHECK_BITS) - 1
    h = ((h << 5) | (h >> (CHECK_BITS - 5))) & m
    return h ^ (hash32(GLYPHS[sym]["id"]) & m)


def check_hash(syms) -> int:
    h = 0
    for s in syms:
        h = check_step(h, s)
    return h


# The envelope: every utterance opens and closes with a marker chord, the
# chord band as a checkerboard of tones (zone + column even to open, odd to
# close). No glyph comes near either, and they share no tone, so together they
# also show a reader how loud each of the 90 tones arrives through this
# speaker, room and microphone. A reader takes only what lies between them.
MARK_HOLD_S = 0.1
MARK_GAP_S = 0.12  # long enough for a far room to swallow the marker's tail
LEAD_S = MARK_HOLD_S + MARK_GAP_S  # room before the first glyph for the opening marker


def mark_tones(parity: int) -> list:
    return [k for k in range(N_TONES) if (k // CHORD_COLS + k % CHORD_COLS) % 2 == parity]


def _hold(out: np.ndarray, c0: int, held: int, tones, rnd) -> None:
    i = idx(held)
    y = zeros(held)
    for k in tones:
        y = y + CHORD_GAIN * np.sin((2 * math.pi * chord_hz(k) * i) / SR + 2 * math.pi * rnd())
    r = min(RAMP, held // 2)
    for j in range(r):
        y[j] *= j / r
        y[held - 1 - j] *= j / r
    a, e = max(0, c0), min(len(out), c0 + held)
    if e > a:
        out[a:e] += y[a - c0: e - c0]


def write_chords(out: np.ndarray, spans) -> None:
    """Each glyph's cells as a steady chord over its slot, then silence."""
    for c0, n, s in _slots(spans):
        held = int(math.floor(n * (1 - CHORD_GUARD)))
        if held <= 0:
            continue
        rnd = prng(hash32(GLYPHS[s]["id"] + ":chord"))
        i = idx(held)
        y = zeros(held)
        for k in glyph_cells(GLYPHS[s]):
            ph = 2 * math.pi * rnd()
            y = y + CHORD_GAIN * np.sin((2 * math.pi * chord_hz(k) * i) / SR + ph)
        r = min(RAMP, held // 2)
        for j in range(r):
            y[j] *= j / r
            y[held - 1 - j] *= j / r
        a, e = max(0, c0), min(len(out), c0 + held)
        if e > a:
            out[a:e] += y[a - c0: e - c0]
    slots = list(_slots(spans))
    if not slots:
        return
    start = min(c0 for c0, _, _ in slots)
    end = max(c0 + n for c0, n, _ in slots)
    hold, gap = ms(MARK_HOLD_S * 1000), ms(MARK_GAP_S * 1000)
    _hold(out, start - gap - hold, hold, mark_tones(0), prng(hash32("open")))
    h = check_hash([s for _, _, s in slots])
    c0 = end + ms(CHECK_GAP_S * 1000)
    held = ms(CHECK_HOLD_S * 1000)
    _hold(out, c0, held, [t1 if (h >> b) & 1 else t0 for b, (t0, t1) in enumerate(check_tones())], prng(hash32("check")))
    _hold(out, c0 + held + gap, hold, mark_tones(1), prng(hash32("close")))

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
