"""Decoder: Tesh audio back to Tesh text, by reading the machine script.

Every element of a Tesh utterance carries its Strata glyphs twice (script.py):
in the sound, for the eye, and condensed above it in 8 to 16 kHz, where the
band-limited roots leave nothing else. The decoder reads the machine band:

  1. image    STFT power per Strata zone (five bar levels and the four gaps
              between them) of the machine band
  2. ink      zones within THRESH_DB of the script's level
  3. blobs    runs of frames that carry ink; a glyph is one to four blobs
  4. glyphs   beam search over blob groups. Each group is scored against
              every glyph's cell shape; consecutive glyphs of one element
              share a time scale and leave the gap their side bearings
              predict; and the sequence must be valid Tesh in spoken order:
              a participant is [degree] [quantifier or number] [determiner]
              [degree] heads and a role, a root unit is operators, roots and
              a current, links stand between clauses
  5. text     spoken order (lead participants, root unit with its
              with-participants, other participants) back to written Tesh

The script carries everything in the text: `that` is written over a silent
span, every link including `;` fills the gap between clauses, the sentence
break `.` fills the gap between sentences, and a mood mark is written over
its call.
"""
from __future__ import annotations

import json
import math
import os
from typing import List, Optional, Tuple

import numpy as np

from .dsp import SR
from .grammar import DEGREES, ROOT, roles
from .script import BANDS, CHECK_BITS, CHORD_COLS, N_TONES, check_step, check_tones, chord_hz, glyph_cells

with open(os.path.join(ROOT, "spec", "glyphs.json"), encoding="utf-8") as f:
    _G = json.load(f)
GLYPHS = _G["glyphs"]
CAP = _G["cap"]

MACHINE = len(BANDS) - 1
LOW_HZ, OCTAVES = BANDS[MACHINE]
HIGH_HZ = LOW_HZ * 2 ** OCTAVES

N_FFT = 1024  # the drawn band is a third of an octave: about 4 bins per zone
HOP = 64
SMOOTH = 1
# Strata geometry: five bar levels and the four gaps between them, bottom up.
ZONES = [(0, 120), (120, 200), (200, 320), (320, 400), (400, 520), (520, 600), (600, 720), (720, 800), (800, 920)]
ROWS = np.array([(a + b) / 2 for a, b in ZONES])
NX = 24
THRESH_DB = 15.0
MIN_FRAMES = 3
TOP_K = 12
MAX_BLOBS = 4
BEAM = 400


def _freq(y: float) -> float:
    return LOW_HZ * 2 ** (OCTAVES * y / CAP)


# ---------- image and ink ----------

def image(x: np.ndarray) -> np.ndarray:
    """dB power per Strata zone of the machine band (rows, bottom up)."""
    w = np.hanning(N_FFT)
    n = 1 + max(0, (len(x) - N_FFT) // HOP)
    frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([x, np.zeros(N_FFT)]), N_FFT)[::HOP][:n]
    P = np.abs(np.fft.rfft(frames * w, axis=1)).T ** 2
    fk = np.fft.rfftfreq(N_FFT, 1 / SR)
    out = np.empty((len(ZONES), n))
    k = np.ones(SMOOTH) / SMOOTH
    for r, (a, b) in enumerate(ZONES):
        lo, hi = _freq(a), _freq(b)
        m = (fk >= lo + 0.1 * (hi - lo)) & (fk <= hi - 0.1 * (hi - lo))
        out[r] = 10 * np.log10(np.convolve(P[m].mean(0), k, "same") + 1e-24)
    return out


def _runs(b: np.ndarray, n: int) -> np.ndarray:
    """Keep only cells in a run of at least n frames."""
    out = np.zeros_like(b)
    for r in range(b.shape[0]):
        i = 0
        row = b[r]
        while i < len(row):
            if row[i]:
                j = i
                while j < len(row) and row[j]:
                    j += 1
                if j - i >= n:
                    out[r, i:j] = True
                i = j
            else:
                i += 1
    return out


def ink(img: np.ndarray) -> np.ndarray:
    ref = np.percentile(img, 99)
    b = img > ref - THRESH_DB
    # a gap zone holds ink only as a post joining the levels on both sides
    for g in range(1, len(ZONES) - 1, 2):
        b[g] &= b[g - 1] & b[g + 1]
    return _runs(b, MIN_FRAMES)


# ---------- glyph shapes ----------

def _template(g) -> Tuple[np.ndarray, float, float]:
    rects = g["rects"]
    x0 = min(r[0] for r in rects)
    x1 = max(r[2] for r in rects)
    t = np.zeros((len(ZONES), NX), bool)
    xs = x0 + (np.arange(NX) + 0.5) * (x1 - x0) / NX
    for rx0, ry0, rx1, ry1 in rects:
        rows = (ROWS >= ry0) & (ROWS <= ry1)
        cols = (xs >= rx0) & (xs <= rx1)
        t[np.ix_(rows, cols)] = True
    return t, x0, x1


TEMPLATES = {s: _template(g) for s, g in GLYPHS.items()}
SYMS = list(TEMPLATES)
TSTACK = np.stack([TEMPLATES[s][0] for s in SYMS]).reshape(len(SYMS), -1)


def _raster(b: np.ndarray, a: int, e: int) -> np.ndarray:
    seg = b[:, a:e].astype(float)
    edges = np.linspace(0, seg.shape[1], NX + 1)
    out = np.zeros((len(ZONES), NX), bool)
    for k in range(NX):
        lo, hi = int(edges[k]), max(int(edges[k]) + 1, int(math.ceil(edges[k + 1])))
        out[:, k] = seg[:, lo:hi].mean(1) > 0.5
    return out


def _scores(obs: np.ndarray) -> np.ndarray:
    o = obs.reshape(-1)
    inter = (TSTACK & o).sum(1)
    union = (TSTACK | o).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


# ---------- grammar of spoken units ----------

def _cls(sym: str) -> str:
    return GLYPHS[sym]["class"]


# unit state: (ops, degree_only, quant, num, det, hdeg, heads, pron, content)
EMPTY = (0, True, False, False, False, False, 0, False, False)


def _step(state, sym):
    """Advance (in_unit, unit, clause_has_root, mood_done) by one glyph, or
    None. The marks between clauses: a link joins two clauses, a mood closes
    a sentence, a break starts the next one."""
    in_unit, u, root, mood = state
    st = _step_unit((in_unit, u, root), sym, mood)
    return st


def _step_unit(state, sym, mood):
    in_unit, u, root = state
    ops, deg_only, q, num, det, hdeg, heads, pron, content = u
    c = _cls(sym)
    gid = GLYPHS[sym]["id"]
    if mood and c != "break":
        return None  # after a mood only a sentence break may follow
    if c == "link":
        return (False, EMPTY, False, False) if (not in_unit and root) else None
    if c == "mood":
        return (False, EMPTY, False, True) if (not in_unit and root) else None
    if c == "break":
        return (False, EMPTY, False, False) if (not in_unit and (root or mood)) else None
    if content:  # the content placeholder takes nothing but its role
        if c == "role":
            return (False, EMPTY, root, False)
        return None
    if c == "op":
        if heads:
            return None
        if not (q or num or det):  # unit-initial: operators of a root, or a quantifier's degree
            return (True, (ops + 1, deg_only and gid in DEGREES, q, num, det, hdeg, heads, pron, content), root, False)
        if gid in DEGREES and not hdeg:  # a head's degree
            return (True, (ops, deg_only, q, num, det, True, heads, pron, content), root, False)
        return None
    if c == "quantifier":
        if heads or q or num or det or hdeg or ops > 1 or (ops and not deg_only):
            return None
        return (True, (ops, deg_only, True, num, det, hdeg, heads, pron, content), root, False)
    if c == "numeral":
        if heads or q or det or hdeg or ops:
            return None
        return (True, (ops, deg_only, q, True, det, hdeg, heads, pron, content), root, False)
    if c == "determiner":
        if heads or det or hdeg or (ops and not q):
            return None
        return (True, (ops, deg_only, q, num, True, hdeg, heads, pron, content), root, False)
    if c in ("root", "pronoun"):
        if heads >= 3:
            return None
        return (True, (ops, deg_only, q, num, det, hdeg, heads + 1, pron or c == "pronoun", content), root, False)
    if c == "content":
        return (True, (0, True, False, False, False, False, 0, False, True), root, False) if u == EMPTY else None
    if c == "role":
        participant = heads or num
        prefix_ops_ok = ops == 0 or (deg_only and ops == 1 and (q or hdeg or heads))
        if participant and prefix_ops_ok and not (det and not heads):
            return (False, EMPTY, root, False)
        return None
    if c == "current":
        if heads and not (pron or q or num or det or hdeg):
            return (False, EMPTY, True, False)
        return None
    return None


# ---------- search ----------

def _blobs(b: np.ndarray):
    active = b.any(0)
    out, i = [], 0
    while i < len(active):
        if active[i]:
            j = i
            while j < len(active) and active[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def glyph_sequence(b: np.ndarray):
    blobs = _blobs(b)
    nb = len(blobs)
    cands = {e: [] for e in range(1, nb + 1)}
    for s0 in range(nb):
        for s1 in range(s0 + 1, min(nb, s0 + MAX_BLOBS) + 1):
            a, e = blobs[s0][0], blobs[s1 - 1][1]
            sc = _scores(_raster(b, a, e))
            for k in np.argsort(-sc, kind="stable")[:TOP_K]:
                sym = SYMS[k]
                _, x0, x1 = TEMPLATES[sym]
                cands[s1].append((s0, s1, sym, float(sc[k]), (e - a) * HOP / max(1.0, x1 - x0)))
    # beam: hypotheses ending at each blob: (score, state, last cand, back)
    start = (0.0, (False, EMPTY, False, False), None, None)
    beams = {0: [start]}
    for end in range(1, nb + 1):
        hyps = []
        for c in cands[end]:
            s0, s1, sym, sc, scale = c
            for h in beams.get(s0, []):
                st = _step(h[1], sym)
                if st is None:
                    continue
                cost = 0.0
                pc = h[2]
                if pc is not None and _cls(pc[2]) not in ("role", "current", "link", "break", "mood"):
                    # same element: shared scale and the gap the bearings predict
                    cost += 1.5 * abs(math.log(scale / pc[4]))
                    pg = GLYPHS[pc[2]]
                    gap_units = (pg["advance"] - TEMPLATES[pc[2]][2]) + TEMPLATES[sym][1]
                    gap_obs = (blobs[s0][0] - blobs[pc[1] - 1][1]) * HOP
                    sm = math.sqrt(scale * pc[4])
                    cost += 0.7 * abs(math.log((gap_obs + HOP) / (gap_units * sm + HOP)))
                hyps.append((h[0] + sc - cost, st, c, h))
        hyps.sort(key=lambda t: -t[0])
        # keep the best per (state, last symbol)
        seen, kept = set(), []
        for hp in hyps:
            key = (hp[1], hp[2][2])
            if key in seen:
                continue
            seen.add(key)
            kept.append(hp)
            if len(kept) >= BEAM:
                break
        beams[end] = kept
    finals = [h for h in beams.get(nb, []) if not h[1][0] and (h[1][2] or h[1][3])]
    if not finals:
        finals = beams.get(nb, [])
    if not finals:
        return []
    h = max(finals, key=lambda t: t[0])
    out = []
    while h is not None and h[2] is not None:
        c = h[2]
        out.append((c[2], blobs[c[0]][0], blobs[c[1] - 1][1]))
        h = h[3]
    return out[::-1]


# ---------- spoken order to written text ----------

def _units(syms: List[str]):
    units, buf = [], []
    for s in syms:
        if _cls(s) in ("link", "break", "mood"):
            if buf:
                units.append(buf)
                buf = []
            units.append([s])
            continue
        buf.append(s)
        if _cls(s) in ("role", "current"):
            units.append(buf)
            buf = []
    if buf:
        units.append(buf)
    return units


def reassemble(syms: List[str]) -> str:
    """Spoken order to written symbol form. A clause starts at a link, at a
    lead participant after a root unit, or at a second root unit."""
    out: List[str] = []
    leads: List[List[str]] = []
    head: Optional[List[str]] = None
    rest: List[List[str]] = []
    link: Optional[str] = None

    def flush():
        nonlocal leads, head, rest, link
        if head is None:
            return
        withs = [u for u in rest if roles.by_sym.get(u[-1]) == "with"]
        others = [u for u in rest if roles.by_sym.get(u[-1]) != "with"]
        parts = leads + withs + others
        text = "".join(head) + (" : " + " ".join("".join(p) for p in parts) if parts else "")
        if out:
            out.append(f" {link} " if link else " ; ")
        out.append(text)
        leads, head, rest, link = [], None, [], None

    for u in _units(syms):
        last = u[-1]
        if _cls(last) in ("link", "break"):
            flush()
            link = last
        elif _cls(last) == "mood":
            flush()
            out.append(f" {last}")
        elif _cls(last) == "current":
            if head is not None:
                flush()
            head = u
        elif roles.by_sym.get(last) == "lead" and head is not None:
            flush()
            leads = [u]
        elif head is None:
            leads.append(u)
        else:
            rest.append(u)
    flush()
    return "".join(out)


# ---------- chord channel ----------

C_FFT = 2048
C_HOP = 256
CHORD_TOP_K = 8
CHORD_DIP_DB = 6.0
CHORD_FLOOR_DB = 15.0  # a chord is within this of the loudest chords
CHORD_MIN_S = 0.035  # shorter than the shortest held chord (a digit, about 58 ms)
CHORD_TONE_DB = 10.0
CHORD_READ = (0.2, 0.8)  # the part of each chord that is read
CHORD_BRIDGE_S = 0.03  # a dip this short inside a chord is a codec dropout, not a gap
C_TEMPLATES = None


def _chord_templates():
    global C_TEMPLATES
    if C_TEMPLATES is None:
        T = np.zeros((len(SYMS), N_TONES), bool)
        for i, s in enumerate(SYMS):
            T[i, glyph_cells(GLYPHS[s])] = True
        C_TEMPLATES = T
    return C_TEMPLATES


def chord_image(x: np.ndarray) -> np.ndarray:
    """dB power per chord tone (rows) and hop (columns)."""
    w = np.hanning(C_FFT)
    n = 1 + max(0, (len(x) - C_FFT) // C_HOP)
    frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([x, np.zeros(C_FFT)]), C_FFT)[::C_HOP][:n]
    P = np.abs(np.fft.rfft(frames * w, axis=1)).T ** 2
    bins = np.array([int(round(chord_hz(k) * C_FFT / SR)) for k in range(N_TONES)])
    T = P[bins]
    return 10 * np.log10(T + 1e-24)


def chord_segments(img: np.ndarray):
    """Chords: runs of frames whose total chord-band energy stays within
    CHORD_DIP_DB of the local peak. The guard after each chord drops below
    that even in a reverberant room: the direct sound stops at once."""
    P = 10 ** (img / 10)
    E = 10 * np.log10(P.sum(0) + 1e-24)
    w = max(1, int(0.06 * SR / C_HOP))
    n = len(E)
    L = np.array([E[max(0, t - w): t + w + 1].max() for t in range(n)])
    ref = np.percentile(E, 99)
    act = (E > L - CHORD_DIP_DB) & (E > ref - CHORD_FLOOR_DB)
    runs, t = [], 0
    while t < n:
        if act[t]:
            u = t
            while u < n and act[u]:
                u += 1
            runs.append((t, u))
            t = u
        else:
            t += 1
    return runs


def _levels(img: np.ndarray, a: int, e: int) -> np.ndarray:
    """dB level of every tone in a run's settled middle."""
    n = e - a
    lo = a + int(CHORD_READ[0] * n)
    hi = max(lo + 1, a + int(CHORD_READ[1] * n))
    return 10 * np.log10((10 ** (img[:, lo:hi] / 10)).mean(1) + 1e-24)


def _iou(v: np.ndarray) -> np.ndarray:
    """IoU of the tones that sound (within CHORD_TONE_DB of the loudest)
    with every glyph's cells."""
    T = _chord_templates()
    pat = v > v.max() - CHORD_TONE_DB
    inter = (T & pat).sum(1)
    union = (T | pat).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def _chord_scores(img: np.ndarray, a: int, e: int, cal=0.0) -> np.ndarray:
    return _iou(_levels(img, a, e) - cal)


def _join_dropouts(img: np.ndarray, runs):
    """A codec can drop the chord band for a moment and cut one chord in two.
    Two runs a short dip apart that read as the same glyph are one chord; two
    different chords keep their gap, however much a room has filled it."""
    bridge = int(CHORD_BRIDGE_S * SR / C_HOP)
    out = []
    for r in runs:
        if out and r[0] - out[-1][1] <= bridge:
            p = out[-1]
            if int(np.argmax(_chord_scores(img, *p))) == int(np.argmax(_chord_scores(img, *r))):
                out[-1] = (p[0], r[1])
                continue
        out.append(r)
    return out


# ---------- envelope ----------

PARITY = (np.arange(N_TONES) // CHORD_COLS + np.arange(N_TONES) % CHORD_COLS) % 2


MARK_AGREE = 0.85  # share of tones that must follow the checkerboard
MARK_ZONE_DB = 20.0  # zones this far below the loudest hold only a room's tail


def _marker(v: np.ndarray) -> int:
    """+1 for the opening marker, -1 for the closing one, 0 for anything else.
    Zone by zone (a speaker's response changes slowly across zones), a tone
    sounds if it is near its zone's loudest; a marker's sounding tones follow
    the checkerboard almost everywhere, a glyph's blocks about half the time,
    noise about half the time."""
    on, valid = np.zeros(N_TONES, bool), np.zeros(N_TONES, bool)
    for z in range(N_TONES // CHORD_COLS):
        seg = slice(z * CHORD_COLS, (z + 1) * CHORD_COLS)
        if v[seg].max() < v.max() - MARK_ZONE_DB:
            continue
        valid[seg] = True
        on[seg] = v[seg] > v[seg].max() - CHORD_TONE_DB
    if valid.sum() < 3 * CHORD_COLS:
        return 0
    a0 = float(np.mean(on[valid] == (PARITY[valid] == 0)))
    return 1 if a0 > MARK_AGREE else -1 if 1 - a0 > MARK_AGREE else 0


def _calibration(img: np.ndarray, opening, closing) -> np.ndarray:
    """How loud each tone arrives, relative to the others, from the markers:
    the opening one sounds half the tones, the closing one the other half.
    A tone neither marker sounded takes its neighbours' level."""
    ref = np.full(N_TONES, np.nan)
    for run, parity in ((opening, 0), (closing, 1)):
        if run is not None:
            v = _levels(img, *run)
            ref[PARITY == parity] = v[PARITY == parity]
    if np.all(np.isnan(ref)):
        return np.zeros(N_TONES)
    for k in np.nonzero(np.isnan(ref))[0]:
        near = [ref[j] for j in (k - 1, k + 1) if 0 <= j < N_TONES and j // CHORD_COLS == k // CHORD_COLS and not np.isnan(ref[j])]
        ref[k] = np.mean(near) if near else np.nan
    ref[np.isnan(ref)] = np.nanmedian(ref)
    # a speaker's response changes slowly across the band; a codec's errors
    # change from tone to tone: keep one level per zone
    z = np.arange(N_TONES) // CHORD_COLS
    zone = np.array([np.median(ref[z == i]) for i in range(N_TONES // CHORD_COLS)])[z]
    return zone - np.median(zone)


def _chord_runs(img: np.ndarray):
    min_len = max(1, int(CHORD_MIN_S * SR / C_HOP))
    return [r for r in _join_dropouts(img, chord_segments(img)) if r[1] - r[0] >= min_len]


def frames(img: np.ndarray, runs):
    """(opening, body, closing) for every marked utterance. A missing marker
    is tolerated on one side; runs outside any envelope are not Tesh."""
    out, opening, body = [], None, []
    for r in runs:
        k = _marker(_levels(img, *r))
        if k == 1:
            if opening is not None and body:
                out.append((opening, body, None))
            opening, body = r, []
        elif k == -1:
            if opening is not None or body:
                out.append((opening, body, r))
            opening, body = None, []
        else:
            body.append(r)
    if opening is not None and body:
        out.append((opening, body, None))
    return out


CHECK_COST = 1.0  # per bit the reading's hash differs from the check chord
SKIP_SCORE = -0.5  # a run read as noise, not a glyph
SPLIT_COST = 1.0  # a run read as two glyphs an echo has joined
SPLIT_K = 3


def _split_point(img: np.ndarray, a: int, e: int, min_len: int) -> int:
    """Where a run's tones change most between before and after."""
    seg = img[:, a:e]
    on = seg > seg.max(0, keepdims=True) - CHORD_TONE_DB
    best, at = -1.0, (a + e) // 2
    for t in range(min_len, e - a - min_len + 1):
        l, r = on[:, :t].mean(1) > 0.5, on[:, t:].mean(1) > 0.5
        d = float((l != r).sum()) / max(1, (l | r).sum())
        if d > best:
            best, at = d, a + t
    return at
DENSE = 0.6  # share of sounding tones above which a run is buried in noise


def _read_runs(img: np.ndarray, runs, cal, partial: bool = False):
    """Glyphs from chord runs whose last run is the check chord, and whether
    the check confirms them."""
    if len(runs) < 2:
        return [], False
    v = _levels(img, *runs[-1]) - cal
    bits = [int(v[t1] > v[t0]) for t0, t1 in check_tones()]
    min_len = max(1, int(CHORD_MIN_S * SR / C_HOP))
    segs = []
    for a, e in runs[:-1]:
        lv = _levels(img, a, e) - cal
        sc = _iou(lv)
        # a run where nearly every tone sounds is a chord buried in noise: it
        # may be any glyph, and the check chord decides
        dense = (lv > lv.max() - CHORD_TONE_DB).mean() > DENSE
        order = np.argsort(-sc, kind="stable")[: len(SYMS) if dense else CHORD_TOP_K]
        cands = [((SYMS[i],), float(sc[i])) for i in order]
        # (): the run is noise or an echo of the chord before, not a glyph
        cands.append(((), SKIP_SCORE))
        # two chords an echo has joined: split where the tones change most
        if e - a >= 2 * min_len:
            t = _split_point(img, a, e, min_len)
            l, r = _iou(_levels(img, a, t) - cal), _iou(_levels(img, t, e) - cal)
            li, ri = np.argsort(-l, kind="stable")[:SPLIT_K], np.argsort(-r, kind="stable")[:SPLIT_K]
            cands += [((SYMS[i], SYMS[j]), float(l[i] + r[j]) - SPLIT_COST) for i in li for j in ri if i != j]
        segs.append(cands)
    # beam over segments, one glyph each, valid Tesh in spoken order; readings
    # that differ only in their hash are all kept, so the check can choose
    beams = [(0.0, (False, EMPTY, False, False), 0, [])]
    for cands in segs:
        nxt = []
        for val, st, h, path in beams:
            for syms, sc in cands:
                ns, nh = st, h
                for sym in syms:
                    ns = _step(ns, sym)
                    if ns is None:
                        break
                    nh = check_step(nh, sym)
                if ns is not None:
                    nxt.append((val + sc, ns, nh, path + list(syms)))
        nxt.sort(key=lambda q: -q[0])
        seen, kept = set(), []
        for q in nxt:
            key = (q[1], q[3][-1] if q[3] else "", q[2])
            if key in seen:
                continue
            seen.add(key)
            kept.append(q)
            if len(kept) >= BEAM:
                break
        if not kept:
            if partial:
                break
            return [], False
        beams = kept

    def miss(h):
        return sum(((h >> b) & 1) != bits[b] for b in range(CHECK_BITS))

    finals = [q for q in beams if not q[1][0] and (q[1][2] or q[1][3])]
    if not finals:
        if partial and beams:
            return max(beams, key=lambda q: q[0])[3], False
        return [], False
    best = max(finals, key=lambda q: q[0] - CHECK_COST * miss(q[2]))
    return best[3], miss(best[2]) == 0


def chord_read(x: np.ndarray, partial: bool = False):
    """Glyphs read from the chords of one utterance, and whether the check
    chord confirms them. Inside an envelope if there is one."""
    img = chord_image(np.asarray(x, dtype=np.float64))
    runs = _chord_runs(img)
    fr = frames(img, runs)
    if fr:
        o, body, c = fr[0]
        return _read_runs(img, body, _calibration(img, o, c), partial)
    return _read_runs(img, runs, np.zeros(N_TONES), partial)


def chord_sequence(x: np.ndarray, partial: bool = False):
    """Glyphs read from the chords (see chord_read)."""
    return chord_read(x, partial)[0]


def _result(syms, channel, complete, checked) -> dict:
    return {
        "symbol": reassemble(syms),
        "glyphs": syms,
        "unknowable": [],
        "channel": channel,
        "complete": complete,
        "checked": checked,
    }


def _decode_span(x: np.ndarray, img: np.ndarray, body, cal) -> dict:
    # the chords first: they survive rooms; the drawn shapes if they fail
    syms, checked = _read_runs(img, body, cal)
    if syms:
        return _result(syms, "chords", True, checked)
    a = max(0, body[0][0] * C_HOP - C_FFT) if body else 0
    e = min(len(x), body[-1][1] * C_HOP + C_FFT) if body else len(x)
    syms = [s for s, _, _ in glyph_sequence(ink(image(x[a:e])))]
    if syms:
        return _result(syms, "shapes", True, False)
    return _result(_read_runs(img, body, cal, partial=True)[0], "chords (partial)", False, False)


def decode_all(x: np.ndarray) -> list:
    """Every utterance in a capture, one result each, in order. Only what an
    envelope frames is read: noise, and anything else, yields nothing."""
    x = np.asarray(x, dtype=np.float64)
    img = chord_image(x)
    out = []
    for o, body, c in frames(img, _chord_runs(img)):
        if body:
            out.append(_decode_span(x, img, body, _calibration(img, o, c)))
    return out


def decode(x: np.ndarray) -> dict:
    """x: mono float audio at 48 kHz holding one utterance. Returns the
    decoded symbol form, the glyphs in spoken order, which channel was read
    and whether the check chord confirms it."""
    x = np.asarray(x, dtype=np.float64)
    found = decode_all(x)
    if found:
        return found[0]
    img = chord_image(x)
    return _decode_span(x, img, _chord_runs(img), np.zeros(N_TONES))
