"""Learned reading of the chord channel, combined with the deterministic one.

A small network (tools/recognizer_train.py) gives, for every frame of the
chord image, the probability of each glyph, of the opening and closing
marker, of the check chord, and of nothing. Its segments replace the
energy runs, its probabilities replace the tone overlap as glyph scores, and
the rest is the deterministic decoder: the envelope, valid Tesh in spoken
order, and the check chord's hash. Runs in numpy alone; the weights are
models/recognizer.npz (tools/recognizer_export.py).
"""
from __future__ import annotations

import math
import os
from typing import List, Optional

import numpy as np

from . import decode as D
from .script import CHECK_BITS, N_TONES, check_step, check_tones

DB_RANGE = 80.0
SMOOTH = 5  # frames over which the class of a frame is judged
MIN_FRAMES = 4  # a segment shorter than this (21 ms) is not a chord...
SHORT_FRAMES, SHORT_PROB = 2, 0.8  # ...unless the network is this sure of it
TOP_K = 8
SKIP_LOGP = -4.0  # a segment read as nothing
IOU_WEIGHT = 1.0  # how much the deterministic tone overlap adds to the model's log-probability
CHECK_COST = 2.0
CHECK_MARGIN = 8.0  # how far below the best reading a confirmed one may score (two skipped segments)
BEAM = 400
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models", "recognizer.npz")


# ---------- the network, in numpy ----------

def _erf(x):
    # Abramowitz and Stegun 7.1.26, |error| < 1.5e-7
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _conv2d(x, w, b, pad, stride=(1, 1)):
    """x [C, H, W], w [O, C, kh, kw]."""
    c, h, wd = x.shape
    o, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    ho = (h + 2 * pad[0] - kh) // stride[0] + 1
    wo = (wd + 2 * pad[1] - kw) // stride[1] + 1
    cols = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(1, 2))[:, ::stride[0], ::stride[1]][:, :ho, :wo]
    # cols [C, ho, wo, kh, kw]
    return np.einsum("chwij,ocij->ohw", cols, w, optimize=True) + b[:, None, None]


def _conv1d(x, w, b, dilation=1):
    """x [C, T], w [O, C, k], 'same' padding."""
    k = w.shape[2]
    pad = dilation * (k - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad)))
    t = x.shape[1]
    out = np.einsum("oc,ct->ot", w[:, :, 0], xp[:, 0:t], optimize=True)
    for j in range(1, k):
        out += np.einsum("oc,ct->ot", w[:, :, j], xp[:, j * dilation: j * dilation + t], optimize=True)
    return out + b[:, None]


def _groupnorm(x, g, b, groups=8, eps=1e-5):
    c, t = x.shape
    y = x.reshape(groups, -1)
    y = (y - y.mean(1, keepdims=True)) / np.sqrt(y.var(1, keepdims=True) + eps)
    return y.reshape(c, t) * g[:, None] + b[:, None]


class Network:
    def __init__(self, path: str = MODEL):
        z = np.load(path, allow_pickle=True)
        self.p = {k: z[k].astype(np.float32) for k in z.files if k not in ("classes", "dilations")}
        self.classes = list(z["classes"])
        self.dilations = [int(d) for d in z["dilations"]]

    def logits(self, feat: np.ndarray) -> np.ndarray:
        """feat [T, 90] uint8 to logits [T, C]."""
        p = self.p
        x = (feat.astype(np.float32) / 255.0).T[None]  # [1, 90, T]
        h = _gelu(_conv2d(x, p["front.0.weight"], p["front.0.bias"], (2, 1)))
        h = _gelu(_conv2d(h, p["front.2.weight"], p["front.2.bias"], (2, 1), (2, 1)))
        h = h.reshape(-1, h.shape[2])
        h = _conv1d(h, p["proj.weight"], p["proj.bias"])
        for i, d in enumerate(self.dilations):
            q = f"blocks.{i}."
            u = _conv1d(h, p[q + "0.weight"], p[q + "0.bias"], d)
            u = _gelu(_groupnorm(u, p[q + "1.weight"], p[q + "1.bias"]))
            h = h + _conv1d(u, p[q + "3.weight"], p[q + "3.bias"])
        return _conv1d(h, p["head.weight"], p["head.bias"]).T


_NET: Optional[Network] = None


def network() -> Network:
    global _NET
    if _NET is None:
        _NET = Network()
    return _NET


def features(img: np.ndarray) -> np.ndarray:
    """The chord image as the network was trained on it."""
    v = np.clip(img - img.max() + DB_RANGE, 0, DB_RANGE)
    return np.round(v * (255 / DB_RANGE)).astype(np.uint8).T


def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


# ---------- segments ----------

def segments(logp: np.ndarray):
    """(start, end, class) runs of one class, judged over SMOOTH frames."""
    k = np.ones(SMOOTH) / SMOOTH
    p = np.exp(logp)
    sm = np.stack([np.convolve(p[:, c], k, "same") for c in range(p.shape[1])], 1)
    cls = sm.argmax(1)
    out, t = [], 0
    while t < len(cls):
        u = t
        while u < len(cls) and cls[u] == cls[t]:
            u += 1
        # a short chord the network is sure of still counts (a role glyph
        # is 57 ms, and a speaker can blur most of it); the search may skip it
        if cls[t] != 0 and (u - t >= MIN_FRAMES or (u - t >= SHORT_FRAMES and p[t:u, cls[t]].max() >= SHORT_PROB)):
            out.append((t, u, int(cls[t])))
        t = u
    return out


def _frames(segs, classes):
    """(opening, body, closing) by the network's markers."""
    o_id, c_id = classes.index("<open>"), classes.index("<close>")
    out, opening, body = [], None, []
    for s in segs:
        if s[2] == o_id:
            if opening is not None and body:
                out.append((opening, body, None))
            opening, body = s, []
        elif s[2] == c_id:
            if opening is not None or body:
                out.append((opening, body, s))
            opening, body = None, []
        else:
            body.append(s)
    if opening is not None and body:
        out.append((opening, body, None))
    return out


# ---------- reading ----------

def _read(img, logp, classes, opening, body, closing, iou_weight=IOU_WEIGHT):
    ck = classes.index("<check>")
    checks = [i for i, s in enumerate(body) if s[2] == ck]
    if not checks:
        return [], False
    check = body[checks[-1]]
    glyph_segs = [s for s in body[: checks[-1]] if s[2] != ck]
    cal = D._calibration(img, opening[:2] if opening else None, closing[:2] if closing else None)
    v = D._levels(img, check[0], check[1]) - cal
    bits = [int(v[t1] > v[t0]) for t0, t1 in check_tones()]
    glyph_ids = np.array([classes.index(s) for s in D.SYMS])
    cands = []
    for a, e, _ in glyph_segs:
        n = e - a
        lo, hi = a + int(0.2 * n), max(a + int(0.2 * n) + 1, a + int(0.8 * n))
        lp = logp[lo:hi][:, glyph_ids].mean(0)
        sc = lp + iou_weight * D._iou(D._levels(img, a, e) - cal) if iou_weight else lp
        order = np.argsort(-sc, kind="stable")[:TOP_K]
        cands.append([((D.SYMS[i],), float(sc[i])) for i in order] + [((), SKIP_LOGP)])
    beams = [(0.0, (False, D.EMPTY, False, False), 0, [])]
    for cs in cands:
        nxt = []
        for val, st, h, path in beams:
            for syms, sc in cs:
                ns, nh = st, h
                for sym in syms:
                    ns = D._step(ns, sym)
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
            return [], False
        beams = kept

    def miss(h):
        return sum(((h >> b) & 1) != bits[b] for b in range(CHECK_BITS))

    finals = [q for q in beams if not q[1][0] and (q[1][2] or q[1][3])]
    if not finals:
        return [], False
    best = max(finals, key=lambda q: q[0] - CHECK_COST * miss(q[2]))
    top = max(finals, key=lambda q: q[0])
    # a hash match far below the network's own best reading is likely a
    # collision: among hundreds of readings, one may match 12 bits by chance
    return best[3], miss(best[2]) == 0 and top[0] - best[0] <= CHECK_MARGIN


def recognize_all(x: np.ndarray, iou_weight: float = IOU_WEIGHT) -> List[dict]:
    """Every utterance in a capture, read with the network and the grammar."""
    x = np.asarray(x, dtype=np.float64)
    img = D.chord_image(x)
    net = network()
    logp = _log_softmax(net.logits(features(img)))
    out = []
    for opening, body, closing in _frames(segments(logp), net.classes):
        syms, checked = _read(img, logp, net.classes, opening, body, closing, iou_weight)
        # Tesh only if the check chord confirms the reading, or the
        # deterministic checkerboard test confirms one of its markers: noise
        # the network mistakes for Tesh passes neither
        marked = (opening is not None and D._marker(D._levels(img, opening[0], opening[1])) == 1) or (
            closing is not None and D._marker(D._levels(img, closing[0], closing[1])) == -1)
        if syms and (checked or marked):
            out.append(D._result(syms, "network", True, checked))
    return out
