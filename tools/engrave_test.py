"""Test: engrave each root's Strata glyph out of its own sound, instead of
painting noise bars onto it.

  painted   current bank: noise bars at fixed 1 to 6 kHz, regrown by
            Stable Audio (tools/inscribe_bank.py)
  engraved  a time-frequency stencil on the root's own spectrum: inside the
            glyph's rectangles the root is boosted, in the rest of the glyph's
            level bands it is dipped, elsewhere untouched. Levels sit on the
            root's harmonics (pitched processes: level 4 on harmonic 3 up to
            level 0 on harmonic 11) or on third-octave bands around its
            spectral centroid (entities). Glyph width maps onto the root's
            cumulative energy, so bars sit where the sound is.
  fused     engraved, then one light Stable Audio audio-to-audio pass

Metrics, each against the variant's own glyph geometry:
  legibility  correlation of log magnitude with the glyph mask, within the
              glyph's level bands
  coupling    correlation of the frame loudness inside the glyph's bars with
              the frame loudness of the rest of the root

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/engrave_test.py [--roots observe,water,time]

Writes analysis/engrave/<root>.png, <root>-<variant>.wav and results.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_bank as gb  # noqa: E402
import glyph_a2a_test as ga  # noqa: E402

TESH = ga.TESH
sys.path.insert(0, os.path.join(TESH, "py"))
from tesh.spectrogram import spectrogram, write_png  # noqa: E402

SR = 48000
N_FFT = 2048
HOP = 256
BOOST_DB = 12.0
DIP_DB = -10.0
HARMONICS = [11, 9, 7, 5, 3]  # level 0 (top) .. level 4 (baseline)
FUSE_NOISE = 0.1
SEED = 4242


def stft(x):
    win = np.hanning(N_FFT)
    pad = np.concatenate([np.zeros(N_FFT // 2), x, np.zeros(N_FFT)])
    frames = 1 + (len(pad) - N_FFT) // HOP
    return np.stack([np.fft.rfft(pad[t * HOP: t * HOP + N_FFT] * win) for t in range(frames)], axis=1)


def istft(S, n):
    win = np.hanning(N_FFT)
    frames = S.shape[1]
    out = np.zeros(frames * HOP + N_FFT)
    norm = np.zeros_like(out)
    for t in range(frames):
        out[t * HOP: t * HOP + N_FFT] += np.fft.irfft(S[:, t], N_FFT) * win
        norm[t * HOP: t * HOP + N_FFT] += win ** 2
    out /= np.maximum(norm, 1e-8)
    return out[N_FFT // 2: N_FFT // 2 + n]


FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)


def level_of(y0, cap):
    return int(round(4 - y0 / ga_step(cap)))


def ga_step(cap):
    return (cap - 120) / 4  # Strata: CAP = 4 * STEP + T, T = 120


ENTITY_SPACING_OCT = 0.5
ENTITY_HALF_WIDTH_OCT = 1 / 6


def level_bands(kind, root, sr_f0):
    """Five (f_lo, f_hi) bands, index = Strata level (0 top .. 4 baseline)."""
    if kind == "pitched":
        f0 = sr_f0
        return [((h - 0.45) * f0, (h + 0.45) * f0) for h in HARMONICS]
    spec = np.abs(stft(root)).mean(1)
    c = float((FREQS * spec).sum() / spec.sum())
    centers = [c * 2 ** ((2 - k) * ENTITY_SPACING_OCT) for k in range(5)]  # level 0 highest
    bands = [(f * 2 ** (-ENTITY_HALF_WIDTH_OCT), f * 2 ** ENTITY_HALF_WIDTH_OCT) for f in centers]
    return [(max(60.0, lo), min(18000.0, hi)) for lo, hi in bands]


def energy_warp(x, frames):
    S = np.abs(stft(x)) ** 2
    e = np.cumsum(S.sum(0))
    e = e / e[-1]
    return lambda u: int(np.clip(np.searchsorted(e, u), 0, frames))


def linear_time(frames):
    """Glyph width over the root's length: x / advance maps onto frames."""
    return lambda u: int(np.clip(round(u * frames), 0, frames))


def glyph_rects(g, cap, bands, warp):
    """Rects as (frame0, frame1, f_lo, f_hi), from Strata geometry."""
    out = []
    adv = g["advance"]
    for x0, y0, x1, y1 in g["rects"]:
        lv = min(4, max(0, level_of(y0, cap)))
        top = min(4, max(0, level_of(y1 - 120, cap)))
        f_lo = bands[lv][0]
        f_hi = bands[top][1]
        out.append((warp(x0 / adv), max(warp(x0 / adv) + 1, warp(x1 / adv)), f_lo, f_hi))
    return out


def smooth(m, t_frames=4, f_bins=3):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    k = np.ones(2 * t_frames + 1) / (2 * t_frames + 1)
    m = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, m)
    k = np.ones(2 * f_bins + 1) / (2 * f_bins + 1)
    return np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, m)


def masks(rects, bands, frames):
    inside = np.zeros((len(FREQS), frames))
    region = np.zeros((len(FREQS), frames), dtype=bool)
    for lo, hi in bands:
        region[(FREQS >= lo) & (FREQS <= hi), :] = True
    for a, b, lo, hi in rects:
        inside[(FREQS >= lo) & (FREQS <= hi), a:b] = 1
    return inside, region


def engrave(x, rects, bands):
    S = stft(x)
    inside, region = masks(rects, bands, S.shape[1])
    gain_db = np.where(region, DIP_DB, 0.0)
    gain_db = np.where(inside > 0, BOOST_DB, gain_db)
    gain = 10 ** (smooth(gain_db) / 20)
    y = istft(S * gain, len(x))
    return y * (gb.PEAK / (np.abs(y).max() or 1))


def metrics(x, rects, bands):
    S = np.abs(stft(x))
    L = 20 * np.log10(S + 1e-9)
    inside, region = masks(rects, bands, S.shape[1])
    live = (S ** 2).sum(0) > 1e-6 * (S ** 2).sum(0).max()
    a = L[region][:, None] if False else L[:, live][region[:, live]]
    b = inside[:, live][region[:, live]]
    a, b = a - a.mean(), b - b.mean()
    leg = float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
    bar = (S ** 2 * inside).sum(0)
    rest = (S ** 2 * ~region).sum(0)
    lb, lr = np.log(bar[live] + 1e-12), np.log(rest[live] + 1e-12)
    coup = float(np.corrcoef(lb, lr)[0, 1]) if lb.std() > 0 and lr.std() > 0 else 0.0
    return round(leg, 3), round(coup, 3)


def painted_geometry(g, cap, n):
    """Geometry the current bank was painted with: fixed 1 to 6 kHz, linear time."""
    frames = stft(np.zeros(n)).shape[1]
    _, rr = ga.noise_layer(g, cap, n, np.random.default_rng(0))
    rects = [(int(frames * a / n), max(int(frames * a / n) + 1, int(frames * b / n)), f0, f1) for a, b, f0, f1 in rr]
    step = ga_step(cap)
    bands = [(ga.freq((4 - k) * step, cap), ga.freq((4 - k) * step + 120, cap)) for k in range(5)]
    return rects, bands


def main():
    global BOOST_DB, DIP_DB, ENTITY_SPACING_OCT, ENTITY_HALF_WIDTH_OCT
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", default="observe,water,time")
    ap.add_argument("--boost", type=float, default=BOOST_DB)
    ap.add_argument("--dip", type=float, default=DIP_DB)
    ap.add_argument("--entity-spacing", type=float, default=ENTITY_SPACING_OCT)
    ap.add_argument("--entity-half-width", type=float, default=ENTITY_HALF_WIDTH_OCT)
    ap.add_argument("--no-fuse", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    BOOST_DB, DIP_DB = args.boost, args.dip
    ENTITY_SPACING_OCT, ENTITY_HALF_WIDTH_OCT = args.entity_spacing, args.entity_half_width
    lex, geo = ga.load_lex()
    roots = {r["id"]: r for r in lex["roots"]}
    out_dir = os.path.join(TESH, "analysis", "engrave", args.tag) if args.tag else os.path.join(TESH, "analysis", "engrave")
    os.makedirs(out_dir, exist_ok=True)

    model = sr_model = None
    if not args.no_fuse:
        from stable_audio_3 import StableAudioModel

        model = StableAudioModel.from_pretrained(gb.MODEL, device="mps")
        sr_model = model.model.sample_rate
    results = {}
    for rid in args.roots.split(","):
        r = roots[rid]
        g = geo["glyphs"][r["sym"]]
        load = lambda p: torchaudio.load(p)[0][0].numpy().astype(np.float64)  # noqa: E731
        base = load(os.path.join(TESH, "lexicon", "roots_base", f"{rid}.wav"))
        painted = load(os.path.join(TESH, "lexicon", r["file"]))
        n = len(base)
        frames = stft(base).shape[1]
        if r["class"] == "process":
            hz, _ = gb.f0_estimate(base)
            bands = level_bands("pitched", base, hz)
        else:
            bands = level_bands("entity", base, None)
        rects = glyph_rects(g, geo["cap"], bands, energy_warp(base, frames))
        engraved = engrave(base, rects, bands)

        if args.no_fuse:
            fused = engraved
        else:
            pad = np.zeros(int(ga.GEN_SECONDS * SR))
            pad[:n] = engraved
            audio = model.generate(prompt=r["prompt_full"], duration=ga.GEN_SECONDS, steps=8, cfg_scale=1.0, seed=SEED,
                                   init_audio=(SR, torch.from_numpy(pad.astype(np.float32))[None, :]), init_noise_level=FUSE_NOISE)
            fused = torchaudio.functional.resample(audio[0].cpu().float().mean(0, keepdim=True), sr_model, SR)[0].numpy().astype(np.float64)[:n]
            fused *= gb.PEAK / (np.abs(fused).max() or 1)

        p_rects, p_bands = painted_geometry(g, geo["cap"], n)
        res = {
            "glyph": r["sym"],
            "bands_hz": [[round(a), round(b)] for a, b in bands],
            "base (engraving geometry)": metrics(base, rects, bands),
            "base (painted geometry)": metrics(base, p_rects, p_bands),
            "painted": metrics(painted, p_rects, p_bands),
            "engraved": metrics(engraved, rects, bands),
            "fused": metrics(fused, rects, bands),
        }
        results[rid] = res
        print(rid, r["sym"], {k: v for k, v in res.items() if k not in ("glyph", "bands_hz")}, flush=True)
        for name, y in (("painted", painted), ("engraved", engraved), ("fused", fused)):
            torchaudio.save(os.path.join(out_dir, f"{rid}-{name}.wav"), torch.from_numpy(y.astype(np.float32))[None, :], SR)
        imgs = [spectrogram(s, SR, hop=96, height=240, floor_db=-80) for s in (base, painted, engraved, fused)]
        w = max(i.shape[1] for i in imgs)
        rows = []
        for i in imgs:
            pane = np.zeros((i.shape[0], w))
            pane[:, : i.shape[1]] = i
            rows += [pane, np.full((6, w), 0.35)]
        write_png(os.path.join(out_dir, f"{rid}.png"), np.vstack(rows[:-1]))
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": "(legibility, coupling)", "boost_db": BOOST_DB, "dip_db": DIP_DB, "harmonics": HARMONICS,
                   "entity_spacing_oct": ENTITY_SPACING_OCT, "entity_half_width_oct": ENTITY_HALF_WIDTH_OCT, "fused": not args.no_fuse,
                   "fuse_noise": FUSE_NOISE, "seed": SEED, "results": results}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
