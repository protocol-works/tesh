"""Test: can Stable Audio grow a root's own Strata glyph into its sound?

Draws each test root's Strata glyph (spec/glyphs.json) into the root as
sine-bank bars in 1 to 6 kHz (log frequency, glyph height over the band,
glyph width over the root's duration), then regenerates it with Stable Audio
audio-to-audio from that input, with the root's prompt, at several noise
levels. Reports glyph legibility (correlation of the band's log spectrogram
with the glyph mask) and closeness to the original root, and writes a
spectrogram sheet per root.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/glyph_a2a_test.py [--roots observe,relate,water] [--levels 0.3,0.5,0.7]

Writes analysis/glyph-a2a/<root>.png, <root>-<level>.wav and results.json.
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
TESH = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TESH, "py"))
from tesh.spectrogram import spectrogram, write_png  # noqa: E402

SR = 48000
LOW, HIGH = 1000.0, 6000.0
SPACING = 25.0
GEN_SECONDS = 2.0
SEED = 4242


def load_lex():
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    with open(os.path.join(TESH, "spec", "glyphs.json"), encoding="utf-8") as f:
        glyphs = json.load(f)
    return lex, glyphs


def freq(y, cap):
    return LOW * (HIGH / LOW) ** (y / cap)


def noise_layer(g, cap, n, rng):
    """Strata glyph as band-limited noise bars (FFT band mask per bar)."""
    y = np.zeros(n)
    rects = []
    adv = g["advance"]
    freqs = np.fft.rfftfreq(n, 1 / SR)
    for x0, y0, x1, y1 in g["rects"]:
        a, b = int(n * x0 / adv), int(n * x1 / adv)
        f0, f1 = freq(y0, cap), freq(y1, cap)
        rects.append((a, b, f0, f1))
        spec = np.fft.rfft(rng.standard_normal(n))
        spec[(freqs < f0) | (freqs > f1)] = 0
        bar = np.fft.irfft(spec, n)
        env = np.zeros(n)
        env[a:b] = 1
        r = min(int(0.004 * SR), (b - a) // 2)
        if r:
            env[a:a + r] = np.linspace(0, 1, r)
            env[b - r:b] = np.linspace(1, 0, r)
        y += bar * env
    return y, rects


def glyph_layer(g, cap, n, rng):
    """Strata glyph as sine-bank bars; returns (signal, rects in (t0, t1, f0, f1))."""
    y = np.zeros(n)
    t = np.arange(n) / SR
    rects = []
    adv = g["advance"]
    for x0, y0, x1, y1 in g["rects"]:
        a, b = int(n * x0 / adv), int(n * x1 / adv)
        f0, f1 = freq(y0, cap), freq(y1, cap)
        rects.append((a, b, f0, f1))
        k = max(1, int((f1 - f0) / SPACING))
        env = np.zeros(n)
        env[a:b] = 1
        r = min(int(0.004 * SR), (b - a) // 2)
        if r:
            env[a:a + r] = np.linspace(0, 1, r)
            env[b - r:b] = np.linspace(1, 0, r)
        for j in range(k):
            f = f0 + (j + 0.5) * (f1 - f0) / k
            y += env * np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi)) / math.sqrt(k)
    return y, rects


def band_image(x, height=96):
    img = spectrogram(x, SR, hop=240, f_min=LOW, f_max=HIGH, height=height, floor_db=-80)
    return img[::-1]  # row 0 = LOW


def mask_image(rects, n, frames, height=96):
    m = np.zeros((height, frames))
    rows = np.geomspace(LOW, HIGH, height)
    for a, b, f0, f1 in rects:
        c0, c1 = int(frames * a / n), max(int(frames * a / n) + 1, int(frames * b / n))
        r = (rows >= f0) & (rows <= f1)
        m[r, c0:c1] = 1
    return m


def legibility(x, rects, n):
    img = band_image(x[:n])
    m = mask_image(rects, n, img.shape[1], img.shape[0])
    a = img - img.mean()
    b = m - m.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def logmel_mean(x):
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=2048, hop_length=480, n_mels=64, f_min=30, f_max=16000)
    return torch.log(mel(torch.from_numpy(x.astype(np.float32))) + 1e-6).mean(1).numpy()


def closeness(x, ref):
    a, b = logmel_mean(x), logmel_mean(ref)
    return float(np.linalg.norm(a - b) / math.sqrt(len(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", default="observe,relate,water")
    ap.add_argument("--levels", default="0.3,0.5,0.7")
    ap.add_argument("--glyph-gain", type=float, default=0.5)
    ap.add_argument("--bars", choices=["sine", "noise"], default="sine")
    args = ap.parse_args()
    levels = [float(v) for v in args.levels.split(",")]
    lex, geo = load_lex()
    roots = {r["id"]: r for r in lex["roots"]}
    out_dir = os.path.join(TESH, "analysis", "glyph-a2a", args.bars)
    os.makedirs(out_dir, exist_ok=True)

    from stable_audio_3 import StableAudioModel

    model = StableAudioModel.from_pretrained("small-sfx", device="mps")
    sr_model = model.model.sample_rate
    results = {}
    for rid in args.roots.split(","):
        r = roots[rid]
        g = geo["glyphs"][r["sym"]]
        x, sr = torchaudio.load(os.path.join(TESH, "lexicon", r["file"]))
        root = x[0].numpy().astype(np.float64)
        n = len(root)
        make = noise_layer if args.bars == "noise" else glyph_layer
        layer, rects = make(g, geo["cap"], n, np.random.default_rng(SEED))
        layer *= args.glyph_gain * np.abs(root).max() / (np.abs(layer).max() or 1)
        inp = root + layer
        inp *= 0.7079 / np.abs(inp).max()
        res = {
            "glyph": r["sym"],
            "original": {"legibility": round(legibility(root, rects, n), 3)},
            "input": {"legibility": round(legibility(inp, rects, n), 3), "distance": round(closeness(inp, root), 3)},
        }
        sheets = [root, inp]
        pad = np.zeros(int(GEN_SECONDS * SR))
        pad[:n] = inp
        for lv in levels:
            audio = model.generate(
                prompt=r["prompt_full"], duration=GEN_SECONDS, steps=8, cfg_scale=1.0, seed=SEED,
                init_audio=(SR, torch.from_numpy(pad.astype(np.float32))[None, :]), init_noise_level=lv,
            )
            y = audio[0].cpu().float().mean(0, keepdim=True)
            y = torchaudio.functional.resample(y, sr_model, SR)[0].numpy().astype(np.float64)[:n]
            y *= 0.7079 / (np.abs(y).max() or 1)
            torchaudio.save(os.path.join(out_dir, f"{rid}-{lv}.wav"), torch.from_numpy(y.astype(np.float32))[None, :], SR)
            res[str(lv)] = {"legibility": round(legibility(y, rects, n), 3), "distance": round(closeness(y, root), 3)}
            sheets.append(y)
            print(rid, lv, res[str(lv)], flush=True)
        results[rid] = res
        # sheet: original, input, levels; full range with the glyph band marked by a gap line
        imgs = [spectrogram(s, SR, hop=96, height=240, floor_db=-80) for s in sheets]
        w = max(i.shape[1] for i in imgs)
        rows = []
        for i in imgs:
            pane = np.zeros((i.shape[0], w))
            pane[:, : i.shape[1]] = i
            rows += [pane, np.full((6, w), 0.35)]
        write_png(os.path.join(out_dir, f"{rid}.png"), np.vstack(rows[:-1]))
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"band_hz": [LOW, HIGH], "seed": SEED, "bars": args.bars, "glyph_gain": args.glyph_gain, "results": results}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
