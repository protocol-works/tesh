"""Measures how far meaning reaches the sound: Mantel tests between the
meaning space (T5Gemma glosses) and three sound spaces, each from log-mel
statistics: the raw Stable Audio roots, the roots as the synthesizer renders
them (meaning style applied), and styled roots with their `go` halo.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/measure_alignment.py

Writes analysis/meaning-sound-alignment.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "py"))
import embed_roots as er  # noqa: E402
from tesh import load_bank  # noqa: E402
from tesh.render import TONIC_HZ, _Renderer, halo, note_hz  # noqa: E402


def logmel_stats(signals, sr):
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=2048, hop_length=480, n_mels=64, f_min=30, f_max=16000)
    rows = []
    for x in signals:
        s = torch.log(mel(torch.from_numpy(np.asarray(x, dtype=np.float32))) + 1e-6)
        rows.append(torch.cat([s.mean(1), s.std(1)]).numpy())
    f = np.array(rows)
    return (f - f.mean(0)) / (f.std(0) + 1e-9)


def main():
    lex, _g, covers = er.load()
    sr = lex["sample_rate"]
    bank = load_bank()
    rend = _Renderer(bank, lex)
    raw = [bank[r["id"]] for r in lex["roots"]]
    styled = [rend.element(r["id"]) for r in lex["roots"]]
    with_halo = []
    for r, x in zip(lex["roots"], styled):
        base = note_hz(r["note"]) if r["class"] == "process" and r.get("note") else TONIC_HZ
        a4 = r["style"][3] if r.get("style") else -1
        h = halo("go", base, len(x), 35 * (a4 + 1) / 2)
        y = np.zeros(max(len(x), len(h)))
        y[: len(x)] += x
        y[: len(h)] += h
        with_halo.append(y)

    f_meaning, _ = er.meaning_features(lex, covers)
    d_meaning = er.cosine(f_meaning)
    classes = np.array([r["class"] for r in lex["roots"]])
    out = {}
    for name, sig in (("raw", raw), ("styled", styled), ("styled_halo", with_halo)):
        d = er.euclid(logmel_stats(sig, sr))
        y_s, _ = er.eigenmap(er.affinity(d))
        y_m, _ = er.eigenmap(er.affinity(d_meaning))
        c = er.compare(y_s, y_m, d, d_meaning, classes)
        out[name] = c
        print(f"{name:12s} Mantel r {c['mantel_r']:+.3f}  p {c['mantel_p']:.4f}  within-class p {c['mantel_p_within_class']:.4f}  Procrustes {c['procrustes_disparity']:.3f} (p {c['procrustes_p']:.4f})", flush=True)
    os.makedirs(os.path.join(er.TESH, "analysis"), exist_ok=True)
    with open(os.path.join(er.TESH, "analysis", "meaning-sound-alignment.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
