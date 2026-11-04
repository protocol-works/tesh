"""Inscribes every root's Strata glyph into its generated audio.

Each root's glyph (spec/glyphs.json) is drawn into the uninscribed root as
band-limited noise bars in 1 to 6 kHz (log frequency; glyph width over the
root's duration), then regrown by Stable Audio audio-to-audio with the root's
own prompt. The model rebuilds the glyph as its own material. Two noise
levels are tried; the highest one that keeps at least MIN_RETAINED of the
glyph's contrast is installed (else the lowest).

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/inscribe_bank.py [--only id,id]

The uninscribed roots are kept in lexicon/roots_base/ (copied there on the
first run), so inscription can be redone. Each root records `inscription`:
noise level, seed, bars, band, gain, base hash and legibility (floor,
ceiling, result). The run is recorded in `generation_runs`. Afterwards run
`bun tools/freeze.ts` and `bun tools/gen-vectors.ts`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_bank as gb  # noqa: E402
import glyph_a2a_test as ga  # noqa: E402

TESH = ga.TESH
SR = ga.SR
LEVELS = [0.15, 0.2]
MIN_RETAINED = 0.35
GLYPH_GAIN = 1.0
SEED = 4242
BASE_DIR = os.path.join(TESH, "lexicon", "roots_base")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    lex, geo = ga.load_lex()
    os.makedirs(BASE_DIR, exist_ok=True)
    only = set(filter(None, args.only.split(",")))

    from stable_audio_3 import StableAudioModel

    model = StableAudioModel.from_pretrained(gb.MODEL, device="mps")
    sr_model = model.model.sample_rate
    prov = gb.provenance("mps", 8)
    prov["kind"] = "inscription"
    prov["inscription"] = {
        "bars": "noise", "band_hz": [ga.LOW, ga.HIGH], "glyph_gain": GLYPH_GAIN, "seed": SEED,
        "levels": LEVELS, "min_retained": MIN_RETAINED, "duration_s": ga.GEN_SECONDS,
        "script": "tools/inscribe_bank.py", "input": "lexicon/roots_base/<id>.wav",
    }
    run = gb.record_run(lex, prov)

    for r in lex["roots"]:
        if only and r["id"] not in only:
            continue
        base_path = os.path.join(BASE_DIR, f'{r["id"]}.wav')
        if not os.path.exists(base_path):
            shutil.copyfile(os.path.join(TESH, "lexicon", r["file"]), base_path)
        x, _ = torchaudio.load(base_path)
        root = x[0].numpy().astype(np.float64)
        n = len(root)
        g = geo["glyphs"][r["sym"]]
        layer, rects = ga.noise_layer(g, geo["cap"], n, np.random.default_rng(SEED))
        layer *= GLYPH_GAIN * np.abs(root).max() / (np.abs(layer).max() or 1)
        inp = root + layer
        inp *= 0.7079 / np.abs(inp).max()
        floor, ceiling = ga.legibility(root, rects, n), ga.legibility(inp, rects, n)
        pad = np.zeros(int(ga.GEN_SECONDS * SR))
        pad[:n] = inp
        tried = []
        for lv in LEVELS:
            audio = model.generate(
                prompt=r["prompt_full"], duration=ga.GEN_SECONDS, steps=8, cfg_scale=1.0, seed=SEED,
                init_audio=(SR, torch.from_numpy(pad.astype(np.float32))[None, :]), init_noise_level=lv,
            )
            y = audio[0].cpu().float().mean(0, keepdim=True)
            y = torchaudio.functional.resample(y, sr_model, SR)[0].numpy().astype(np.float64)[:n]
            f = int(0.015 * SR)
            y[-f:] *= np.linspace(1, 0, f)
            y *= gb.PEAK / (np.abs(y).max() or 1)
            leg = ga.legibility(y, rects, n)
            retained = (leg - floor) / (ceiling - floor) if ceiling > floor else 0.0
            tried.append({"noise": lv, "legibility": round(leg, 3), "retained": round(retained, 3), "y": y})
        ok = [t for t in tried if t["retained"] >= MIN_RETAINED]
        pick = max(ok, key=lambda t: t["noise"]) if ok else min(tried, key=lambda t: t["noise"])
        y = pick["y"]
        gb.write_wav(os.path.join(TESH, "lexicon", r["file"]), y)
        if r["class"] == "process":
            hz, clarity = gb.f0_estimate(y)
            old = next((c for c in r["candidates"] if c["seed"] == r["seed"]), {})
            if hz and clarity >= (old.get("clarity") or 0) - 0.1:
                r["f0_hz"] = round(gb.fold_octaves(hz, gb.note_hz(r["note"])), 3)
        r["inscription"] = {
            "run": run, "noise": pick["noise"], "seed": SEED, "bars": "noise", "band_hz": [ga.LOW, ga.HIGH],
            "glyph_gain": GLYPH_GAIN, "base_sha256": sha(base_path),
            "legibility": {"floor": round(floor, 3), "ceiling": round(ceiling, 3), "result": pick["legibility"], "retained": pick["retained"]},
            "tried": [{k: v for k, v in t.items() if k != "y"} for t in tried],
        }
        with open(os.path.join(TESH, "lexicon", "lexicon.json"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")
        print(f'{r["id"]:8s} {r["sym"]} noise {pick["noise"]}  retained {pick["retained"]:.2f}  ({[(t["noise"], t["retained"]) for t in tried]})', flush=True)


if __name__ == "__main__":
    main()
