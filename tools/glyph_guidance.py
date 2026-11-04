"""Test: glyph guidance. Stable Audio grows a root around its Strata glyph
during generation, after "Images that Sound" (Chen, Geng and Owens, 2024).

At every step of the distilled model's ping-pong sampler, the denoised
estimate is decoded to audio, the Strata stencil is applied to it (the
engraving of tools/engrave_test.py: +18 dB inside the glyph's bars, -18 dB in
the rest of its level bands; harmonics of the estimate's own pitch for
processes, octave bands around its centroid for entities; glyph width over
its cumulative energy), encoded back, and the estimate is pulled toward it
with strength LAMBDA[i]. The sampler is wrapped, not modified.

Compares, per root and from the same seed:
  unguided  plain generation from the root's prompt
  guided    with glyph guidance
  current   the installed bank root
on glyph legibility (each against its own engraving geometry) and pitch
clarity.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/glyph_guidance.py [--roots observe,think,remain,water,body]

Writes analysis/guidance/<root>-<variant>.wav, <root>.png and results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engrave_bank as eb  # noqa: E402
import engrave_test as et  # noqa: E402
import generate_bank as gb  # noqa: E402
import glyph_a2a_test as ga  # noqa: E402

TESH = ga.TESH
sys.path.insert(0, os.path.join(TESH, "py"))
from tesh.spectrogram import spectrogram, write_png  # noqa: E402

OUT = os.path.join(TESH, "analysis", "guidance")
# Guidance by noise level, not step: the distilled schedule spends its first
# steps near t = 1, where the next input is almost all fresh noise and any pull
# is lost. Pull only once t <= T_START.
T_START = 0.9
LAMBDA_LATE = 0.8
GUIDE_DB = 24.0
SECONDS = 2.0
SEED = 909


def geometry(x, r, glyph, cap):
    frames = et.stft(x).shape[1]
    if r["class"] == "process":
        hz, clarity = gb.f0_estimate(x)
        if not hz or clarity < 0.3:
            hz = gb.note_hz(r["note"])
        bands = et.level_bands("pitched", x, hz)
    else:
        bands = et.level_bands("entity", x, None)
    return et.glyph_rects(glyph, cap, bands, et.energy_warp(x, frames)), bands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", default="observe,think,remain,move,break")
    args = ap.parse_args()
    et.BOOST_DB, et.DIP_DB = eb.BOOST, eb.DIP
    et.ENTITY_SPACING_OCT, et.ENTITY_HALF_WIDTH_OCT = eb.ENTITY_SPACING, eb.ENTITY_HALF_WIDTH
    lex, geo = ga.load_lex()
    roots = {r["id"]: r for r in lex["roots"]}
    os.makedirs(OUT, exist_ok=True)

    import stable_audio_3.inference.sampling as sampling
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.inference.audio_utils import prepare_audio

    model = StableAudioModel.from_pretrained(gb.MODEL, device="mps")
    pt = model.model.pretransform
    sr = model.model.sample_rate
    original = sampling.sample_flow_pingpong
    state = {"cb": None}

    def wrapped(model_, x, sigmas, callback=None, disable_tqdm=False, **kw):
        return original(model_, x, sigmas, callback=state["cb"] or callback, disable_tqdm=disable_tqdm, **kw)

    sampling.sample_flow_pingpong = wrapped

    def to48(a):
        return torchaudio.functional.resample(a.float().cpu().mean(0, keepdim=True), sr, gb.SR)[0].numpy().astype(np.float64)

    def make_cb(r, glyph):
        def cb(d):
            lam = LAMBDA_LATE if float(d["t"]) <= T_START else 0.0
            if lam <= 0:
                return
            den = d["denoised"]
            with torch.no_grad():
                audio = pt.decode(den)[0]
            x = to48(audio)
            rects, bands = geometry(x, r, glyph, geo["cap"])
            et.BOOST_DB, et.DIP_DB = GUIDE_DB, -GUIDE_DB
            y = et.engrave(x, rects, bands) * (np.abs(x).max() / gb.PEAK)
            et.BOOST_DB, et.DIP_DB = eb.BOOST, eb.DIP
            y_t = torch.from_numpy(y.astype(np.float32))[None, :]
            target = prepare_audio(y_t, in_sr=gb.SR, target_sr=sr, target_length=audio.shape[-1],
                                   target_channels=pt.io_channels, device="mps")
            with torch.no_grad():
                z = pt.encode(target.to(den.dtype))
            z = z[..., : den.shape[-1]]
            den.copy_((1 - lam) * den + lam * z)
        return cb

    results = {}
    for rid in args.roots.split(","):
        r = roots[rid]
        glyph = geo["glyphs"][r["sym"]]
        out = {}
        for variant in ("unguided", "guided"):
            state["cb"] = make_cb(r, glyph) if variant == "guided" else None
            a = model.generate(prompt=r["prompt_full"], duration=SECONDS, steps=8, cfg_scale=1.0, seed=SEED)
            state["cb"] = None
            y = torchaudio.functional.resample(a[0].float().cpu(), sr, gb.SR)
            out[variant] = gb.process(y, gb.SR)
        out["current"] = eb.load(os.path.join(TESH, "lexicon", r["file"]))
        # the bank's engraving applied on top of each generation
        for k in ("unguided", "guided"):
            rects, bands = geometry(out[k], r, glyph, geo["cap"])
            out[k + "+engraved"] = et.engrave(out[k], rects, bands)
        res = {"glyph": r["sym"], "method_in_bank": r.get("glyph_method")}
        for k, x in out.items():
            rects, bands = geometry(x, r, glyph, geo["cap"])
            leg, _ = et.metrics(x, rects, bands)
            clar = gb.f0_estimate(x)[1] if r["class"] == "process" else None
            res[k] = {"legibility": leg, "clarity": None if clar is None else round(float(clar), 3)}
            gb.write_wav(os.path.join(OUT, f"{rid}-{k}.wav"), x)
        results[rid] = res
        print(rid, r["sym"], {k: v for k, v in res.items() if k not in ("glyph",)}, flush=True)
        imgs = [spectrogram(out[k], gb.SR, hop=96, height=240, floor_db=-80) for k in ("unguided", "guided", "guided+engraved", "current")]
        w = max(i.shape[1] for i in imgs)
        rows = []
        for i in imgs:
            pane = np.zeros((i.shape[0], w))
            pane[:, : i.shape[1]] = i
            rows += [pane, np.full((6, w), 0.35)]
        write_png(os.path.join(OUT, f"{rid}.png"), np.vstack(rows[:-1]))
    sampling.sample_flow_pingpong = original
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"t_start": T_START, "lambda_late": LAMBDA_LATE, "guide_db": GUIDE_DB, "seed": SEED, "boost_db": eb.BOOST, "dip_db": eb.DIP, "results": results}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
