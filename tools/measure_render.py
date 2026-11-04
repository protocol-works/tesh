"""Measures the rendered language, not the bank: for every root, the
one-word utterance "<root>→" (current go, no spectral script) is rendered
with the synthesizer in two chorus modes:

  response  current: the root alone, its meaning neighbors answer afterwards
  blend     previous: the root blended 60/40 with its neighbors

Reports, per mode,
  legibility  of each engraved root's glyph inside the rendered root span
              (engraving geometry scaled by the renderer's retuning)
  meaning     Mantel test between meaning and the rendered utterances'
              log-mel statistics

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/measure_render.py

Writes analysis/render-measures.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "py"))
import embed_roots as er  # noqa: E402
import engrave_bank as eb  # noqa: E402
import engrave_test as et  # noqa: E402
import generate_bank as gb  # noqa: E402
import glyph_a2a_test as ga  # noqa: E402
from measure_alignment import logmel_stats  # noqa: E402
from tesh import load_bank  # noqa: E402
from tesh import render as tesh_render  # noqa: E402
from tesh.dsp import zeros, mix_into  # noqa: E402
from tesh.render import PRE_ROLL, _Renderer, note_hz  # noqa: E402

SR = 48000


def blended(self, rid):
    entry = self.by_id.get(rid) or {}
    own = self.own_element(rid)
    chorus = entry.get("chorus")
    if not chorus or not self.chorus_mix:
        return own
    parts = [(self.own_element(j), w) for j, w in chorus]
    y = zeros(max([len(own)] + [len(p) for p, _ in parts]))
    mix_into(y, own, 0, 1 - self.chorus_mix)
    for p, w in parts:
        mix_into(y, p, 0, self.chorus_mix * w)
    return y


def render_mode(text, bank, lex, mode):
    orig_el, orig_resp = _Renderer.element, _Renderer.response
    if mode == "blend":
        _Renderer.element = blended
        _Renderer.response = lambda self, t, h: None
    try:
        return tesh_render(text, bank, lex, channels=1, script=False)[0].astype(np.float64)
    finally:
        _Renderer.element, _Renderer.response = orig_el, orig_resp


def main():
    et.BOOST_DB, et.DIP_DB = eb.BOOST, eb.DIP
    et.ENTITY_SPACING_OCT, et.ENTITY_HALF_WIDTH_OCT = eb.ENTITY_SPACING, eb.ENTITY_HALF_WIDTH
    lex, geo = ga.load_lex()
    _, _g, covers = er.load()
    bank = load_bank()
    go = next(c["sym"] for c in json.load(open(os.path.join(ga.TESH, "spec", "grammar.json")))["currents"] if c["id"] == "go")
    out = {}
    for mode in ("blend", "response"):
        renders, legs = [], {}
        for r in lex["roots"]:
            y = render_mode(r["sym"] + go, bank, lex, mode)
            renders.append(y)
            if r.get("glyph_method") != "engraved":
                continue
            base = eb.load(os.path.join(eb.BASE_DIR, f'{r["id"]}.wav'))
            frames = et.stft(base).shape[1]
            if r["class"] == "process":
                hz, _ = gb.f0_estimate(base)
                bands = et.level_bands("pitched", base, hz)
                ratio = note_hz(r["note"]) / r["f0_hz"]
            else:
                bands = et.level_bands("entity", base, None)
                ratio = 1.0
            rects = et.glyph_rects(geo["glyphs"][r["sym"]], geo["cap"], bands, et.energy_warp(base, frames))
            off = int(round(PRE_ROLL / et.HOP))
            rects = [(off + int(a / ratio), off + max(int(a / ratio) + 1, int(b / ratio)), lo * ratio, hi * ratio) for a, b, lo, hi in rects]
            bands = [(lo * ratio, hi * ratio) for lo, hi in bands]
            span = y[: PRE_ROLL + int(len(base) / ratio)]
            legs[r["id"]] = et.metrics(span, rects, bands)[0]
        d_sound = er.euclid(logmel_stats(renders, SR))
        f_m, _ = er.meaning_features(lex, covers)
        d_m = er.cosine(f_m)
        classes = np.array([r["class"] for r in lex["roots"]])
        c = er.compare(er.eigenmap(er.affinity(d_sound))[0], er.eigenmap(er.affinity(d_m))[0], d_sound, d_m, classes)
        out[mode] = {"legibility": legs, "legibility_mean": round(float(np.mean(list(legs.values()))), 3), "meaning": c}
        print(f"{mode:9s} glyph legibility mean {out[mode]['legibility_mean']:.3f}  meaning Mantel r {c['mantel_r']:+.3f} p {c['mantel_p']:.4f} within-class p {c['mantel_p_within_class']:.4f}", flush=True)
    print("per root (blend -> response):", {k: (out["blend"]["legibility"][k], out["response"]["legibility"][k]) for k in out["response"]["legibility"]})
    with open(os.path.join(ga.TESH, "analysis", "render-measures.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
