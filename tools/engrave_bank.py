"""Installs the hybrid root bank: each root's Strata glyph is either engraved
out of its own spectrum or painted in by Stable Audio, whichever reads.

  engraved  deterministic time-frequency stencil on the uninscribed root
            (lexicon/roots_base/): +18 dB inside the glyph's bars, -18 dB in
            the rest of its level bands. Levels on harmonics 3, 5, 7, 9, 11
            for pitched processes; on octave-spaced bands around the spectral
            centroid for entities. Glyph width over the root's full length,
            as in painted roots and the synthesizer's script.
  painted   noise bars regrown by Stable Audio (tools/inscribe_bank.py);
            kept in lexicon/roots_painted/.

A root is engraved unless its engraved legibility is more than MARGIN below
its painted legibility: engraving is preferred because the glyph is made of
the root's own sound.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/engrave_bank.py

Records `glyph_method` and `engraving` on every root. Afterwards run
`bun tools/freeze.ts` and `bun tools/gen-vectors.ts`.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engrave_test as et  # noqa: E402
import generate_bank as gb  # noqa: E402
import glyph_a2a_test as ga  # noqa: E402

TESH = ga.TESH
BOOST, DIP = 18.0, -18.0
ENTITY_SPACING, ENTITY_HALF_WIDTH = 1.0, 0.4
MARGIN = 0.02
PAINTED_DIR = os.path.join(TESH, "lexicon", "roots_painted")
BASE_DIR = os.path.join(TESH, "lexicon", "roots_base")


def load(p):
    return torchaudio.load(p)[0][0].numpy().astype(np.float64)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    et.BOOST_DB, et.DIP_DB = BOOST, DIP
    et.ENTITY_SPACING_OCT, et.ENTITY_HALF_WIDTH_OCT = ENTITY_SPACING, ENTITY_HALF_WIDTH
    lex, geo = ga.load_lex()
    os.makedirs(PAINTED_DIR, exist_ok=True)
    counts = {"engraved": 0, "painted": 0}
    for r in lex["roots"]:
        rid = r["id"]
        live = os.path.join(TESH, "lexicon", r["file"])
        painted_path = os.path.join(PAINTED_DIR, f"{rid}.wav")
        if not os.path.exists(painted_path):
            shutil.copyfile(live, painted_path)
        base = load(os.path.join(BASE_DIR, f"{rid}.wav"))
        painted = load(painted_path)
        n = len(base)
        g = geo["glyphs"][r["sym"]]
        frames = et.stft(base).shape[1]
        if r["class"] == "process":
            base_hz, _ = gb.f0_estimate(base)
            bands = et.level_bands("pitched", base, base_hz)
        else:
            base_hz = None
            bands = et.level_bands("entity", base, None)
        rects = et.glyph_rects(g, geo["cap"], bands, et.linear_time(frames))
        engraved = et.engrave(base, rects, bands)
        leg_e, coup_e = et.metrics(engraved, rects, bands)
        p_rects, p_bands = et.painted_geometry(g, geo["cap"], n)
        leg_p, coup_p = et.metrics(painted, p_rects, p_bands)
        method = "engraved" if leg_e >= leg_p - MARGIN else "painted"
        counts[method] += 1
        if method == "engraved":
            gb.write_wav(live, engraved)
            if base_hz:
                r["f0_hz"] = round(gb.fold_octaves(base_hz, gb.note_hz(r["note"])), 3)
        else:
            shutil.copyfile(painted_path, live)
            if r["class"] == "process":
                hz, _ = gb.f0_estimate(painted)
                if hz:
                    r["f0_hz"] = round(gb.fold_octaves(hz, gb.note_hz(r["note"])), 3)
        r["glyph_method"] = method
        r["engraving"] = {
            "boost_db": BOOST, "dip_db": DIP, "n_fft": et.N_FFT, "hop": et.HOP,
            "levels": "harmonics " + ",".join(map(str, et.HARMONICS)) if r["class"] == "process"
            else f"centroid bands, spacing {ENTITY_SPACING} oct, half width {ENTITY_HALF_WIDTH} oct",
            "bands_hz": [[round(a), round(b)] for a, b in bands],
            "time": "linear over the root's length",
            "base_sha256": sha(os.path.join(BASE_DIR, f"{rid}.wav")),
            "legibility": {"engraved": leg_e, "painted": leg_p},
        }
        print(f"{rid:8s} {r['sym']} engraved {leg_e:.3f}  painted {leg_p:.3f}  -> {method}", flush=True)
    lex["glyph_methods"] = {"rule": f"engraved unless engraved legibility < painted - {MARGIN}", **counts}
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
