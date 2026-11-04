"""Meaning style vectors: each root's gloss, encoded by the T5Gemma text
encoder that conditions Stable Audio, reduced by PCA to four axes. The
synthesizer shapes each root's sound with its vector, so roots that mean
similar things are processed similarly.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/style_vectors.py

Writes `style` ([a1, a2, a3, a4], each in -1..1) on every root and a
`style_basis` record (encoder, explained variance, source texts) to
lexicon.json.

  a1  brightness       tilt between bands below and above 1.2 kHz
  a2  tremolo          rate 2..6 Hz, depth 0..0.3
  a3  room             private reverb send 0..0.45
  a4  halo consonance  halo tones detuned 0..35 cents

Also writes `chorus` on every root: its three nearest neighbors in style
space with locally scaled Gaussian weights summing to 1. The synthesizer
blends each root with its chorus (style_basis.chorus_mix of the neighbors),
so roots that mean similar things share sound material. Filtering alone did
not carry meaning into the sound (tools/measure_alignment.py); the chorus
does.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_roots as er  # noqa: E402

AXES = ["brightness", "tremolo", "room", "halo_consonance"]
CHORUS_K = 3
CHORUS_MIX = 0.4


def main():
    lex, _glyphs, covers = er.load()
    f, texts = er.meaning_features(lex, covers)
    c = f - f.mean(0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    scores = c @ vt[: len(AXES)].T
    # deterministic sign: the first root scores positive on every axis
    scores *= np.where(scores[0] < 0, -1, 1)
    scores /= np.abs(scores).max(0)
    var = (s ** 2) / (s ** 2).sum()
    for r, v in zip(lex["roots"], scores):
        r["style"] = [round(float(x), 4) for x in v]
    S = np.array([r["style"] for r in lex["roots"]])
    d = np.sqrt(((S[:, None, :] - S[None, :, :]) ** 2).sum(-1))
    sig = np.sort(d, axis=1)[:, CHORUS_K]
    for i, r in enumerate(lex["roots"]):
        nb = [int(j) for j in np.argsort(d[i], kind="stable") if j != i][:CHORUS_K]
        w = np.array([np.exp(-d[i, j] ** 2 / (sig[i] * sig[j])) for j in nb])
        w = w / w.sum()
        r["chorus"] = [[lex["roots"][j]["id"], round(float(x), 4)] for j, x in zip(nb, w)]
    lex["style_basis"] = {
        "encoder": "stabilityai/stable-audio-3-small-sfx t5gemma-b-b-ul2, mean-pooled",
        "source": "Covers column of skill/SKILL.md",
        "method": "PCA of centered embeddings; axis scores scaled to max |1|; sign fixed so the first root is positive",
        "axes": AXES,
        "explained_variance": [round(float(v), 4) for v in var[: len(AXES)]],
        "chorus_k": CHORUS_K,
        "chorus_mix": CHORUS_MIX,
    }
    with open(os.path.join(er.TESH, "lexicon", "lexicon.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")
    print("explained variance:", lex["style_basis"]["explained_variance"])
    for r in lex["roots"]:
        print(f'  {r["id"]:8s} {r["style"]}  chorus {r["chorus"]}')


if __name__ == "__main__":
    main()
