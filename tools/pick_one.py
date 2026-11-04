"""Picks a candidate for one root while every other root stays fixed: the
candidate farthest from its nearest neighbor among the other roots' base
(uninscribed) sounds, in the same spectral embedding pick_spectral.py uses
for the 20 roots. Processes keep the pitch clarity rule.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/pick_one.py remain [--install]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_bank as gb  # noqa: E402
import pick_spectral as ps  # noqa: E402

TESH = os.path.dirname(HERE)


def main():
    rid = sys.argv[1]
    install = "--install" in sys.argv
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=48000, n_fft=2048, hop_length=480, n_mels=64, f_min=30, f_max=16000)
    ps.K, ps.DIMS = 5, 6
    others = [r for r in lex["roots"] if r["id"] != rid]
    target = next(r for r in lex["roots"] if r["id"] == rid)
    def base_path(r):
        # the uninscribed sound; a root not yet inscribed has only its installed pick
        p = os.path.join(TESH, "lexicon", "roots_base", f'{r["id"]}.wav')
        return p if os.path.exists(p) else os.path.join(TESH, "lexicon", r["file"])

    others = [r for r in others if os.path.exists(base_path(r))]
    base = [ps.features(base_path(r), 48000, mel) for r in others]
    allowed = [k for k, m in enumerate(target["candidates"])
               if target["class"] != "process" or (m.get("clarity") or 0) >= ps.CLARITY_MIN] or list(range(len(target["candidates"])))
    scores = []
    for k in range(len(target["candidates"])):
        f = np.array(base + [ps.features(os.path.join(TESH, "lexicon", "candidates", rid, f"{k}.wav"), 48000, mel)])
        f = (f - f.mean(0)) / (f.std(0) + 1e-9)
        y = ps.eigenmap(f)
        d = np.sqrt(((y[:-1] - y[-1]) ** 2).sum(1))
        j = int(np.argmin(d))
        scores.append((float(d[j]), others[j]["id"]))
        print(f"{rid}[{k}] nearest {others[j]['id']:8s} at {d[j]:.3f}" + ("" if k in allowed else "  (excluded: clarity)"))
    best = max(allowed, key=lambda k: scores[k][0])
    print(f"pick {best}: nearest {scores[best][1]} at {scores[best][0]:.3f}")
    if install:
        gb.install(lex, target, best)
        target["pick_method"] = "pick_one: farthest from the other roots' base sounds"
        with open(os.path.join(TESH, "lexicon", "lexicon.json"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")
        print("installed")


if __name__ == "__main__":
    main()
