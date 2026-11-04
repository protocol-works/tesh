"""Picks one candidate per root by spectral graph analysis, maximizing how far
apart the chosen roots are, so the vocabulary stays distinguishable by ear.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/pick_spectral.py            # report only
    uv run python ~/Repos/tesh/tools/pick_spectral.py --install  # install picks

Method
  1. Features for every candidate in lexicon/candidates/: mean and deviation
     of 64 log-mel bands, plus envelope shape (attack time, decay slope,
     duration, spectral flux), z-scored over all candidates.
  2. Graph over all candidates: locally scaled Gaussian affinity
     w_ij = exp(-d_ij^2 / (s_i s_j)), s_i the distance to the 7th neighbor.
  3. Normalized Laplacian eigenmap to 8 dimensions.
  4. Choose one candidate per root maximizing the minimum embedded distance
     between any two chosen roots (sum of distances breaks ties). Processes
     may only use candidates with pitch clarity of at least 0.4, unless none
     of theirs reaches it. Coordinate ascent from 200 random starts.
  5. Report root pairs that stay close whichever candidates are chosen.

Writes analysis/candidate-picks.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torchaudio

TESH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CAND = os.path.join(TESH, "lexicon", "candidates")
K = 7
DIMS = 8
STARTS = 200
CLARITY_MIN = 0.4
RNG = np.random.default_rng(20261104)


def features(path: str, sr: int, mel) -> np.ndarray:
    x, s = torchaudio.load(path)
    assert s == sr
    x = x.mean(0)
    m = torch.log(mel(x) + 1e-6)
    env = x.abs().numpy()
    n = len(env)
    win = max(1, int(0.005 * sr))
    sm = np.convolve(env, np.ones(win) / win, "same")
    pk = int(np.argmax(sm))
    attack = pk / sr
    tail = sm[pk:] + 1e-6
    t = np.arange(len(tail)) / sr
    decay = float(np.polyfit(t, 20 * np.log10(tail), 1)[0]) if len(tail) > 10 else 0.0
    flux = float(torch.relu(m[:, 1:] - m[:, :-1]).sum(0).mean())
    shape = np.array([attack, decay / 100, n / sr, flux])
    return np.concatenate([m.mean(1).numpy(), m.std(1).numpy(), shape])


def eigenmap(f: np.ndarray) -> np.ndarray:
    g = (f ** 2).sum(1)
    d = np.sqrt(np.maximum(g[:, None] + g[None, :] - 2 * f @ f.T, 0))
    s = np.sort(d, axis=1)[:, K]
    w = np.exp(-(d ** 2) / (s[:, None] * s[None, :]))
    np.fill_diagonal(w, 0)
    deg = w.sum(1)
    dm = 1 / np.sqrt(deg)
    lap = np.eye(len(w)) - dm[:, None] * w * dm[None, :]
    vals, vecs = np.linalg.eigh(lap)
    y = dm[:, None] * vecs[:, 1: 1 + DIMS]
    y = (y - y.mean(0)) / y.std(0)
    return y


def score(choice, idx, dist):
    sel = [idx[r][c] for r, c in enumerate(choice)]
    sub = dist[np.ix_(sel, sel)]
    iu = np.triu_indices(len(sel), 1)
    return (float(sub[iu].min()), float(sub[iu].sum()))


def optimize(idx, dist, allowed):
    best, best_s = None, None
    n = len(idx)
    for _ in range(STARTS):
        choice = [int(RNG.choice(a)) for a in allowed]
        s = score(choice, idx, dist)
        improved = True
        while improved:
            improved = False
            for r in RNG.permutation(n):
                for c in allowed[r]:
                    if c == choice[r]:
                        continue
                    trial = choice.copy()
                    trial[r] = c
                    ts = score(trial, idx, dist)
                    if ts > s:
                        choice, s, improved = trial, ts, True
        if best_s is None or s > best_s:
            best, best_s = choice, s
    return best, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", action="store_true")
    args = ap.parse_args()

    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    sr = lex["sample_rate"]
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=2048, hop_length=480, n_mels=64, f_min=30, f_max=16000)

    roots = lex["roots"]
    rows, idx, allowed = [], [], []
    for r in roots:
        ids = []
        for k in range(len(r["candidates"])):
            rows.append(features(os.path.join(CAND, r["id"], f"{k}.wav"), sr, mel))
            ids.append(len(rows) - 1)
        idx.append(ids)
        ok = [k for k, m in enumerate(r["candidates"]) if r["class"] != "process" or (m.get("clarity") or 0) >= CLARITY_MIN]
        allowed.append(ok or list(range(len(r["candidates"]))))
    f = np.array(rows)
    f = (f - f.mean(0)) / (f.std(0) + 1e-9)
    y = eigenmap(f)
    g = (y ** 2).sum(1)
    dist = np.sqrt(np.maximum(g[:, None] + g[None, :] - 2 * y @ y.T, 0))
    scale = float(np.median(dist[np.triu_indices(len(dist), 1)]))

    before = [r.get("pick", 0) for r in roots]
    s_before = score(before, idx, dist)
    choice, s_after = optimize(idx, dist, allowed)

    # pairs that stay close whatever is chosen: best-case distance between roots
    close = []
    for a in range(len(roots)):
        for b in range(a + 1, len(roots)):
            best = float(dist[np.ix_(idx[a], idx[b])].max())
            close.append((best, roots[a]["id"], roots[b]["id"]))
    close.sort()

    sel = [idx[r][c] for r, c in enumerate(choice)]
    sub = dist[np.ix_(sel, sel)]
    np.fill_diagonal(sub, np.inf)
    nearest = {roots[i]["id"]: (roots[int(np.argmin(sub[i]))]["id"], round(float(sub[i].min()), 3)) for i in range(len(roots))}

    report = {
        "method": __doc__.split("Method")[1].split("Writes")[0].strip(),
        "distance_scale_median": round(scale, 3),
        "before": {"picks": dict(zip([r["id"] for r in roots], before)), "min_distance": round(s_before[0], 3), "sum": round(s_before[1], 1)},
        "after": {"picks": dict(zip([r["id"] for r in roots], choice)), "min_distance": round(s_after[0], 3), "sum": round(s_after[1], 1)},
        "nearest_neighbor_after": nearest,
        "inherently_close_pairs": [{"pair": [a, b], "best_case_distance": round(d, 3)} for d, a, b in close[:5]],
    }
    os.makedirs(os.path.join(TESH, "analysis"), exist_ok=True)
    with open(os.path.join(TESH, "analysis", "candidate-picks.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)

    print(f"min distance between roots: before {s_before[0]:.3f}, after {s_after[0]:.3f} (median pair distance {scale:.3f})")
    print(f"sum of distances: before {s_before[1]:.1f}, after {s_after[1]:.1f}")
    for r, b, c in zip(roots, before, choice):
        mark = "  changed" if b != c else ""
        cl = r["candidates"][c].get("clarity")
        print(f"  {r['id']:8s} {b} -> {c}{mark}" + (f"  clarity {cl}" if cl is not None else ""))
    print("closest pairs whatever is chosen:", [(a, b, round(d, 2)) for d, a, b in close[:5]])
    print("nearest neighbor after:", {k: v for k, v in sorted(nearest.items(), key=lambda kv: kv[1][1])[:6]})

    if args.install:
        import generate_bank as gb
        for r, c in zip(roots, choice):
            gb.install(lex, r, c)
            r["pick_method"] = "spectral: max-min distance in Laplacian eigenmap of all candidates"
        with open(os.path.join(TESH, "lexicon", "lexicon.json"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")
        print("installed")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
