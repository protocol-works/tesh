"""Spectral graph embeddings of the Tesh roots in three spaces: sound, glyph and
meaning. Compares the spaces with orthogonal Procrustes and Mantel tests.

Runs inside a stable-audio-3 environment (needs torch, torchaudio, transformers
and the Small-SFX download, whose T5Gemma encoder defines the meaning space):

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/embed_roots.py

Spaces
  sound    log-mel statistics (mean and deviation of 64 bands) of each root's
           audio in lexicon/roots/, z-scored per feature; euclidean distance
  glyph    Tesh Strata bar coverage, five levels by ten columns; Hamming
           distance (the same measure the font build uses)
  meaning  T5Gemma encoder states, mean-pooled over the "Covers" gloss of
           each root in skill/SKILL.md; cosine distance

Embedding
  Fully connected graph with locally scaled Gaussian weights
  w_ij = exp(-d_ij^2 / (s_i s_j)), s_i the distance to the 5th neighbor.
  Normalized Laplacian eigenmap, eigenvectors 2 to 4, scaled by D^-1/2.

Comparison
  Procrustes: embeddings centered and scaled to unit norm; disparity
  1 - (sum of singular values of B^T A)^2, 0 identical, 1 unrelated.
  Mantel: Spearman correlation of the two distance matrices.
  Both tested against 5000 random relabelings. The Mantel test is repeated
  with relabelings only within each class (process, entity), which separates
  agreement that comes from the class distinction from agreement within it.

Writes analysis/root-embeddings.json.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import torch
import torchaudio

TESH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
K = 5
PERMUTATIONS = 5000
RNG = np.random.default_rng(20261104)


def load():
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    with open(os.path.join(TESH, "font", "glyphs.json"), encoding="utf-8") as f:
        glyphs = json.load(f)
    with open(os.path.join(TESH, "skill", "SKILL.md"), encoding="utf-8") as f:
        skill = f.read()
    covers = {}
    for m in re.finditer(r"^\| (\S+) \| (\w+) \| (process|entity) \| (.+?) \|$", skill, re.M):
        covers[m.group(2)] = m.group(4).strip()
    return lex, glyphs, covers


# ---------- features ----------

def sound_features(lex):
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=lex["sample_rate"], n_fft=2048, hop_length=480, n_mels=64, f_min=30, f_max=16000)
    feats = []
    for r in lex["roots"]:
        x, sr = torchaudio.load(os.path.join(TESH, "lexicon", r["file"]))
        assert sr == lex["sample_rate"]
        s = torch.log(mel(x.mean(0)) + 1e-6)
        feats.append(torch.cat([s.mean(1), s.std(1)]).numpy())
    f = np.array(feats)
    f = (f - f.mean(0)) / (f.std(0) + 1e-9)
    return f


STATES = {".": [], "F": [(0, 10)], "L": [(0, 4)], "R": [(6, 10)], "C": [(3, 7)], "S": [(0, 3), (7, 10)]}


def glyph_features(lex, glyphs):
    rows = []
    for r in lex["roots"]:
        v = np.zeros((5, 10))
        for k, s in enumerate(glyphs["roots"][r["id"]]):
            for a, b in STATES[s]:
                v[k, a:b] = 1
        rows.append(v.ravel())
    return np.array(rows)


def meaning_features(lex, covers):
    from transformers import AutoConfig, AutoTokenizer, T5GemmaEncoderModel

    repo, sub = "stabilityai/stable-audio-3-small-sfx", "t5gemma-b-b-ul2"
    tok = AutoTokenizer.from_pretrained(repo, subfolder=sub)
    cfg = AutoConfig.from_pretrained(repo, subfolder=sub)
    cfg.is_encoder_decoder = False
    model = T5GemmaEncoderModel.from_pretrained(repo, subfolder=sub, config=cfg).eval()
    texts = [covers[r["id"]] for r in lex["roots"]]
    enc = tok(texts, padding=True, return_tensors="pt")
    with torch.no_grad():
        h = model(**enc)["last_hidden_state"]
    m = enc["attention_mask"].unsqueeze(-1).float()
    v = ((h * m).sum(1) / m.sum(1)).numpy()
    return v / np.linalg.norm(v, axis=1, keepdims=True), texts


# ---------- distances, graph, embedding ----------

def euclid(f):
    g = (f ** 2).sum(1)
    return np.sqrt(np.maximum(g[:, None] + g[None, :] - 2 * f @ f.T, 0))


def hamming(f):
    return np.abs(f[:, None, :] - f[None, :, :]).sum(-1)


def cosine(f):
    return np.clip(1 - f @ f.T, 0, 2)


def affinity(d):
    s = np.sort(d, axis=1)[:, K]
    s = np.where(s > 0, s, d[d > 0].min())
    w = np.exp(-(d ** 2) / (s[:, None] * s[None, :]))
    np.fill_diagonal(w, 0)
    return w


def eigenmap(w, dims=3):
    deg = w.sum(1)
    dm = 1 / np.sqrt(deg)
    lap = np.eye(len(w)) - dm[:, None] * w * dm[None, :]
    vals, vecs = np.linalg.eigh(lap)
    y = dm[:, None] * vecs[:, 1: 1 + dims]
    return normalize(y), vals[1: 1 + dims]


def normalize(y):
    y = y - y.mean(0)
    return y / np.linalg.norm(y)


# ---------- comparison ----------

def procrustes(a, b):
    """Disparity of b fitted onto a, plus the rotation and scale doing it."""
    u, s, vt = np.linalg.svd(b.T @ a)
    rot = u @ vt
    return 1 - s.sum() ** 2, rot, s.sum()


def ranks(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


def compare(ya, yb, da, db, classes):
    n = len(ya)
    iu = np.triu_indices(n, 1)
    disp, _, _ = procrustes(ya, yb)
    r = spearman(da[iu], db[iu])
    disp_null = np.empty(PERMUTATIONS)
    r_null = np.empty(PERMUTATIONS)
    r_within = np.empty(PERMUTATIONS)
    groups = [np.nonzero(classes == c)[0] for c in np.unique(classes)]
    for t in range(PERMUTATIONS):
        p = RNG.permutation(n)
        disp_null[t] = procrustes(ya, yb[p])[0]
        r_null[t] = spearman(da[iu], db[p][:, p][iu])
        q = np.arange(n)
        for g in groups:  # shuffle only within process / entity
            q[g] = RNG.permutation(g)
        r_within[t] = spearman(da[iu], db[q][:, q][iu])
    return {
        "procrustes_disparity": round(float(disp), 4),
        "procrustes_p": round(float((np.sum(disp_null <= disp) + 1) / (PERMUTATIONS + 1)), 4),
        "mantel_r": round(r, 4),
        "mantel_p": round(float((np.sum(r_null >= r) + 1) / (PERMUTATIONS + 1)), 4),
        "mantel_p_within_class": round(float((np.sum(r_within >= r) + 1) / (PERMUTATIONS + 1)), 4),
    }


def edges(w, k=3):
    out = set()
    for i in range(len(w)):
        for j in np.argsort(-w[i])[:k]:
            out.add((min(i, int(j)), max(i, int(j))))
    return [[i, j, round(float(w[i, j]), 4)] for i, j in sorted(out)]


def main():
    lex, glyphs, covers = load()
    f_sound = sound_features(lex)
    f_glyph = glyph_features(lex, glyphs)
    f_meaning, texts = meaning_features(lex, covers)
    dist = {"sound": euclid(f_sound), "glyph": hamming(f_glyph), "meaning": cosine(f_meaning)}

    spaces = {}
    for name, d in dist.items():
        w = affinity(d)
        y, vals = eigenmap(w)
        spaces[name] = {"w": w, "y": y, "eigenvalues": vals}

    # align glyph and meaning onto the sound frame for display
    ref = spaces["sound"]["y"]
    for name in ("glyph", "meaning"):
        _, rot, scale = procrustes(ref, spaces[name]["y"])
        spaces[name]["aligned"] = spaces[name]["y"] @ rot * scale
    spaces["sound"]["aligned"] = ref

    classes = np.array([r["class"] for r in lex["roots"]])
    for name, d in dist.items():
        assert np.all(np.isfinite(d)), name
    pairs = {}
    for a, b in (("sound", "glyph"), ("sound", "meaning"), ("glyph", "meaning")):
        pairs[f"{a}-{b}"] = compare(spaces[a]["y"], spaces[b]["y"], dist[a], dist[b], classes)
        print(a, b, pairs[f"{a}-{b}"], flush=True)

    out = {
        "lexicon": lex["lexicon"],
        "method": "normalized Laplacian eigenmap, locally scaled Gaussian affinity, k=5; "
                  "Procrustes and Mantel tests with 5000 permutations",
        "roots": [
            {"id": r["id"], "sym": r["sym"], "class": r["class"], "covers": t, "status": r.get("status")}
            for r, t in zip(lex["roots"], texts)
        ],
        "spaces": {
            name: {
                "coords": [[round(float(v), 5) for v in row] for row in s["aligned"]],
                "eigenvalues": [round(float(v), 5) for v in s["eigenvalues"]],
                "edges": edges(s["w"]),
            }
            for name, s in spaces.items()
        },
        "comparisons": pairs,
    }
    os.makedirs(os.path.join(TESH, "analysis"), exist_ok=True)
    path = os.path.join(TESH, "analysis", "root-embeddings.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
