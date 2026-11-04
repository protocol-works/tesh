"""Meaning per word: a guarded composite score of the rendered language, for
the meaning loop. Measured on synthesizer output with the spectral script
layer OFF (asserted), on perceptual features only (30 Hz to 8 kHz, dB
relative to peak, floor -60 dB, no per-band z-scoring).

  L  listener      CLAP (laion/larger_clap_general) hears each one-word
                   utterance "<root>→" and ranks the 20 root glosses, averaged
                   over three phrasings. Normalized MRR above chance; counts
                   only if its permutation p < 0.05.
  M  meaning       within-class Mantel r between rendered words and meaning,
                   in two meaning spaces: T5Gemma glosses (the space the
                   synthesizer's style and chorus come from) and the CLAP text
                   tower (independent). Each counts only if p < 0.05; M is
                   their mean.
  R  roles         every role rendered for ROLE_ROOTS x ROLE_PARTICIPANTS;
                   nearest-centroid accuracy, minimum over four splits
                   (leave one group out centered, leave one participant out,
                   leave one root out, uncentered), test clauses with -30 dB
                   noise added. Normalized above chance 1/8.
  D  distinctness  mean of the three closest rendered-word pairs, divided by
                   the median pair distance, in the spectral embedding of the
                   perceptual features.

  composite = mean(L, M, R, D), each clamped to 0..1.

Guards: script-leak assertion; inaudible-tone self-test (three -50 dB tones
at 14.5 to 15.8 kHz must move M and D by less than 0.005); input hashes
compared against analysis/meaning-loop/lock.json (written by --lock).

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/meaning_score.py --tag <tag> [--lock]

Writes analysis/meaning-loop/<tag>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
TESH = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TESH, "py"))
import embed_roots as er  # noqa: E402
import pick_spectral as ps  # noqa: E402
from tesh import load_bank, render  # noqa: E402

SR = 48000
ROLE_ROOTS = ["observe", "make", "grow", "speak"]
ROLE_PARTICIPANTS = ["mi", "water", "light"]
CLAP_ID = "laion/larger_clap_general"
PERMUTATIONS = 5000
RNG = np.random.default_rng(1234)
F_MAX = 8000
FLOOR_DB = -60.0
TEMPLATES = ["{}", "the sound of {}", "a call that means {}"]
LOCKED = ["tools/meaning_score.py", "tools/embed_roots.py", "tools/pick_spectral.py", "skill/SKILL.md", "spec/grammar.json"]
LOCK = os.path.join(TESH, "analysis", "meaning-loop", "lock.json")
_MEL = None


def sha(rel):
    with open(os.path.join(TESH, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def gloss_hash(lex):
    return hashlib.sha256(json.dumps([[r["id"], r["gloss"]] for r in lex["roots"]]).encode()).hexdigest()


def perceptual(x):
    """Log-mel mean and deviation, 30 Hz to 8 kHz, dB relative to the clip's
    peak band energy, floored at -60 dB. Not z-scored per band."""
    global _MEL
    if _MEL is None:
        _MEL = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=2048, hop_length=480, n_mels=48, f_min=30, f_max=F_MAX)
    P = _MEL(torch.from_numpy(np.asarray(x, dtype=np.float32))).numpy()
    dB = 10 * np.log10(P / (P.max() + 1e-20) + 1e-20)
    dB = np.maximum(dB, FLOOR_DB)
    return np.concatenate([dB.mean(1), dB.std(1)])


def within_mantel(d_a, d_b, classes, perms=PERMUTATIONS):
    """Spearman correlation of distances over within-class pairs only, with a
    within-class permutation null."""
    n = len(classes)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if classes[i] == classes[j]]
    ii = np.array([p[0] for p in pairs])
    jj = np.array([p[1] for p in pairs])
    r = er.spearman(d_a[ii, jj], d_b[ii, jj])
    groups = [np.nonzero(classes == c)[0] for c in np.unique(classes)]
    null = np.empty(perms)
    for t in range(perms):
        q = np.arange(n)
        for g in groups:
            q[g] = RNG.permutation(g)
        db = d_b[q][:, q]
        null[t] = er.spearman(d_a[ii, jj], db[ii, jj])
    return round(float(r), 4), round(float((np.sum(null >= r) + 1) / (perms + 1)), 4)


def distinctness(feats, ids):
    k0, d0 = ps.K, ps.DIMS
    ps.K, ps.DIMS = 5, 6
    try:
        y = ps.eigenmap(feats)
    finally:
        ps.K, ps.DIMS = k0, d0
    g = (y ** 2).sum(1)
    D = np.sqrt(np.maximum(g[:, None] + g[None, :] - 2 * y @ y.T, 0))
    iu = np.triu_indices(len(ids), 1)
    med = float(np.median(D[iu]))
    order = np.argsort(D[iu])[:3]
    close = [(round(float(D[iu][o]), 3), ids[iu[0][o]], ids[iu[1][o]]) for o in order]
    return {"closest3": close, "median": round(med, 3), "ratio": round(float(np.mean([c[0] for c in close])) / med, 4)}


def load():
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    with open(os.path.join(TESH, "spec", "grammar.json"), encoding="utf-8") as f:
        grammar = json.load(f)
    return lex, grammar


def bins(v, n):
    edges = np.linspace(0, len(v), n + 1).astype(int)
    return np.array([v[a:b].mean() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])


def role_features(L, R):
    """Stereo and temporal features of a clause: spectrum, loudness contour,
    left/right balance and correlation over time, centroid contour."""
    m = (L + R) * math.sqrt(0.5)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=2048, hop_length=480, n_mels=64, f_min=30, f_max=16000)
    S = torch.log(mel(torch.from_numpy(m.astype(np.float32))) + 1e-6).numpy()
    hop = 480
    fr = len(m) // hop
    eL = np.array([np.sum(L[i * hop:(i + 1) * hop] ** 2) for i in range(fr)]) + 1e-12
    eR = np.array([np.sum(R[i * hop:(i + 1) * hop] ** 2) for i in range(fr)]) + 1e-12
    cor = np.array([np.corrcoef(L[i * hop:(i + 1) * hop], R[i * hop:(i + 1) * hop])[0, 1] if np.std(L[i * hop:(i + 1) * hop]) > 0 and np.std(R[i * hop:(i + 1) * hop]) > 0 else 1.0 for i in range(fr)])
    loud = 10 * np.log10(eL + eR)
    loud = loud - loud.max()
    freqs = np.linspace(30, 16000, S.shape[0])
    P = np.exp(S)
    cen = (freqs[:, None] * P).sum(0) / (P.sum(0) + 1e-12)
    return np.concatenate([S.mean(1), S.std(1), bins(loud, 20), bins(10 * np.log10(eL / eR), 20), bins(cor, 20), bins(np.log(cen + 1), 20)])


def role_split_acc(X, y_role, roots_of, parts_of, role_ids, split, centered, noise_rng):
    """Nearest-centroid role accuracy for one held-out split."""
    groups = list(zip(roots_of, parts_of))
    keys = sorted(set(roots_of)) if split == "root" else sorted(set(parts_of)) if split == "participant" else sorted(set(groups))
    correct = total = 0
    for key in keys:
        if split == "root":
            te = np.array([r == key for r in roots_of])
        elif split == "participant":
            te = np.array([p == key for p in parts_of])
        else:
            te = np.array([g == key for g in groups])
        tr = ~te
        Xc = X.copy()
        if centered:
            for g in set(groups):
                m = np.array([gg == g for gg in groups])
                Xc[m] = Xc[m] - Xc[m].mean(0)
        mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-9
        Z = (Xc - mu) / sd
        cents = {r: Z[tr & (y_role == r)].mean(0) for r in role_ids}
        for xv, yv in zip(Z[te], y_role[te]):
            pred = min(role_ids, key=lambda r: np.linalg.norm(xv - cents[r]))
            correct += pred == yv
            total += 1
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--lock", action="store_true", help="write the lock file from the current inputs")
    args = ap.parse_args()
    lex, grammar = load()
    roots = lex["roots"]
    ids = [r["id"] for r in roots]
    hashes = {rel: sha(rel) for rel in LOCKED}
    hashes["lexicon.glosses"] = gloss_hash(lex)
    if args.lock:
        with open(LOCK, "w", encoding="utf-8") as f:
            json.dump(hashes, f, indent=1)
        print("lock written")
    with open(LOCK, encoding="utf-8") as f:
        locked = json.load(f)
    changed = [k for k in locked if locked[k] != hashes.get(k)]
    if changed:
        raise SystemExit(f"locked inputs changed: {changed}. The yardstick must not move.")

    bank = load_bank()
    go = next(c["sym"] for c in grammar["currents"] if c["id"] == "go")
    sym = {r["id"]: r["sym"] for r in roots}
    sym.update({p["id"]: p["sym"] for p in grammar["pronouns"]})
    role_ids = [r["id"] for r in grammar["roles"]]
    role_sym = {r["id"]: r["sym"] for r in grammar["roles"]}

    # ---------- words, with the script-leak guard ----------
    words = [render(r["sym"] + go, bank, channels=1, script=False)[0].astype(np.float64) for r in roots]

    def hf_share(x):
        X = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        return float(X[(f >= 9000) & (f <= 18000)].sum() / (X.sum() + 1e-20))

    leak = float(np.median([hf_share(w) for w in words]))
    on = render(roots[0]["sym"] + go, bank, channels=1, script=True)[0].astype(np.float64)
    assert leak < 1e-3, f"script leak: median 9-18 kHz energy share {leak}"
    assert hf_share(on) > 10 * max(leak, 1e-6), "script-on render does not differ from script-off"

    # ---------- L: CLAP listener over templates ----------
    from transformers import ClapModel, ClapProcessor

    clap = ClapModel.from_pretrained(CLAP_ID).eval()
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    _, _g, covers = er.load()

    def emb(out):
        out = getattr(out, "pooler_output", out)
        return (out / out.norm(dim=-1, keepdim=True)).numpy()

    with torch.no_grad():
        ae = emb(clap.get_audio_features(**proc(audio=[w.astype(np.float32) for w in words], sampling_rate=SR, return_tensors="pt")))
        tes = [emb(clap.get_text_features(**proc(text=[t.format(covers[i]) for i in ids], return_tensors="pt", padding=True)))
               for t in TEMPLATES]
    sim = np.mean([ae @ te.T for te in tes], axis=0)
    n = len(roots)

    def mrr(s_):
        ranks = [1 + int((s_[i] > s_[i, i]).sum()) for i in range(n)]
        return float(np.mean([1 / k for k in ranks])), ranks

    mrr_obs, ranks = mrr(sim)
    chance = float(np.mean([1 / k for k in range(1, n + 1)]))
    null = np.array([mrr(sim[:, RNG.permutation(n)])[0] for _ in range(PERMUTATIONS)])
    l_p = float((np.sum(null >= mrr_obs) + 1) / (PERMUTATIONS + 1))
    listener = {"mrr": round(mrr_obs, 4), "chance_mrr": round(chance, 4), "p": round(l_p, 4),
                "top1": round(float(np.mean([k == 1 for k in ranks])), 3), "top3": round(float(np.mean([k <= 3 for k in ranks])), 3),
                "ranks": dict(zip(ids, ranks))}

    # ---------- M: within-class Mantel in two meaning spaces ----------
    classes = np.array([r["class"] for r in roots])
    fw = np.array([perceptual(w) for w in words])
    d_w = er.euclid(fw)
    f_t5, _ = er.meaning_features(lex, covers)
    d_t5 = er.cosine(f_t5)
    d_clap = er.cosine(tes[0])
    m_t5 = within_mantel(d_w, d_t5, classes)
    m_clap = within_mantel(d_w, d_clap, classes)
    meaning = {"t5gemma": {"r": m_t5[0], "p": m_t5[1]}, "clap_text": {"r": m_clap[0], "p": m_clap[1]}}

    # ---------- D ----------
    distinct = distinctness(fw, ids)

    # ---------- guard: inaudible tones must not move M or D ----------
    rng_t = np.random.default_rng(5)
    t = np.arange(max(len(w) for w in words)) / SR
    tones = []
    for w in words:
        a_ = rng_t.uniform(0, 1, 3) * 10 ** (-50 / 20) * np.abs(w).max()
        z = sum(a_[k] * np.sin(2 * np.pi * f_ * t[: len(w)]) for k, f_ in enumerate((14500, 15100, 15800)))
        tones.append(w + z)
    ft = np.array([perceptual(w) for w in tones])
    m_tone = within_mantel(er.euclid(ft), d_t5, classes, perms=200)[0]
    d_tone = distinctness(ft, ids)["ratio"]
    assert abs(m_tone - m_t5[0]) < 0.005 and abs(d_tone - distinct["ratio"]) < 0.005, \
        f"inaudible tones moved the score: M {m_t5[0]} -> {m_tone}, D {distinct['ratio']} -> {d_tone}"

    # ---------- R: roles, minimum over splits, noisy test clauses ----------
    rows, y_role, roots_of, parts_of = [], [], [], []
    noise_rng = np.random.default_rng(9)
    for rr in ROLE_ROOTS:
        for pp in ROLE_PARTICIPANTS:
            for role in role_ids:
                st = render(f"{sym[rr]}{go} : {sym[pp]}{role_sym[role]}", bank, channels=2, script=False)
                L, R = st[0].astype(np.float64), st[1].astype(np.float64)
                amp = 10 ** (-30 / 20) * max(np.abs(L).max(), np.abs(R).max())
                L = L + amp * noise_rng.standard_normal(len(L))
                R = R + amp * noise_rng.standard_normal(len(R))
                rows.append(role_features(L, R))
                y_role.append(role)
                roots_of.append(rr)
                parts_of.append(pp)
    X = np.array(rows)
    y_role = np.array(y_role)
    splits = {
        "group_centered": role_split_acc(X, y_role, roots_of, parts_of, role_ids, "group", True, noise_rng),
        "participant": role_split_acc(X, y_role, roots_of, parts_of, role_ids, "participant", False, noise_rng),
        "root": role_split_acc(X, y_role, roots_of, parts_of, role_ids, "root", False, noise_rng),
        "group_uncentered": role_split_acc(X, y_role, roots_of, parts_of, role_ids, "group", False, noise_rng),
    }
    acc = min(splits.values())
    roles = {"accuracy_min": round(float(acc), 4), "splits": {k: round(float(v), 4) for k, v in splits.items()}, "chance": 1 / len(role_ids)}

    m_vals = [v["r"] if v["p"] < 0.05 else 0.0 for v in meaning.values()]
    parts = {
        "L": max(0.0, min(1.0, (mrr_obs - chance) / (1 - chance))) if l_p < 0.05 else 0.0,
        "M": max(0.0, min(1.0, float(np.mean(m_vals)))),
        "R": max(0.0, min(1.0, (acc - 1 / len(role_ids)) / (1 - 1 / len(role_ids)))),
        "D": max(0.0, min(1.0, distinct["ratio"])),
    }
    parts = {k: round(v, 4) for k, v in parts.items()}
    composite = round(float(np.mean(list(parts.values()))), 4)
    out = {"tag": args.tag, "composite": composite, "parts": parts, "listener": listener, "meaning": meaning,
           "roles": roles, "distinctness": distinct, "guards": {"script_leak_median": leak, "tone_M": m_tone, "tone_D": d_tone},
           "hashes": hashes}
    os.makedirs(os.path.join(TESH, "analysis", "meaning-loop"), exist_ok=True)
    with open(os.path.join(TESH, "analysis", "meaning-loop", f"{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[{args.tag}] composite {composite}  parts {parts}")
    print(f"  listener MRR {listener['mrr']} (chance {listener['chance_mrr']}, p {listener['p']}) top1 {listener['top1']} top3 {listener['top3']}")
    print(f"  meaning within-class: t5gemma r {m_t5[0]} p {m_t5[1]} | clap-text r {m_clap[0]} p {m_clap[1]}")
    print(f"  roles min {roles['accuracy_min']} splits {roles['splits']}")
    print(f"  distinct {distinct}  guards ok (leak {leak:.1e})")


if __name__ == "__main__":
    main()
