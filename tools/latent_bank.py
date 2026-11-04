"""Experimental root bank in a coherent, meaning-shaped latent space, steered
by the Tesh symbols.

  mother   one sound from the shared style alone, no symbol
  poles    for each of the four style axes and each sign, an anchor grown
           from the mother (audio-to-audio, noise POLE_NOISE) with the
           symbols of the two roots most extreme on that pole as the prompt
  start    for each root, the mother's latent moved toward the poles by the
           root's style vector (SAME latents of the generation model),
           decoded to audio
  root     regrown from its start with its bare Unicode symbol as the whole
           prompt, at each noise level in LEVELS

Nothing is installed. Writes analysis/latent/<level>/<id>.wav, the mother and
poles, vocabulary rolls, and results.json with, per level and for the
current bank: coherence (mean pairwise distance), distinctness (closest pair
in the spectral embedding), meaning alignment (Mantel) and pitch clarity.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/latent_bank.py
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
import embed_roots as er  # noqa: E402
import generate_bank as gb  # noqa: E402
import pick_spectral as ps  # noqa: E402

TESH = os.path.dirname(HERE)
OUT = os.path.join(TESH, "analysis", "latent")
LEVELS = [0.4, 0.6, 0.8]
POLE_NOISE = 0.7
SECONDS = 2.0
SEED = 777
MOTHER_PROMPT = "alien whale call"


def main():
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    roots = lex["roots"]
    suffix = lex["prompt_suffix"]
    os.makedirs(OUT, exist_ok=True)

    from stable_audio_3 import StableAudioModel
    from stable_audio_3.inference.audio_utils import prepare_audio

    model = StableAudioModel.from_pretrained(gb.MODEL, device="mps")
    pt = model.model.pretransform
    sr = model.model.sample_rate
    n = int(SECONDS * sr)

    def gen(prompt, seed, init=None, noise=1.0):
        kw = {}
        if init is not None:
            kw = {"init_audio": (sr, init.cpu()), "init_noise_level": noise}
        a = model.generate(prompt=prompt, duration=SECONDS, steps=8, cfg_scale=1.0, seed=seed, **kw)
        return a[0].float()[:, :n]

    def encode(a):
        x = prepare_audio(a, in_sr=sr, target_sr=sr, target_length=n, target_channels=pt.io_channels, device="mps")
        with torch.no_grad():
            return pt.encode(x.to(next(pt.parameters()).dtype))

    def decode(z):
        with torch.no_grad():
            return pt.decode(z)[0].float()[:, :n]

    def save(path, a):
        y = torchaudio.functional.resample(a.cpu().mean(0, keepdim=True), sr, gb.SR)[0].numpy().astype(np.float64)
        gb.write_wav(path, y * (gb.PEAK / (np.abs(y).max() or 1)))

    mother = gen(f"{MOTHER_PROMPT}, {suffix}", SEED)
    save(os.path.join(OUT, "mother.wav"), mother)
    z_m = encode(mother)

    S = np.array([r["style"] for r in roots])
    poles, pole_prompts = {}, {}
    for i in range(S.shape[1]):
        for sign in (1, -1):
            order = np.argsort(-sign * S[:, i])[:2]
            prompt = "".join(roots[j]["sym"] for j in order)
            a = gen(prompt, SEED + 10 * i + (1 if sign > 0 else 2), init=mother, noise=POLE_NOISE)
            save(os.path.join(OUT, f"pole-{i + 1}{'+' if sign > 0 else '-'}.wav"), a)
            poles[(i, sign)] = encode(a)
            pole_prompts[f"{i + 1}{'+' if sign > 0 else '-'}"] = prompt
    print("poles:", pole_prompts, flush=True)

    starts = {}
    for r in roots:
        s = np.array(r["style"])
        scale = 1 / max(1.0, float(np.abs(s).sum()))
        z = z_m.clone()
        for i, v in enumerate(s):
            if v:
                z = z + float(abs(v) * scale) * (poles[(i, 1 if v > 0 else -1)] - z_m)
        starts[r["id"]] = decode(z)

    for lv in LEVELS:
        d = os.path.join(OUT, str(lv))
        os.makedirs(d, exist_ok=True)
        for k, r in enumerate(roots):
            a = gen(r["sym"], SEED + 100 + k, init=starts[r["id"]], noise=lv)
            y = torchaudio.functional.resample(a.cpu().mean(0, keepdim=True), sr, gb.SR)
            gb.write_wav(os.path.join(d, f'{r["id"]}.wav'), gb.process(y, gb.SR))
        print("generated level", lv, flush=True)

    # ---------- measures ----------
    sets = {"current": os.path.join(TESH, "lexicon", "roots_base")}
    sets.update({str(lv): os.path.join(OUT, str(lv)) for lv in LEVELS})
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=gb.SR, n_fft=2048, hop_length=480, n_mels=64, f_min=30, f_max=16000)
    raw = {k: np.array([ps.features(os.path.join(p, f'{r["id"]}.wav'), gb.SR, mel) for r in roots]) for k, p in sets.items()}
    pooled = np.vstack(list(raw.values()))
    mu, sd = pooled.mean(0), pooled.std(0) + 1e-9
    _, _g, covers = er.load()
    f_m, _ = er.meaning_features(lex, covers)
    d_m = er.cosine(f_m)
    classes = np.array([r["class"] for r in roots])
    iu = np.triu_indices(len(roots), 1)
    ps.K, ps.DIMS = 5, 6
    results = {"mother_prompt": MOTHER_PROMPT, "pole_prompts": pole_prompts, "pole_noise": POLE_NOISE, "seed": SEED, "levels": {}}
    for k, f in raw.items():
        z = (f - mu) / sd
        dist = er.euclid(z)
        y = ps.eigenmap((f - f.mean(0)) / (f.std(0) + 1e-9))
        g = (y ** 2).sum(1)
        D = np.sqrt(np.maximum(g[:, None] + g[None, :] - 2 * y @ y.T, 0))
        np.fill_diagonal(D, np.inf)
        a, b = np.unravel_index(np.argmin(D), D.shape)
        c = er.compare(er.eigenmap(er.affinity(dist))[0], er.eigenmap(er.affinity(d_m))[0], dist, d_m, classes)
        clar = []
        for r in roots:
            if r["class"] == "process":
                x = torchaudio.load(os.path.join(sets[k], f'{r["id"]}.wav'))[0][0].numpy().astype(np.float64)
                clar.append(gb.f0_estimate(x)[1])
        res = {
            "coherence_mean_distance": round(float(dist[iu].mean()), 3),
            "distinctness_closest_pair": [round(float(D[a, b]), 3), roots[a]["id"], roots[b]["id"]],
            "meaning": c,
            "process_clarity_mean": round(float(np.mean(clar)), 3),
        }
        results["levels"][k] = res
        print(f"{k:8s} coherence {res['coherence_mean_distance']:.2f}  closest {res['distinctness_closest_pair']}  "
              f"meaning r {c['mantel_r']:+.3f} p {c['mantel_p']:.4f} within {c['mantel_p_within_class']:.4f}  clarity {res['process_clarity_mean']:.2f}", flush=True)
        # vocabulary roll
        gap = np.zeros(int(0.3 * gb.SR))
        parts = []
        for r in roots:
            parts += [torchaudio.load(os.path.join(sets[k], f'{r["id"]}.wav'))[0][0].numpy().astype(np.float64), gap]
        gb.write_wav(os.path.join(OUT, f"vocabulary-{k}.wav"), np.concatenate(parts))
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
