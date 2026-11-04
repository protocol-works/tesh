"""Generates the Tesh root bank with Stable Audio 3 Small-SFX.

Runs inside a stable-audio-3 checkout's environment (it needs torch,
torchaudio and stable_audio_3):

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/generate_bank.py [--only id,id] [--candidates 4]

For each root: generates N candidates from its prompt plus the shared suffix
with fixed seeds, then for each candidate downmixes to mono, resamples to
48 kHz, trims from the onset, fades out, normalizes to -3 dBFS and, for
processes, measures the fundamental. Candidates are kept in
lexicon/candidates/<id>/; the default pick (processes: clearest pitch;
entities: most energy in the first 300 ms) is installed as lexicon/roots/<id>.wav.
Afterwards run `bun tools/freeze.ts` and `bun tools/gen-vectors.ts`.

To choose a different candidate by ear:

    uv run python ~/Repos/tesh/tools/generate_bank.py --pick observe=2
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess

import numpy as np
import torch
import torchaudio

TESH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEX = os.path.join(TESH, "lexicon", "lexicon.json")
CAND = os.path.join(TESH, "lexicon", "candidates")
SR = 48000
GEN_SECONDS = 2.0
CFG_SCALE = 1.0
BAND_HZ = 8000.0
MODEL = "small-sfx"
MODEL_REPO = "stabilityai/stable-audio-3-small-sfx"
ONSET_DB = -30
END_DB = -45
FADE_MS = 15
MAX_MS = 700
PEAK = 0.7079457843841379  # -3 dBFS
NOTE_SEMIS = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}


def note_hz(note: str) -> float:
    return 440 * 2 ** ((NOTE_SEMIS[note[0]] + 12 * (int(note[1:]) - 4)) / 12)


def seed_for(rid: str, k: int) -> int:
    h = 0x811C9DC5
    for ch in rid:
        h = ((h ^ ord(ch)) * 0x01000193) & 0xFFFFFFFF
    return (h + 7919 * k) % 99999


def write_wav(path: str, x: np.ndarray):
    t = torch.from_numpy(x.astype(np.float32))[None, :]
    torchaudio.save(path, t, SR, encoding="PCM_F", bits_per_sample=32)


def process(audio: torch.Tensor, sr_in: int) -> np.ndarray:
    """[channels, samples] at sr_in -> trimmed mono float64 at 48 kHz."""
    x = audio.float().mean(dim=0, keepdim=True)
    x = torchaudio.functional.resample(x, sr_in, SR)[0].numpy().astype(np.float64)
    x = x - x.mean()
    env = np.abs(x)
    pk = env.max() or 1.0
    # onset: first sample within -30 dB of the peak, minus 5 ms
    on = int(np.argmax(env > pk * 10 ** (ONSET_DB / 20)))
    on = max(0, on - int(0.005 * SR))
    x = x[on: on + int(MAX_MS / 1000 * SR)]
    # end: last sample within -45 dB of the peak, plus 20 ms
    env = np.abs(x)
    above = np.nonzero(env > pk * 10 ** (END_DB / 20))[0]
    end = min(len(x), (above[-1] if len(above) else len(x) - 1) + int(0.02 * SR))
    x = x[: max(end, int(0.15 * SR))]
    f = int(FADE_MS / 1000 * SR)
    x[-f:] *= np.linspace(1, 0, f)
    x[: int(0.002 * SR)] *= np.linspace(0, 1, int(0.002 * SR))
    x = band_limit(x)
    return x * (PEAK / (np.abs(x).max() or 1.0))


def band_limit(x: np.ndarray) -> np.ndarray:
    """Roots stay below BAND_HZ, so the top of the spectral script (8 to 16
    kHz) is written on silence, and the 9-18 kHz leak guard of
    tools/meaning_score.py can tell script from sound. Four cascaded biquads
    (about 48 dB per octave)."""
    t = torch.from_numpy(x.astype(np.float32))[None, :]
    for _ in range(4):
        t = torchaudio.functional.lowpass_biquad(t, SR, BAND_HZ, 0.707)
    return t[0].numpy().astype(np.float64)


def f0_estimate(x: np.ndarray, lo=60.0, hi=1200.0):
    """Normalized autocorrelation over the loudest 150 ms. Returns (hz, clarity)."""
    n = int(0.15 * SR)
    if len(x) > n:
        e = np.convolve(x ** 2, np.ones(n), "valid")
        s = int(np.argmax(e))
        seg = x[s: s + n]
    else:
        seg = x
    seg = seg - seg.mean()
    spec = np.fft.rfft(seg, 2 * len(seg))
    ac = np.fft.irfft(np.abs(spec) ** 2)[: len(seg)]
    if ac[0] <= 0:
        return None, 0.0
    ac = ac / ac[0]
    a, b = int(SR / hi), int(SR / lo)
    lag = a + int(np.argmax(ac[a:b]))
    clarity = float(ac[lag])
    if 1 <= lag < len(ac) - 1:  # parabolic refinement
        y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
        den = y0 - 2 * y1 + y2
        d = (y0 - y2) / (2 * den) if den != 0 else 0.0
        lag = lag + float(np.clip(d, -0.5, 0.5))
    hz = SR / lag
    if not np.isfinite(hz) or hz <= 0:
        return None, 0.0
    return float(hz), clarity


def fold_octaves(f0: float, target: float) -> float:
    """Octave-shift a measurement to the octave nearest the target note, so the
    renderer never resamples by more than six semitones."""
    if not f0 or not math.isfinite(f0) or f0 <= 0:
        return target
    while f0 < target / math.sqrt(2):
        f0 *= 2
    while f0 > target * math.sqrt(2):
        f0 /= 2
    return f0


def early_energy(x: np.ndarray) -> float:
    return float(np.sum(x[: int(0.3 * SR)] ** 2))


def provenance(device: str, steps: int) -> dict:
    """Everything needed to regenerate the bank from its seeds."""
    from huggingface_hub import HfApi

    import stable_audio_3

    sa3_dir = os.path.dirname(os.path.dirname(os.path.abspath(stable_audio_3.__file__)))
    try:
        sa3_commit = subprocess.check_output(["git", "-C", sa3_dir, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sa3_commit = None
    try:
        revision = HfApi().model_info(MODEL_REPO).sha
    except Exception:
        revision = None
    with open(os.path.abspath(__file__), "rb") as f:
        script_sha = hashlib.sha256(f.read()).hexdigest()
    return {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": MODEL,
        "model_repo": MODEL_REPO,
        "model_revision": revision,
        "stable_audio_3_commit": sa3_commit,
        "torch": torch.__version__,
        "device": device,
        "steps": steps,
        "cfg_scale": CFG_SCALE,
        "duration_s": GEN_SECONDS,
        "seed_rule": "fnv1a32(id) + 7919 * k, mod 99999, for candidate k",
        "processing": {
            "sample_rate": SR, "downmix": "mean of channels", "resample": "torchaudio.functional.resample",
            "onset_db": ONSET_DB, "end_db": END_DB, "max_ms": MAX_MS, "fade_ms": FADE_MS, "peak_dbfs": -3,
        },
        "script": "tools/generate_bank.py",
        "script_sha256": script_sha,
        "reproduce": f"cd stable-audio-3 && uv run python <tesh>/tools/generate_bank.py --device {device} --steps {steps} --candidates 4",
        "note": "Seeds reproduce exactly only with the same model revision, code, torch version and device.",
    }


def record_run(lex, prov: dict) -> int:
    runs = lex.setdefault("generation_runs", [])
    key = {k: v for k, v in prov.items() if k != "date"}
    for i, run in enumerate(runs):
        if {k: v for k, v in run.items() if k != "date"} == key:
            return i
    runs.append(prov)
    return len(runs) - 1


def install(lex, r, k: int):
    meta = r["candidates"][k]
    src = os.path.join(CAND, r["id"], f"{k}.wav")
    x, _ = torchaudio.load(src)
    write_wav(os.path.join(TESH, "lexicon", r["file"]), x[0].numpy())
    r["seed"] = meta["seed"]
    r["pick"] = k
    if r["class"] == "process":
        r["f0_hz"] = meta["f0_folded_hz"]
    r["status"] = "generated"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--pick", default="", help="id=k[,id=k]: install a kept candidate, no generation")
    ap.add_argument("--verify", default="", help="id=k: regenerate one candidate and compare with the kept file")
    args = ap.parse_args()

    with open(LEX, encoding="utf-8") as f:
        lex = json.load(f)
    roots = {r["id"]: r for r in lex["roots"]}

    if args.verify:
        rid, k = args.verify.split("=")
        r, k = roots[rid], int(k)
        run = lex["generation_runs"][r["generation_run"]]
        from stable_audio_3 import StableAudioModel

        model = StableAudioModel.from_pretrained(run["model"], device=run["device"])
        sr_in = model.model.sample_rate
        audio = model.generate(prompt=r["prompt_full"], duration=run["duration_s"], steps=run["steps"],
                               cfg_scale=run["cfg_scale"], seed=r["candidates"][k]["seed"])
        x = process(audio[0].cpu(), sr_in).astype(np.float32)
        kept, _ = torchaudio.load(os.path.join(CAND, rid, f"{k}.wav"))
        kept = kept[0].numpy()
        same = len(x) == len(kept) and np.array_equal(x, kept)
        diff = float(np.max(np.abs(x[: len(kept)] - kept[: len(x)]))) if len(x) and len(kept) else float("nan")
        print(f"{rid}[{k}] seed {r['candidates'][k]['seed']}: identical={same} max_diff={diff:.3g} len={len(x)}/{len(kept)}")
        return

    if args.pick:
        for item in args.pick.split(","):
            rid, k = item.split("=")
            install(lex, roots[rid], int(k))
            print(f"{rid}: installed candidate {k}")
        with open(LEX, "w", encoding="utf-8") as f:
            f.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")
        return

    from stable_audio_3 import StableAudioModel

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = StableAudioModel.from_pretrained(MODEL, device=device)
    run = record_run(lex, provenance(device, args.steps))
    sr_in = model.model.sample_rate if hasattr(model, "model") else 44100
    only = set(filter(None, args.only.split(",")))
    suffix = lex["prompt_suffix"]

    for r in lex["roots"]:
        if only and r["id"] not in only:
            continue
        prompt = f'{r["prompt"]}, {suffix}'
        if r.get("candidates"):
            # keep what this root was generated from before, so it stays reproducible
            r.setdefault("prompt_history", []).append({
                k: r.get(k) for k in ("prompt_full", "generation_run", "candidates", "pick", "pick_method", "f0_hz", "sha256")
            })
        os.makedirs(os.path.join(CAND, r["id"]), exist_ok=True)
        for old in os.listdir(os.path.join(CAND, r["id"])):
            os.remove(os.path.join(CAND, r["id"], old))
        cands = []
        for k in range(args.candidates):
            seed = seed_for(r["id"], k)
            audio = model.generate(prompt=prompt, duration=GEN_SECONDS, steps=args.steps, cfg_scale=CFG_SCALE, seed=seed)
            x = process(audio[0].cpu(), sr_in)
            write_wav(os.path.join(CAND, r["id"], f"{k}.wav"), x)
            meta = {"seed": seed, "duration_ms": round(len(x) / SR * 1000)}
            if r["class"] == "process":
                hz, clarity = f0_estimate(x)
                target = note_hz(r["note"])
                meta["f0_raw_hz"] = round(hz, 3) if hz else None
                meta["clarity"] = round(float(clarity), 3)
                meta["f0_folded_hz"] = round(fold_octaves(hz, target), 3) if hz else target
            else:
                meta["early_energy"] = round(early_energy(x), 3)
            cands.append(meta)
            print(f'{r["id"]}[{k}] seed {seed}: {meta}', flush=True)
        r["candidates"] = cands
        r["prompt_full"] = prompt
        r["generation_run"] = run
        if r["class"] == "process":
            best = max(range(len(cands)), key=lambda k: cands[k]["clarity"])
        else:
            best = max(range(len(cands)), key=lambda k: cands[k]["early_energy"])
        install(lex, r, best)
        with open(LEX, "w", encoding="utf-8") as f:
            f.write(json.dumps(lex, ensure_ascii=False, indent=2) + "\n")
        print(f'{r["id"]}: installed candidate {best}', flush=True)


if __name__ == "__main__":
    main()
