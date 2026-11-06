"""Training data for a Tesh recognizer: random valid utterances, rendered by
the synthesizer, labelled frame by frame with what the chord channel holds
(a glyph, the opening or closing marker, the check chord, or nothing), and
played through simulated listening: speakers, rooms with early echoes,
background sound from Stable Audio, noise, codecs and sample-rate detours.

    python3 tools/recognizer_data.py render N          # N random utterances
    python3 tools/recognizer_data.py build N [shard]   # N augmented captures

Features are the decoder's chord image (90 tones, 2048-point frames every
256 samples) as uint8 dB; labels are class indices per frame. Not part of
the language: training material only.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "py"))
sys.path.insert(0, HERE)

import tesh.decode as D  # noqa: E402
import tesh.script as SC  # noqa: E402
from tesh import load_bank, parse, render  # noqa: E402
from tesh.dsp import ms  # noqa: E402
from tesh.grammar import default_lexicon  # noqa: E402
from tesh.render import _Renderer  # noqa: E402

SR = 48000
DATA = os.path.join(ROOT, "data")
RENDERED = os.path.join(DATA, "rendered")
SHARDS = os.path.join(DATA, "shards")
BACKGROUNDS = os.path.join(DATA, "backgrounds")
CLASSES = ["<none>", "<open>", "<check>", "<close>"] + list(D.SYMS)
CLASS = {c: i for i, c in enumerate(CLASSES)}
DB_RANGE = 80.0  # features: dB below the capture's loudest tone, 0 to 80, as uint8


# ---------- render ----------

def events(text: str, bank) -> list:
    """(start, end, label) in samples for everything the chord channel holds."""
    r = _Renderer(bank, default_lexicon)
    r.utterance(parse(text))
    lead = ms(SC.LEAD_S * 1000)
    spans = [(at + lead, ln, sy) for at, ln, sy in r.spans]
    slots = list(SC._slots(spans))
    out = [(c0, c0 + int(n * (1 - SC.CHORD_GUARD)), s) for c0, n, s in slots]
    start = min(c0 for c0, _, _ in slots)
    end = max(c0 + n for c0, n, _ in slots)
    hold, gap = ms(SC.MARK_HOLD_S * 1000), ms(SC.MARK_GAP_S * 1000)
    c0, held = end + ms(SC.CHECK_GAP_S * 1000), ms(SC.CHECK_HOLD_S * 1000)
    out += [(start - gap - hold, start - gap, "<open>"), (c0, c0 + held, "<check>"),
            (c0 + held + gap, c0 + held + gap + hold, "<close>")]
    return sorted(out)


_BANK = None


def _render_one(args):
    i, seed = args
    global _BANK
    if _BANK is None:
        _BANK = load_bank()
    import tesh_sampler
    text = tesh_sampler.sample(random.Random(seed))
    y = render(text, _BANK, channels=1)[0]
    np.save(os.path.join(RENDERED, f"{i:05d}.npy"), (np.clip(y, -1, 1) * 32767).astype(np.int16))
    return {"i": i, "seed": seed, "text": text, "events": events(text, _BANK), "seconds": len(y) / SR}


def render_all(n: int):
    os.makedirs(RENDERED, exist_ok=True)
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        items = pool.map(_render_one, [(i, 7_000_000 + i) for i in range(n)], chunksize=8)
    with open(os.path.join(RENDERED, "index.json"), "w") as f:
        json.dump(items, f, ensure_ascii=False)
    print(f"rendered {len(items)} utterances, {sum(x['seconds'] for x in items) / 3600:.2f} h")


# ---------- listening conditions ----------

MACBOOK = [(8000, 0), (9500, -1.5), (10000, -3.4), (10500, -0.5), (11000, -4.3), (12000, -3.2), (13000, -1.2),
           (14000, -1.2), (14500, -4.7), (15000, -13), (15500, -6.8), (16000, -8.2), (17000, -3.8), (18000, -4.7),
           (19000, -4.8), (20000, -6), (21000, -11.4), (24000, -40)]  # measured: speaker to microphone


def overload(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A small speaker driven hard: soft clipping and a little asymmetry."""
    if rng.random() < 0.6:
        return x
    peak = np.abs(x).max() + 1e-9
    y = x / peak
    drive = rng.uniform(1.5, 8)
    y = np.tanh(drive * y) / np.tanh(drive) + rng.uniform(0, 0.08) * y ** 2
    return y * peak


def speaker(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random speaker and microphone: smooth response above 4 kHz, often
    with a roll-off, a few narrow resonances and notches, and sometimes two
    speakers combing at the microphone; sometimes the measured MacBook."""
    if rng.random() < 0.5:  # two speakers, a little apart
        d = int(rng.uniform(0.00005, 0.001) * SR) + 1
        x = x + np.concatenate([np.zeros(d), x[:-d]]) * rng.uniform(0.3, 1.0)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    if rng.random() < 0.15:
        pts = MACBOOK
    else:
        fs = [4000 * 2 ** (k / 2) for k in range(0, 9)]
        pts = [(fq, float(rng.normal(0, 4))) for fq in fs]
        if rng.random() < 0.5:
            fc = rng.uniform(11000, 20000)
            pts = [(fq, g - 12 * max(0.0, np.log2(fq / fc)) * rng.uniform(1, 3)) for fq, g in pts]
    g = np.interp(np.log2(np.maximum(f, 1)), np.log2([p[0] for p in pts]), [p[1] for p in pts])
    g[f < 4000] = np.interp(np.log2(np.maximum(f[f < 4000], 1)), [np.log2(50), np.log2(4000)], [-6, pts[0][1]])
    lf = np.log2(np.maximum(f, 1))
    for _ in range(rng.integers(0, 4)):
        c, w = np.log2(rng.uniform(8000, 18000)), rng.uniform(0.02, 0.15)
        g += rng.uniform(-12, 8) * np.exp(-0.5 * ((lf - c) / w) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (g / 20), len(x))


def room(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exponential tail plus a few discrete early echoes (desk, walls)."""
    if rng.random() < 0.1:
        return x
    rt = rng.uniform(0.1, 0.6)
    dr = rng.uniform(-8, 12)
    n = int(1.5 * rt * SR)
    t = np.arange(n) / SR
    tail = rng.normal(0, 1, n) * 10 ** (-3 * t / rt)
    tail[: int(0.003 * SR)] = 0
    tail *= np.sqrt(1 / np.sum(tail ** 2) / 10 ** (dr / 10))
    ir = tail
    ir[0] += 1
    for _ in range(rng.integers(0, 5)):
        d = int(rng.uniform(0.002, 0.09) * SR)
        if d < n:
            ir[d] += rng.uniform(0.15, 0.7) * rng.choice([-1, 1])
    return signal.fftconvolve(x, ir)[: len(x)]


_BG = None


def background(n: int, rng: np.random.Generator) -> np.ndarray:
    global _BG
    if _BG is None:
        _BG = sorted(f for f in os.listdir(BACKGROUNDS) if f.endswith(".wav")) if os.path.isdir(BACKGROUNDS) else []
    k = rng.random()
    if k < 0.15 or not _BG:
        w = rng.normal(0, 1, n)
        if rng.random() < 0.5:  # pink
            F = np.fft.rfft(w)
            F[1:] /= np.sqrt(np.arange(1, len(F)))
            w = np.fft.irfft(F, n)
        return w / (np.std(w) + 1e-12)
    import wave
    out = np.zeros(n)
    at = 0
    while at < n:
        with wave.open(os.path.join(BACKGROUNDS, _BG[rng.integers(len(_BG))])) as f:
            b = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16) / 32768
        o = rng.integers(0, max(1, len(b) - SR))
        b = b[o:]
        m = min(len(b), n - at)
        out[at: at + m] = b[:m]
        at += m
    return out / (np.std(out) + 1e-12)


def beeps(n: int, rng: np.random.Generator) -> np.ndarray:
    y = np.zeros(n)
    for _ in range(rng.integers(1, 8)):
        m = int(rng.uniform(0.04, 0.3) * SR)
        a = int(rng.integers(0, max(1, n - m)))
        i = np.arange(m)
        if rng.random() < 0.5:  # random sets of chord tones: the hardest impostor
            ks = rng.choice(SC.N_TONES, rng.integers(4, 60), replace=False)
            y[a: a + m] += sum(np.sin(2 * np.pi * SC.chord_hz(int(k)) * i / SR + rng.uniform(0, 6.3)) for k in ks) * 0.036
        else:
            y[a: a + m] += 0.1 * np.sin(2 * np.pi * rng.uniform(6000, 18000) * i / SR)
    return y


def codec(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    rate = int(rng.choice([64, 96, 128, 192]))
    lib = ["-c:a", "libmp3lame"] if rng.random() < 0.6 else ["-c:a", "libopus"]
    ext = "mp3" if lib[1] == "libmp3lame" else "opus"
    with tempfile.TemporaryDirectory() as d:
        src, enc, back = (os.path.join(d, n) for n in ("a.wav", f"b.{ext}", "c.wav"))
        import wave
        with wave.open(src, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, *lib, "-b:a", f"{rate}k", enc], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", enc, "-ar", str(SR), "-ac", "1", back], check=True)
        with wave.open(back) as w:
            y = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768
    y = y[: len(x)]
    return np.pad(y, (0, len(x) - len(y)))


# ---------- captures ----------

_INDEX = None


def capture(rng: np.random.Generator):
    """One training capture: audio and its events (label spans in samples)."""
    global _INDEX
    if _INDEX is None:
        _INDEX = json.load(open(os.path.join(RENDERED, "index.json")))
    parts, evs, at = [], [], int(rng.uniform(0.05, 0.8) * SR)
    parts.append(np.zeros(at))
    if rng.random() >= 0.08:  # otherwise noise only: nothing to find
        for _ in range(int(rng.choice([1, 1, 1, 2, 2, 3]))):
            it = _INDEX[rng.integers(len(_INDEX))]
            y = np.load(os.path.join(RENDERED, f"{it['i']:05d}.npy")).astype(np.float64) / 32767
            y *= 10 ** (rng.uniform(-12, 0) / 20)
            evs += [(a + at, e + at, lab) for a, e, lab in it["events"]]
            parts.append(y)
            at += len(y)
            g = int(rng.choice([rng.uniform(0.0, 0.3), rng.uniform(0.3, 2.0)]) * SR)
            parts.append(np.zeros(g))
            at += g
    parts.append(np.zeros(int(rng.uniform(0.1, 0.8) * SR)))
    x = np.concatenate(parts)
    if len(x) < 2 * SR:
        x = np.pad(x, (0, 2 * SR - len(x)))
    x = room(speaker(overload(x, rng), rng), rng)
    p = np.sqrt(np.mean(x ** 2)) + 1e-9
    snr = rng.uniform(-5, 30)
    x = x + background(len(x), rng) * p / 10 ** (snr / 20)
    if rng.random() < 0.2:
        x = x + beeps(len(x), rng) * p * rng.uniform(0.3, 3)
    if rng.random() < 0.5:  # a 44.1 kHz device on the way
        x = signal.resample_poly(signal.resample_poly(x, 147, 160), 160, 147)[: len(x)]
    x = x / (np.abs(x).max() + 1e-9) * 10 ** (rng.uniform(-20, -1) / 20)
    if rng.random() < 0.15:
        x = codec(x, rng)
    x = x + rng.normal(0, 10 ** (rng.uniform(-90, -70) / 20), len(x))  # the microphone's own floor
    return x, evs


def features(x: np.ndarray) -> np.ndarray:
    """uint8 dB below the loudest tone of the capture, [frames, 90]."""
    img = D.chord_image(x)
    v = np.clip(img - img.max() + DB_RANGE, 0, DB_RANGE)
    return np.round(v * (255 / DB_RANGE)).astype(np.uint8).T


def labels(evs, n_frames: int) -> np.ndarray:
    """Class per frame: what sounds at the frame's centre."""
    lab = np.zeros(n_frames, np.int16)
    centre = np.arange(n_frames) * D.C_HOP + D.C_FFT // 2
    for a, e, s in evs:
        lab[(centre >= a) & (centre < e)] = CLASS[s]
    return lab


def _build_one(seed: int):
    rng = np.random.default_rng(seed)
    x, evs = capture(rng)
    f = features(x)
    return f, labels(evs, len(f)), [s for _, _, s in sorted(evs)]


def build(n: int, shard: int, per_shard: int = 500):
    os.makedirs(SHARDS, exist_ok=True)
    seeds = list(range(9_000_000 + shard * 1_000_000, 9_000_000 + shard * 1_000_000 + n))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        for s0 in range(0, n, per_shard):
            out = pool.map(_build_one, seeds[s0: s0 + per_shard], chunksize=4)
            feats = np.concatenate([o[0] for o in out])
            labs = np.concatenate([o[1] for o in out])
            lens = np.array([len(o[0]) for o in out])
            stem = os.path.join(SHARDS, f"s{shard:02d}-{s0 // per_shard:03d}")
            # plain arrays, so training can map them from disk instead of memory
            np.save(stem + ".feats.npy", feats)
            np.save(stem + ".labels.npy", labs)
            np.save(stem + ".lens.npy", lens)
            with open(stem + ".seqs.json", "w") as f:
                json.dump(["".join(o[2]) for o in out], f, ensure_ascii=False)
            print(stem, feats.shape, flush=True)
    with open(os.path.join(SHARDS, "classes.json"), "w") as f:
        json.dump(CLASSES, f, ensure_ascii=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "render":
        render_all(int(sys.argv[2]))
    elif cmd == "build":
        build(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
