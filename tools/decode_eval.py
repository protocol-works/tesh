"""Round trip: Tesh text -> audio -> decoder -> Tesh text.

    python3 tools/decode_eval.py [--degrade clean,noise20,mp3_128,opus_96] [--corpus vectors,news,multilingual]

Compares the decoded symbol form with the source text, exactly. Also reports
glyph accuracy (edit-distance alignment against the
renderer's own spans). Writes analysis/decode/results.json.
"""
from __future__ import annotations

import argparse, difflib, json, os, subprocess, sys, tempfile
import numpy as np

TESH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TESH, "py"))
from tesh import load_bank, parse, format  # noqa: E402
from tesh.render import _Renderer, render  # noqa: E402
from tesh.grammar import CONTENT, default_lexicon, grammar  # noqa: E402
from tesh.decode import decode  # noqa: E402
from tesh.wav import encode_wav, decode_wav  # noqa: E402

SR = 48000


def visible(ir) -> str:
    """The symbol form the script can carry."""
    ir = json.loads(json.dumps(ir))
    sents = ir["sentences"]
    clauses = []
    for si, s in enumerate(sents):
        for ci, c in enumerate(s["clauses"]):
            c = dict(c)
            c["participants"] = [p for p in c["participants"] if p["ref"][0] != CONTENT["id"]]
            if si > 0 and ci == 0:
                c["link"] = "seq"
            clauses.append(c)
    return format({"tesh": ir["tesh"], "lexicon": ir["lexicon"], "sentences": [{"mood": "state", "clauses": clauses}]}, "sym")


ROOMS = {"room_near": (0.2, 6), "room": (0.3, 0), "room_far": (0.4, -6)}  # (reverberation s, direct to echo dB)


def room(y: np.ndarray, rt: float, dr_db: float, rng) -> np.ndarray:
    n = int(1.5 * rt * SR)
    t = np.arange(n) / SR
    tail = rng.normal(0, 1, n) * 10 ** (-3 * t / rt)
    tail[: int(0.003 * SR)] = 0
    tail *= np.sqrt(1 / np.sum(tail ** 2) / 10 ** (dr_db / 10))
    ir = tail
    ir[0] += 1
    from scipy import signal
    return signal.fftconvolve(y, ir)[: len(y)]


def degrade(y: np.ndarray, kind: str, seed: int = 7) -> np.ndarray:
    if kind == "clean":
        return y
    if kind in ROOMS:
        return room(y, *ROOMS[kind], np.random.default_rng(seed))
    if kind.startswith("noise"):
        snr = float(kind[5:])
        rng = np.random.default_rng(7)
        p = float(np.mean(y ** 2))
        return y + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(y))
    codec, rate = kind.split("_")
    with tempfile.TemporaryDirectory() as d:
        src, enc, back = os.path.join(d, "a.wav"), os.path.join(d, "a." + ("mp3" if codec == "mp3" else "ogg")), os.path.join(d, "b.wav")
        with open(src, "wb") as f:
            f.write(encode_wav([y.astype(np.float32)], SR))
        lib = ["-codec:a", "libmp3lame"] if codec == "mp3" else ["-codec:a", "libopus"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, *lib, "-b:a", f"{rate}k", enc], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", enc, "-ar", str(SR), "-ac", "1", back], check=True)
        with open(back, "rb") as f:
            _, ch = decode_wav(f.read())
    out = ch[0].astype(np.float64)
    return out[: len(y)] if len(out) >= len(y) else np.concatenate([out, np.zeros(len(y) - len(out))])


def corpus(names):
    texts = []
    if "vectors" in names:
        texts += [l.strip() for l in open(os.path.join(TESH, "vectors", "cases.txt")) if l.strip()]
    for n, path in (("news", "scratch/news"), ("multilingual", "analysis/multilingual")):
        if n in names and os.path.isdir(os.path.join(TESH, path)):
            for fn in sorted(os.listdir(os.path.join(TESH, path))):
                if fn.endswith(".out.json"):
                    for it in json.load(open(os.path.join(TESH, path, fn))):
                        texts.append(it["symbol"])
    return list(dict.fromkeys(texts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degrade", default="clean")
    ap.add_argument("--corpus", default="vectors")
    ap.add_argument("--reader", default="deterministic", choices=["deterministic", "network"])
    args = ap.parse_args()
    if args.reader == "network":
        from tesh.recognizer import recognize_all

        def read(x):
            found = recognize_all(x)
            return found[0] if found else {"symbol": "", "glyphs": []}
    else:
        read = decode
    bank = load_bank()
    texts = corpus(args.corpus.split(","))
    rows, summary = [], {}
    for kind in args.degrade.split(","):
        exact = glyph_ok = glyph_tot = 0
        for k, text in enumerate(texts):
            ir = parse(text)
            y = render(ir, bank, channels=1)[0].astype(np.float64)
            r = _Renderer(bank, default_lexicon)
            r.utterance(ir)
            truth = [s for _, _, syms in r.spans for s in syms if s]
            d = read(degrade(y, kind, seed=7 + k))
            want = format(ir, "sym")
            ok = d["symbol"] == want
            exact += ok
            sm = difflib.SequenceMatcher(a=truth, b=d["glyphs"], autojunk=False)
            glyph_ok += sum(b.size for b in sm.get_matching_blocks())
            glyph_tot += len(truth)
            rows.append({"degrade": kind, "text": text, "want": want, "got": d["symbol"], "ok": ok})
        summary[kind] = {"utterances": len(texts), "exact": exact, "glyph_accuracy": round(glyph_ok / glyph_tot, 3)}
        print(f"{kind:10s} exact {exact}/{len(texts)}  glyphs {glyph_ok}/{glyph_tot} ({glyph_ok / glyph_tot:.1%})", flush=True)
    os.makedirs(os.path.join(TESH, "analysis", "decode"), exist_ok=True)
    name = "results.json" if args.reader == "deterministic" else f"results-{args.reader}.json"
    with open(os.path.join(TESH, "analysis", "decode", name), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
