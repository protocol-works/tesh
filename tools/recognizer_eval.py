"""Compares the deterministic decoder with the network readers on simulated
listening (scratch/decode/envelope_eval.py) and on real recordings.

    python3 tools/recognizer_eval.py [--real DIR] [--sim]

A real recording is a WAV plus a plan JSON (the utterances played, in
order); success is the exact list of utterances read, nothing more.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "py"))
sys.path.insert(0, os.path.join(ROOT, "scratch", "decode"))

import tesh.decode as D  # noqa: E402
import tesh.recognizer as R  # noqa: E402

def combined(x):
    """Both readers; per utterance, the one the check chord confirms (the
    network if both or neither are confirmed)."""
    net, det = R.recognize_all(x, iou_weight=0.0), D.decode_all(x)
    if len(net) != len(det):
        return net if len(net) >= len(det) else det
    return [d if (d["checked"] and not n["checked"]) else n for n, d in zip(net, det)]


READERS = {
    "deterministic": lambda x: D.decode_all(x),
    "network": lambda x: R.recognize_all(x, iou_weight=0.0),
    "network + overlap": lambda x: R.recognize_all(x, iou_weight=1.0),
    "combined": combined,
}


def wav(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768


def real(directory):
    sessions = [("session.wav", "plan.json"), ("session2.wav", "plan2.json")]
    for name, read in READERS.items():
        exact = total = extra = 0
        for w, p in sessions:
            if not os.path.exists(os.path.join(directory, w)):
                continue
            want = [q["text"] for q in json.load(open(os.path.join(directory, p)))]
            got = [d["symbol"] for d in read(wav(os.path.join(directory, w)))]
            m = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
            exact += sum(b.size for b in m.get_matching_blocks())
            total += len(want)
            extra += max(0, len(got) - len(want))
        print(f"real  {name:18} exact {exact}/{total}, readings beyond those played {extra}", flush=True)


def sim():
    import envelope_eval as E
    cases = E.cases(np.random.default_rng(11))
    for name, read in READERS.items():
        line = []
        for k, v in cases.items():
            ok = sum([d["glyphs"] for d in read(x)] == tr for x, tr in v)
            line.append(f"{k} {ok}/{len(v)}")
        print(f"sim   {name:18} " + "  ".join(line), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real")
    ap.add_argument("--sim", action="store_true")
    a = ap.parse_args()
    if a.real:
        real(a.real)
    if a.sim:
        sim()
