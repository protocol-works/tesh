"""Side experiment: the root prompts written in Gowith (Andy Ayrey, CC0), the
relational notation Tesh's grammar is adapted from. Each prompt is one Gowith
clause, PROCESS-CURRENT: PARTICIPANT-GOWITH, ..., with the sound itself as a
participant. Same seeds, shared suffix, processing and default pick as
tools/generate_bank.py. Nothing is installed.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/gowith_bank.py

Writes analysis/gowith/candidates/<id>/<k>.wav, picks/<id>.wav,
vocabulary-gowith.wav (picks) and vocabulary-current.wav (the installed
bank before inscription, lexicon/roots_base), and prompts.json.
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

TESH = os.path.dirname(HERE)
OUT = os.path.join(TESH, "analysis", "gowith")

GOWITH = {
    "relate": "Relate-hold: call-between-answer, sound-through, dark-water-among.",
    "observe": "Attend-hold: sound-through, distance-toward, stillness-among.",
    "think": "Model-go: sound-through, pattern-toward, pulse-with.",
    "speak": "Say-settle: sound-lead, breath-from, listener-toward.",
    "listen": "Hear-go: sound-across, hollow-through, silence-among.",
    "make": "Form-settle: sound-lead, matter-from, shape-toward.",
    "move": "Travel-go: sound-with, low-from, high-toward.",
    "rest": "Pause-hold: sound-through, calm-among.",
    "open": "Open-bud: sound-through, space-toward, light-for.",
    "close": "Seal-settle: sound-through, space-across, quiet-toward.",
    "grow": "Increase-go: sound-through, many-voices-with, size-toward.",
    "break": "Divide-settle: sound-across, crack-through, fragments-toward.",
    "remain": "Persist-hold: sound-through, one-pitch-as, time-around.",
    "light": "Signal-go: light-as, sound-through, eye-toward, height-among.",
    "water": "Flow-go: water-lead, sound-through, ground-across.",
    "ground": "Support-hold: ground-as, sound-through, weight-against.",
    "pattern": "Repeat-hold: pattern-as, structure-through, clicks-with.",
    "body": "Contain-hold: body-as, vessel-through, breath-with, device-among.",
    "time": "Pass-go: time-as, duration-through, sound-with.",
    "other": "Differ-hold: other-lead, mi-across, distance-among, sound-through.",
}


def main():
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    suffix = lex["prompt_suffix"]
    from stable_audio_3 import StableAudioModel

    model = StableAudioModel.from_pretrained(gb.MODEL, device="mps")
    sr_in = model.model.sample_rate
    os.makedirs(os.path.join(OUT, "picks"), exist_ok=True)
    record = {"suffix": suffix, "roots": {}}
    gap = np.zeros(int(0.3 * gb.SR))
    roll, roll_cur = [], []
    for r in lex["roots"]:
        prompt = f'{GOWITH[r["id"]]} {suffix}'
        d = os.path.join(OUT, "candidates", r["id"])
        os.makedirs(d, exist_ok=True)
        cands, xs = [], []
        for k in range(4):
            seed = gb.seed_for(r["id"], k)
            a = model.generate(prompt=prompt, duration=gb.GEN_SECONDS, steps=8, cfg_scale=gb.CFG_SCALE, seed=seed)
            x = gb.process(a[0].cpu(), sr_in)
            gb.write_wav(os.path.join(d, f"{k}.wav"), x)
            xs.append(x)
            m = {"seed": seed}
            if r["class"] == "process":
                m["clarity"] = round(float(gb.f0_estimate(x)[1]), 3)
            else:
                m["early_energy"] = round(gb.early_energy(x), 3)
            cands.append(m)
        key = "clarity" if r["class"] == "process" else "early_energy"
        best = max(range(4), key=lambda k: cands[k][key])
        gb.write_wav(os.path.join(OUT, "picks", f'{r["id"]}.wav'), xs[best])
        record["roots"][r["id"]] = {"sym": r["sym"], "prompt": GOWITH[r["id"]], "candidates": cands, "pick": best}
        print(r["sym"], r["id"], "pick", best, cands[best], flush=True)
        roll += [xs[best], gap]
        cur = torchaudio.load(os.path.join(TESH, "lexicon", "roots_base", f'{r["id"]}.wav'))[0][0].numpy().astype(np.float64)
        roll_cur += [cur, gap]
    gb.write_wav(os.path.join(OUT, "vocabulary-gowith.wav"), np.concatenate(roll))
    gb.write_wav(os.path.join(OUT, "vocabulary-current.wav"), np.concatenate(roll_cur))
    with open(os.path.join(OUT, "prompts.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
