"""Generates background sound for training a Tesh recognizer: the rooms a
listener actually hears (people talking, streets, music, machines), so a
model learns to read Tesh through them. Runs inside a stable-audio-3
checkout's environment:

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/gen_backgrounds.py [--seeds 6] [--seconds 30]

Writes data/backgrounds/<kind>-<seed>.wav (48 kHz mono, 16-bit) and a
manifest. Not part of the language: training material only.
"""
from __future__ import annotations

import argparse
import json
import os
import wave

import numpy as np
import torch
import torchaudio

KINDS = {
    "cafe": "busy cafe, many people talking, cups and plates clinking, background chatter",
    "office": "open plan office, people talking quietly, keyboards typing, phone ringing far away",
    "conversation": "two people having a conversation in a room, close microphone",
    "crowd": "large crowd talking in a hall, reverberant murmur",
    "restaurant": "restaurant dinner noise, cutlery, laughter, people talking",
    "children": "children playing and shouting in a playground",
    "street": "city street, cars passing, footsteps, distant horns",
    "traffic": "heavy traffic on a highway, engines and tyres",
    "train": "inside a moving train, rumble, announcements far away",
    "tv": "television playing in the next room, voices and music",
    "radio": "radio talk show playing on a small speaker",
    "pop music": "pop music playing on a laptop speaker",
    "electronic music": "electronic dance music with bright hi-hats and synths",
    "piano": "solo piano music in a living room",
    "jazz": "jazz band in a small club, cymbals and saxophone",
    "orchestra": "orchestral music, strings and brass, concert hall",
    "kitchen": "kitchen, dishes washing, water running, pans clattering",
    "keyboard": "fast typing on a mechanical keyboard, close up",
    "mouse clicks": "computer mouse clicking and desk sounds",
    "keys jingling": "keys jingling and coins rattling in a pocket",
    "paper": "paper rustling, pages turning, plastic bag crinkling",
    "fan": "desk fan and air conditioning hum, steady noise",
    "laptop fan": "laptop cooling fan spinning fast, high whine",
    "fridge": "refrigerator hum and electrical buzz in a quiet kitchen",
    "rain": "heavy rain on a window, drops and wind",
    "wind": "strong wind outside, gusts against a house",
    "birds": "birds chirping loudly in a garden in the morning",
    "insects": "cicadas and crickets buzzing at night, high pitched",
    "dog": "dog barking in the house, footsteps",
    "phone": "mobile phone ringing and notification sounds",
    "construction": "construction site, drilling, hammering, power tools",
    "vacuum": "vacuum cleaner running in a room",
    "applause": "audience applause and cheering",
    "footsteps": "footsteps on a wooden floor, doors opening and closing",
    "water": "water fountain and splashing",
    "shower": "shower running in a bathroom, hiss of water",
    "sizzle": "food sizzling in a frying pan, oil crackling",
    "whispering": "people whispering, sibilant speech, shh sounds",
    "video call": "video call with several people talking through laptop speakers",
    "arcade": "electronic beeps, game sounds and alarms in an arcade",
}

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "backgrounds")
SR = 48000


def write_wav(path: str, x: np.ndarray):
    y = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((y * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()
    from stable_audio_3 import StableAudioModel

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = StableAudioModel.from_pretrained("small-sfx", device=device)
    os.makedirs(OUT, exist_ok=True)
    manifest = []
    for kind, prompt in KINDS.items():
        for k in range(args.seeds):
            seed = 1000 + k
            name = f"{kind.replace(' ', '-')}-{k}.wav"
            path = os.path.join(OUT, name)
            if not os.path.exists(path):
                audio = model.generate(prompt=prompt, duration=args.seconds, steps=args.steps, cfg_scale=1.0, seed=seed)
                a = audio[0].float().cpu()
                sr_in = round(a.shape[-1] / args.seconds)
                m = a.mean(0, keepdim=True)
                m = torchaudio.functional.resample(m, sr_in, SR)[0].numpy()
                m = m / (np.abs(m).max() + 1e-9) * 0.7
                write_wav(path, m)
            manifest.append({"file": name, "kind": kind, "prompt": prompt, "seed": seed})
        print(kind, flush=True)
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump({"model": "stabilityai/stable-audio-3-small-sfx", "steps": args.steps, "items": manifest}, f, indent=1)


if __name__ == "__main__":
    main()
