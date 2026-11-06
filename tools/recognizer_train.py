"""Trains a small Tesh recognizer: for every frame of the chord image, which
glyph, marker or check chord sounds, or nothing. The grammar search and the
check chord then read Tesh from these probabilities (tesh.recognizer).
Runs in an environment with torch (the stable-audio-3 checkout's):

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/recognizer_train.py [--steps 6000]

Reads data/shards/*.npz (tools/recognizer_data.py build); the last shard of
series s01 is held out. Writes models/recognizer.pt and a training log.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SHARDS = os.path.join(ROOT, "data", "shards")
OUT = os.path.join(ROOT, "models")
N_TONES = 90


LARGE = {"front": 32, "width": 256, "dilations": [1, 2, 4, 8, 16, 32, 64] * 2}


class Recognizer(nn.Module):
    """Chord image [B, T, 90] (uint8 dB) to class logits [B, T, C]."""

    def __init__(self, n_classes: int, front: int = 16, width: int = 128,
                 dilations=(1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32)):
        super().__init__()
        # tones and their neighbours, over a few frames
        self.front = nn.Sequential(
            nn.Conv2d(1, front, (5, 3), padding=(2, 1)), nn.GELU(),
            nn.Conv2d(front, front, (5, 3), padding=(2, 1), stride=(2, 1)), nn.GELU(),
        )
        self.proj = nn.Conv1d(front * (N_TONES // 2), width, 1)
        self.blocks = nn.ModuleList()
        for d in dilations:
            self.blocks.append(nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GroupNorm(8, width), nn.GELU(),
                nn.Conv1d(width, width, 1)))
        self.head = nn.Conv1d(width, n_classes, 1)

    def forward(self, x):  # x: [B, T, 90] float in 0..1
        b, t, f = x.shape
        h = self.front(x.transpose(1, 2).unsqueeze(1))  # [B, front, 45, T]
        h = self.proj(h.reshape(b, -1, t))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).transpose(1, 2)


class Shards:
    """Shards mapped from disk: (feats, labels, lens, starts) each."""

    def __init__(self, stems):
        self.s = []
        for st in stems:
            lens = np.load(st + ".lens.npy")
            self.s.append((np.load(st + ".feats.npy", mmap_mode="r"), np.load(st + ".labels.npy", mmap_mode="r"),
                           lens, np.concatenate([[0], np.cumsum(lens)[:-1]])))

    def frames(self):
        return sum(int(x[2].sum()) for x in self.s)

    def label_counts(self, n_classes):
        c = np.zeros(n_classes)
        for _, lab, _, _ in self.s:
            c += np.bincount(np.asarray(lab[::7]), minlength=n_classes)
        return c


def batches(data: Shards, bs, crop, rng):
    while True:
        X = np.zeros((bs, crop, N_TONES), np.uint8)
        Y = np.full((bs, crop), -100, np.int64)
        for k in range(bs):
            feats, labs, lens, starts = data.s[rng.integers(len(data.s))]
            i = rng.integers(len(lens))
            n = lens[i]
            o = rng.integers(0, max(1, n - crop))
            m = min(crop, n - o)
            X[k, :m] = feats[starts[i] + o: starts[i] + o + m]
            Y[k, :m] = labs[starts[i] + o: starts[i] + o + m]
        yield torch.from_numpy(X).float() / 255.0, torch.from_numpy(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--large", action="store_true")
    args = ap.parse_args()
    classes = json.load(open(os.path.join(SHARDS, "classes.json")))
    stems = sorted(p[: -len(".lens.npy")] for p in glob.glob(os.path.join(SHARDS, "*.lens.npy")))
    held = [p for p in stems if os.path.basename(p).startswith("s01")]
    train = Shards([p for p in stems if p not in held])
    val = Shards(held)
    print(f"train shards {len(train.s)} ({train.frames() / 187.5 / 3600:.1f} h), held-out {len(val.s)}, classes {len(classes)}", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    config = LARGE if args.large else {"front": 16, "width": 128, "dilations": [1, 2, 4, 8, 16, 32] * 2}
    model = Recognizer(len(classes), **config).to(device)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    # <none> dominates; weight it down so glyph frames matter
    counts = train.label_counts(len(classes)) + 1
    w = (counts.sum() / counts) ** 0.3
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    rng = np.random.default_rng(0)
    gen = batches(train, args.bs, args.crop, rng)
    vgen = batches(val, 64, args.crop, np.random.default_rng(1))
    vX, vY = next(vgen)
    log = []
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    for step in range(1, args.steps + 1):
        X, Y = next(gen)
        X, Y = X.to(device), Y.to(device)
        X = X * (1 + 0.1 * torch.randn(X.shape[0], 1, 1, device=device))  # level jitter
        loss = F.cross_entropy(model(X).reshape(-1, len(classes)), Y.reshape(-1), weight=w, ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                p = model(vX.to(device)).argmax(-1).cpu()
            model.train()
            m = vY != -100
            g = m & (vY >= 4)  # glyph frames
            acc, gacc = float((p[m] == vY[m]).float().mean()), float((p[g] == vY[g]).float().mean())
            log.append({"step": step, "loss": float(loss), "frame_acc": acc, "glyph_frame_acc": gacc})
            print(f"step {step:5d} loss {float(loss):.3f} held-out frame acc {acc:.3f} glyph frames {gacc:.3f} ({time.time() - t0:.0f}s)", flush=True)
            torch.save({"state": model.state_dict(), "classes": classes, "config": config}, os.path.join(OUT, "recognizer.pt"))
    with open(os.path.join(OUT, "recognizer-log.json"), "w") as f:
        json.dump({"args": vars(args), "log": log}, f, indent=1)


if __name__ == "__main__":
    main()
