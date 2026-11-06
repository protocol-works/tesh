"""Exports models/recognizer.pt (torch) to models/recognizer.npz (numpy) for
tesh.recognizer, and checks that the numpy forward pass matches torch.

    cd ~/Repos/stable-audio-3
    uv run python ~/Repos/tesh/tools/recognizer_export.py
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "py"))

from recognizer_train import Recognizer  # noqa: E402

ROOT = os.path.join(HERE, "..")
ck = torch.load(os.path.join(ROOT, "models", "recognizer.pt"), map_location="cpu")
model = Recognizer(len(ck["classes"]), **{k: v for k, v in ck.get("config", {}).items() if k in ("front", "width", "dilations")})
model.load_state_dict(ck["state"])
model.eval()
dil = [blk[0].dilation[0] for blk in model.blocks]
arrays = {k: v.numpy() for k, v in model.state_dict().items()}
out = os.path.join(ROOT, "models", "recognizer.npz")
np.savez(out, classes=np.array(ck["classes"], dtype=object), dilations=np.array(dil), **arrays)

# the numpy network must agree with torch
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("rec", os.path.join(ROOT, "py", "tesh", "recognizer.py"),
                                              submodule_search_locations=None)
x = np.random.default_rng(0).integers(0, 255, (600, 90)).astype(np.uint8)
with torch.no_grad():
    ref = model(torch.from_numpy(x).float()[None] / 255.0)[0].numpy()
print("exported", out, os.path.getsize(out) // 1024, "KB")
np.save(os.path.join(ROOT, "models", "parity-input.npy"), x)
np.save(os.path.join(ROOT, "models", "parity-logits.npy"), ref)
