"""Writes the recognizer for browsers: models/recognizer.npz to a JSON
manifest and half-precision weights, read by js/src/recognizer.ts.

    python3 tools/recognizer_export_web.py <out-dir>   # writes recognizer.json, recognizer.bin
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
z = np.load(os.path.join(ROOT, "models", "recognizer.npz"), allow_pickle=True)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
tensors, parts, offset = {}, [], 0
for k in z.files:
    if k in ("classes", "dilations") or k.endswith("num_batches_tracked"):
        continue
    a = z[k].astype(np.float16).ravel()
    tensors[k] = {"shape": list(z[k].shape), "offset": offset, "length": int(a.size)}
    parts.append(a)
    offset += a.size
blob = np.concatenate(parts)
blob.tofile(os.path.join(out, "recognizer.bin"))
with open(os.path.join(out, "recognizer.json"), "w") as f:
    json.dump({"classes": [str(c) for c in z["classes"]], "dilations": [int(d) for d in z["dilations"]],
               "tensors": tensors}, f, ensure_ascii=False)
print(f"wrote {out}/recognizer.bin ({blob.nbytes / 1e6:.1f} MB) and recognizer.json")
