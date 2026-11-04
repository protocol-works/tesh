"""Exports the installed root bank for publication: one MP3 and one
spectrogram mask PNG per root (the stored sample as frozen in the bank, with
its engraved or painted glyph, before any grammar is applied), and a manifest.

    python3 tools/export_roots.py <assets-dir> <manifest.json>

Needs ffmpeg with libmp3lame. Spectrograms are computed from the lossless
sample (log frequency, 60 Hz to 20 kHz), at the scale of render_examples.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

TESH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TESH, "py"))

import numpy as np  # noqa: E402

from tesh import SR  # noqa: E402
from tesh.spectrogram import spectrogram, write_png_mask  # noqa: E402

PX_PER_SECOND = 240
HEIGHT = 320


def read_wav(path):
    with open(path, "rb") as f:
        data = f.read()
    # 32-bit float WAV: find the data chunk
    i = 12
    fmt = None
    while i < len(data):
        cid, size = data[i:i + 4], int.from_bytes(data[i + 4:i + 8], "little")
        if cid == b"fmt ":
            fmt = int.from_bytes(data[i + 8:i + 10], "little")
        if cid == b"data":
            raw = data[i + 8:i + 8 + size]
            return np.frombuffer(raw, "<f4" if fmt == 3 else "<i2").astype(np.float64) / (1 if fmt == 3 else 32768)
        i += 8 + size + (size & 1)
    raise ValueError(path)


def main(out_dir, manifest_path):
    with open(os.path.join(TESH, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    for r in lex["roots"]:
        src = os.path.join(TESH, "lexicon", r["file"])
        x = read_wav(src)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-codec:a", "libmp3lame",
                        "-b:a", "256k", "-cutoff", "19500", os.path.join(out_dir, f'{r["id"]}.mp3')], check=True)
        img = spectrogram(x, SR, hop=SR // PX_PER_SECOND, height=HEIGHT, floor_db=-80)
        write_png_mask(os.path.join(out_dir, f'{r["id"]}.png'), img)
        manifest.append({
            "id": r["id"], "sym": r["sym"], "class": r["class"], "note": r.get("note"),
            "gloss": ", ".join(r["gloss"]), "glyph_method": r.get("glyph_method"),
            "seconds": round(len(x) / SR, 3),
        })
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(len(manifest), "roots")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
