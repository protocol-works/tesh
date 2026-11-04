"""Renders Tesh examples for publication: stereo MP3 plus a spectrogram mask
PNG per example, and a manifest.

    python3 tools/render_examples.py examples.json <assets-dir> <manifest.json>

examples.json: [{"id": "attention", "text": "<tesh>", "gloss": "..."}, ...]
Needs ffmpeg with libmp3lame. The spectrogram is computed from the lossless
render (log frequency, 60 Hz to 20 kHz), so the script (250 Hz to 16 kHz) is exact.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))

import numpy as np  # noqa: E402

from tesh import SR, encode_wav, format, load_bank, parse, render  # noqa: E402
from tesh.spectrogram import spectrogram, write_png_mask  # noqa: E402

PX_PER_SECOND = 240
HEIGHT = 320


def main(spec_path: str, out_dir: str, manifest_path: str):
    with open(spec_path, encoding="utf-8") as f:
        examples = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    bank = load_bank()
    manifest = []
    for ex in examples:
        ir = parse(ex["text"])
        stereo = render(ir, bank)
        mono = (stereo[0].astype(np.float64) + stereo[1]) * np.sqrt(0.5)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(encode_wav(stereo, SR))
        mp3 = os.path.join(out_dir, f'{ex["id"]}.mp3')
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp.name, "-codec:a", "libmp3lame",
                        "-b:a", "320k", "-cutoff", "19500", mp3], check=True)
        os.unlink(tmp.name)
        img = spectrogram(mono, SR, hop=SR // PX_PER_SECOND, height=HEIGHT, floor_db=-80)
        write_png_mask(os.path.join(out_dir, f'{ex["id"]}.png'), img)
        manifest.append({
            "id": ex["id"],
            "sym": format(ir, "sym"),
            "word": format(ir, "word"),
            "gloss": ex.get("gloss", ""),
            "seconds": round(len(mono) / SR, 3),
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
        })
        print(ex["id"], manifest[-1]["seconds"], "s")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
