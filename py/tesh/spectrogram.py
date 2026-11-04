"""Spectrogram PNG, numpy only. Log frequency, so the Tesh script layer
(250 Hz to 16 kHz, six octaves) reads with the same proportions as the font."""
from __future__ import annotations

import struct
import zlib

import numpy as np


def spectrogram(x: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 128,
                f_min: float = 60.0, f_max: float = 20000.0, height: int = 480,
                floor_db: float = -90.0) -> np.ndarray:
    """Returns an image array [height, frames] in 0..1, low frequencies at the bottom."""
    x = np.asarray(x, dtype=np.float64)
    win = np.hanning(n_fft)
    frames = max(1, 1 + (len(x) - n_fft) // hop)
    pad = np.concatenate([x, np.zeros(n_fft)])
    spec = np.empty((n_fft // 2 + 1, frames))
    for t in range(frames):
        seg = pad[t * hop: t * hop + n_fft] * win
        spec[:, t] = np.abs(np.fft.rfft(seg))
    db = 20 * np.log10(spec / (spec.max() or 1) + 1e-12)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    rows = np.geomspace(f_min, f_max, height)
    img = np.empty((height, frames))
    for t in range(frames):
        img[:, t] = np.interp(rows, freqs, db[:, t])
    img = np.clip((img - floor_db) / -floor_db, 0, 1)
    return img[::-1]


def write_png(path: str, img: np.ndarray) -> None:
    """Grayscale PNG from an array in 0..1."""
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    h, w = a.shape
    raw = b"".join(b"\x00" + a[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def write_png_mask(path: str, img: np.ndarray, gamma: float = 0.8) -> None:
    """White PNG whose alpha is the intensity, for use as a CSS mask so the
    spectrogram takes the page's foreground color in any theme."""
    a = (np.clip(img, 0, 1) ** gamma * 255).astype(np.uint8)
    h, w = a.shape
    rows = []
    for r in range(h):
        px = np.empty(2 * w, dtype=np.uint8)
        px[0::2] = 255
        px[1::2] = a[r]
        rows.append(b"\x00" + px.tobytes())

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 4, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)
