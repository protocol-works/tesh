"""Minimal WAV codec. Writes 32-bit float; reads 16/24-bit PCM and 32-bit float."""
from __future__ import annotations

import struct
from typing import List, Tuple

import numpy as np


def encode_wav(channels: List[np.ndarray], sample_rate: int) -> bytes:
    data = np.stack([np.asarray(c, dtype=np.float32) for c in channels], axis=1).astype("<f4").tobytes()
    nch = len(channels)
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 3, nch, sample_rate, sample_rate * nch * 4, nch * 4, 32)
    header += b"data" + struct.pack("<I", len(data))
    return header + data


def decode_wav(b: bytes) -> Tuple[int, List[np.ndarray]]:
    if b[0:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    o = 12
    fmt = None
    while o + 8 <= len(b):
        cid = b[o:o + 4]
        size = struct.unpack("<I", b[o + 4:o + 8])[0]
        body = o + 8
        if cid == b"fmt ":
            fmt_code, nch, sr = struct.unpack("<HHI", b[body:body + 8])
            bits = struct.unpack("<H", b[body + 14:body + 16])[0]
            if fmt_code == 0xFFFE:
                fmt_code = struct.unpack("<H", b[body + 24:body + 26])[0]
            fmt = (fmt_code, nch, sr, bits)
        elif cid == b"data":
            if fmt is None:
                raise ValueError("WAV data before fmt")
            code, nch, sr, bits = fmt
            raw = b[body:body + size]
            if code == 3 and bits == 32:
                a = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            elif code == 1 and bits == 16:
                a = (np.frombuffer(raw, dtype="<i2") / 32768).astype(np.float32)
            elif code == 1 and bits == 24:
                u = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
                v = u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16)
                v = np.where(v & 0x800000, v - 0x1000000, v)
                a = (v / 8388608).astype(np.float32)
            else:
                raise ValueError(f"unsupported WAV format {code}/{bits}")
            n = len(a) // nch
            a = a[: n * nch].reshape(n, nch)
            return sr, [a[:, c].copy() for c in range(nch)]
        o = body + size + (size % 2)
    raise ValueError("WAV has no data chunk")


def to_mono(channels: List[np.ndarray]) -> np.ndarray:
    if len(channels) == 1:
        return channels[0]
    s = np.zeros(len(channels[0]), dtype=np.float64)
    for ch in channels:
        s = s + ch.astype(np.float64)
    return (s / len(channels)).astype(np.float32)
