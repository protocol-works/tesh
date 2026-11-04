"""DSP primitives. Mirrors js/src/dsp.ts operation for operation, in float64,
so both implementations produce the same samples. Recursive filters are plain
per-sample loops; everything else is vectorized with numpy using the same
arithmetic order."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

SR = 48000
Signal = np.ndarray


def ms(t: float) -> int:
    return int(math.floor(t / 1000 * SR + 0.5))


def zeros(n: int) -> Signal:
    return np.zeros(max(0, int(n)), dtype=np.float64)


def prng(seed: int) -> Callable[[], float]:
    """mulberry32, uint32 arithmetic."""
    state = [seed & 0xFFFFFFFF]
    M = 0xFFFFFFFF

    def imul(a: int, b: int) -> int:
        return (a * b) & M

    def nxt() -> float:
        a = (state[0] + 0x6D2B79F5) & M
        state[0] = a
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & M) ^ t
        return ((t ^ (t >> 14)) & M) / 4294967296

    return nxt


def hash32(s: str) -> int:
    h = 0x811C9DC5
    for ch in s:
        h = ((h ^ ord(ch)) * 0x01000193) & 0xFFFFFFFF
    return h


def gain(x: Signal, g: float) -> Signal:
    return x * g


def idx(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64)


def fades(x: Signal, f: int) -> Signal:
    n = len(x)
    k = min(f, n // 2)
    if k == 0:
        return x.copy()
    i = idx(n)
    env = np.ones(n)
    env[:k] = i[:k] / k
    env[n - k:] = (n - 1 - i[n - k:]) / k
    return x * env


def reverse(x: Signal) -> Signal:
    return x[::-1].copy()


def concat(*xs: Signal) -> Signal:
    return np.concatenate([np.asarray(x, dtype=np.float64) for x in xs]) if xs else zeros(0)


def mix_into(dst: Signal, src: Signal, offset: int, g: float = 1.0) -> None:
    a = max(0, offset)
    b = min(len(dst), offset + len(src))
    if b > a:
        dst[a:b] += src[a - offset:b - offset] * g


def crossfade(a: Signal, b: Signal, f: int) -> Signal:
    k = min(f, len(a), len(b))
    y = zeros(len(a) + len(b) - k)
    y[: len(a) - k] = a[: len(a) - k]
    if k:
        t = np.ones(k) if k == 1 else idx(k) / (k - 1)
        y[len(a) - k: len(a)] = a[len(a) - k:] * (1 - t) + b[:k] * t
    y[len(a):] = b[k:]
    return y


def varispeed(x: Signal, rate: Callable[[float, int], float]) -> Signal:
    n = len(x)
    xs = x.tolist()
    out = []
    p = 0.0
    while p <= n - 1:
        i = int(math.floor(p))
        f = p - i
        a = xs[i]
        b = xs[i + 1] if i + 1 < n else 0.0
        out.append(a + (b - a) * f)
        p += rate(p, n)
    return np.array(out, dtype=np.float64)


def semitones(st: float) -> float:
    return math.pow(2, st / 12)


def _biquad_coefs(kind: str, fc: float, q: float):
    w = (2 * math.pi * fc) / SR
    cw = math.cos(w)
    alpha = math.sin(w) / (2 * q)
    a0 = 1 + alpha
    if kind == "lowpass":
        return ((1 - cw) / 2 / a0, (1 - cw) / a0, (1 - cw) / 2 / a0, (-2 * cw) / a0, (1 - alpha) / a0)
    return (alpha / a0, 0.0, -alpha / a0, (-2 * cw) / a0, (1 - alpha) / a0)


def biquad(x: Signal, kind: str, fc: Callable[[int, int], float], q: float) -> Signal:
    n = len(x)
    xs = x.tolist()
    y = [0.0] * n
    x1 = x2 = y1 = y2 = 0.0
    const = getattr(fc, "const", None)
    coefs = _biquad_coefs(kind, const, q) if const is not None else None
    for i in range(n):
        b0, b1, b2, a1, a2 = coefs if coefs else _biquad_coefs(kind, fc(i, n), q)
        v = b0 * xs[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = xs[i]
        y2 = y1
        y1 = v
        y[i] = v
    return np.array(y, dtype=np.float64)


def one_pole(x: Signal, fc: Callable[[int, int], float]) -> Signal:
    n = len(x)
    xs = x.tolist()
    y = [0.0] * n
    s = 0.0
    const = getattr(fc, "const", None)
    ac = 1 - math.exp((-2 * math.pi * const) / SR) if const is not None else None
    for i in range(n):
        a = ac if ac is not None else 1 - math.exp((-2 * math.pi * fc(i, n)) / SR)
        s += a * (xs[i] - s)
        y[i] = s
    return np.array(y, dtype=np.float64)


def sweep(f0: float, f1: float):
    def fc(i: int, n: int) -> float:
        return f0 * math.pow(f1 / f0, 0 if n <= 1 else i / (n - 1))
    return fc


def fixed(f: float):
    def fc(i: int = 0, n: int = 0) -> float:
        return f
    fc.const = f  # type: ignore[attr-defined]
    return fc


_COMBS = [[1557, 1617, 1491, 1422], [1577, 1637, 1511, 1442]]
_ALLPASS = [[225, 556], [245, 576]]


def reverb(x: Signal, channel: int, tail: int = None) -> Signal:
    tail = ms(900) if tail is None else tail
    n = len(x) + tail
    xs = x.tolist() + [0.0] * tail
    wet = [0.0] * n
    for d in _COMBS[channel]:
        buf = [0.0] * d
        k = 0
        for i in range(n):
            out = buf[k]
            buf[k] = xs[i] + out * 0.82
            k = (k + 1) % d
            wet[i] += out * 0.25
    y = wet
    for d in _ALLPASS[channel]:
        buf = [0.0] * d
        z = [0.0] * n
        k = 0
        for i in range(n):
            b = buf[k]
            v = y[i] + b * 0.5
            buf[k] = v
            z[i] = b - v * 0.5
            k = (k + 1) % d
        y = z
    return np.array(y, dtype=np.float64)


def sine(hz: float, length: int, g: float = 1.0) -> Signal:
    i = idx(length)
    return g * np.sin((2 * math.pi * hz * i) / SR)


def peak(x: Signal) -> float:
    return float(np.max(np.abs(x))) if len(x) else 0.0


def saturate(x: Signal, drive: float) -> Signal:
    return np.tanh(drive * x) / math.tanh(drive)


def ringmod(a: Signal, b: Signal, g: float = 1.0) -> Signal:
    n = min(len(a), len(b))
    return a[:n] * b[:n] * g


def buzz(hz: float, length: int, g: float = 1.0) -> Signal:
    y = zeros(length)
    i = idx(length)
    k = 1
    while k * hz < 8000:
        w = (2 * math.pi * hz * k) / SR
        y = y + (g * np.sin(w * i)) / k
        k += 2
    return y


def call(hz: float, length: int, glide_st: float, vib_hz: float, vib_st: float, g: float = 1.0) -> Signal:
    y = [0.0] * length
    ph = 0.0
    att = min(ms(40), length // 3)
    rel = min(ms(80), length // 2)
    two_pi = 2 * math.pi
    for i in range(length):
        st = (glide_st * i) / max(1, length - 1) + vib_st * math.sin((two_pi * vib_hz * i) / SR)
        ph += (two_pi * hz * math.pow(2, st / 12)) / SR
        env = 1.0
        if i < att:
            env = i / att
        if i >= length - rel:
            env = min(env, (length - 1 - i) / rel)
        y[i] = g * env * (math.sin(ph) + 0.3 * math.sin(2 * ph) + 0.1 * math.sin(3 * ph))
    return np.array(y, dtype=np.float64)


_FDN = [[1931, 2477, 3037, 3517], [2011, 2591, 3119, 3637]]
FDN_FEEDBACK = 0.86
FDN_DAMP_HZ = 4500


def space_reverb(x: Signal, channel: int, tail: int = None) -> Signal:
    tail = ms(3500) if tail is None else tail
    D = _FDN[channel]
    n = len(x) + tail
    pre = ms(30)
    xs = x.tolist()
    nx = len(xs)
    bufs = [[0.0] * d for d in D]
    pos = [0, 0, 0, 0]
    lp = [0.0, 0.0, 0.0, 0.0]
    a = 1 - math.exp((-2 * math.pi * FDN_DAMP_HZ) / SR)
    y = [0.0] * n
    b0, b1, b2, b3 = bufs
    d0, d1, d2, d3 = D
    p0 = p1 = p2 = p3 = 0
    l0 = l1 = l2 = l3 = 0.0
    fb = FDN_FEEDBACK
    for i in range(n):
        j = i - pre
        inp = xs[j] if 0 <= j < nx else 0.0
        o0, o1, o2, o3 = b0[p0], b1[p1], b2[p2], b3[p3]
        s = o0 + o1
        s += o2
        s += o3
        y[i] = s * 0.25
        m = s * 0.5
        l0 += a * (o0 - m - l0)
        l1 += a * (o1 - m - l1)
        l2 += a * (o2 - m - l2)
        l3 += a * (o3 - m - l3)
        b0[p0] = inp * 0.5 + fb * l0
        b1[p1] = inp * 0.5 + fb * l1
        b2[p2] = inp * 0.5 + fb * l2
        b3[p3] = inp * 0.5 + fb * l3
        p0 = (p0 + 1) % d0
        p1 = (p1 + 1) % d1
        p2 = (p2 + 1) % d2
        p3 = (p3 + 1) % d3
    return np.array(y, dtype=np.float64)
