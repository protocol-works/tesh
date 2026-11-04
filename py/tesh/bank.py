"""Loads the root bank from the lexicon directory."""
from __future__ import annotations

import os

import numpy as np

from .grammar import LEXICON_DIR, default_lexicon
from .wav import decode_wav, to_mono


def load_bank(lex=None, directory: str = LEXICON_DIR):
    lex = lex or default_lexicon
    bank = {}
    for r in lex["roots"]:
        with open(os.path.join(directory, r["file"]), "rb") as f:
            sr, chans = decode_wav(f.read())
        if sr != lex["sample_rate"]:
            raise ValueError(f'{r["file"]}: sample rate {sr}, lexicon expects {lex["sample_rate"]}')
        bank[r["id"]] = to_mono(chans).astype(np.float64)
    return bank
