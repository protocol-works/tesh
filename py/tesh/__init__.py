"""Tesh synthesizer: valid Tesh text in, audio out."""
from .bank import load_bank
from .dsp import SR
from .format import format
from .grammar import TeshError, default_lexicon, grammar
from .parse import content_roles, parse
from .render import note_hz, render
from .wav import decode_wav, encode_wav, to_mono


def render_wav(text_or_ir, bank=None, lexicon=None, channels: int = 2, script: bool = True) -> bytes:
    bank = bank if bank is not None else load_bank(lexicon)
    return encode_wav(render(text_or_ir, bank, lexicon, channels, script), SR)


__all__ = [
    "parse", "format", "render", "render_wav", "load_bank", "content_roles",
    "encode_wav", "decode_wav", "to_mono", "note_hz", "TeshError", "grammar",
    "default_lexicon", "SR",
]
