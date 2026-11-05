"""python -m tesh render "<tesh>" [-o out.wav] [--mono] [--no-script]
python -m tesh spectrogram "<tesh>" [-o out.png] [--script-band]
python -m tesh spectrogram --wav in.wav [-o out.png] [--script-band]
python -m tesh check|format|parse "<tesh>" [--sym|--word]
python -m tesh number <decimal>     octal digits of a number, in word and symbol form
python -m tesh decode <in.wav> [--word]   Tesh text read back from audio (machine script)"""
from __future__ import annotations

import json
import sys

from . import TeshError, format, parse, render_wav


def format_octal(n: int) -> str:
    return oct(n)[2:]


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    cmd, rest = args[0], args[1:]
    out = None
    if "-o" in rest:
        k = rest.index("-o")
        out = rest[k + 1]
        del rest[k:k + 2]
    wav_in = None
    if "--wav" in rest:
        k = rest.index("--wav")
        wav_in = rest[k + 1]
        del rest[k:k + 2]
    flags = {a for a in rest if a.startswith("--")}
    pos = [a for a in rest if not a.startswith("--")]
    if cmd == "decode":
        from .decode import decode
        from .format import format as fmt
        from .parse import parse as prs
        from .wav import decode_wav, to_mono

        if not pos:
            print(__doc__, file=sys.stderr)
            return 2
        with open(pos[0], "rb") as f:
            sr, chans = decode_wav(f.read())
        if sr != 48000:
            print(f"decode expects 48 kHz audio, got {sr} Hz", file=sys.stderr)
            return 2
        d = decode(to_mono(chans))
        text = d["symbol"]
        if "--word" in flags and text:
            text = fmt(prs(text), "word")
        print(text)
        print("not carried by the script: " + ", ".join(d["unknowable"]), file=sys.stderr)
        return 0 if d["symbol"] else 1
    if cmd == "spectrogram" and wav_in:
        from .spectrogram import spectrogram, write_png
        from .wav import decode_wav, to_mono

        with open(wav_in, "rb") as f:
            sr, chans = decode_wav(f.read())
        _png(to_mono(chans), sr, out or "tesh.png", "--script-band" in flags)
        return 0
    text = (pos[0] if pos else ("" if sys.stdin.isatty() else sys.stdin.read())).strip()
    if not text:
        print(__doc__, file=sys.stderr)
        return 2
    if cmd == "number":
        from .grammar import digits, grammar

        if not text.isdigit():
            print("number expects a non-negative decimal integer", file=sys.stderr)
            return 2
        names = [d["id"] for d in sorted(grammar["digits"], key=lambda d: d["value"])]
        octal = [names[int(c)] for c in format_octal(int(text))]
        print(f"{text} = octal {format_octal(int(text))}")
        print("word:  " + "+".join(octal))
        print("sym:   " + "".join(digits.by_id[i] for i in octal))
        return 0
    try:
        if cmd == "check":
            parse(text)
            print("valid")
        elif cmd == "parse":
            print(json.dumps(parse(text), ensure_ascii=False, indent=2))
        elif cmd == "format":
            print(format(parse(text), "word" if "--word" in flags else "sym"))
        elif cmd == "render":
            path = out or "tesh.wav"
            with open(path, "wb") as f:
                f.write(render_wav(text, channels=1 if "--mono" in flags else 2, script="--no-script" not in flags))
            print(f"{path} ({format(parse(text), 'sym')})")
        elif cmd == "spectrogram":
            from . import load_bank, render
            from .dsp import SR

            mono = render(text, load_bank(), channels=1, script="--no-script" not in flags)[0]
            _png(mono, SR, out or "tesh.png", "--script-band" in flags)
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except TeshError as e:
        print(f"invalid Tesh: {e}", file=sys.stderr)
        return 1
    return 0


def _png(x, sr, path, script_band):
    from .script import SCRIPT_HIGH_HZ, SCRIPT_LOW_HZ
    from .spectrogram import spectrogram, write_png

    if script_band:
        lo, hi = SCRIPT_LOW_HZ / 1.15, SCRIPT_HIGH_HZ * 1.1
        img = spectrogram(x, sr, f_min=lo, f_max=hi, height=300, hop=96)
    else:
        img = spectrogram(x, sr, height=480, hop=96)
    write_png(path, img)
    print(path)


if __name__ == "__main__":
    sys.exit(main())
