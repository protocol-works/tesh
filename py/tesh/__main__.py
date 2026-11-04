"""python -m tesh render "<tesh>" [-o out.wav] [--mono]
python -m tesh check|format|parse "<tesh>" [--sym|--word]"""
from __future__ import annotations

import json
import sys

from . import TeshError, format, parse, render_wav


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
    flags = {a for a in rest if a.startswith("--")}
    pos = [a for a in rest if not a.startswith("--")]
    text = (pos[0] if pos else ("" if sys.stdin.isatty() else sys.stdin.read())).strip()
    if not text:
        print(__doc__, file=sys.stderr)
        return 2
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
                f.write(render_wav(text, channels=1 if "--mono" in flags else 2))
            print(f"{path} ({format(parse(text), 'sym')})")
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except TeshError as e:
        print(f"invalid Tesh: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
