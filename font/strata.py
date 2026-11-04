"""Tesh Strata: the Tesh typeface.

Every glyph is built from horizontal and vertical bars on a fixed grid. The
glyphs are abstract: they do not depict sound. Each grammatical class has its
own construction, so the structure of a clause is visible without knowing the
vocabulary:

  roots        full height, horizontal bars on five levels
                 processes: level 0 is a full bar
                 entities:  level 0 is partial, level 4 is a full bar
  currents     a full-height spine with ticks to its left
  roles        bars on the two lowest levels only, narrow
  pronouns     a block in the lower zone (filled, open, half)
  quantifiers  bars on the lower three levels (all, one, two, some, few,
               many) or an open frame (none)
  determiners  a stem over the lower three levels, marked beside it
  operators    upper zone only
  links        a spine with detached dots, or a double spine
  content      three squares on the baseline

The glyphs sit on the existing Unicode code points of the Tesh script, so text
stays standard Unicode and falls back to the standard symbols without the font.

    uv run --no-project --with fonttools --with brotli python font/strata.py
"""
from __future__ import annotations

import itertools
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

UPM = 1000
T = 120  # bar thickness
STEP = 200  # level pitch
G = 60  # horizontal grid unit
SB = 70  # side bearing
MIN_ROOT_DISTANCE = 4  # grid units of differing bar area between any two roots

# Output transform. Glyphs are designed on the grid above and drawn larger and
# lower so the five levels fill the line box of the companion text face
# (Geist Mono: ascent 1005, descent 295). The font declares the same metrics,
# so mixing Tesh and Latin never changes line height.
K = 1.35
Y0 = -230
ASCENT, DESCENT = 1005, 295
CAP = 4 * STEP + T  # 920


def level_y(k: int):
    """Bottom and top of level k (0 = top, 4 = baseline)."""
    b = (4 - k) * STEP
    return b, b + T


# ---- roots: five levels, each in one of these states (grid units 0..10) ----
STATES = {
    ".": [],
    "F": [(0, 10)],
    "L": [(0, 4)],
    "R": [(6, 10)],
    "C": [(3, 7)],
    "S": [(0, 3), (7, 10)],
}

ROOTS = {
    # processes: level 0 = F
    "relate": "F.S.F",
    "observe": "F.C.F",
    "think": "FS.SF",
    "speak": "F.R.L",
    "listen": "F.L.R",
    "make": "FC.CF",
    "move": "FL.RF",
    "rest": "F...F",
    "open": "F...S",
    "close": "F...C",
    "grow": "FR.LF",
    "break": "F.L.S",
    "remain": "F.F.F",
    "feel": "F..CF",
    "want": "FR..F",
    "know": "FF..F",
    "give": "F.R.F",
    "take": "F.L.F",
    "hurt": "F.S.S",
    "end": "F....",
    "care": "FC..F",
    "eat": "F..LF",
    "choose": "F.C.L",
    "oppose": "FS..F",
    "play": "F.C.S",
    "happen": "F.F..",
    "live": "FL...",
    "good": "FR...",
    "bad": "F..L.",
    "big": "FS...",
    "small": "FC...",
    "true": "F.R..",
    "above": "FF...",
    "below": "F..F.",
    "near": "F.L..",
    "far": "F.S..",
    "inside": "F.C..",
    "touch": "F..R.",
    "govern": "F..C.",
    "guide": "F..S.",
    "win": "F...L",
    "judge": "F...R",
    "cold": "FFF..",
    # entities: level 0 partial, level 4 = F
    "light": "C.C.F",
    "water": "L.R.F",
    "ground": "S...F",
    "pattern": "S.S.F",
    "body": "C...F",
    "time": "L..RF",
    "other": "R.L.F",
    "person": "R...F",
    "air": "L...F",
    "heat": "C.L.F",
    "food": "C.R.F",
    "place": "S.C.F",
    "plant": "C..CF",
    "value": "S.L.F",
    "animal": "R..LF",
    "side": "S..FF",
    "part": "LF..F",
    "kind": "L.F.F",
    "group": "RF..F",
}

# currents: spine plus ticks on these levels
CURRENTS = {
    "bud": [4],
    "go": [2],
    "hold": [0, 4],
    "settle": [0],
    "echo": [0, 2, 4],
    "fade": [1, 3],
    "lean": [0, 2],
}

# roles: (level 3 state, level 4 state), states over a 6-unit width
ROLE_STATES = {".": [], "F": [(0, 6)], "L": [(0, 2.5)], "R": [(3.5, 6)]}
ROLES = {
    "lead": ".F",
    "with": "FF",
    "through": "LL",
    "toward": "RF",
    "from": "LF",
    "between": "LR",
    "about": "L.",
    "as": "RL",
    "like": "RR",
    "witness": "F.",
}


def rect(x0, y0, x1, y1):
    return (x0, y0, x1, y1)


def frame(x0, y0, x1, y1, t=80):
    """An open rectangle as four non-overlapping bars."""
    return [
        rect(x0, y1 - t, x1, y1),
        rect(x0, y0, x1, y0 + t),
        rect(x0, y0 + t, x0 + t, y1 - t),
        rect(x1 - t, y0 + t, x1, y1 - t),
    ]


def root_rects(pattern: str):
    out = []
    for k, s in enumerate(pattern):
        b, t = level_y(k)
        for a, c in STATES[s]:
            out.append(rect(a * G, b, c * G, t))
    return out, 10 * G


def current_rects(levels):
    # spine on the right: with the spine on the left, currents read as the
    # Latin capitals E, F and L next to word-form text
    tick = 3.5 * G
    out = [rect(tick, 0, tick + T, CAP)]
    for k in levels:
        bt, t = level_y(k)
        out.append(rect(0, bt, tick, t))
    return out, tick + T


def role_rects(pair: str):
    out = []
    for k, s in zip((3, 4), pair):
        b, t = level_y(k)
        for a, c in ROLE_STATES[s]:
            out.append(rect(a * G, b, c * G, t))
    return out, 6 * G


def build_glyphs(lexicon, grammar):
    """Returns {codepoint: (id, class, rects, width)}."""
    g = {}
    for r in lexicon["roots"]:
        rs, w = root_rects(ROOTS[r["id"]])
        g[ord(r["sym"])] = (r["id"], "root", rs, w)
    for c in grammar["currents"]:
        rs, w = current_rects(CURRENTS[c["id"]])
        g[ord(c["sym"])] = (c["id"], "current", rs, w)
    for r in grammar["roles"]:
        rs, w = role_rects(ROLES[r["id"]])
        g[ord(r["sym"])] = (r["id"], "role", rs, w)

    lo, hi = 0, level_y(3)[1]  # lower zone: levels 3 and 4
    bw = 4 * G
    pron = {
        "mi": [rect(0, lo, bw, hi)],
        "yu": frame(0, lo, bw, hi),
        "they": [rect(0, lo, bw / 2, hi)] + [
            rect(bw / 2, hi - 80, bw, hi), rect(bw / 2, lo, bw, lo + 80), rect(bw - 80, lo + 80, bw, hi - 80)
        ],
    }
    for p in grammar["pronouns"]:
        g[ord(p["sym"])] = (p["id"], "pronoun", pron[p["id"]], bw)

    q = {"all": [rect(0, level_y(k)[0], bw, level_y(k)[1]) for k in (2, 3, 4)]}
    q["none"] = frame(0, 0, bw, level_y(2)[1])
    lvl = lambda k, x0=0, x1=bw: rect(x0, level_y(k)[0], x1, level_y(k)[1])  # noqa: E731
    q["one"] = [lvl(4)]
    q["two"] = [lvl(3), lvl(4)]
    q["some"] = [lvl(3, 0, bw / 2), lvl(4)]
    q["few"] = [lvl(4, 0, bw / 2)]
    q["many"] = [lvl(k, x0, x1) for k in (2, 3, 4) for x0, x1 in ((0, 1.5 * G), (2.5 * G, bw))]
    for x in grammar["quantifiers"]:
        g[ord(x["sym"])] = (x["id"], "quantifier", q[x["id"]], bw)

    b0, t0 = level_y(0)
    b1, t1 = level_y(1)
    ops = {
        "not": [rect(0, b0, bw - T, t0), rect(bw - T, b1, bw, t0)],
        "return": [rect(0, b1, T, t0), rect(T, b0, bw, t0), rect(T, b1, bw, t1)],
        "very": [rect(0, b0, bw, t0), rect(0, b1, bw, t1)],
        "more": [rect(0, b0, bw, t0), rect(1.5 * G, b1, 2.5 * G, t1)],
        "can": [rect(0, b0, bw / 2, t0), rect(0, b1, bw, t1)],
        "maybe": [rect(0, b0, 1.5 * G, t0), rect(2.5 * G, b0, bw, t0), rect(1.5 * G, b1, 2.5 * G, t1)],
    }
    for o in grammar["ops"]:
        g[ord(o["sym"])] = (o["id"], "op", ops[o["id"]], bw)

    # determiners: a stem over the lower three levels, marked beside it
    stem = rect(0, 0, T, level_y(2)[1])
    dw = 5 * G
    dets = {
        "this": [stem, rect(T + 60, level_y(2)[0], dw, level_y(2)[1])],
        "same": [stem, rect(dw - T, 0, dw, level_y(2)[1])],
        "else": [stem, rect(T + 60, 0, dw, level_y(4)[1])],
    }
    for d in grammar["determiners"]:
        g[ord(d["sym"])] = (d["id"], "determiner", dets[d["id"]], dw)

    gap = 80
    spine = rect(0, 0, T, CAP)
    dot = lambda x, k: rect(x, level_y(k)[0], x + T, level_y(k)[1])  # noqa: E731
    links = {
        "cond": ([spine, rect(T + gap, 0, 2 * T + gap, CAP)], 2 * T + gap),
        "cause": ([spine, dot(T + gap, 0)], 2 * T + gap),
        "so": ([spine, dot(T + gap, 4)], 2 * T + gap),
        "but": ([rect(T + gap, 0, 2 * T + gap, CAP), dot(0, 2), dot(2 * T + 2 * gap, 2)], 3 * T + 2 * gap),
        "before": ([dot(0, 2), rect(T + gap, 0, 2 * T + gap, CAP)], 2 * T + gap),
        "after": ([spine, dot(T + gap, 2)], 2 * T + gap),
    }
    for l in grammar["links"]:
        if l["id"] == "seq":
            continue  # ";" stays in the text face
        rs, w = links[l["id"]]
        g[ord(l["sym"])] = (l["id"], "link", rs, w)

    c = grammar["content"]
    g[ord(c["sym"])] = (c["id"], "content", [dot(0, 4), dot(T + gap, 4), dot(2 * (T + gap), 4)], 3 * T + 2 * gap)
    return g


def check_distinct(glyphs):
    """Every glyph must have a unique rectangle set."""
    seen = {}
    for cp, (gid, cls, rs, w) in glyphs.items():
        key = tuple(sorted(rs))
        if key in seen:
            raise SystemExit(f"glyphs {seen[key]} and {gid} are identical")
        seen[key] = gid
    # roots: the area that differs between any two roots, in grid units,
    # must be at least MIN_ROOT_DISTANCE (a whole short bar)
    def cover(state):
        c = set()
        for a, b in STATES[state]:
            c |= set(range(a, b))
        return c

    best = None
    for (a, pa), (b, pb) in itertools.combinations(ROOTS.items(), 2):
        d = sum(len(cover(x) ^ cover(y)) for x, y in zip(pa, pb))
        if d < MIN_ROOT_DISTANCE:
            raise SystemExit(f"roots {a} and {b} are too close ({d} < {MIN_ROOT_DISTANCE})")
        if best is None or d < best[0]:
            best = (d, a, b)
    return best


def build_font(glyphs, path_ttf, path_woff2):
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    order = [".notdef"] + [f"tesh_{gid}" for _, (gid, *_r) in sorted(glyphs.items())]
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(order)
    # Tesh code points only: every other character, including space, falls
    # through to the next font in the stack.
    cmap = {cp: f"tesh_{gid}" for cp, (gid, *_r) in glyphs.items()}
    fb.setupCharacterMap(cmap)

    def draw(rects):
        pen = TTGlyphPen(None)
        for x0, y0, x1, y1 in rects:
            X0, X1 = round((x0 + SB) * K), round((x1 + SB) * K)
            B, U = round(y0 * K + Y0), round(y1 * K + Y0)
            pen.moveTo((X0, B))
            pen.lineTo((X0, U))
            pen.lineTo((X1, U))
            pen.lineTo((X1, B))
            pen.closePath()
        return pen.glyph()

    glyf = {".notdef": draw(frame(0, 0, 400, CAP))}
    metrics = {".notdef": (round((400 + 2 * SB) * K), round(SB * K))}
    for cp, (gid, cls, rs, w) in glyphs.items():
        glyf[f"tesh_{gid}"] = draw(rs)
        metrics[f"tesh_{gid}"] = (round((w + 2 * SB) * K), round(SB * K))
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ASCENT, descent=-DESCENT)
    fb.setupNameTable({
        "familyName": "Tesh Strata",
        "styleName": "Regular",
        "uniqueFontIdentifier": "ABSRD:TeshStrata-Regular:0.1",
        "fullName": "Tesh Strata Regular",
        "psName": "TeshStrata-Regular",
        "version": "Version 0.100",
        "copyright": "ABSRD, 2026. Dedicated to the public domain (CC0 1.0).",
        "licenseDescription": "CC0 1.0 Universal",
        "licenseInfoURL": "https://creativecommons.org/publicdomain/zero/1.0/",
    })
    fb.setupOS2(sTypoAscender=ASCENT, sTypoDescender=-DESCENT, sTypoLineGap=0, usWinAscent=ASCENT, usWinDescent=DESCENT,
                sxHeight=round(level_y(3)[1] * K + Y0), sCapHeight=round(CAP * K + Y0), achVendID="ABSR", fsSelection=0x40 | 0x80, version=4)
    fb.setupPost()
    fb.save(path_ttf)
    fb.font.flavor = "woff2"
    fb.font.save(path_woff2)


def specimen_svg(glyphs, cell=64, cols=10):
    s = cell / UPM * 0.9
    items = sorted(glyphs.items(), key=lambda kv: ["root", "current", "role", "pronoun", "quantifier", "determiner", "op", "link", "content"].index(kv[1][1]))
    rows = (len(items) + cols - 1) // cols
    W, H = cols * cell * 1.6, rows * cell * 1.6
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}">']
    for i, (cp, (gid, cls, rs, w)) in enumerate(items):
        cx, cy = (i % cols) * cell * 1.6 + 10, (i // cols) * cell * 1.6 + 10
        base = cy + CAP * s
        for x0, y0, x1, y1 in rs:
            out.append(f'<rect x="{cx + x0 * s:.1f}" y="{base - y1 * s:.1f}" width="{(x1 - x0) * s:.1f}" height="{(y1 - y0) * s:.1f}" fill="currentColor"/>')
        out.append(f'<text x="{cx:.1f}" y="{base + 22:.1f}" font-size="11" fill="currentColor" opacity=".6" font-family="monospace">{chr(cp)} {gid}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main():
    with open(os.path.join(ROOT, "lexicon", "lexicon.json"), encoding="utf-8") as f:
        lexicon = json.load(f)
    with open(os.path.join(ROOT, "spec", "grammar.json"), encoding="utf-8") as f:
        grammar = json.load(f)
    glyphs = build_glyphs(lexicon, grammar)
    closest = check_distinct(glyphs)
    build_font(glyphs, os.path.join(HERE, "TeshStrata.ttf"), os.path.join(HERE, "TeshStrata.woff2"))
    with open(os.path.join(HERE, "specimen.svg"), "w", encoding="utf-8") as f:
        f.write(specimen_svg(glyphs))
    with open(os.path.join(HERE, "glyphs.json"), "w", encoding="utf-8") as f:
        json.dump({"roots": ROOTS, "currents": CURRENTS, "roles": ROLES}, f, indent=2)
    # Geometry for the synthesizer's spectral script layer (design units,
    # side bearings applied, y up from the baseline, height CAP).
    geo = {
        "cap": CAP,
        "glyphs": {
            chr(cp): {
                "id": gid,
                "class": cls,
                "advance": round(w + 2 * SB),
                "rects": [[round(x0 + SB), round(y0), round(x1 + SB), round(y1)] for x0, y0, x1, y1 in rs],
            }
            for cp, (gid, cls, rs, w) in sorted(glyphs.items())
        },
    }
    with open(os.path.join(ROOT, "spec", "glyphs.json"), "w", encoding="utf-8") as f:
        json.dump(geo, f, ensure_ascii=False, indent=1)
    print(f"{len(glyphs)} glyphs; closest roots: {closest[1]} and {closest[2]}, distance {closest[0]}")


if __name__ == "__main__":
    main()
