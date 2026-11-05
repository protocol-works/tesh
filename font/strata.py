"""Tesh Strata: the Tesh typeface.

Every glyph is built from horizontal and vertical bars on a fixed grid. The
glyphs are abstract: they do not depict sound. Each grammatical class has its
own construction, so the structure of a clause is visible without knowing the
vocabulary:

  roots        full height, horizontal bars on five levels
                 processes: level 0 is a full bar
                 entities:  level 0 is partial, level 4 is a full bar
  currents     a full-height spine with ticks to its left
  roles        a cell grid on levels 2 to 4 (thirds of the width, posts)
  pronouns     a cell grid on levels 3 and 4
  quantifiers  a cell grid on levels 2 to 4, always inked on level 2
  determiners  a cell grid on levels 2 to 4: a left stem, marked beside it
  numerals     octal digits: one bar per set bit, beside a stem
  operators    a cell grid on levels 0 and 1, always with a post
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

# Cell-grid classes (roles, pronouns, quantifiers, determiners, operators).
# A glyph is a set of cells: thirds of its width (left, middle, right) on each
# of its levels, top to bottom, plus posts joining a cell to the one below.
# Glyphs are read by machines from a spectrum whose time axis is stretched to
# each element's sound, so bar lengths do not survive: shapes differ in which
# cells hold ink, and every pair that can stand in the same place differs in
# at least MIN_CELL_DISTANCE cells (roles, pronouns, quantifiers with
# determiners) or 3 (operators). Rows use "#" for a bar cell and "." for
# none; posts use "|" under the cell they join to the next level.
MIN_CELL_DISTANCE = 4
GRID_W = 6 * G

ROLES = {  # levels 2, 3, 4
    "lead": (["...", "...", "###"], ["   ", "   "]),       # a baseline
    "with": (["###", "#.#", "#.#"], ["| |", "| |"]),       # two legs under one lintel
    "through": (["###", "#..", "###"], ["|  ", "|  "]),    # a channel open to the right
    "toward": (["..#", "###", "..#"], ["  |", "  |"]),     # arriving at the right
    "from": (["#..", "###", "#.."], ["|  ", "|  "]),       # leaving from the left
    "between": (["#.#", ".#.", "#.#"], ["   ", "   "]),    # a crossing
    "about": ([".#.", ".#.", "###"], [" | ", " | "]),      # a post on a base
    "as": (["###", ".#.", ".#."], [" | ", " | "]),         # a post under a lintel
    "like": (["###", "..#", "###"], ["  |", "  |"]),       # a channel open to the left
    "witness": (["###", "...", "..."], ["   ", "   "]),    # a line above
}
PRONOUNS = {  # levels 3, 4
    "mi": (["###", "###"], [" | "]),
    "yu": (["###", "#.#"], ["| |"]),
    "they": (["###", "..."], ["   "]),
}
QUANTIFIERS = {  # levels 2, 3, 4; every quantifier has ink on level 2
    "all": (["###", "###", "###"], ["   ", "   "]),
    "none": (["##.", ".#.", "..#"], ["   ", "   "]),     # a slash
    "one": ([".#.", "#..", "###"], ["   ", "   "]),
    "two": (["#..", ".##", ".##"], ["   ", " ||"]),
    "some": ([".##", "###", ".##"], ["  |", "  |"]),
    "many": ([".#.", "###", "#.#"], [" | ", "| |"]),      # branching
    "few": (["###", "###", "##."], ["|  ", "|| "]),
}
CONTENT_GLYPH = (["...", "#.#", "###"], ["   ", "   "])  # levels 2, 3, 4: an open cup
DETERMINERS = {  # levels 2, 3, 4: built on a left stem
    "this": (["###", "#..", "#.."], ["|  ", "|  "]),
    "same": (["#.#", "###", "#.#"], ["| |", "| |"]),   # two stems joined
    "else": (["#..", "#..", "###"], ["|  ", "|  "]),
}
OPS = {  # levels 0, 1; every operator has a post, which no root has
    "not": (["###", "..#"], ["  |"]),
    "return": (["###", "#.."], ["|  "]),
    "very": (["###", "###"], ["| |"]),
    "more": ([".#.", "###"], [" | "]),
    "can": (["#..", "###"], ["|  "]),
    "maybe": (["#.#", ".#."], ["   "]),
}


def grid_cells(spec):
    rows, posts = spec
    cells = {("b", k, x) for k, r in enumerate(rows) for x, c in enumerate(r) if c == "#"}
    cells |= {("p", k, x) for k, r in enumerate(posts) for x, c in enumerate(r) if c == "|"}
    return cells


def grid_rects(spec, levels, width=GRID_W):
    """Rects for a cell-grid glyph on the given levels (top to bottom)."""
    cw = width / 3
    out = []
    for kind, k, x in sorted(grid_cells(spec)):
        if kind == "b":
            b, t = level_y(levels[k])
            out.append(rect(x * cw, b, (x + 1) * cw, t))
        else:  # post: from the lower level's top to the upper level's bottom
            out.append(rect(x * cw, level_y(levels[k + 1])[1], (x + 1) * cw, level_y(levels[k])[0]))
    return out


def check_cells(name, specs, minimum):
    """Every pair differs in at least `minimum` cells, ink reaches both outer
    columns (so stretching a glyph to its sound keeps its cells in place),
    and every post joins two bar cells. Every column holds ink, so a glyph
    stays one piece in time."""
    cells = {k: grid_cells(v) for k, v in specs.items()}
    for k, c in cells.items():
        cols = {x for _, _, x in c}
        if cols != {0, 1, 2}:
            # a glyph with an empty column falls apart in time, and the gap
            # inside it looks like the gap between two glyphs
            raise SystemExit(f"{name} {k}: every column must hold ink")
        for kind, lv, x in c:
            if kind == "p" and not ({("b", lv, x), ("b", lv + 1, x)} <= c):
                raise SystemExit(f"{name} {k}: post at level {lv}, column {x} joins no bars")
    for (a, ca), (b, cb) in itertools.combinations(cells.items(), 2):
        if len(ca ^ cb) < minimum:
            raise SystemExit(f"{name} {a} and {b} differ in {len(ca ^ cb)} cells (< {minimum})")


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


def role_rects(rid: str):
    return grid_rects(ROLES[rid], (2, 3, 4)), GRID_W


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
        rs, w = role_rects(r["id"])
        g[ord(r["sym"])] = (r["id"], "role", rs, w)

    check_cells("roles", ROLES, MIN_CELL_DISTANCE)
    check_cells("pronouns", PRONOUNS, MIN_CELL_DISTANCE)
    check_cells("quantifiers and determiners", {**QUANTIFIERS, **DETERMINERS}, MIN_CELL_DISTANCE)
    check_cells("operators", OPS, 3)
    for p in grammar["pronouns"]:
        g[ord(p["sym"])] = (p["id"], "pronoun", grid_rects(PRONOUNS[p["id"]], (3, 4)), GRID_W)
    for x in grammar["quantifiers"]:
        g[ord(x["sym"])] = (x["id"], "quantifier", grid_rects(QUANTIFIERS[x["id"]], (2, 3, 4)), GRID_W)
    for o in grammar["ops"]:
        g[ord(o["sym"])] = (o["id"], "op", grid_rects(OPS[o["id"]], (0, 1)), GRID_W)
    for d in grammar["determiners"]:
        g[ord(d["sym"])] = (d["id"], "determiner", grid_rects(DETERMINERS[d["id"]], (2, 3, 4)), GRID_W)

    # octal digits: one bar per set bit (level 1 is 1, level 2 is 2, level 3
    # is 4) left of a stem over levels 1 to 4 that marks a digit, so 0 is the
    # stem alone. The determiners' stem is on the left, the digits' on the right.
    nb = 5 * G  # wide bit bars: a bit is the whole zone beside the stem
    ngap = 0  # bits touch the stem: a digit is one piece in time
    nw = nb + ngap + T
    for d in grammar["digits"]:
        rs = [rect(nb + ngap, 0, nw, level_y(1)[1])]
        for b, k in enumerate((1, 2, 3)):
            if d["value"] & (1 << b):
                rs.append(rect(0, level_y(k)[0], nb, level_y(k)[1]))
        g[ord(d["sym"])] = (d["id"], "numeral", rs, nw)

    gap = T  # gaps as wide as a bar survive being read from a spectrum
    spine = rect(0, 0, T, CAP)
    dot = lambda x, k: rect(x, level_y(k)[0], x + T, level_y(k)[1])  # noqa: E731
    links = {
        # every mark touches its spine, so a link is one piece in time
        "cond": ([spine, rect(T, level_y(2)[0], T + gap, level_y(2)[1]), rect(T + gap, 0, 2 * T + gap, CAP)], 2 * T + gap),
        "cause": ([spine, dot(T, 0)], 2 * T),
        "so": ([spine, dot(T, 4)], 2 * T),
        "but": ([rect(T, 0, 2 * T, CAP), dot(0, 2), dot(2 * T, 2)], 3 * T),
        # before and after: a long arm right of the spine, on levels no other
        # link uses (currents tick the spine's left)
        "before": ([spine, rect(T, level_y(1)[0], 4 * T, level_y(1)[1])], 4 * T),
        "after": ([spine, rect(T, level_y(3)[0], 4 * T, level_y(3)[1])], 4 * T),
    }
    for l in grammar["links"]:
        if l["id"] == "seq":
            continue  # ";" stays in the text face
        rs, w = links[l["id"]]
        g[ord(l["sym"])] = (l["id"], "link", rs, w)

    c = grammar["content"]
    g[ord(c["sym"])] = (c["id"], "content", grid_rects(CONTENT_GLYPH, (2, 3, 4)), GRID_W)
    return g


def script_only_glyphs():
    """Shapes the synthesizer writes but the font does not draw: the text
    keeps ASCII ";", ".", "?" and "!", which would otherwise turn every
    semicolon and full stop on a page set in Strata into a glyph. Same spine
    family as the links, marks on the right, one piece in time."""
    spine = rect(0, 0, T, CAP)
    arm = lambda k: rect(T, level_y(k)[0], 4 * T, level_y(k)[1])  # noqa: E731
    return {
        ";": ("seq", "link", [spine, arm(0), arm(4)], 4 * T),
        ".": ("stop", "break", [spine, arm(0), arm(2), arm(4)], 4 * T),
        "?": ("ask", "mood", [spine, arm(0), arm(2)], 4 * T),
        "!": ("urge", "mood", [spine, arm(2), arm(4)], 4 * T),
    }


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
    items = sorted(glyphs.items(), key=lambda kv: ["root", "current", "role", "pronoun", "quantifier", "determiner", "numeral", "op", "link", "content"].index(kv[1][1]))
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
    closest = check_distinct({**glyphs, **{ord(ch) + 0x100000: v for ch, v in script_only_glyphs().items()}})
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
    for ch, (gid, cls, rs, w) in script_only_glyphs().items():
        geo["glyphs"][ch] = {
            "id": gid,
            "class": cls,
            "advance": round(w + 2 * SB),
            "rects": [[round(x0 + SB), round(y0), round(x1 + SB), round(y1)] for x0, y0, x1, y1 in rs],
            "script_only": True,
        }
    with open(os.path.join(ROOT, "spec", "glyphs.json"), "w", encoding="utf-8") as f:
        json.dump(geo, f, ensure_ascii=False, indent=1)
    print(f"{len(glyphs)} glyphs; closest roots: {closest[1]} and {closest[2]}, distance {closest[0]}")


if __name__ == "__main__":
    main()
