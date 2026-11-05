"""Python must reproduce the TypeScript golden vectors."""
import json
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tesh import decode_wav, format, load_bank, parse, render  # noqa: E402
from tesh.grammar import ROOT, TeshError  # noqa: E402

VEC = os.path.join(ROOT, "vectors")
with open(os.path.join(VEC, "cases.json"), encoding="utf-8") as f:
    SPEC = json.load(f)
BANK = load_bank()


def residual_db(ref, out):
    if len(ref) != len(out):
        return float("inf")
    d = math.sqrt(float(np.mean((ref.astype(np.float64) - out.astype(np.float64)) ** 2)))
    r = math.sqrt(float(np.mean(ref.astype(np.float64) ** 2)))
    return -math.inf if d == 0 else 20 * math.log10(d / r)


class Vectors(unittest.TestCase):
    def test_parse_and_format(self):
        for c in SPEC["cases"]:
            with self.subTest(c["id"]):
                self.assertEqual(parse(c["text"]), c["ir"])
                self.assertEqual(parse(c["word"]), c["ir"])
                self.assertEqual(format(c["ir"], "sym"), c["text"])
                self.assertEqual(format(c["ir"], "word"), c["word"])

    def test_render_matches_typescript(self):
        limit = SPEC["max_residual_db"]
        for c in SPEC["cases"]:
            for ch, name in ((2, "stereo"), (1, "mono")):
                with self.subTest(f'{c["id"]}-{name}'):
                    with open(os.path.join(VEC, f'{c["id"]}-{name}.wav'), "rb") as f:
                        _, ref = decode_wav(f.read())
                    out = render(c["text"], BANK, channels=ch)
                    self.assertEqual(len(out), len(ref))
                    for a, b in zip(ref, out):
                        self.assertEqual(len(a), len(b), "length")
                        self.assertLessEqual(residual_db(a, b), limit)

    def test_invalid(self):
        for bad in ["◎→ : ○⇀ ●▸", "fly-go", "⊛→ : ●▸ ⋯⇀", "relate+make+open+close-go", "",
                    "observe-go: very+place-toward", "observe-go: many+very+person-toward",
                    "observe-go: this+many+person-toward", "observe-go: person+this-toward",
                    "observe-go: very-toward", "speak-go: mi-lead, yu-like, other-about",
                    "observe-go: nil+mon+person-toward", "observe-go: pen+nil+many+person-toward",
                    "observe-go: person+pen-toward", "observe-go: pen+this-toward"]:
            with self.subTest(bad):
                with self.assertRaises(TeshError):
                    parse(bad)


if __name__ == "__main__":
    unittest.main()
