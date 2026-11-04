# Tesh

Synthesizer for Tesh, the spoken register for relational grammar developed at ABSRD (Augmented Bio-Synthetic Relationality Department). The specification is published at [absrd.ai/tesh](https://absrd.ai/tesh).

Valid Tesh text in, audio out. There is no translation engine: translation from any human language into Tesh is done by a language model loading [`skill/SKILL.md`](skill/SKILL.md).

```
◎⟷⊡ : ●⋈ ○⋈
observe+relate-hold: mi-between, yu-between      (the same utterance in word form)
```

## Use

TypeScript (Bun, Node, browser core):

```bash
bun js/src/cli.ts render "◎⟷⊡ : ●⋈ ○⋈" -o attention.wav
bun js/src/cli.ts check  "think-go: mi-lead, yu-with"
bun js/src/cli.ts format --word "⊛→ : ●▸ ○∥"
```

```ts
import { parse, format, render, renderWav } from "@absrd/tesh";
import { loadBank } from "@absrd/tesh/js/src/bank";
const wav = renderWav("✶↓", { bank: loadBank() });
```

Python (numpy only):

```bash
cd py && python3 -m tesh render "◎⟷⊡ : ●⋈ ○⋈" -o attention.wav
```

```python
from tesh import render_wav
wav = render_wav("light-fade")
```

Invalid text is rejected with the position and the rule it breaks. The synthesizer never repairs input.

## Layout

```
spec/grammar.json     currents, roles, operators, pronouns, links, quantifiers
lexicon/              lexicon.json + roots/*.wav (48 kHz mono)
skill/SKILL.md        the translator
js/                   TypeScript synthesizer
py/                   Python synthesizer
vectors/              golden cases rendered by TS; Python must match
tools/                placeholder generator, bank freezer, vector generator
font/                 Tesh Strata typeface and its generator
```

## Root bank

The roots in `lexicon/roots/` are **placeholders**: additive tones for processes, filtered noise for entities. To install a Stable Audio root, replace its file (48 kHz; any bit depth), set `f0_hz` in `lexicon.json` to the measured fundamental for pitched processes, and run:

```bash
bun tools/freeze.ts      # records sha256 and duration, checks format
bun tools/gen-vectors.ts # re-renders golden vectors
```

## Typeface

`font/TeshStrata.woff2` (and `.ttf`) is Tesh Strata, the Tesh script face. Its glyphs sit on the Tesh Unicode code points, so text stays standard Unicode and falls back to the standard symbols without the font. It covers only those code points; put it first in a font stack and every other character falls through to the text face. Metrics match Geist Mono, so mixing never changes line height.

Glyphs are abstract and built from bars on five levels, with one construction per grammatical class (see `font/strata.py`). The build fails if two roots are closer than one short bar of difference.

```bash
uv run --no-project --with fonttools --with brotli python font/strata.py
```

## Equivalence

Both synthesizers implement the same DSP in float64 with the same operation order. The spec allows a residual of -60 dB; the current implementations are bit-identical before 16-bit storage of the vectors.

```bash
bun test js/test
python3 -m unittest discover -s py/tests
```

## License

CC0. The written grammar is adapted from Gowith by Andy Ayrey (CC0).
