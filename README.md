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

The roots in `lexicon/roots/` are generated with Stable Audio 3 Small-SFX by `tools/generate_bank.py`, run inside a [stable-audio-3](https://github.com/Stability-AI/stable-audio-3) checkout. Each root gets four candidates from its prompt plus the shared suffix; the default pick (processes: clearest pitch; entities: most early energy) is installed. Prompts are derived from each root by `tools/meaning_prompts.py`: its gloss, its Strata glyph read as a sound shape, and a shared family phrase. Roots are band-limited to 8 kHz; `tools/pick_spectral.py` picks for distinctness, and `tools/inscribe_bank.py` and `tools/engrave_bank.py` write each root's glyph into it (painted or engraved). Candidates are kept locally in `lexicon/candidates/` (not committed).

**Reproducibility.** `lexicon.json` records, for every root, the seed of each candidate, the installed pick, the full prompt and its `generation_run`. Each entry in `generation_runs` records the model revision, stable-audio-3 commit, torch version, device, steps, guidance scale, duration, processing parameters and the generator's hash. With the same model revision, code, torch version and device, a seed regenerates bit-identically:

```bash
cd ~/Repos/stable-audio-3
uv run python ~/Repos/tesh/tools/generate_bank.py --verify observe=2   # identical=True
uv run python ~/Repos/tesh/tools/generate_bank.py --pick observe=1     # install another candidate
```

After changing any root:

```bash
bun tools/freeze.ts      # records sha256 and duration, checks format
bun tools/gen-vectors.ts # re-renders golden vectors
```

`tools/gen-placeholders.ts` regenerates the synthetic placeholder bank used before generation.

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

## Decoder

`python -m tesh decode in.wav [--word]` reads Tesh text back from audio. Every utterance carries its Strata glyphs three times: drawn into the sound (250 Hz to 8 kHz), drawn condensed above it (8 to 10 kHz), and held as chords, one tone per cell (10 to 16 kHz), framed by an opening and a closing marker chord (checkerboards of tones) and closed by a check chord carrying a 24-bit hash of every glyph. The deterministic decoder reads the chords between the markers, the drawn copy if they fail, and among valid readings keeps the one whose hash agrees.

`tesh.recognizer` (and `js/src/recognizer.ts`) reads with a learned network instead: 4.1 million parameters over the 90 chord tones, giving every 5 ms frame a glyph, marker, check or nothing; its segments and probabilities go into the same grammar search and check, and a reading counts only if the check confirms it or the checkerboard test confirms a marker. Training material: `tools/gen_backgrounds.py` (Stable Audio backgrounds), `tools/tesh_sampler.py` (random valid utterances), `tools/recognizer_data.py` (rendered, labelled, played through simulated speakers, rooms, noise and codecs), `tools/recognizer_train.py`, `tools/recognizer_export.py` and `tools/recognizer_export_web.py` (weights in `models/`). On 94 utterances the recognizer is exact on clean audio, 10 dB noise, MP3 at 128 and 64 kbit/s, Opus at 64 kbit/s and in near, typical and far simulated rooms; the rules alone keep 92, 89 and 82 in the hardest three. Played through a laptop speaker into its microphone, 79 of 79 (rules: 37); in 135 noise captures it finds nothing (`tools/decode_eval.py --reader network`, `tools/recognizer_eval.py`, `analysis/decode/summary.json`). Both readers are bundled into the ABSRD site (`bun tools/export-web.ts <absrd-repo>`, weights via `tools/recognizer_export_web.py`), where /tesh listens through the microphone and decodes in the browser.
