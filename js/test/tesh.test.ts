import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "bun:test";
import { parse, format, render, decode, decodeWav, toMono, TeshError } from "../src/index";
import { BANDS } from "../src/script";
import { DECODER_BANDS, decodeAll } from "../src/decode";
import { loadRecognizer, recognizeAll } from "../src/recognizer";
import { loadBank } from "../src/bank";

const pairs: [string, string][] = [
  ["◎⟷⊡ : ●⋈ ○⋈", "observe+relate-hold: mi-between, yu-between"],
  ["✶↓", "light-fade"],
  ["¬◎↘ : ●▸ ◇⇀", "not observe-settle: mi-lead, other-toward"],
  ["⤳→ : ⧗▸ ⇒ ∎↓ : ∀◇◌", "move-go: time-lead cond remain-fade: all+other-witness"],
  ["⌇↘ : ◑▸ ●⇀ ⋯⇀ ; ⊛↺ : ≋▸ ∀◇⇀", "speak-settle: they-lead, mi-toward, that-toward ; think-echo: water-lead, all+other-toward"],
  ["↩⤳↘ : ●▸ ⊥ ∎↘ : ∅⬭▸ ▤⊂", "return move-settle: mi-lead but remain-settle: none+body-lead, ground-through"],
  ["⌓→ : ○▸ ●⇀ ?", "listen-go: yu-lead, mi-toward ?"],
  ["¬⊛↓ : ◇⇀ ○◌ !", "not think-fade: other-toward, yu-witness !"],
  ["¬∎⊡ : ●▤▸ ○▤⧉", "not remain-hold: mi+ground-lead, yu+ground-as"],
  ["⊛→ : ●▸ ○∥ . ✶↓", "think-go: mi-lead, yu-with . light-fade"],
  ["⟠⌇→ : ⧻⬠▸ ⩔◇⇀ ○⊸", "can speak-go: many+person-lead, bad+other-toward, yu-about"],
  ["⊘↘ : ⇈⧻⬠◌ ≻ ≬↘ : ◑▸ ⇈▰⧗⊂", "end-settle: very+many+person-witness after live-settle: they-lead, very+big+time-through"],
  ["△↘ : ○▸ ⦶⇡◇⇀ ⌖⌘⬠∝", "make-settle: yu-lead, one+more+other-toward, this+kind+person-like"],
  ["∎⊡ : ⧗▸ ⡃⡇⡅⡂⧉", "remain-hold: time-lead, tri+hep+pen+duo-as"],
  ["⊕↘ : ◑▸ ⡅⡀⊗⇀", "give-settle: they-lead, pen+nil+value-toward"],
];

describe("parse and format", () => {
  for (const [sym, word] of pairs) {
    test(word, () => {
      const a = parse(sym);
      const b = parse(word);
      expect(a).toEqual(b);
      expect(format(a, "sym")).toBe(sym);
      expect(format(a, "word")).toBe(word);
    });
  }
});

describe("invalid text is rejected", () => {
  const bad: [string, RegExp][] = [
    ["◎→ : ○⇀ ●▸", /out of order/],
    ["think-go: mi-lead, yu-wit", /unknown role/],
    ["fly-go", /not a root/],
    ["mi-go", /pronouns cannot be processes/],
    ["⊛→ : ●▸ ⋯⇀", /no content clause/],
    ["⊛→ : ●▸ ⋯⇀ ⇒ ✶↓", /must follow with/],
    ["relate+make+open+close-go", /limit is 3/],
    ["observe-go: other+all-toward", /must begin/],
    ["observe-go: all+that-toward", /takes no quantifier/],
    ["◎ : ●▸", /not a root symbol/],
    ["observe-go: very+place-toward", /"very" must precede/],
    ["observe-go: many+very+person-toward", /"very" must precede/],
    ["observe-go: this+many+person-toward", /quantifier must begin/],
    ["observe-go: person+this-toward", /determiner must precede/],
    ["observe-go: very-toward", /prefix without/],
    ["speak-go: mi-lead, yu-like, other-about", /out of order/],
    ["observe-go: nil+mon+person-toward", /leading zero/],
    ["observe-go: pen+nil+many+person-toward", /quantifier must begin/],
    ["observe-go: person+pen-toward", /number must begin/],
    ["observe-go: pen+this-toward", /prefix without/],
    ["observe-go: mon+mon+mon+mon+mon+mon+mon+mon+mon+mon+mon+mon+mon+person-toward", /at most 12 digits/],
    ["", /empty/],
  ];
  for (const [text, re] of bad) {
    test(JSON.stringify(text), () => {
      expect(() => parse(text)).toThrow(TeshError);
      expect(() => parse(text)).toThrow(re);
    });
  }
});

describe("render", () => {
  const bank = loadBank();
  test("deterministic, normalized, stereo and mono", () => {
    const a = render("◎⟷⊡ : ●⋈ ○⋈", { bank });
    const b = render("observe+relate-hold: mi-between, yu-between", { bank });
    expect(a.length).toBe(2);
    expect(a[0]).toEqual(b[0]);
    const peak = Math.max(...a.map((ch) => ch.reduce((m, v) => Math.max(m, Math.abs(v)), 0)));
    expect(peak).toBeCloseTo(0.8913, 3);
    const m = render("✶↓", { bank, channels: 1 });
    expect(m.length).toBe(1);
  });
  test("every pair renders", () => {
    for (const [sym] of pairs) expect(render(sym, { bank })[0].length).toBeGreaterThan(4800);
  }, 30000);
});

describe("golden vectors", () => {
  const { readFileSync } = require("node:fs") as typeof import("node:fs");
  const { join } = require("node:path") as typeof import("node:path");
  const { decodeWav } = require("../src/wav") as typeof import("../src/wav");
  const dir = join(import.meta.dir, "..", "..", "vectors");
  const spec = JSON.parse(readFileSync(join(dir, "cases.json"), "utf8"));
  const bank = loadBank();
  for (const c of spec.cases) {
    test(`${c.id} ${c.text}`, () => {
      expect(parse(c.text)).toEqual(c.ir);
      expect(parse(c.word)).toEqual(c.ir);
      for (const [ch, name] of [[2, "stereo"], [1, "mono"]] as const) {
        const ref = decodeWav(readFileSync(join(dir, `${c.id}-${name}.wav`))).channels;
        const out = render(c.text, { bank, channels: ch });
        expect(out.length).toBe(ref.length);
        out.forEach((o, k) => {
          expect(o.length).toBe(ref[k].length);
          let d = 0, r = 0;
          for (let i = 0; i < o.length; i++) {
            d += (o[i] - ref[k][i]) ** 2;
            r += ref[k][i] ** 2;
          }
          expect(10 * Math.log10(d / r)).toBeLessThanOrEqual(spec.max_residual_db);
        });
      }
    });
  }
});

describe("decoder", () => {
  test("reads the same bands the script writes", () => {
    expect(DECODER_BANDS).toEqual(BANDS);
  });
  // every golden vector reads back to its exact text, confirmed by its check chord
  const dir = join(import.meta.dir, "..", "..", "vectors");
  const spec = JSON.parse(readFileSync(join(dir, "cases.json"), "utf8"));
  for (const c of spec.cases) {
    test(c.id, () => {
      const w = decodeWav(readFileSync(join(dir, `${c.id}-mono.wav`)));
      const d = decode(toMono(w));
      expect(d.symbol).toBe(c.text);
      expect(d.word).toBe(c.word);
      expect(d.checked).toBe(true);
    }, 20000);
  }
  // the envelope: two utterances in one capture come back as two
  test("back to back", () => {
    const [a, b] = spec.cases.slice(3, 5);
    const xa = toMono(decodeWav(readFileSync(join(dir, `${a.id}-mono.wav`))));
    const xb = toMono(decodeWav(readFileSync(join(dir, `${b.id}-mono.wav`))));
    const x = new Float64Array(xa.length + xb.length);
    x.set(xa);
    x.set(xb, xa.length);
    expect(decodeAll(x).map((d) => d.symbol)).toEqual([a.text, b.text]);
  }, 20000);
  // noise without an envelope is not Tesh
  test("noise yields nothing", () => {
    let seed = 7;
    const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
    for (const amp of [0.001, 0.05, 0.5]) {
      const x = Float64Array.from({ length: 48000 * 2 }, () => amp * rnd());
      expect(decodeAll(x)).toEqual([]);
    }
  });
});

// the learned recognizer (models/web, tools/recognizer_export_web.py) reads
// every golden vector, confirmed by its check chord
describe("recognizer", () => {
  const dir = join(import.meta.dir, "..", "..", "vectors");
  const web = join(import.meta.dir, "..", "..", "models", "web");
  const spec = JSON.parse(readFileSync(join(dir, "cases.json"), "utf8"));
  const net = loadRecognizer(JSON.parse(readFileSync(join(web, "recognizer.json"), "utf8")), readFileSync(join(web, "recognizer.bin")).buffer as ArrayBuffer);
  for (const c of spec.cases) {
    test(c.id, () => {
      const found = recognizeAll(net, toMono(decodeWav(readFileSync(join(dir, `${c.id}-mono.wav`)))));
      expect(found.map((d) => d.symbol)).toEqual([c.text]);
      expect(found[0].checked).toBe(true);
    }, 60000);
  }
});
