export { parse, contentRoles } from "./parse";
export { format, type Form } from "./format";
export { render, noteHz, type Bank, type RenderOptions } from "./render";
export { encodeWav, decodeWav, toMono } from "./wav";
export { decode } from "./decode";
export { SR } from "./dsp";
export {
  TeshError, grammar, defaultLexicon,
  type Ir, type Sentence, type Clause, type Participant, type Lexicon,
  type Current, type Role, type Op, type Link, type Mood,
} from "./grammar";

import { render, type RenderOptions } from "./render";
import { encodeWav } from "./wav";
import type { Ir } from "./grammar";
import { SR } from "./dsp";

export function renderWav(input: string | Ir, opts: RenderOptions): Uint8Array {
  return encodeWav(render(input, opts), SR);
}
