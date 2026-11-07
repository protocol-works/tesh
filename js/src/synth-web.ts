// The browser bundle for speaking Tesh: parse (symbol or word form), format,
// and render with a root bank fetched by the page.
import { decodeWav, toMono } from "./wav";
import type { Bank } from "./render";
import { defaultLexicon } from "./grammar";

export { parse } from "./parse";
export { format } from "./format";
export { render } from "./render";
export { defaultLexicon } from "./grammar";

/** A root bank from fetched WAV files, keyed by root id. */
export function bankFromWavs(files: Record<string, ArrayBuffer>): Bank {
  const bank: Bank = new Map();
  for (const r of defaultLexicon.roots) {
    const buf = files[r.id];
    if (!buf) throw new Error(`missing root sound: ${r.id}`);
    bank.set(r.id, Float64Array.from(toMono(decodeWav(new Uint8Array(buf)))));
  }
  return bank;
}
