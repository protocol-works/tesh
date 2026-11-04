#!/usr/bin/env bun
// tesh render "<tesh>" [-o out.wav] [--mono]
// tesh check  "<tesh>"
// tesh format "<tesh>" [--sym | --word]
// tesh parse  "<tesh>"           prints IR as JSON
// Text may also be piped on stdin.

import { writeFileSync, readFileSync } from "node:fs";
import { parse } from "./parse";
import { format } from "./format";
import { TeshError } from "./grammar";
import { loadBank } from "./bank";
import { renderWav } from "./index";

const [cmd, ...rest] = process.argv.slice(2);
const flags = new Set(rest.filter((a) => a.startsWith("-")));
const outIdx = rest.indexOf("-o");
const out = outIdx >= 0 ? rest[outIdx + 1] : undefined;
const positional = rest.filter((a, i) => !a.startsWith("-") && rest[i - 1] !== "-o");
const text = (positional[0] ?? (process.stdin.isTTY ? "" : readFileSync(0, "utf8"))).trim();

function usage(): never {
  console.error(`usage:
  tesh render "<tesh>" [-o out.wav] [--mono]
  tesh check  "<tesh>"
  tesh format "<tesh>" [--sym | --word]
  tesh parse  "<tesh>"`);
  process.exit(2);
}

if (!cmd || !text) usage();

try {
  switch (cmd) {
    case "check":
      parse(text);
      console.log("valid");
      break;
    case "parse":
      console.log(JSON.stringify(parse(text), null, 2));
      break;
    case "format": {
      const ir = parse(text);
      console.log(format(ir, flags.has("--word") ? "word" : "sym"));
      break;
    }
    case "render": {
      const wav = renderWav(text, { bank: loadBank(), channels: flags.has("--mono") ? 1 : 2 });
      const path = out ?? "tesh.wav";
      writeFileSync(path, wav);
      console.log(`${path} (${format(parse(text), "sym")})`);
      break;
    }
    default:
      usage();
  }
} catch (e) {
  if (e instanceof TeshError) {
    console.error(`invalid Tesh: ${e.message}`);
    process.exit(1);
  }
  throw e;
}
