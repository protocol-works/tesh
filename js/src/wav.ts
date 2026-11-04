// Minimal WAV codec. Writes 32-bit float (default) or 16-bit PCM. Reads 16/24-bit
// PCM and 32-bit float,
// any channel count (downmixed to mono by averaging when mono is requested).

export function encodeWav(channels: Float32Array[], sampleRate: number, bits: 16 | 32 = 32): Uint8Array {
  const nch = channels.length;
  const n = channels[0]?.length ?? 0;
  const bps = bits / 8;
  const dataBytes = n * nch * bps;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const str = (o: number, s: string) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i));
  };
  str(0, "RIFF");
  v.setUint32(4, 36 + dataBytes, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, bits === 32 ? 3 : 1, true); // IEEE float or PCM
  v.setUint16(22, nch, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * nch * bps, true);
  v.setUint16(32, nch * bps, true);
  v.setUint16(34, bits, true);
  str(36, "data");
  v.setUint32(40, dataBytes, true);
  let o = 44;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < nch; c++) {
      const x = channels[c][i];
      if (bits === 32) v.setFloat32(o, x, true);
      else v.setInt16(o, Math.max(-32768, Math.min(32767, Math.round(x * 32768))), true);
      o += bps;
    }
  }
  return new Uint8Array(buf);
}

export type DecodedWav = { sampleRate: number; channels: Float32Array[] };

export function decodeWav(bytes: Uint8Array): DecodedWav {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (o: number) => String.fromCharCode(...bytes.subarray(o, o + 4));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a WAV file");
  let o = 12;
  let fmt: { format: number; nch: number; sr: number; bits: number } | null = null;
  while (o + 8 <= bytes.length) {
    const id = tag(o);
    const size = v.getUint32(o + 4, true);
    const body = o + 8;
    if (id === "fmt ") {
      let format = v.getUint16(body, true);
      if (format === 0xfffe) format = v.getUint16(body + 24, true); // extensible
      fmt = {
        format,
        nch: v.getUint16(body + 2, true),
        sr: v.getUint32(body + 4, true),
        bits: v.getUint16(body + 14, true),
      };
    } else if (id === "data") {
      if (!fmt) throw new Error("WAV data before fmt");
      const { format, nch, sr, bits } = fmt;
      const bps = bits / 8;
      const n = Math.floor(size / (bps * nch));
      const channels = Array.from({ length: nch }, () => new Float32Array(n));
      for (let i = 0; i < n; i++) {
        for (let c = 0; c < nch; c++) {
          const p = body + (i * nch + c) * bps;
          let s: number;
          if (format === 3 && bits === 32) s = v.getFloat32(p, true);
          else if (format === 1 && bits === 16) s = v.getInt16(p, true) / 32768;
          else if (format === 1 && bits === 24) {
            const b = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
            s = ((b << 8) >> 8) / 8388608;
          } else throw new Error(`unsupported WAV format ${format}/${bits}`);
          channels[c][i] = s;
        }
      }
      return { sampleRate: sr, channels };
    }
    o = body + size + (size % 2);
  }
  throw new Error("WAV has no data chunk");
}

export function toMono(w: DecodedWav): Float32Array {
  if (w.channels.length === 1) return w.channels[0];
  const n = w.channels[0].length;
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (const ch of w.channels) s += ch[i];
    y[i] = s / w.channels.length;
  }
  return y;
}
