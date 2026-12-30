import assert from "node:assert/strict";
import { gzipSync } from "node:zlib";
import { floats, pageBytes, scales, steps, tip, unpackPage } from "../src/dudukPage.ts";
import { flac16 } from "./flac.mjs";

/** A page of measurements from tools/duduk.py as it travels: the inverse of
 * unpackPage(), checked byte for byte before it is handed over. */
export async function packPage(page) {
  assert.equal(page.length, pageBytes);
  const bytes = new Uint8Array(page), data = bytes.buffer;
  const rest = new Uint8Array(pageBytes - 2 * tip[1] * tip[2]);
  let p = 0;
  for (const [start, size] of scales) {
    rest.set(bytes.subarray(start, start + size), p);
    p += size;
  }
  for (const [start, height, width] of floats) {
    const n = height * width;
    for (let c = 0; c < width; c++)
      for (let r = 0, from = start + 4 * c; r < height; r++, p++, from += 4 * width)
        for (let k = 0; k < 4; k++) rest[p + k * n] = bytes[from + k];
    p += 3 * n;
  }
  for (const [start, height, width] of steps) {
    const n = height * width, values = new Int16Array(data, start, n);
    for (let c = 0; c < width; c++)
      for (let r = 0, before = 0; r < height; r++, p++) {
        const x = values[r * width + c], change = (x - before) << 16 >> 16;
        const folded = (change << 1) ^ (change >> 31);
        rest[p] = folded;
        rest[p + n] = folded >> 8;
        before = x;
      }
    p += n;
  }
  assert.equal(p, rest.length);
  const flac = flac16(new Int16Array(data, tip[0], tip[1] * tip[2]), tip[2], 48000);
  const head = Buffer.alloc(4);
  head.writeUInt32LE(flac.length);
  const file = Buffer.concat([head, flac, gzipSync(rest)]);
  const back = await unpackPage(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
  assert(Buffer.from(back).equals(bytes), "The page does not come back whole");
  return file;
}
