import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { FlacReader } from "../src/flac.ts";

const file = readFileSync(new URL(
  "../../../data/instruments/descriptions/clarinet/performances/mozart-lab-10b-stand.flac", import.meta.url));
// The encoder stores the MD5 of the samples it was given.
const wanted = file.subarray(26, 42).toString("hex");

function decode(bytes, piece) {
  const md5 = createHash("md5"), starts = [];
  const flac = new FlacReader((samples, count, at) => {
    starts.push(at);
    const width = flac.bits / 8, out = Buffer.alloc(count * samples.length * width);
    let k = 0;
    for (let i = 0; i < count; i++) for (const x of samples) k = out.writeIntLE(x[i], k, width);
    md5.update(out);
  });
  for (let i = 0; i < bytes.length; i += piece) flac.push(bytes.subarray(i, i + piece));
  const early = flac.known;
  flac.end();
  return { flac, early, starts, md5: md5.digest("hex") };
}

test("G0 · a recording decodes to the encoder's own samples, however its bytes arrive", () => {
  for (const piece of [1, 977, 65536, file.length]) {
    const { flac, early, starts, md5 } = decode(file, piece);
    assert.equal(md5, wanted, "pieces of " + piece);
    assert.equal(flac.known, flac.length);
    // All but the last frames are known before the file has ended.
    assert.ok(early >= flac.length - 3 * (starts[1] - starts[0]));
  }
});

test("G4 · a damaged or shortened recording is refused", () => {
  assert.throws(() => decode(file.subarray(0, file.length - 5000), 65536), /recording/);
  assert.throws(() => decode(file.subarray(4), 65536), /Not a FLAC/);
  for (const at of [9001, 100_003, file.length - 40]) {
    const damaged = Buffer.from(file);
    damaged[at] ^= 16;
    assert.throws(() => decode(damaged, 4096), /recording/, "byte " + at);
  }
});
