// Pack one complete solve. No decoder, recording, track mix or DSP here.
// node tools/bassoon-pack.mjs RAW NEW_OUTPUT
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { closeSync, mkdirSync, openSync, readSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { gzipSync } from "node:zlib";

const [, , source, out] = process.argv;
const rate = 48000, seconds = 335, page = 5, pascals = 2.5;
const duration = rate * seconds;
const detail = [0, 3, 4, 5, 6, 15];
const database = { pascals, seconds, page, planes: true, listen: {}, body: [], tip: [], onset: [] };
mkdirSync(out);

function file(tag, count) {
  const path = join(source, tag + ".f32");
  assert.equal(statSync(path).size, count * 4, path);
  return openSync(path);
}

function read(fd, count) {
  const block = new Float32Array(count);
  for (let at = 0; at < block.byteLength; ) {
    const n = readSync(fd, block, at, block.byteLength - at);
    assert(n > 0, "incomplete pressure record");
    at += n;
  }
  return block;
}

const written = new Set();
function save(bytes) {
  const digest = createHash("sha256").update(bytes).digest("hex").slice(0, 24);
  if (!written.has(digest)) writeFileSync(join(out, digest + ".bin"), bytes, { flag: "wx" });
  written.add(digest);
  return digest;
}

// Each field gets its own scale in physical units on each page. Column
// order lets the deflater see repeated positions of the individual keys.
// Keep the high bytes together so small changes don't hide long runs.
function fields(block, width, columns) {
  const rows = block.length / width;
  const channels = columns?.length ?? width;
  const bytes = Buffer.alloc(channels * (4 + 2 * rows));
  for (let c = 0; c < channels; c++) {
    const index = columns?.[c] ?? c;
    let peak = 0;
    for (let k = index; k < block.length; k += width) peak = Math.max(peak, Math.abs(block[k]));
    assert(Number.isFinite(peak), "nonfinite simulation field");
    bytes.writeFloatLE(peak / 32767, c * 4);
    if (peak === 0) continue;
    let offset = 4 * channels + rows * c;
    for (let k = index; k < block.length; k += width) {
      const word = Math.round(block[k] * 32767 / peak);
      bytes[offset] = word & 255;
      bytes[offset + rows * channels] = word >> 8;
      offset++;
    }
  }
  return save(gzipSync(bytes, { level: 5 }));
}

for (const mic of ["seat", "near", "loft"]) {
  const left = file(mic + "-l", duration), right = file(mic + "-r", duration);
  const blocks = [], envelope = [], check = createHash("sha256");
  let peak = 0;
  const count = page * rate;
  for (let second = 0; second < seconds; second += page) {
    const l = read(left, count), r = read(right, count);
    const raw = Buffer.alloc(count * 4);
    let square = 0;
    for (let i = 0; i < count; i++) {
      peak = Math.max(peak, Math.abs(l[i]), Math.abs(r[i]));
      assert(peak < pascals, "outside fixed microphone scale at " + mic);
      raw.writeInt16LE(Math.round(l[i] * 32767 / pascals), 4 * i);
      raw.writeInt16LE(Math.round(r[i] * 32767 / pascals), 4 * i + 2);
      square += l[i] ** 2 + r[i] ** 2;
      if ((i + 1) % 4800 === 0) {
        envelope.push(Math.round(10000 * Math.sqrt(square / 9600)));
        square = 0;
      }
    }
    check.update(raw);
    const rle = spawnSync("flac", ["-5", "-s", "--no-padding", "--no-seektable", "--force-raw-format",
      "--endian=little", "--sign=signed", "--bps=16", "--sample-rate=" + rate,
      "--channels=2", "--input-size=" + raw.length, "-c", "-"], { input: raw, maxBuffer: 2 ** 22 });
    assert.equal(rle.status, 0, rle.stderr?.toString());
    blocks.push(save(rle.stdout));
  }
  database.listen[mic] = { blocks, envelope, peak, sha: check.digest("hex") };
  closeSync(left);
  closeSync(right);
  console.log(mic, "peak", peak, "Pa");
}

// Only views that resolve a cycle need the 48 kHz reed packets. The
// first attack can also be stepped at every actual 288 kHz substep.
const body = file("body", seconds * 240 * 256);
const tip = file("reed", duration * 16);
const onset = file("event", 6 * rate * 16);
for (let second = 0; second < seconds; second += page) {
  // Bring the sampled area and width to the slower views too. A signed
  // gap alone loses partial seating at the two edges and tongue contact.
  const rows = page * 240;
  const mechanics = read(body, rows * 256), joined = new Float32Array(rows * 259);
  for (let i = 0; i < page * 2; i++) {
    const half = read(tip, rate * 8);
    database.tip.push(fields(half, 16, detail));
    for (let j = 0; j < 120; j++) {
      const k = 120 * i + j, last = (200 * j + 199) * 16;
      assert.equal(mechanics[256 * k + 251], half[last + 3], "asynchronous probe clocks");
      joined.set(mechanics.subarray(256 * k, 256 * (k + 1)), k * 259);
      joined.set(half.subarray(last + 4, last + 7), k * 259 + 256);
    }
  }
  database.body.push(fields(joined, 259));
}
for (let i = 0; i < 20; i++) database.onset.push(fields(read(onset, 6 * rate * 16 / 20), 16));
for (const fd of [body, tip, onset]) closeSync(fd);
writeFileSync(join(out, "take.json"), JSON.stringify(database), { flag: "wx" });
