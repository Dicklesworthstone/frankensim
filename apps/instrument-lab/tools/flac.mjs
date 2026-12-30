import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";

let scratch;
/** 16-bit samples, channels interleaved, as a FLAC file. Needs the flac command. */
export function flac16(samples, channels, rate) {
  // The encoder can only finish the header of a file it can go back in.
  scratch ??= mkdtempSync(resolve(tmpdir(), "flac-"));
  const input = resolve(scratch, "samples.raw"), output = resolve(scratch, "samples.flac");
  writeFileSync(input, samples);
  const { status, stderr } = spawnSync("flac", ["-8", "-s", "-f", "--no-padding", "--no-seektable",
    "--force-raw-format", "--endian=little", "--sign=signed", "--bps=16", "--sample-rate=" + rate,
    "--channels=" + channels, "-o", output, input], { encoding: "utf8" });
  assert.equal(status, 0, "flac: " + stderr);
  return readFileSync(output);
}
