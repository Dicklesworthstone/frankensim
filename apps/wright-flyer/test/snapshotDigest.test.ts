// The flight's receipt: the same snapshots give the same digest on every run, and snapshots that
// differ in any bit give another, where or however slightly they differ.

import assert from "node:assert/strict";
import { test } from "node:test";
import { SnapshotDigest } from "../src/kernel/engineClient.ts";

const words = (...values: number[]): Float64Array => Float64Array.from(values);

/** Two snapshots folded in: a fixed one, then the one under test. */
const flight = (last: Float64Array): string => {
  const digest = new SnapshotDigest();
  digest.add(words(0, 1, -2.5, 3));
  digest.add(last);
  return digest.hex;
};

test("the same snapshots give the same digest, whatever the run", () => {
  const a = new SnapshotDigest();
  const b = new SnapshotDigest();
  for (const w of [words(0, 1, -2.5, 3), words(1e300, 5e-324, -0)]) {
    a.add(w);
    b.add(Float64Array.from(w));
  }
  assert.equal(a.hex, b.hex);
  assert.match(a.hex, /^[0-9a-f]{16}$/);
  assert.equal(a.words, 7);
});

test("a snapshot that differs in one bit gives another digest, and so does one in another order", () => {
  const base = flight(words(7, 8, 9, 1));
  // 1 + 2^-52 prints as 1, and -0 prints as 0: the receipt reads bits, not printed values.
  assert.notEqual(base, flight(words(7, 8, 9, 1 + Number.EPSILON)));
  assert.notEqual(flight(words(7, 8, 9, 0)), flight(words(7, 8, 9, -0)));
  assert.notEqual(base, flight(words(7, 9, 8, 1)));
  assert.equal(base, flight(words(7, 8, 9, 1)));
});

test("a digest starts over with the flight: no words, and nothing carried over", () => {
  const fresh = new SnapshotDigest();
  assert.equal(fresh.words, 0);
  assert.equal(fresh.hex, "811c9dc59e3779b9");
});
