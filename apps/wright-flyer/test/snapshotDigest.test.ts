// The flight's receipt: the same snapshots give the same digest on every run, and snapshots that
// differ in any bit give another, where or however slightly they differ.

import assert from "node:assert/strict";
import { test } from "node:test";
import { EngineClient, SnapshotDigest } from "../src/kernel/engineClient.ts";
import { type EngineMessage, type EngineRequest, K, SNAPSHOT_F64S } from "../src/kernel/protocol.ts";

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

test("queued replies from a replaced flight cannot change the new flight or its receipt", (t) => {
  let port: QueuedWorker;
  class QueuedWorker {
    onmessage!: (event: { data: EngineMessage }) => void;
    starts: number[] = [];
    constructor() { port = this; }
    postMessage(msg: EngineRequest): void {
      if (msg.type === "start") this.starts.push(msg.runId);
    }
    terminate(): void {}
  }
  const previous = Object.getOwnPropertyDescriptor(globalThis, "Worker");
  Object.defineProperty(globalThis, "Worker", { configurable: true, value: QueuedWorker });
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, "Worker", previous);
    else Reflect.deleteProperty(globalThis, "Worker");
  });
  const events: string[] = [];
  const client = new EngineClient({
    onReady: ({ first }) => events.push(`ready ${first.timeS}`),
    onSnapshot: (snapshot) => events.push(`frame ${snapshot.timeS}`),
    onRefusal: () => events.push("refusal"),
    onFatal: () => events.push("fatal"),
  });
  // Restart the same scenario while its first ready and frame are still in transit.
  client.start("kittyHawkDec17", 12, true);
  client.start("kittyHawkDec17", 12, true);
  const [oldRun, run] = port!.starts;
  assert.equal(typeof run, "number");
  assert.notEqual(oldRun, run);
  const send = (data: EngineMessage) => port!.onmessage({ data });
  const first = new Float64Array(SNAPSHOT_F64S);
  const next = first.slice();
  next[K.timeS] = 0.1;
  const ready = {
    type: "ready", scenario: 0, stepS: 0.1, trimCanardRad: 0, words: first,
    cardJson: JSON.stringify({
      mass_kg: 340, ixx_kg_m2: 5, iyy_kg_m2: 6, izz_kg_m2: 7, rho_kg_m3: 1.2,
      rail_length_m: 18, rail_cg_height_m: 1, canard_stop_rad: 0.5, catapult: false,
    }),
  } as const;
  send({ ...ready, runId: oldRun! });
  send({ type: "frame", stepMs: 1, words: next, runId: oldRun! });
  send({ type: "fatal", message: "old failure", runId: oldRun! });
  assert.deepEqual(events, []);
  assert.equal(client.snapshotCount(), 0);

  send({ ...ready, runId: run! });
  send({ type: "refusal", message: "old refusal", runId: oldRun! });
  send({ type: "frame", stepMs: 1, words: next, runId: run! });
  const expected = new SnapshotDigest();
  expected.add(first);
  expected.add(next);
  assert.deepEqual(events, ["ready 0", "frame 0.1"]);
  assert.equal(client.receipt(), expected.hex);
  assert.equal(client.snapshotCount(), 2);

  // A current-run frame that fails decoding must not alter accepted history.
  const invalid = next.slice();
  invalid[K.lift] = NaN;
  send({ type: "frame", stepMs: 1, words: invalid, runId: run! });
  assert.deepEqual(events, ["ready 0", "frame 0.1", "fatal"]);
  assert.equal(client.receipt(), expected.hex);
  assert.equal(client.snapshotCount(), 2);
});
