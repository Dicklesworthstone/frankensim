// The flight's receipt: the same snapshots give the same digest on every run, and snapshots that
// differ in any bit give another, where or however slightly they differ.

import assert from "node:assert/strict";
import { test } from "node:test";
import { DESIGN_1903 } from "../src/design.ts";
import { decodeFlight, encodeFlight, FlightReplay, type FlightRecord } from "../src/flightRecord.ts";
import { describeRun } from "../src/hud.ts";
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
  const records: FlightRecord[] = [];
  const client = new EngineClient({
    onReady: ({ first }) => events.push(`ready ${first.timeS}`),
    onSnapshot: (snapshot) => events.push(`frame ${snapshot.timeS}`),
    onEnd: (record) => {
      events.push("end");
      records.push(record);
    },
    onFatal: () => events.push("fatal"),
    onUnflyable: () => events.push("unflyable"),
  });
  // Restart the same scenario while its first ready and frame are still in transit.
  const launch = { scenario: "kittyHawkDec17", headwindMps: 12, assist: true, gustSeed: null, design: DESIGN_1903 } as const;
  client.start(launch);
  client.start(launch);
  const [oldRun, run] = port!.starts;
  assert.equal(typeof run, "number");
  assert.notEqual(oldRun, run);
  const send = (data: EngineMessage) => port!.onmessage({ data });
  const first = new Float64Array(SNAPSHOT_F64S);
  first[K.posZ] = -1.23; // on its rail, not in the sand
  const next = first.slice();
  next[K.timeS] = 0.1;
  const air = new Float64Array(3); // the client keeps it and does not read it
  const ready = {
    type: "ready", scenario: 0, stepS: 0.1, trimCanardRad: 0, words: first, air, engine: "0badc0de",
    cardJson: JSON.stringify({
      mass_kg: 340, ixx_kg_m2: 5, iyy_kg_m2: 6, izz_kg_m2: 7, rho_kg_m3: 1.2,
      rail_length_m: 18, rail_cg_height_m: 1, canard_stop_rad: 0.5, catapult: false,
    }),
  } as const;
  send({ ...ready, runId: oldRun! });
  const input = { canard: 0, warp: 0, assist: true };
  send({ type: "frame", stepMs: 1, input, words: next, air, runId: oldRun! });
  send({ type: "fatal", message: "old failure", runId: oldRun! });
  assert.deepEqual(events, []);
  assert.equal(client.snapshotCount(), 0);

  send({ ...ready, runId: run! });
  send({ type: "refusal", message: "old refusal", input, runId: oldRun! });
  send({ type: "frame", stepMs: 1, input, words: next, air, runId: run! });
  const expected = new SnapshotDigest();
  expected.add(first);
  expected.add(next);
  assert.deepEqual(events, ["ready 0", "frame 0.1"]);
  assert.equal(client.receipt(), expected.hex);
  assert.equal(client.snapshotCount(), 2);

  // A refused step ends the flight with its reason, and the flight is kept whole: every accepted state, and the
  // input the engine refused after them. It plays back like any other.
  client.start(launch);
  const second = port!.starts.at(-1)!;
  const refusedOn = { canard: 700, warp: 0, assist: true };
  send({ ...ready, runId: second });
  send({ type: "frame", stepMs: 1, input, words: next.slice(), air, runId: second });
  send({ type: "refusal", message: "after 0 steps: no solution", input: refusedOn, runId: second });
  send({ type: "frame", stepMs: 1, input, words: next.slice(), air, runId: second });
  assert.deepEqual(events.splice(2), ["ready 0", "frame 0.1", "end"], "and nothing after its end belongs to it");
  const [record] = records;
  assert.deepEqual(record!.facts.ended, { refusal: "after 0 steps: no solution", timeS: 0.1 });
  assert.deepEqual(record!.inputs, [input, refusedOn]);
  assert.equal(record!.digest, expected.hex);
  assert.match(describeRun(record!.facts, record!.card, "kittyHawkDec17").lines.join(" "), /no solution/);
  const replay = new FlightReplay(record!);
  replay.advance(5);
  assert.equal(replay.now().snapshot.timeS, 0.1);
  assert.deepEqual(decodeFlight(encodeFlight(record!))?.inputs, record!.inputs);

  // A current-run frame that fails decoding must not alter accepted history.
  client.start(launch);
  const third = port!.starts.at(-1)!;
  send({ ...ready, runId: third });
  send({ type: "frame", stepMs: 1, input, words: next.slice(), air, runId: third });
  events.splice(2);
  const invalid = next.slice();
  invalid[K.lift] = NaN;
  send({ type: "frame", stepMs: 1, input, words: invalid, air, runId: third });
  assert.deepEqual(events, ["ready 0", "frame 0.1", "fatal"]);
  assert.equal(client.receipt(), expected.hex);
  assert.equal(client.snapshotCount(), 2);
});
