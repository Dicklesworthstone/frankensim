// A recorded flight: it plays back what the engine returned, a link carries all it takes to fly it
// again, and the porpoising report measures the flight it is given.

import assert from "node:assert/strict";
import { test } from "node:test";
import { DESIGN_1903, designFromParams, designValues } from "../src/design.ts";
import { decodeFlight, encodeFlight, FlightReplay, type FlightRecord } from "../src/flightRecord.ts";
import { viewFromSnapshot } from "../src/flightView.ts";
import { accumulate, emptyFacts, outOfSite, parseCard, SnapshotDigest } from "../src/kernel/engineClient.ts";
import {
  configureGusts,
  controlAngles,
  decodeSnapshot,
  type FlightSnapshot,
  type Launch,
  pilotThrottle,
  SCENARIO,
  SNAPSHOT_F64S,
  STEP_S,
  type StepInput,
} from "../src/kernel/protocol.ts";
import { noseAngles, porpoised, porpoiseSentence, readPorpoise } from "../src/porpoise.ts";
import { liveEngine, skipEngine } from "./flyerTestEngine.ts";

type Pilot = (seen: readonly FlightSnapshot[]) => Omit<StepInput, "assist"> | null;

/** Fly a launch as the worker does, one input a step, until it ends, the pilot stops or `steps` have passed. */
async function fly(launch: Launch, pilot: Pilot, steps = 900): Promise<FlightRecord> {
  const { FlyerDynamicAircraft } = await liveEngine();
  const sim = FlyerDynamicAircraft.with_design(SCENARIO[launch.scenario], launch.headwindMps, designValues(launch.design));
  try {
    configureGusts(sim, launch.gustSeed, launch.headwindMps);
    sim.set_assist(launch.assist);
    const throttle = pilotThrottle();
    const digest = new SnapshotDigest();
    const snapshots: FlightSnapshot[] = [];
    const air: Float64Array[] = [];
    const inputs: StepInput[] = [];
    let facts = emptyFacts();
    let power = 1;
    const read = (): void => {
      const words = new Float64Array(SNAPSHOT_F64S);
      sim.snapshot_into(words);
      digest.add(words);
      snapshots.push(decodeSnapshot(words));
      const around = new Float64Array(sim.air_len);
      sim.air_into(around);
      air.push(around);
      facts = accumulate(facts, snapshots.at(-1)!);
      if (snapshots.length > 1) power = throttle(words);
    };
    read();
    while (inputs.length < steps && facts.ended === null && !outOfSite(snapshots.at(-1)!)) {
      const hands = pilot(snapshots);
      if (hands === null) break;
      const input = { ...hands, assist: launch.assist };
      const { canardOffsetRad, warpRad } = controlAngles(input, launch.design.warpStopRad);
      inputs.push(input);
      try {
        sim.set_controls(canardOffsetRad, warpRad, power, -launch.headwindMps, 0, 0);
        sim.advance(STEP_S, 1);
      } catch (err) {
        facts = { ...facts, ended: { refusal: String(err), timeS: facts.last!.timeS } };
        break;
      }
      read();
    }
    return {
      launch,
      engine: "00000000",
      stepS: STEP_S,
      card: parseCard(sim.card_json()),
      trimCanardRad: sim.trim_canard_rad,
      snapshots,
      air,
      inputs,
      facts,
      digest: digest.hex,
    };
  } finally {
    sim.free();
  }
}

const LEVEL: Launch = { scenario: "airborneTrim", headwindMps: 0, assist: false, gustSeed: null, design: DESIGN_1903 };

/** A pilot who sees the nose `delaySteps` late and pulls against it. */
const latePilot = (delaySteps: number, gain: number): Pilot => (seen) => {
  const level = seen[0]!.eulerRad[1];
  const nudge = seen.length < 6 ? 20 : 0;
  const late = seen[seen.length - 1 - delaySteps];
  const error = late === undefined ? 0 : late.eulerRad[1] - level;
  return { canard: Math.max(-1000, Math.min(1000, Math.round(nudge - gain * error))), warp: 0 };
};

test("a link carries every input and every launch setting exactly", () => {
  const inputs: StepInput[] = [];
  for (let i = 0; i < 700; i += 1) {
    inputs.push({ canard: Math.round(1000 * Math.sin(i / 9)), warp: i < 300 ? 0 : 300 - (i % 7) * 100, assist: i > 40 && i < 500 });
  }
  const flight = {
    launch: { scenario: "kittyHawkDec17", headwindMps: 27 / 2.2369362920544, assist: false, gustSeed: 18446744073709551615n, design: designFromParams(new URLSearchParams("aircraft=1905&stabilizer=1&cg=7&elevator=6.5&droop=-10&power=16&warp=11.5")) },
    engine: "0badc0de",
    inputs,
    digest: "0123456789abcdef",
  } as const;
  const word = encodeFlight(flight);
  assert.match(word, /^[\w.~-]+$/, "nothing in it needs escaping in an address");
  assert.deepEqual(decodeFlight(word), flight);
});

test("a link this page cannot fly is refused", () => {
  const good = encodeFlight({
    launch: LEVEL,
    engine: "0badc0de",
    inputs: [{ canard: 1000, warp: 0, assist: false }],
    digest: "0123456789abcdef",
  });
  assert.notEqual(decodeFlight(good), null);
  const parts = good.split("~");
  const change = (at: number, text: string): string => parts.map((part, i) => (i === at ? text : part)).join("~");
  const overTravel = encodeFlight({ launch: LEVEL, engine: "0badc0de", inputs: [{ canard: 1001, warp: 0, assist: false }], digest: "0123456789abcdef" });
  for (const bad of ["", "1", change(0, "2"), change(1, "xyz"), change(2, "9"), change(3, "400"), change(3, ""), change(4, "-1"),
    change(5, "3"), change(5, parts[5]!.replace("0.148", "0.3")), change(5, parts[5]!.replace("1903", "1904")), change(5, `${parts[5]!}_1`), change(6, "00"), change(7, ""), change(7, "A"), change(7, "gA"), change(7, "_____w"), overTravel]) {
    assert.equal(decodeFlight(bad), null, bad);
  }
});

test("the flight in a link comes out the same, snapshot for snapshot", { skip: skipEngine }, async () => {
  const launch: Launch = { scenario: "kittyHawkDec17", headwindMps: 27 / 2.2369362920544, assist: true, gustSeed: 19031217n, design: { ...DESIGN_1903, wingDroopM: 0 } };
  const first = await fly(launch, (seen) => ({ canard: Math.round(300 * Math.sin(seen.length / 20)), warp: seen.length > 120 ? 40 : 0 }), 200);
  const shared = decodeFlight(encodeFlight(first));
  assert.ok(shared !== null);
  const again = await fly(shared.launch, (seen) => shared.inputs[seen.length - 1] ?? null);
  assert.equal(again.digest, first.digest);
  assert.deepEqual(again.snapshots, first.snapshots);
  const other = await fly({ ...shared.launch, gustSeed: 19031218n }, (seen) => shared.inputs[seen.length - 1] ?? null);
  assert.notEqual(other.digest, first.digest, "another wind is another flight");
});

test("a replay shows every recorded state at its own time, and lies between two of them otherwise", { skip: skipEngine }, async () => {
  const record = await fly(LEVEL, latePilot(0, 2000), 60);
  const origin = [1, 2, 3] as const;
  const replay = new FlightReplay(record);
  replay.advance(0);
  for (const s of record.snapshots) {
    replay.seek(s.timeS);
    assert.deepEqual({ ...replay.view(origin), omegaPropRadS: s.omegaProp }, viewFromSnapshot(s, origin, LEVEL.design));
    assert.equal(replay.now().snapshot, s);
  }
  const [a, b] = [record.snapshots[10]!, record.snapshots[11]!];
  replay.seek((a.timeS + b.timeS) / 2);
  const [from, to] = [viewFromSnapshot(a, origin, LEVEL.design), viewFromSnapshot(b, origin, LEVEL.design)];
  assert.ok(Math.abs(replay.view(origin).position[0] - (from.position[0] + to.position[0]) / 2) < 1e-9);
  assert.equal(replay.now().snapshot, a);
  assert.equal(replay.now().input, record.inputs[9], "the input that led to the state on show");

  replay.seek(0);
  replay.rate = 0.25;
  replay.advance(1);
  assert.ok(Math.abs(replay.timeS - 0.25) < 1e-12, "a quarter of the speed");
  replay.advance(1e3);
  assert.equal(replay.timeS, record.snapshots.at(-1)!.timeS);
  assert.equal(replay.playing, false, "it stops at the end");
  replay.toggle();
  assert.equal(replay.timeS, record.snapshots[0]!.timeS, "and plays from the start again");
});

test("the nose angle carries on past the vertical, and a bank does not touch it", () => {
  const at = (roll: number, pitch: number) => ({ eulerRad: [roll, pitch, 0] }) as unknown as FlightSnapshot;
  const degrees = (path: FlightSnapshot[]) => noseAngles(path).map((a) => Math.round((a * 180) / Math.PI));
  const d = Math.PI / 180;
  // All the way round, nose up and nose down: past the vertical the engine's roll is half a turn and its pitch comes back.
  const round = [0, 40, 80, 100, 140, 180, 220, 260, 280, 320, 360];
  const folded = (a: number) => at(Math.cos(a * d) < 0 ? Math.PI : 0, Math.asin(Math.sin(a * d)));
  assert.deepEqual(degrees(round.map(folded)), round);
  assert.deepEqual(degrees(round.map((a) => folded(-a))), round.map((a) => -a || 0));
  assert.deepEqual(degrees([0, 60, 100, 170, -170, -100].map((roll) => at(roll * d, 10 * d))), [10, 10, 10, 10, 10, 10]);
});

test("a machine that goes over backwards is not said to porpoise", { skip: skipEngine }, async () => {
  const over = readPorpoise(await fly(LEVEL, () => ({ canard: 600, warp: 0 }), 120));
  assert.ok(over !== null && over.overS !== null, "the lever held back takes it over the top");
  assert.equal(porpoised(over), false);
  assert.match(porpoiseSentence(over), /went past the vertical/);
});

test("a pilot who answers later makes the swings grow faster", { skip: skipEngine }, async () => {
  const reports = [];
  for (const delaySteps of [0, 3, 6]) {
    const flown = await fly(LEVEL, latePilot(delaySteps, 4000), 240);
    const report = readPorpoise(flown);
    assert.ok(report !== null);
    const nose = noseAngles(flown.snapshots);
    const farthestDeg = (Math.max(...nose.map((a) => Math.abs(a - nose[0]!))) * 180) / Math.PI;
    console.log(`delay ${(delaySteps * STEP_S).toFixed(2)} s: measured ${report.delayS?.toFixed(2)} s, doubling ${report.doublingS?.toFixed(2)} s, feeding ${report.feedingShare.toFixed(2)}, swings ${report.turns.length - 1}: ${porpoiseSentence(report)}`);
    reports.push({ given: delaySteps * STEP_S, farthestDeg, ...report });
  }
  const [prompt, late, later] = reports as [(typeof reports)[0], (typeof reports)[0], (typeof reports)[0]];
  // Nobody answers at once: the elevator itself takes a moment to turn. The swings stay under half a degree for 8 s.
  assert.ok(prompt.farthestDeg < 0.5, `a pilot who answers at once lets the nose go ${prompt.farthestDeg.toFixed(2)} degrees`);
  assert.ok(late.farthestDeg > 5 * prompt.farthestDeg && later.farthestDeg > 2 * late.farthestDeg, `${late.farthestDeg.toFixed(1)} and ${later.farthestDeg.toFixed(1)} degrees`);
  for (const r of [late, later]) {
    assert.ok(r.delayS !== null && Math.abs(r.delayS - r.given) < 0.06, `the delay is measured: ${r.delayS} for ${r.given}`);
    assert.ok(r.doublingS !== null && r.doublingS > 0, "the swings grow");
  }
  assert.ok(later.doublingS! < late.doublingS! && later.doublingS! < 2, "a fifth of a second late, the swings double within two seconds");
  assert.ok(later.feedingShare > late.feedingShare, "and the elevator feeds them for more of the time");
});
