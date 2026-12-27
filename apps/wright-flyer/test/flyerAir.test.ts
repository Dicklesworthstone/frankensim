// The air around the Flyer as the page draws it: the engine's own package answers through `AirTracer`, on the
// records a real flight leaves. What the pictures show has to be what the aircraft flies in.

import assert from "node:assert/strict";
import { test } from "node:test";
import { recordsFor } from "../src/air/airClient.ts";
import { FORCE_LOOK, forceColor, forceTotals, momentArc, newtonsPerMetre, roundUp, share, speedRange, spinRange } from "../src/air/airLook.ts";
import { AIR, type AirAsk, ARROW, REMEMBERED_STEPS, SEEN, SMOKE_STEPS, type Views } from "../src/air/airProtocol.ts";
import { AirTracer } from "../src/air/airTracer.ts";
import { DESIGN_1903, designValues } from "../src/design.ts";
import { SCENARIO, STEP_S } from "../src/kernel/protocol.ts";
import { browserEngine, skipBrowser } from "./flyerTestEngine.ts";

const OFF: Views = { forces: false, streamlines: false, vortices: false, smoke: false, wind: null, probe: null };
const AIRCRAFT = { scenario: SCENARIO.airborneTrim, design: DESIGN_1903 };

/** The air records of a flight in the air, one a step, the first before it. */
async function flown(steps: number): Promise<{ pkg: Awaited<ReturnType<typeof browserEngine>>; air: Float64Array[] }> {
  const pkg = await browserEngine();
  const sim = new pkg.FlyerDynamicAircraft(AIRCRAFT.scenario, 4);
  sim.set_assist(true);
  sim.set_gusts(19031217n, 0.6, 0.4, 0.13, 2.5, 2.0, 1.0);
  const read = (): Float64Array => {
    const words = new Float64Array(sim.air_len);
    sim.air_into(words);
    return words;
  };
  const air = [read()];
  for (let i = 0; i < steps; i += 1) {
    sim.advance(STEP_S, 1);
    air.push(read());
  }
  sim.free();
  return { pkg, air };
}

const ask = (records: Float64Array[], fresh: boolean, views: Views, letGo = false): AirAsk => ({ id: 1, aircraft: AIRCRAFT, records, fresh, views, letGo });

test("the pictures are the air the aircraft flies in", { skip: skipBrowser }, async () => {
  const { pkg, air } = await flown(60);
  const tracer = new AirTracer(pkg.FlyerAirView);
  const at: [number, number, number] = [-3, 3, 0];
  const answer = tracer.answer(
    ask(air, true, { forces: true, streamlines: true, vortices: true, smoke: true, wind: { centre: [-3, 0, 0], halfM: 7, seen: "aboard" }, probe: { at, rides: true } }),
  );

  // The drawn vortices, in the drawn air, carry what the solver put on the wings.
  const [drawn, solved] = answer.wingCheck;
  assert.ok(solved > 2000, `the wings carry ${solved} N`);
  assert.ok(Math.abs(drawn - solved) < 0.02 * solved, `${drawn} N drawn of ${solved} N`);

  // The arrows add up to the sum's arrow, and the weight is the aircraft's. The forces are the step's and are turned by
  // the attitude at its end, so they miss by as much as the nose turned within the step.
  const forces = answer.forces!;
  const sum = [0, 0, 0];
  let net: number[] = [];
  for (let i = 0; i < forces.length; i += 7) {
    const vector = Array.from(forces.subarray(i + 4, i + 7));
    if (forces[i] === ARROW.net) net = vector;
    else if (forces[i] !== ARROW.moment) vector.forEach((x, k) => (sum[k]! += x));
  }
  assert.ok(Math.hypot(...sum.map((x, k) => x - net[k]!)) < 1e-3 * solved, `${sum} is not ${net}`);
  assert.ok(Math.abs(forceTotals(forces).get("weight")! - 340.2 * 9.80665) < 1);

  // The probe is the engine's own number at the same place, part by part.
  const view = new pkg.FlyerAirView(AIRCRAFT.scenario, designValues(AIRCRAFT.design));
  view.show(air.at(-1)!);
  const place = view.to_world(Float64Array.from(at));
  const probe = answer.probe!;
  assert.deepEqual(probe.at, Array.from(place));
  assert.deepEqual([...probe.wind, ...probe.wings, ...probe.propellers, probe.spreading], Array.from(view.probe(place[0]!, place[1]!, place[2]!)));
  assert.ok(probe.wings[2] > 0.3, `behind a wing the air sinks: ${probe.wings}`);
  assert.ok(Math.abs(probe.spreading) < 1e-5, `it keeps its volume: ${probe.spreading}`);
  const newest = probe.history.subarray(-4);
  assert.equal(newest[0], answer.timeS);
  assert.deepEqual(Array.from(newest.subarray(1)), Array.from(view.velocities(place, SEEN.ground)));

  // Streamlines start ahead of the wings and end behind them; some speed up and some slow down on the way.
  const lines = answer.streamlines!;
  const count = lines.speed.length / lines.each;
  assert.ok(count >= 8, `${count} lines`);
  const north = (line: number, i: number): number => lines.at[3 * (line * lines.each + i)]!;
  for (let line = 0; line < count; line += 1) assert.ok(north(line, 0) - north(line, lines.each - 1) > 10, `line ${line} does not pass the aircraft`);
  assert.ok(Math.max(...lines.speed) > 1.05 * answer.airspeedMps && Math.min(...lines.speed) < 0.97 * answer.airspeedMps);

  // Every wind arrow stands above the sand, and far from the wings meets the aircraft at about its airspeed.
  const wind = answer.wind!;
  assert.equal(wind.at.length, 3 * 5 * 9 * 4);
  for (let i = 0; i < wind.at.length; i += 3) {
    assert.ok(wind.at[i + 2]! < 0);
    const speed = Math.hypot(wind.velocity[i]!, wind.velocity[i + 1]!, wind.velocity[i + 2]!);
    assert.ok(speed > 0.5 * answer.airspeedMps && speed < 2 * answer.airspeedMps, `${speed} m/s`);
  }

  // Vortex lines: bound ones and legs, of both senses.
  const vortices = answer.vortices!;
  const legs = Array.from({ length: vortices.length / 8 }, (_, i) => vortices[8 * i]!);
  assert.ok(legs.includes(0) && legs.includes(1));
  const spins = legs.map((_, i) => vortices[8 * i + 7]!);
  assert.ok(Math.min(...spins) < 0 && Math.max(...spins) > 0);
  view.free();
  tracer.dispose();
  console.log(JSON.stringify({ suite: "wf-flyer-air", step: "pictures", points: answer.points, ms: Number(answer.ms.toFixed(1)), drawn, solved }));
});

test("smoke and the probe's history are the same whether switched on early, late or after a jump", { skip: skipBrowser }, async () => {
  const { pkg, air } = await flown(80);
  const views: Views = { ...OFF, smoke: true, probe: { at: [-2, -3, 0.4], rides: true } };

  // On from the start, a step at a time, as in flight.
  const early = new AirTracer(pkg.FlyerAirView);
  let seen = early.answer(ask([air[0]!], true, views));
  assert.equal(seen.smoke!.at.length, 3 * seen.smoke!.seeds, "one puff a seed at first");
  for (const record of air.slice(1)) seen = early.answer(ask([record], false, views));
  assert.equal(seen.smoke!.at.length, 3 * seen.smoke!.seeds * SMOKE_STEPS);

  // Off in flight, and switched on in a pause: a question with no new step in it.
  const late = new AirTracer(pkg.FlyerAirView);
  late.answer(ask(air, true, OFF));
  const paused = late.answer(ask([], false, views));
  assert.deepEqual(paused.smoke, seen.smoke);
  assert.deepEqual(paused.probe, seen.probe);

  // Watched again from the middle: the steps before it come along.
  const jumped = early.answer(ask(air.slice(0, 41), true, views));
  const there = late.answer(ask(air.slice(0, 41), true, views));
  assert.deepEqual(jumped.smoke, there.smoke);
  assert.equal(jumped.timeS, air[40]![AIR.timeS]);
  assert.equal(jumped.probe!.history.length, 4 * 41);

  // The newest puffs are at the seeds, the oldest have drifted back past the aircraft by about its airspeed.
  const { at, seeds } = seen.smoke!;
  const oldest = 3 * seeds * (SMOKE_STEPS - 1);
  const drift = seen.airspeedMps * (SMOKE_STEPS - 1) * STEP_S;
  for (let k = 0; k < seeds; k += 1) {
    const behind = at[3 * k]! - at[oldest + 3 * k]!;
    assert.ok(Math.abs(behind - drift) < 0.25 * drift, `seed ${k}: ${behind} m behind, ${drift} m of air went by`);
  }
  early.dispose();
  late.dispose();
});

test("a puff let go at the probe is followed step by step", { skip: skipBrowser }, async () => {
  const { pkg, air } = await flown(40);
  const tracer = new AirTracer(pkg.FlyerAirView);
  // It stays over the sand, out to the side, where the air is the wind.
  const start: [number, number, number] = [air[0]![AIR.position]!, 60, -20];
  const views: Views = { ...OFF, probe: { at: start, rides: false } };
  tracer.answer(ask(air.slice(0, 11), true, views));
  tracer.answer(ask([], false, views, true));
  const end = tracer.answer(ask(air.slice(11), false, views));
  const track = end.track!;
  assert.equal(track.length, 3 * (1 + 30));
  assert.deepEqual(Array.from(track.subarray(0, 3)), start);
  let north = start[0];
  for (let i = 11; i <= 40; i += 1) north += 0.5 * (air[i - 1]![AIR.wind]! + air[i]![AIR.wind]!) * (air[i]![AIR.timeS]! - air[i - 1]![AIR.timeS]!);
  assert.ok(Math.abs(track.at(-3)! - north) < 0.1, `${track.at(-3)} is not ${north}`);
  assert.equal(tracer.answer(ask(air.slice(0, 5), true, views)).track, null, "a jump ends it");
  tracer.dispose();
});

test("the worker is sent the steps it lacks, and the ones before a jump", () => {
  const air = Array.from({ length: 400 }, (_, i) => Float64Array.of(i));
  const first = recordsFor({ air, index: 390 } as never, null);
  assert.equal(first.fresh, true);
  assert.deepEqual([first.records.length, first.records[0]![0], first.records.at(-1)![0]], [REMEMBERED_STEPS, 390 - REMEMBERED_STEPS + 1, 390]);
  const next = recordsFor({ air, index: 392 } as never, { air, index: 390 });
  assert.deepEqual([next.fresh, next.records.map((r) => r[0])], [false, [391, 392]]);
  assert.deepEqual(recordsFor({ air, index: 392 } as never, { air, index: 392 }), { records: [], fresh: false });
  const back = recordsFor({ air, index: 20 } as never, { air, index: 392 });
  assert.deepEqual([back.fresh, back.records.length], [true, 21]);
  assert.equal(recordsFor({ air: [...air], index: 393 } as never, { air, index: 392 }).fresh, true, "another flight");
});

test("the legends say what is drawn", () => {
  const arrows = FORCE_LOOK.flatMap((look) => [...look.arrows]);
  assert.deepEqual([...arrows].sort((a, b) => a - b), Object.values(ARROW), "every arrow has one colour");
  assert.equal(new Set(FORCE_LOOK.map((look) => look.color)).size, FORCE_LOOK.length);
  assert.equal(forceColor(ARROW.struts), forceColor(ARROW.drag));
  assert.ok(newtonsPerMetre(ARROW.weight) > newtonsPerMetre(ARROW.lift));

  const forces = Float64Array.of(ARROW.lift, 0, 0, 0, 0, 3, -4, ARROW.lift, 9, 9, 9, 0, 0, -4, ARROW.struts, 0, 0, 0, -2, 0, 0, ARROW.drag, 0, 0, 0, -1, 0, 0);
  const totals = forceTotals(forces);
  assert.equal(totals.get("lift"), Math.hypot(3, 8));
  assert.equal(totals.get("drag"), 3);
  assert.equal(totals.get("thrust"), 0);

  assert.equal(momentArc(-250), Math.PI / 2);
  assert.ok(momentArc(1e6) < 2 * Math.PI);
  assert.deepEqual([0.3, 1, 1.2, 4.9, 7, 20].map(roundUp), [0.5, 1, 2, 5, 10, 20]);
  assert.deepEqual([share(5, [0, 10]), share(-1, [0, 10]), share(11, [0, 10])], [0.5, 0, 1]);
  assert.deepEqual(speedRange("aboard", 14, 12), [10, 18]);
  assert.deepEqual(speedRange("ground", 14, 12), [0, 16]);
  assert.equal(spinRange(Float64Array.of(1, 0, 0, 0, 0, 0, 0, -3.2)), 5);
});
