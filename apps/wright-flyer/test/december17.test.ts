// The four flights of 17 December 1903 against the page's engine: the draw, the pilot and the score, and two launches
// flown twice. The campaign itself is `node scripts/december17.mjs`, and `--check` shows that the score can tell the
// page's aircraft from two wrong ones.
// Repro: node --test test/december17.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { browserEngine, skipBrowser } from "./flyerTestEngine.ts";
import { DESIGN_1903 } from "../src/design.ts";
import { recordedBesideSimulated, SIMULATED_NOTE } from "../src/hud.ts";
import { engineVersion, launchFromParams, STEP_S, windInAddress } from "../src/kernel/protocol.ts";
import table from "../src/missions/december17.json" with { type: "json" };
import { drawDay, energyScore, fly, LIMIT_S, Pilot, quantile, RECORDED, REGISTERED_PILOTS, summarize, UNKNOWN, visitorLaunch, type SimulatedFlight, PRACTISED_PILOTS, trimPitchRad } from "../src/missions/december17.ts";

test("a day is the same whenever it is drawn, stays inside its ranges and fills them", () => {
  for (const flight of RECORDED) {
    const days = Array.from({ length: 400 }, (_, i) => drawDay(flight, i));
    assert.deepEqual(days[7], drawDay(flight, 7));
    assert.notDeepEqual(days[7], drawDay(flight, 7, 1), "another sample has days of its own");
    const inside = (values: number[], [low, high]: readonly number[]): void => {
      assert.ok(values.every((v) => v >= low! && v <= high!));
      const middle = values.reduce((a, b) => a + b, 0) / values.length;
      // The mean of 400 equal chances lies within a tenth of the range's width of its middle but once in 10^11 times.
      assert.ok(Math.abs(middle - (low! + high!) / 2) < 0.1 * (high! - low!), `${middle} in ${low} to ${high}`);
    };
    inside(days.map((d) => d.headwindMps), flight.windMps);
    inside(days.map((d) => d.windOffTrackDeg), UNKNOWN.windOffTrackDeg.range);
    inside(days.map((d) => d.gustShare), UNKNOWN.gustShare.range);
    inside(days.map((d) => d.gustLengthM), UNKNOWN.gustLengthM.range);
    inside(days.map((d) => d.power), UNKNOWN.power.range);
    inside(days.map((d) => d.aimDeg), UNKNOWN.aimDeg.range);
    assert.deepEqual([...new Set(days.map((d) => d.pilot))].sort(), [0, 1, 2]);
  }
});

test("the wind falls from the first flight to the last, as the readings did", () => {
  const winds = RECORDED.map((f) => f.windMps);
  assert.deepEqual(winds[0], [9.0, 12.07]);
  assert.ok(winds.every((w, i) => i === 0 || (w[0] < winds[i - 1]![0] && w[1] < winds[i - 1]![1])));
  assert.ok(Math.abs(winds[3]![0] - 8.0) < 1e-9 && Math.abs(winds[3]![1] - 10.73) < 1e-9);
});

test("the pilot answers a raised nose with the elevator down, a tenth of a second late and through his arm's lag", () => {
  const pilot = new Pilot(REGISTERED_PILOTS[0]!, 0);
  const at = (n: number): number => pilot.answer({ timeS: n * STEP_S, eulerRad: [0, 0.1, 0], omegaBody: [0, 0, 0] }).canardRad;
  const answers = Array.from({ length: 60 }, (_, n) => at(n));
  assert.ok(answers.slice(0, 3).every((a) => a === 0), "nothing before the reaction time has passed");
  assert.ok(answers[4]! < 0);
  assert.ok(answers.every((a, i) => i === 0 || a <= answers[i - 1]!), "a steady error is approached from one side");
  assert.ok(Math.abs(answers[59]! + 1.6 * 0.1) < 1e-9, "and answered with the registered gain");
});

test("the score is the energy score", () => {
  // Three flights at 0, 1 and 2 along one axis against one at 1: mean distance 2/3, mean over pairs 4/3, half of it 2/3.
  assert.ok(Math.abs(energyScore([[0, 0], [1, 0], [2, 0]], [1, 0]).score) < 1e-12);
  // One at 11 is 10 away from them on average. Leaving out each flight in turn gives 9, 9 and 10.
  const { score, standardError } = energyScore([[0, 0], [1, 0], [2, 0]], [11, 0]);
  assert.ok(Math.abs(score - (10 - 2 / 3)) < 1e-12);
  assert.ok(Math.abs(standardError - 2 / 3) < 1e-12);
  assert.throws(() => energyScore([[0, 0], [1, 1]], [0, 0]), RangeError);
  assert.equal(quantile([4, 1, 3, 2], 0.5), 2.5);
});

test("a refusal by the engine counts as a flight that failed", () => {
  const flight = (distanceM: number, end: SimulatedFlight["end"]): SimulatedFlight =>
    ({ distanceM, durationS: distanceM / 3, end, highestM: 3, runM: 12, refusal: null });
  const row = summarize(RECORDED[0]!, [flight(30, "touched the sand"), flight(5, "engine refused"), flight(60, "touched the sand")]);
  assert.equal(row.days, 3);
  assert.deepEqual(row.ends, { "touched the sand": 2, "never left the sand": 0, "still flying": 0, "engine refused": 1 });
  assert.equal(row.shorter, 2 / 3);
});

test("the page offers each flight's wind with the recorded and the simulated distance", () => {
  for (const flight of RECORDED) {
    const launch = visitorLaunch(flight);
    assert.ok(launch.headwindMps > flight.windMps[0] && launch.headwindMps < flight.windMps[1]);
    const link = new URLSearchParams({ launch: launch.scenario, wind: windInAddress(launch.headwindMps), gust: String(launch.gustSeed) });
    assert.match(link.get("wind")!, /^\d+(\.5)?$/, "a wind the slider can stand on");
    const { assist: _, ...linked } = launchFromParams(link);
    assert.deepEqual(linked, launch, "its address opens the same launch, to the last bit");
  }
  assert.equal(new Set(RECORDED.map((f) => visitorLaunch(f).gustSeed)).size, 4);
  assert.match(recordedBesideSimulated(4), /^852 ft in 59 s that day\. Simulated: [\d,]+ ft in the middle, eight in ten between [\d,]+ and [\d,]+ ft\.$/);
  assert.ok(SIMULATED_NOTE.includes(`${table.days} flights`) && !/NaN|undefined/.test(SIMULATED_NOTE), SIMULATED_NOTE);
});

test("the table on the page was made with the ranges in the code and what the page's engine computes", { skip: skipBrowser }, async () => {
  assert.deepEqual(table.ranges, JSON.parse(JSON.stringify(UNKNOWN)));
  if (table.engine === engineVersion(readFileSync(new URL("../src/wasm-pkg/fs_flyer_wasm_bg.wasm", import.meta.url)))) return;
  // Another build. The same source built in another folder has other bytes, but every flight comes out the same: fly the
  // first day of each row again.
  const engine = await browserEngine();
  for (const [kind, pilots] of [["registered", REGISTERED_PILOTS], ["practised", PRACTISED_PILOTS]] as const) {
    for (const [k, row] of table.flights[kind].entries()) {
      const flown = fly(engine, drawDay(RECORDED[k]!, 0), pilots);
      assert.deepEqual(flown, (row as { firstDay?: SimulatedFlight }).firstDay, `flight ${row.id}, ${kind} pilots: node scripts/december17.mjs --write`);
    }
  }
});

test("a pilot aims from the pitch of level flight, which is not the one on the rail", { skip: skipBrowser }, async () => {
  const engine = await browserEngine();
  const trim = trimPitchRad(engine, DESIGN_1903);
  assert.ok(trim > 0.09 && trim < 0.14, `${trim} rad is not five to eight degrees`);
  // The page's aircraft for half a second, with every elevator angle that is asked of it written down.
  const asked: number[] = [];
  const FlyerDynamicAircraft = {
    with_design: (...launch: Parameters<typeof engine.FlyerDynamicAircraft.with_design>) => {
      const sim = engine.FlyerDynamicAircraft.with_design(...launch);
      const set = sim.set_controls.bind(sim);
      sim.set_controls = (canard, ...others) => {
        if (asked.push(canard) > 15) throw new Error("seen enough");
        set(canard, ...others);
      };
      return sim;
    },
  };
  assert.equal(fly({ FlyerDynamicAircraft } as never, { ...drawDay(RECORDED[0]!, 0), aimDeg: 0 }, PRACTISED_PILOTS).end, "engine refused");
  assert.ok(asked.at(-1)! > 0.04, `on the rail the nose points below his aim, and he pulls it up: ${asked}`);
});

test("the page's engine flies the same day the same way twice", { skip: skipBrowser }, async () => {
  const engine = await browserEngine();
  for (const [flight, day] of [[0, 0], [3, 1]] as const) {
    const drawn = drawDay(RECORDED[flight]!, day);
    const once = fly(engine, drawn);
    assert.deepEqual(fly(engine, drawn), once);
    assert.ok(once.durationS <= LIMIT_S && once.distanceM >= 0 && Number.isFinite(once.highestM));
    // A strong gust lifts it where it stands, and may have pushed it back a little by then.
    assert.ok(once.runM > -1 && once.runM < 20, `it left the 18.3 m rail after ${once.runM} m`);
    assert.notDeepEqual(fly(engine, { ...drawn, gustSeed: drawn.gustSeed ^ 1n }), once, "other gusts, another flight");
  }
});
