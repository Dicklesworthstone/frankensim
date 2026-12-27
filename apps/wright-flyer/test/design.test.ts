// The aircraft a visitor may change: the sliders, the address and the engine have to mean the same machine.

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  asBuilt, atPosition, BALANCE, type Design, DESIGN_1903, DESIGN_1905, DESIGN_SLIDERS, designFrom, designFromParams, designIntoParams, designNumbers, designValues, doublingS, positionOf,
  readStability, sameDesign, stabilityText,
} from "../src/design.ts";
import { deepestPart, outlineOf } from "../src/flightView.ts";
import { decodeSnapshot, K, SCENARIO, SNAPSHOT_F64S, STEP_S } from "../src/kernel/protocol.ts";
import { browserEngine, skipBrowser } from "./flyerTestEngine.ts";

const design = (query: string): Design => designFromParams(new URLSearchParams(query));

const YEARS = [1903, 1905] as const;

test("a slider rests on the machine's exact value and every other position is a round number", () => {
  for (const year of YEARS) {
    const machine = asBuilt(year);
    for (const slider of DESIGN_SLIDERS) {
      const rest = slider.built[year];
      assert.equal(atPosition(slider, rest, year), machine[slider.key], slider.label);
      const near = slider.toSi(rest);
      assert.ok(Math.abs(near - machine[slider.key]) <= slider.toSi(slider.step) / 2 + 1e-12, `${slider.label}: ${year} is ${machine[slider.key]}, not ${near}`);
      for (let p = slider.low; p <= slider.high; p += slider.step) {
        assert.equal(positionOf(slider, atPosition(slider, p, year), year), p, `${slider.label} at ${p}`);
      }
    }
  }
});

test("an address carries a changed aircraft and says nothing of the one of 1903", () => {
  const changed = design("cg=-12&elevator=6.5&droop=0&power=18&warp=4.5");
  assert.deepEqual(changed, { year: 1903, cgForwardM: -0.12, elevatorAreaM2: 6.5, wingDroopM: 0, enginePowerW: 18 * 745.7, warpStopRad: (4.5 * Math.PI) / 180, stabilizer: false });
  const params = new URLSearchParams("wind=21&cg=3");
  designIntoParams(changed, params);
  assert.deepEqual(designFromParams(params), changed);
  designIntoParams(DESIGN_1903, params);
  assert.equal(params.toString(), "wind=21");
  assert.ok(sameDesign(design("elevator=40&droop=12.3&power=&warp=x"), DESIGN_1903), "what no slider has is left at 1903");
  assert.deepEqual(designFrom(designNumbers(changed)), changed);
  assert.equal(designFrom([1903, 0, 0, 0, 0]), null);
  assert.equal(designFrom([...designValues(changed), 2]), null, "a stabilizer is there or it is not");
  assert.equal(designFrom([1903, 0.001, ...designNumbers(DESIGN_1903).slice(2)]), null, "between two positions");
  assert.equal(designFrom([1904, ...designNumbers(DESIGN_1903).slice(1)]), null, "a machine the page does not have");
});

test("an address names the machine of 1905, and a value it leaves out is that machine's", () => {
  assert.deepEqual(design("aircraft=1905"), DESIGN_1905);
  const heavy = design("aircraft=1905&cg=10");
  assert.deepEqual(heavy, { ...DESIGN_1905, cgForwardM: 0.1 });
  const params = new URLSearchParams("wind=21&droop=25");
  designIntoParams(heavy, params);
  assert.equal(params.toString(), "wind=21&aircraft=1905&cg=10");
  assert.deepEqual(designFrom(designNumbers(heavy)), heavy);
  const modern = design("stabilizer=1");
  assert.deepEqual(modern, { ...DESIGN_1903, stabilizer: true });
  assert.equal(sameDesign(modern, DESIGN_1903), false);
  assert.deepEqual(designFrom(designNumbers(modern)), modern);
  assert.deepEqual([...designValues(modern)], [...designValues(DESIGN_1903)], "the airframe is the same");
  designIntoParams(modern, params);
  assert.equal(params.toString(), "wind=21&stabilizer=1");
  designIntoParams(DESIGN_1903, params);
  assert.equal(params.toString(), "wind=21");
  assert.equal(sameDesign({ ...DESIGN_1903, year: 1905 }, DESIGN_1903), false, "the same five values make another aircraft of the other machine");
});

test("wings that hang lower reach the sand sooner, and a larger elevator reaches farther", () => {
  const at = (roll: number, pitch: number, z: number): ReturnType<typeof decodeSnapshot> => {
    const words = new Float64Array(SNAPSHOT_F64S);
    words[K.roll] = roll;
    words[K.pitch] = pitch;
    words[K.posZ] = z;
    return decodeSnapshot(words);
  };
  const depth = (query: string, s: ReturnType<typeof decodeSnapshot>): number => deepestPart(s, outlineOf(design(query)))?.depthM ?? 0;
  const banked = at(0.15, 0, -1.4);
  assert.equal(deepestPart(banked, outlineOf(DESIGN_1903))?.part, "right wing");
  assert.ok(Math.abs(depth("droop=50", banked) - depth("", banked) - 0.246 * Math.cos(0.15)) < 1e-9);
  assert.ok(depth("droop=0", banked) < depth("", banked));
  const nosedown = at(0, -1.2, -2.5);
  assert.equal(deepestPart(nosedown, outlineOf(DESIGN_1903))?.part, "elevator");
  assert.ok(depth("elevator=8", nosedown) > depth("", nosedown));
});

test("the page says what a design's pitch means", () => {
  const of1903 = { levelSpeedMps: 13, staticMargin: -0.26, growthPerS: 1.4, swingRadS: 0 };
  assert.equal(doublingS(of1903)?.toFixed(2), "0.50");
  assert.equal(
    stabilityText(of1903, null),
    "Hands off, the nose runs away: any error doubles every 0.50 s. It would balance itself only with its weight 26% of the wing's chord farther forward.",
  );
  const calmer = stabilityText({ ...of1903, staticMargin: -0.1, growthPerS: 0.7 }, of1903);
  assert.match(calmer, /doubles every 0\.99 s\. The machine of 1903: 0\.50 s\./);
  const steady = stabilityText({ ...of1903, staticMargin: 0.05, growthPerS: -0.1 }, of1903);
  assert.match(steady, /comes back to level flight by itself.*5% of the wing's chord ahead/);
  assert.match(stabilityText({ ...of1903, swingRadS: 1 }, of1903), /the swings double/);
});

test("the sliders stay inside the engine's limits, and both machines are the engine's to the last bit", { skip: skipBrowser }, async () => {
  const { flyer_design_ranges } = await browserEngine();
  for (const year of YEARS) {
    const ranges = JSON.parse(flyer_design_ranges(year)) as { name: string; registered: number; low: number; high: number; source: string }[];
    assert.deepEqual(ranges.map((r) => r.name), ["cg_forward_m", "elevator_area_m2", "wing_droop_m", "engine_power_w", "warp_stop_rad"]);
    assert.deepEqual([year, ...ranges.map((r) => r.registered)], [...designValues(asBuilt(year))]);
    for (const [k, slider] of DESIGN_SLIDERS.entries()) {
      const { low, high, source } = ranges[k]!;
      assert.ok(atPosition(slider, slider.low, year) >= low && atPosition(slider, slider.high, year) <= high, `${slider.label} leaves ${low} to ${high}`);
      assert.ok(source.length > 0);
    }
  }
});

test("weight farther forward steadies the nose, in the engine's answer and in the flight", { skip: skipBrowser }, async () => {
  const engine = await browserEngine();
  const forward = design(`cg=${BALANCE.high}`);
  const [before, after] = [DESIGN_1903, forward].map((d) => readStability(engine.flyer_pitch_stability(designValues(d)))) as [ReturnType<typeof readStability>, ReturnType<typeof readStability>];
  console.log(JSON.stringify({ of1903: before, forward: after }));
  assert.ok(before.staticMargin < 0, "the machine of 1903 does not balance itself");
  assert.ok(after.staticMargin > before.staticMargin + 0.05, `${before.staticMargin} to ${after.staticMargin}`);
  assert.ok(after.growthPerS < before.growthPerS, `${before.growthPerS} to ${after.growthPerS}`);

  // The same nudge of the elevator, then hands off: how far the nose has gone after two seconds.
  const strayed = (d: Design): number => {
    const run = (nudge: number): number => {
      const sim = engine.FlyerDynamicAircraft.with_design(SCENARIO.airborneTrim, 0, designValues(d));
      const words = new Float64Array(SNAPSHOT_F64S);
      for (let i = 0; i < Math.round(2 / STEP_S); i += 1) {
        sim.set_controls(i < 3 ? nudge : 0, 0, 1, 0, 0, 0);
        sim.advance(STEP_S, 1);
      }
      sim.snapshot_into(words);
      sim.free();
      return decodeSnapshot(words).eulerRad[1];
    };
    return Math.abs(run(0.01) - run(0));
  };
  const [loose, steadier] = [strayed(DESIGN_1903), strayed(forward)];
  assert.ok(steadier < loose, `the nose strays ${steadier} rad with the weight forward, ${loose} rad as in 1903`);
});

test("the engine refuses an aircraft it cannot fly, in words a visitor can read", { skip: skipBrowser }, async () => {
  const { flyer_pitch_stability } = await browserEngine();
  assert.throws(() => flyer_pitch_stability(Float64Array.of(1903, 0, 40, 0.254, 8948, 0.148)), (why) => {
    assert.equal(why, "elevator_area_m2 must lie between 2 and 9 m^2, not 40");
    return true;
  });
});
