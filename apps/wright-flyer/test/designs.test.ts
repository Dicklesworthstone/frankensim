// The search over designs: every design meets the same winds, and the search finds an optimum that is planted for it.

import assert from "node:assert/strict";
import { test } from "node:test";
import { atPosition, type Design, DESIGN_1903, DESIGN_SLIDERS, positionOf, sameDesign } from "../src/design.ts";
import { fly, PRACTISED_PILOTS } from "../src/missions/december17.ts";
import { beats, FOLLOWED_S, FRESH, type Score, scoreOf, SEARCHED, searchDesign, windOf } from "../src/missions/designs.ts";
import { browserEngine, skipBrowser } from "./flyerTestEngine.ts";

const worst = (worstS: number, meanS = worstS): Score => ({ worstS, meanS, middleS: meanS, middleM: 0, stillFlying: 0, flights: 8 });

/** A made-up aircraft whose worst flight is longest at `best`, which no slider reaches in one stride. */
const planted = (best: Design) => (designs: Design[]): Promise<Score[]> =>
  Promise.resolve(designs.map((d) => worst(-DESIGN_SLIDERS.reduce((sum, s) => sum + (((positionOf(s, d[s.key], d.year) - positionOf(s, best[s.key], d.year)) / (s.high - s.low)) ** 2), 0))));

test("the search finds the best design wherever it is planted", async () => {
  const corners: number[][] = [[-20, 2.5, -50, 9, 0], [12, 8, 50, 24, 14.5], [7, 6.5, -15, 19, 3.5], [0, 4.5, 25, 12, 8.5]];
  for (const positions of corners) {
    const best: Design = { ...DESIGN_1903, ...Object.fromEntries(DESIGN_SLIDERS.map((s, k) => [s.key, atPosition(s, positions[k]!, 1903)])) };
    const found = await searchDesign(DESIGN_1903, planted(best), 500);
    assert.ok(found.finished);
    assert.deepEqual(found.best.design, best);
    const twice = found.tried.some((t, i) => found.tried.findIndex((u) => sameDesign(u.design, t.design)) !== i);
    assert.equal(twice, false, "no design is flown twice");
  }
});

test("a search that runs out of designs says so and keeps the best it has", async () => {
  const best = { ...DESIGN_1903, cgForwardM: 0.12, warpStopRad: 0 };
  const found = await searchDesign(DESIGN_1903, planted(best), 12);
  assert.equal(found.finished, false);
  assert.ok(found.tried.length <= 12);
  assert.ok(found.tried.every((t) => !beats(t.score, found.best.score)));
});

test("the worst flight decides, then the mean, and a design the engine refuses loses to every other", () => {
  assert.ok(beats(worst(5, 6), worst(4, 60)));
  assert.ok(beats(worst(5, 7), worst(5, 6)));
  assert.equal(beats(worst(5, 6), worst(5, 6)), false);
  assert.ok(beats(scoreOf([{ durationS: 0, distanceM: 0, end: "never left the sand" }]), scoreOf([])));
  assert.deepEqual(scoreOf([{ durationS: 4, distanceM: 10, end: "touched the sand" }, { durationS: 60, distanceM: 400, end: "still flying" }]), {
    worstS: 4, meanS: 32, middleS: 32, middleM: 205, stillFlying: 1, flights: 2,
  });
});

test("the days of the search and the fresh ones are different days, and both are the same for every design", () => {
  const seeds = (set: typeof SEARCHED | typeof FRESH): bigint[] => Array.from({ length: set.days }, (_, k) => windOf(set, k).gustSeed);
  const all = [...seeds(SEARCHED), ...seeds(FRESH)];
  assert.equal(new Set(all).size, all.length);
  assert.deepEqual(windOf(SEARCHED, 5), windOf(SEARCHED, 5));
});

test("two designs in the same wind differ by the design alone", { skip: skipBrowser }, async () => {
  const engine = await browserEngine();
  const day = windOf(SEARCHED, 0);
  const once = fly(engine, day, PRACTISED_PILOTS, { design: DESIGN_1903, power: 1 }, 8);
  assert.deepEqual(fly(engine, day, PRACTISED_PILOTS, { design: DESIGN_1903, power: 1 }, 8), once);
  assert.notDeepEqual(fly(engine, day, PRACTISED_PILOTS, { design: { ...DESIGN_1903, enginePowerW: 18 * 745.7 }, power: 1 }, 8), once);
  assert.ok(once.durationS <= 8 && FOLLOWED_S > 59);
});
