// What the page says about its guided experiments, held against the shipped wasm engine: the texts of
// index.html quote these outcomes. The set-ups are those of `runPreset` in src/main.ts.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import initWasm, { PocketWatchSim } from "../src/wasm-pkg/fs_pocket_watch.js";
import { decodeWatchSnapshot } from "../src/snapshotLayout.ts";
import { annealedSpring, CAGE_SWING_S_DAY, HorologicalTimegrapher, runningStatus } from "../src/timegrapher.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
await initWasm({ module_or_path: readFileSync(join(__dirname, "../src/wasm-pkg/fs_pocket_watch_bg.wasm")) });

const POWER_RESERVE_H = 13; // index in escapement_state()
const CRYSTAL_CRACK = 0; // index in damage_and_arc_state()
const N_BALANCE = 10;

const withSim = (fn) => {
  const sim = new PocketWatchSim();
  sim.set_compensated_hairspring(true);
  try {
    return fn(sim);
  } finally {
    sim.free();
  }
};
const run = (sim, labS, each) => {
  for (let i = 1; i <= Math.round(labS * 10); i++) {
    sim.step(0.1);
    each?.(i / 10);
  }
  return decodeWatchSnapshot(sim.snapshot());
};

/** Beats of a watch with a steady rate and a swing that turns with the cage, both in s/day. */
const beatsOf = (seconds, steady, swing) => {
  const flat = [];
  for (let k = 0; k * 0.2 <= seconds; k++) {
    const t = k * 0.2;
    // The rate steady + swing sin(2 pi t / 60) integrated; a fast watch beats early.
    const ahead = (steady * t + (swing * 60 * (1 - Math.cos((2 * Math.PI * t) / 60))) / (2 * Math.PI)) / 86_400;
    flat.push(t - ahead, k % 2, 1);
  }
  return Float64Array.from(flat);
};

test("the mean over a cage turn leaves the swing out and waits for a full turn", () => {
  const tg = new HorologicalTimegrapher();
  tg.ingestImpacts(beatsOf(50, 2.5, 7));
  assert.equal(tg.readings(50).turnMeanSDay, null, "50 s are no full turn");
  let widest = 0;
  for (const seconds of [65, 75, 85, 95, 105, 115]) {
    const t = new HorologicalTimegrapher();
    t.ingestImpacts(beatsOf(seconds, 2.5, 7));
    const r = t.readings(seconds);
    assert.ok(Math.abs(r.turnMeanSDay - 2.5) < 0.1, `mean ${r.turnMeanSDay} s/day at ${seconds} s`);
    widest = Math.max(widest, Math.abs(r.rateSDay - 2.5));
  }
  assert.ok(widest > 3, `the momentary rate must swing for this to show anything: ${widest}`);
});

test("the page's verdict on a running watch", () => {
  assert.equal(runningStatus(280, null, null).detail, "Measuring the rate");
  assert.equal(runningStatus(300, 6.8, null).detail, "Timing one turn of the cage");
  assert.equal(runningStatus(316, -7.8, -0.7).detail, "Within chronometer limits");
  assert.equal(runningStatus(316, 2, 9).detail, "Outside chronometer limits");
  assert.equal(runningStatus(150, 0, 0).detail, "Multiphysics perturbed", "a collapsed amplitude is no chronometer's");
  assert.equal(runningStatus(290, -50, 0).detail, "Multiphysics perturbed", "a rate far out is no swing of the cage");
});

test("the untouched watch swings through the limits and keeps them over a cage turn", () =>
  withSim((sim) => {
    const tg = new HorologicalTimegrapher();
    let lo = Infinity;
    let hi = -Infinity;
    const seen = new Set();
    const s = run(sim, 125, (t) => {
      tg.ingestImpacts(sim.timegrapher_drain());
      if (t < 5 || t % 5 !== 0) return;
      const now = decodeWatchSnapshot(sim.snapshot());
      lo = Math.min(lo, now.measuredRateSPerDay);
      hi = Math.max(hi, now.measuredRateSPerDay);
      const r = tg.readings(now.labTimeS);
      const status = runningStatus(now.balanceAmplitudeDeg, r.rateSDay, r.turnMeanSDay);
      assert.equal(status.tone, "ok", `at ${t} s: rate ${r.rateSDay}, mean ${r.turnMeanSDay}`);
      seen.add(status.detail);
    });
    assert.ok(lo < -4 && hi > 6, `the momentary rate must leave the limits on both sides: ${lo} to ${hi}`);
    assert.ok(Math.max(-lo, hi) < CAGE_SWING_S_DAY, `swing ${lo} to ${hi} s/day`);
    assert.ok(seen.has("Within chronometer limits"), [...seen].join(", "));
    assert.ok(Math.abs(s.balanceAmplitudeDeg - 315) < 5, `card: about 315°, engine: ${s.balanceAmplitudeDeg}°`);
  }));

test("a flame cracks the closed crystal and the nitrogen after it adds nothing", () =>
  withSim((sim) => {
    sim.set_gravity_vector(0, 0, -1);
    sim.set_blowtorch(1, 0, -8, 1.5);
    run(sim, 3);
    const early = sim.damage_and_arc_state()[CRYSTAL_CRACK];
    assert.ok(early > 0.5, `crack after 3 s of flame: ${early}`);
    run(sim, 19);
    const flame = sim.damage_and_arc_state()[CRYSTAL_CRACK];
    sim.set_blowtorch(0, 0, -8, 1.5);
    sim.set_liquid_nitrogen(1, 0, -8, 2.5);
    const s = run(sim, 10);
    assert.ok(s.ln2BoilingPowerW > 50, `the nitrogen must boil: ${s.ln2BoilingPowerW} W`);
    assert.ok(sim.damage_and_arc_state()[CRYSTAL_CRACK] - flame < 0.01, "card: the crystal is already gone");
  }));

test("a watch held in the flame stops with a wound mainspring that lost its temper", () =>
  withSim((sim) => {
    sim.set_blowtorch(1, 0, -25, 1.5);
    const s = run(sim, 95);
    const reserve = () => sim.escapement_state()[POWER_RESERVE_H];
    assert.equal(sim.status_label(), "STOPPED — MAINSPRING UNWOUND");
    assert.ok(s.mainspringWind > 0.5, `turns left on the barrel: ${s.mainspringWind}`);
    assert.ok(s.mainspringTorqueNm < 2e-3, `torque ${s.mainspringTorqueNm} N·m`);
    assert.equal(annealedSpring(s.mainspringWind, reserve(), s.mainspringTorqueNm)?.detail, "Mainspring lost its temper");
    // "Winding does not bring it back": flame off, the barrel wound full, the balance knocked.
    sim.set_blowtorch(0, 0, -25, 1.5);
    sim.wind_crown(1.5);
    sim.wind_crown(1.5);
    sim.trigger_mechanical_shock(500);
    assert.equal(run(sim, 5).totalBeats, s.totalBeats, "the watch must stay stopped");
  }));

test("a spring that ran down is still called unwound", () => {
  assert.equal(annealedSpring(0.01, 0, 1e-4), null);
  assert.equal(annealedSpring(0.2, 0, 6.5e-3), null, "a sound spring stops driving the watch with a fifth of its turns left");
  assert.equal(annealedSpring(0.7, 27, 8e-3), null, "a spring with reserve did not stop the watch");
});

test("the flood stalls the balance, and with the dropper gone the oil stays inside the watch", () =>
  withSim((sim) => {
    sim.set_oil_pour(0.85, 0, -11, 2);
    const flooded = run(sim, 7);
    assert.match(sim.status_label(), /OIL FLOOD/);
    sim.set_oil_pour(0, 0, -11, 2);
    const later = run(sim, 20);
    // The barrel still pushes the wheels through the oil now and then: a few beats where a free watch makes 100.
    const crept = later.totalBeats - flooded.totalBeats;
    assert.ok(crept < 20, `card: viscous drag stalls the balance; ${crept} beats in 20 s`);
    assert.ok(later.nodes[N_BALANCE].oilFilmUm < 10_000, `film ${later.nodes[N_BALANCE].oilFilmUm} µm in a watch about 10 mm thick`);
  }));
