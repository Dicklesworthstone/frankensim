// The experiment cards tell a visitor what will happen. Each test here runs a card's own `apply` on
// the shipped engine in the page's 20 ms steps and holds every number the card states against it:
// `says` is the wording on the card, `value` what the engine gave, `within` the rounding allowed.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import initWasm, { SteamTurbineSim } from "../src/wasm-pkg/fs_steam_turbine.js";
import { decodeSnapshot, STATUS_LABELS } from "../src/snapshotLayout.ts";
import { EXPERIMENTS } from "../src/experiments.ts";
import { FIXED_DT_S } from "../src/turbineWorkerCore.ts";

const here = dirname(fileURLToPath(import.meta.url));
await initWasm({ module_or_path: readFileSync(resolve(here, "../src/wasm-pkg/fs_steam_turbine_bg.wasm")) });

/** Run a card for `seconds`; `at(t)` is the snapshot of the step that ends at `t` seconds. */
function run(id, seconds) {
  const card = EXPERIMENTS.find((e) => e.id === id);
  assert.ok(card, `no card ${id}`);
  const sim = new SteamTurbineSim();
  card.apply(sim);
  const snaps = [];
  for (let k = 0; k < Math.round(seconds / FIXED_DT_S); k++) {
    assert.ok(sim.step(FIXED_DT_S), `${id} at ${(k * FIXED_DT_S).toFixed(2)} s: ${sim.last_error()}`);
    snaps.push(decodeSnapshot(sim.snapshot()));
  }
  sim.free();
  return {
    snaps,
    at: (t) => snaps[Math.round(t / FIXED_DT_S) - 1],
    /** Time [s] of the first step for which `holds` is true. */
    first: (holds) => {
      const k = snaps.findIndex(holds);
      assert.ok(k >= 0, `${id}: never within ${seconds} s`);
      return (k + 1) * FIXED_DT_S;
    },
    states: (says, stated, value, within) => {
      assert.ok(`${card.summary} ${card.whatToWatch}`.includes(says), `card ${id} does not say "${says}"`);
      assert.ok(Math.abs(value - stated) <= within, `card ${id} says "${says}"; the engine gives ${value}`);
    },
  };
}

const status = (s) => STATUS_LABELS[s.statusCode].text;
const nominal = run("nominal", 2);
const base = nominal.at(2);

test("nominal", () => {
  const n = nominal;
  n.states("about 8.6 kPa", 8.6, base.condKpa, 0.1);
  n.states("about 51 MW", 51, base.elecMw, 0.5);
  n.states("42% CHP", 42, base.chpEffPct, 0.5);
  n.states("29.5% electric", 29.5, base.elecEffPct, 0.1);
  n.states("91% dryness", 91, 100 * base.lpQualityX, 0.5);
  const swing = run("chp_swing", 6);
  const s = swing.at(6);
  n.states("(53% in CHP Swing)", 53, s.chpEffPct, 0.5);
  swing.states("from 7.6 to", 7.6, base.extFlowKgS, 0.05);
  swing.states("to 17.5 kg/s", 17.5, s.extFlowKgS, 0.05);
  swing.states("from 100 to", 100, base.condDutyMw, 0.5);
  swing.states("to 91 MW", 91, s.condDutyMw, 0.5);
  swing.states("from 42% to 53%", 53, s.chpEffPct, 0.5);
});

test("load rejection", () => {
  const e = run("load_rejection", 6);
  const top = Math.max(...e.snaps.map((s) => s.rpm));
  e.states("about 3,140 rpm", 3140, top, 5);
  e.states("below the 3,300 rpm overspeed trip", 0, e.snaps.filter((s) => status(s).startsWith("TRIP")).length, 0);
  assert.ok(e.at(6).rpm < e.at(3).rpm && e.at(6).rpm > 3100, "it comes back, and slowly");
});

test("air in the condenser", () => {
  const e = run("air_ingress", 6);
  const s = e.at(6);
  e.states("falls by half", 0.5, s.hCondWm2K / base.hCondWm2K, 0.05);
  e.states("from about 8.6", 8.6, base.condKpa, 0.1);
  e.states("to 13 kPa", 13, s.condKpa, 0.3);
  e.states("falls by about 1 MW", 1, base.elecMw - s.elecMw, 0.1);
});

test("oil whip", () => {
  const e = run("oil_whip", 12);
  e.states("within a second", 0.5, e.first((s) => status(s) === "TRIP: VIBRATION"), 0.5);
  assert.ok(e.at(1).spectralAbscissaPerS > 0, "max Re(λ) is past zero");
  const s = e.at(12);
  assert.ok(s.breakerClosed, "the card says the breaker stays closed");
  e.states("at 3,000 rpm", 3000, s.rpm, 3);
  e.states("about half running speed", 0.5, s.dominantWhirlHz / (s.rpm / 60), 0.03);
  e.states("about 25 Hz", 25, s.dominantWhirlHz, 1);
});

test("cold start", () => {
  const e = run("cold_start", 60);
  const [early, late] = [e.at(1), e.at(60)];
  e.states("40 bar", 40, early.liveSteamBar, 0);
  e.states("340 °C", 340, early.liveSteamC, 1e-6);
  e.states("breaker open", 0, Number(late.breakerClosed), 0);
  const metal = (early.tHpRotorC + early.tHpCasingC + early.tIpRotorC + early.tIpCasingC) / 4;
  e.states("about 40 °C metal", 40, metal, 3);
  e.states("a few hundred rpm per minute", 300, (late.rpm - early.rpm) * (60 / 59), 110);
  e.states("about 3,200 rpm", 3200, late.crit1Rpm, 30);
  assert.ok(late.tHpRotorC - early.tHpRotorC > late.tHpCasingC - early.tHpCasingC, "the rotor warms first");
  assert.ok(late.diffExpansionMm > early.diffExpansionMm, "and expands ahead of the casing");
});

test("wet steam", () => {
  const e = run("wet_steam", 4);
  const s = e.at(4);
  e.states("from 91% to about 81.5%", 81.5, 100 * s.lpQualityX, 0.3);
  e.states("from 79% to", 79, base.iplpEtaPct, 0.5);
  e.states("to 73%", 73, s.iplpEtaPct, 0.5);
});

test("labyrinth rub", () => {
  const e = run("labyrinth_rub", 1);
  assert.ok(e.first((s) => status(s) === "TRIP: VIBRATION") < 1);
  assert.ok(e.at(1).esvOpen < 0.05, "the trip shuts the stop valve");
  const touch = e.snaps.find((s) => s.rubForceKn > 0);
  assert.ok(touch && Math.max(...e.snaps.map((s) => s.sealExcursionUm)) > 175, "the shaft crosses the 175 µm gap");
});

test("lube oil loss", () => {
  const e = run("lube_failure", 40);
  e.states("from 145", 145, base.frontFilmUm, 0.5);
  e.states("to about 30 µm", 30, e.at(40).frontFilmUm, 1);
  const hot = e.first((s) => Math.max(s.tFrontBrgC, s.tRearBrgC) >= 110);
  e.states("past the 110 °C alarm after about 20 s", 20, hot, 1.5);
  assert.equal(status(e.at(40)), "ALARM");
  e.states("to about half within 40 s", 0.5, e.at(40).elecMw / base.elecMw, 0.03);
  // The end takes 450 simulated seconds, too long for this suite: here only that both go on.
  const bearing = (s) => Math.max(s.tFrontBrgC, s.tRearBrgC);
  assert.ok(e.at(40).elecMw < e.at(30).elecMw && bearing(e.at(40)) > bearing(e.at(30)), "it goes on");
});
