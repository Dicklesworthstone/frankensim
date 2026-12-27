// The engine snapshot as the page reads it: the layout mirrors
// `FlyerFlightSystem::snapshot_into` (crates/fs-flyer-wasm/src/system.rs), and a
// snapshot the engine did not write must never be shown.

import assert from "node:assert/strict";
import { test } from "node:test";
import { GUST_PRESET_WIND_MPS, K, SCENARIO, SCENARIO_INFO, SNAPSHOT_F64S, STEP_S, configureGusts, decodeSnapshot, engineFault, launchFromParams, pilotThrottle } from "../src/kernel/protocol.ts";

/**
 * The engine's word order (`FlyerFlightSystem::snapshot_into`), written out by
 * number rather than through the page's own table: the test then fails when the
 * two disagree, where a writer that used `K` could not.
 */
function syntheticWords(): Float64Array {
  return Float64Array.from([
    4.5, // 0 time_s
    20.25, // 1 pos_world_m[0]
    -0.5, // 2 pos_world_m[1]
    -3.75, // 3 pos_world_m[2]
    13, // 4 vel_world_mps[0]
    0.25, // 5 vel_world_mps[1]
    0.1, // 6 vel_world_mps[2]
    0.02, // 7 euler_rad[0] roll
    0.05, // 8 euler_rad[1] pitch
    -0.01, // 9 euler_rad[2] yaw
    0.001, // 10 omega_body_rad_s[0] p
    -0.002, // 11 omega_body_rad_s[1] q
    0.003, // 12 omega_body_rad_s[2] r
    37.3, // 13 omega_prop_rad_s
    13.1, // 14 airspeed_mps
    0.07, // 15 alpha_rad
    3100, // 16 lift_n
    280, // 17 drag_n
    500, // 18 thrust_n
    1, // 19 lattice_weight
    0, // 20 flag(on_rail)
    1, // 21 flag(rail_released)
    1, // 22 flag(skid_in_contact)
    7, // 23 rail_normal_n
    3336, // 24 skid_normal_n
    12, // 25 skid_friction_n
    0.95, // 26 sliding_distance_m
    100, // 27 airframe_energy_j
    -1.7e-12, // 28 ledger_energy_residual_j
    0.4, // 29 ledger_entropy_j_per_k
    5000, // 30 atmosphere_heat_j
    200, // 31 ground_skid_heat_j
    0.12, // 32 applied_canard_rad
    -0.03, // 33 commanded_warp_rad
    0.1, // 34 commanded_canard_rad
    -12.07, // 35 wind_world_mps[0]
    0.5, // 36 wind_world_mps[1]
    -0.25, // 37 wind_world_mps[2]
    240, // 38 prop_torque_nm
    340.2, // 39 mass_kg
    3336.2, // 40 weight_n
    1, // 41 flag(assist_active)
    2, // 42 newton_iterations
    1 / 30, // 43 dt_accepted_s
    2, // 44 outcome
    0.01, // 45 beta_rad
    135, // 46 steps
    1, // 47 shortenings
  ]);
}

test("the layout has one index per field and no gaps", () => {
  const indices = Object.values(K);
  assert.equal(new Set(indices).size, indices.length, "indices are unique");
  assert.deepEqual([...indices].sort((a, b) => a - b), [...Array(SNAPSHOT_F64S).keys()]);
  assert.equal(K.shortenings, SNAPSHOT_F64S - 1);
});

test("a snapshot decodes word for word", () => {
  const s = decodeSnapshot(syntheticWords());
  assert.equal(s.timeS, 4.5);
  assert.deepEqual(s.posNed, [20.25, -0.5, -3.75]);
  assert.deepEqual(s.velNed, [13, 0.25, 0.1]);
  assert.deepEqual(s.eulerRad, [0.02, 0.05, -0.01]);
  assert.deepEqual(s.omegaBody, [0.001, -0.002, 0.003]);
  assert.equal(s.omegaProp, 37.3);
  assert.equal(s.airspeed, 13.1);
  assert.equal(s.alpha, 0.07);
  assert.equal(s.beta, 0.01);
  assert.equal(s.lift, 3100);
  assert.equal(s.drag, 280);
  assert.equal(s.thrust, 500);
  assert.equal(s.latticeWeight, 1);
  assert.equal(s.onRail, false);
  assert.equal(s.railReleased, true);
  assert.equal(s.skidInContact, true);
  assert.equal(s.railNormal, 7);
  assert.equal(s.skidNormal, 3336);
  assert.equal(s.skidFriction, 12);
  assert.equal(s.slidingDistance, 0.95);
  assert.equal(s.airframeEnergy, 100);
  assert.equal(s.ledgerResidual, -1.7e-12);
  assert.equal(s.entropy, 0.4);
  assert.equal(s.atmosphereHeat, 5000);
  assert.equal(s.groundHeat, 200);
  assert.equal(s.canardApplied, 0.12);
  assert.equal(s.warpCommanded, -0.03);
  assert.equal(s.canardCommanded, 0.1);
  assert.deepEqual(s.windNed, [-12.07, 0.5, -0.25]);
  assert.equal(s.propTorque, 240);
  assert.equal(s.mass, 340.2);
  assert.equal(s.weight, 3336.2);
  assert.equal(s.assistActive, true);
  assert.equal(s.newtonIterations, 2);
  assert.equal(s.dtAccepted, 1 / 30);
  assert.equal(s.outcome, "on-skids");
  assert.equal(s.steps, 135);
  assert.equal(s.shortenings, 1);
});

test("a snapshot the engine did not write is refused", () => {
  assert.throws(() => decodeSnapshot(new Float64Array(SNAPSHOT_F64S - 1)), RangeError);
  assert.throws(() => decodeSnapshot(new Float64Array(SNAPSHOT_F64S + 1)), RangeError);
  const nan = syntheticWords();
  nan[K.lift] = Number.NaN;
  assert.throws(() => decodeSnapshot(nan), /word 16 is not finite/);
  const badOutcome = syntheticWords();
  badOutcome[K.outcome] = 7;
  assert.throws(() => decodeSnapshot(badOutcome), /outcome code 7/);
});

test("scenario numbering matches the engine and the recorded winds are restated", () => {
  assert.equal(SCENARIO.kittyHawkDec17, 0);
  assert.equal(SCENARIO.huffman1904Catapult, 1);
  assert.equal(SCENARIO.airborneTrim, 2);
  assert.equal(SCENARIO_INFO.kittyHawkDec17.headwindMps, 21 * 0.44704, "the wind read at the camp");
  assert.equal(SCENARIO_INFO.kittyHawkDec17.railLengthM, 18.288);
  assert.equal(SCENARIO_INFO.huffman1904Catapult.railLengthM, 30);
  assert.equal(SCENARIO_INFO.airborneTrim.headwindMps, 0);
});

test("the page steps at 1/30 s", () => {
  assert.equal(STEP_S, 1 / 30);
});

test("the start-up check passes a working engine and names what a broken one did", () => {
  const engine = (change: (words: Float64Array) => void) =>
    class {
      advance(dtS: number, steps: number): number {
        assert.equal(dtS * steps, 1);
        return steps;
      }
      snapshot_into(words: Float64Array): void {
        words[K.timeS] = 1;
        words[K.posX] = 0.46;
        words[K.onRail] = 1;
        change(words);
      }
      free(): void {}
    };
  assert.equal(engineFault(engine(() => {})), null);
  assert.match(engineFault(engine((w) => (w[K.ledgerResidual] = 2))) ?? "", /energy account is off by 2 J/);
  assert.match(engineFault(engine((w) => (w[K.posX] = -4))) ?? "", /it is at -4 m/);
  assert.match(engineFault(engine((w) => (w[K.timeS] = 0.5))) ?? "", /lasted 0.5 s/);
  assert.throws(() => engineFault(engine((w) => (w[K.posZ] = Number.NaN))), RangeError);
});

test("the pilot shuts the engine off once the machine has been down for a second, and not for a skip", () => {
  const next = pilotThrottle();
  const at = (timeS: number, outcome: number): number => {
    const words = new Float64Array(SNAPSHOT_F64S);
    words[K.timeS] = timeS;
    words[K.outcome] = outcome;
    return next(words);
  };
  assert.deepEqual([at(4, 1), at(5, 2), at(5.9, 2), at(6, 1), at(6.1, 2), at(7.05, 2)], [1, 1, 1, 1, 1, 1], "a skip");
  assert.equal(at(7.2, 2), 0);
  assert.equal(at(7.3, 1), 0, "it is not started again in the air");
});

test("a shared launch passes the full seed and the coastal preset to the WASM gust setter", () => {
  const calls: [bigint, ...number[]][] = [];
  const aircraft = { set_gusts: (seed: bigint, ...params: number[]) => calls.push([seed, ...params]) };
  for (const seed of [0n, 19031217n, 18446744073709551615n]) {
    const launch = launchFromParams(new URLSearchParams({ gust: String(seed) }));
    configureGusts(aircraft, launch.gustSeed, GUST_PRESET_WIND_MPS);
    assert.deepEqual(calls.at(-1), [seed, 1.8, 1.2, 0.4, 2.5, 2.0, 1.0]);
  }
  configureGusts(aircraft, 5n, GUST_PRESET_WIND_MPS / 2);
  assert.deepEqual(calls.at(-1), [5n, 0.9, 0.6, 0.2, 2.5, 2.0, 1.0], "half the wind has half the gusts");
  for (const query of ["", "gust=", "gust=-1", "gust=1.2", "gust=18446744073709551616"]) {
    configureGusts(aircraft, launchFromParams(new URLSearchParams(query)).gustSeed, 12);
  }
  configureGusts(aircraft, 5n, 0);
  assert.equal(calls.length, 4, "steady launches and calm air leave the fresh engine's wind alone");
});

test("launchFromParams round-trips wash mode, throttle, mechanical canard, and boundary-layer wind without altering defaults", () => {
  const plain = launchFromParams(new URLSearchParams(""));
  assert.equal("slipstream" in plain, false);
  assert.equal("throttle" in plain, false);
  assert.equal("mechanicalCanard" in plain, false);
  assert.equal("boundaryLayerWind" in plain, false);

  const custom = launchFromParams(new URLSearchParams("?wash=prescribed&throttle=75&canardMech=1&blWind=1"));
  assert.equal(custom.slipstream, "prescribed");
  assert.equal(custom.throttle, 0.75);
  assert.equal(custom.mechanicalCanard, true);
  assert.equal(custom.boundaryLayerWind, true);

  const off = launchFromParams(new URLSearchParams("?wash=disabled&throttle=100&canardMech=0&blWind=0"));
  assert.equal(off.slipstream, "disabled");
  assert.equal("throttle" in off, false, "100% throttle stays default");
  assert.equal("mechanicalCanard" in off, false);
  assert.equal("boundaryLayerWind" in off, false);

  assert.equal("airframeStrikes" in plain, false);
  assert.equal("realisticEngine" in plain, false);
  assert.equal("addedMass" in plain, false);
  const ext = launchFromParams(new URLSearchParams("?strikes=1&realEng=1&addedMass=1"));
  assert.equal(ext.airframeStrikes, true);
  assert.equal(ext.realisticEngine, true);
  assert.equal(ext.addedMass, true);
});
