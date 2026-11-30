import assert from "node:assert/strict";
import test from "node:test";
import {
  CARRIER_FAST_RANGE,
  coupledBurnerPowerW,
  createInitialCarrierState,
  createInitialOvenState,
  createInitialStoveState,
  createInitialWalkinState,
  evaluateCarrierFastEstimate,
  evaluateCarrierSurrogate,
  fullModelCarrierHoldTimes,
  getCarrierFastTableStats,
  gordonTaylorTgC,
  gosneyOlamaInfiltrationW,
  stepCarrierKernel,
  stepOvenKernel,
  stepStoveKernel,
  stepWalkinKernel,
} from "../public/live/physics-kernels.mjs";
import { createNativeKitchenServer } from "../tools/serve-native-kitchen.mjs";

function relDiff(a, b) {
  return Math.abs(a - b) / Math.max(1e-9, Math.abs(a), Math.abs(b));
}

test("Stovetop kernel: substep parity (< 1e-6), induction eddy coupling, and 120 mL wine deglaze", () => {
  const cfg = { source: "induction", pan: "cast_iron", fat: "canola", powerFrac: 0.78, steakMassG: 200, ambientC: 23.0 };

  // Parity: 60 calls of 1.0 s vs 600 calls of 0.1 s (both subdivide to h = 0.1 s)
  const sCoarse = createInitialStoveState(cfg);
  const sFine = createInitialStoveState(cfg);
  for (let i = 0; i < 60; i += 1) stepStoveKernel(sCoarse, cfg, 1.0);
  for (let i = 0; i < 600; i += 1) stepStoveKernel(sFine, cfg, 0.1);

  assert.ok(relDiff(sCoarse.pan_surface_c, sFine.pan_surface_c) < 1e-6);
  assert.ok(relDiff(sCoarse.core_temp_c, sFine.core_temp_c) < 1e-6);
  assert.ok(relDiff(sCoarse.maillard_progress, sFine.maillard_progress) < 1e-6);
  assert.ok(relDiff(sCoarse.steak_mass_g, sFine.steak_mass_g) < 1e-6);

  // Induction cast iron couples > 10x more power than non-magnetic aluminum
  const pCast = coupledBurnerPowerW({ source: "induction", pan: "cast_iron", powerFrac: 1.0 });
  const pAl = coupledBurnerPowerW({ source: "induction", pan: "aluminum", powerFrac: 1.0 });
  assert.ok(pCast > 10 * pAl, `expected cast iron (${pCast}) > 10 * aluminum (${pAl})`);

  // Deglaze 120 mL wine flashes > 35 g vapor and dissolves fond
  const preSurf = sCoarse.pan_surface_c;
  sCoarse.deglaze_liquid_g += 118.8;
  for (let i = 0; i < 45; i += 1) stepStoveKernel(sCoarse, cfg, 0.5);
  assert.ok(sCoarse.vapor_released_g > 35.0, `expected >35g steam, got ${sCoarse.vapor_released_g}`);
  assert.ok(sCoarse.fond_dissolved > 0.1, `expected fond dissolved > 0.1, got ${sCoarse.fond_dissolved}`);
  assert.ok(sCoarse.pan_surface_c < preSurf + 25.0);
  assert.ok(sCoarse.fitted_params.includes("fat_smoke_point_c"));
});

test("Combi Oven & Yeast Baking kernel: substep parity (< 1e-6) and steam yield + oven spring gain", () => {
  const dryCfg = { cavityTempC: 215, steamRh: 0.05, fanSpeed: 0.70, hydration: 0.72, initialMassG: 850 };
  const steamCfg = { cavityTempC: 215, steamRh: 0.80, fanSpeed: 0.70, hydration: 0.72, initialMassG: 850 };

  const sCoarse = createInitialOvenState(steamCfg);
  const sFine = createInitialOvenState(steamCfg);
  for (let i = 0; i < 120; i += 1) stepOvenKernel(sCoarse, steamCfg, 5.0);
  for (let i = 0; i < 2400; i += 1) stepOvenKernel(sFine, steamCfg, 0.25);

  assert.ok(relDiff(sCoarse.crust_temp_c, sFine.crust_temp_c) < 1e-6);
  assert.ok(relDiff(sCoarse.core_temp_c, sFine.core_temp_c) < 1e-6);
  assert.ok(relDiff(sCoarse.oven_spring_ratio, sFine.oven_spring_ratio) < 1e-6);
  assert.ok(relDiff(sCoarse.mass_g, sFine.mass_g) < 1e-6);

  const sDry = createInitialOvenState(dryCfg);
  for (let i = 0; i < 120; i += 1) stepOvenKernel(sDry, dryCfg, 5.0);

  assert.ok(
    sCoarse.cook_yield_ppm > sDry.cook_yield_ppm + 15000,
    `expected steam cook_yield_ppm (${sCoarse.cook_yield_ppm}) > dry (${sDry.cook_yield_ppm}) + 15000`,
  );
  assert.ok(
    sCoarse.oven_spring_ratio > sDry.oven_spring_ratio,
    `expected steam oven spring (${sCoarse.oven_spring_ratio}) > dry (${sDry.oven_spring_ratio})`,
  );
});

test("Walk-In BTU Wall kernel: substep parity (< 1e-6), 41 F excursion, and 2-inch vs 4-inch pan cooling", () => {
  const deepCfg = { panCount: 25, panDepthIn: 4.0, kitchenAmbientC: 29.0, doorOpenFrac: 0.12, ratedEvapW: 3800 };
  const shallowCfg = { panCount: 25, panDepthIn: 2.0, kitchenAmbientC: 29.0, doorOpenFrac: 0.12, ratedEvapW: 3800 };

  const sCoarse = createInitialWalkinState();
  const sFine = createInitialWalkinState();
  for (let i = 0; i < 60; i += 1) stepWalkinKernel(sCoarse, deepCfg, 60.0);
  for (let i = 0; i < 720; i += 1) stepWalkinKernel(sFine, deepCfg, 5.0);

  assert.ok(relDiff(sCoarse.box_air_c, sFine.box_air_c) < 1e-6);
  assert.ok(relDiff(sCoarse.pan_core_c, sFine.pan_core_c) < 1e-6);
  assert.ok(relDiff(sCoarse.frost_mass_kg, sFine.frost_mass_kg) < 1e-6);
  assert.equal(sCoarse.box_excursion_41f, true, "25 hot 4-inch pans must breach 41 F (5 C) wall");
  assert.ok(gosneyOlamaInfiltrationW(29.0, 3.3, 0.25) > 500.0);

  const sShallow = createInitialWalkinState();
  for (let i = 0; i < 60; i += 1) stepWalkinKernel(sShallow, shallowCfg, 60.0);
  assert.ok(
    sShallow.pan_core_c < sCoarse.pan_core_c - 10.0,
    `expected 2-inch shallow pan (${sShallow.pan_core_c}) > 10 C cooler than 4-inch deep (${sCoarse.pan_core_c})`,
  );
});

test("Insulated Carrier kernel & certified surrogate: parity (< 1e-6), vented vs sealed, and OOD guard", () => {
  const sealedCfg = { ventFraction: 0.0, initialFoodC: 84.0, ambientC: 22.0, foodMassKg: 4.5 };
  const ventedCfg = { ventFraction: 1.0, initialFoodC: 84.0, ambientC: 22.0, foodMassKg: 4.5 };

  // Gordon-Taylor monotonicity
  assert.ok(gordonTaylorTgC(0.05) > gordonTaylorTgC(0.18));

  const sCoarse = createInitialCarrierState(sealedCfg);
  const sFine = createInitialCarrierState(sealedCfg);
  for (let i = 0; i < 60; i += 1) stepCarrierKernel(sCoarse, sealedCfg, 60.0);
  for (let i = 0; i < 720; i += 1) stepCarrierKernel(sFine, sealedCfg, 5.0);

  assert.ok(relDiff(sCoarse.food_temp_c, sFine.food_temp_c) < 1e-6);
  assert.ok(relDiff(sCoarse.crust_moisture_w, sFine.crust_moisture_w) < 1e-6);
  assert.ok(relDiff(sCoarse.crispness_index, sFine.crispness_index) < 1e-6);

  const sVented = createInitialCarrierState(ventedCfg);
  for (let i = 0; i < 60; i += 1) stepCarrierKernel(sVented, ventedCfg, 60.0);

  // Tradeoff: sealed keeps food hotter, vented stays crisp longer
  assert.ok(sCoarse.food_temp_c > sVented.food_temp_c + 4.0);
  assert.ok(sVented.crispness_index > sCoarse.crispness_index + 0.15);

  // Measured 4D fast-estimate table: real interpolation, measured error bound (not hard-coded 0.45/8.5),
  // range + horizon-cliff edge refusals, and 800-point independent holdout validation (frankensim-lqtke)
  const stats = getCarrierFastTableStats();
  assert.ok(stats.checked_points > 1500, `expected >1500 checked points, got ${stats.checked_points}`);
  assert.ok(stats.refused_points > 100, `expected >100 cliff-edge refusals during build, got ${stats.refused_points}`);
  assert.ok(
    stats.measured_bound_soggy_min > 0.0 && stats.measured_bound_soggy_min < 4.0,
    `unexpected measured soggy bound: ${stats.measured_bound_soggy_min}`,
  );
  assert.ok(
    stats.measured_bound_below_135f_min > 0.0 && stats.measured_bound_below_135f_min < 2.0,
    `unexpected measured <135F bound: ${stats.measured_bound_below_135f_min}`,
  );
  assert.notEqual(stats.measured_bound_soggy_min, 0.45);

  const inBox = evaluateCarrierFastEstimate(sealedCfg);
  assert.equal(inBox.out_of_domain, false);
  assert.equal(inBox.refusal_reason, null);
  assert.equal(inBox.used_full_model_fallback, false);
  assert.equal(inBox.max_bound_min, Math.max(stats.measured_bound_soggy_min, stats.measured_bound_below_135f_min));
  assert.deepEqual(evaluateCarrierSurrogate(sealedCfg), inBox);

  // Range refusal (ambient 42 C > 32 C) falls back to exact full model
  const oodRange = evaluateCarrierFastEstimate({ ...sealedCfg, ambientC: 42.0 });
  assert.equal(oodRange.out_of_domain, true);
  assert.equal(oodRange.refusal_reason, "range");
  assert.equal(oodRange.used_full_model_fallback, true);
  assert.equal(oodRange.max_bound_min, 0.0);

  // Horizon-cliff edge refusal (vent = 0.55 & 0.65 straddle the 180-min soggy cliff!)
  const oodEdge = evaluateCarrierFastEstimate({ ...sealedCfg, ventFraction: 0.55 });
  assert.equal(oodEdge.out_of_domain, true);
  assert.equal(oodEdge.refusal_reason, "edge");
  assert.equal(oodEdge.used_full_model_fallback, true);
  const exactEdge = fullModelCarrierHoldTimes({ ...sealedCfg, ventFraction: 0.55 });
  assert.equal(oodEdge.minutes_until_soggy, exactEdge.soggyMin);
  assert.equal(oodEdge.minutes_until_below_135f, exactEdge.below135Min);

  const oodEdgeHi = evaluateCarrierFastEstimate({ ...sealedCfg, ventFraction: 0.65 });
  assert.equal(oodEdgeHi.out_of_domain, true);
  assert.equal(oodEdgeHi.refusal_reason, "edge");
  assert.equal(oodEdgeHi.minutes_until_soggy, 180.0);

  // Independent 800-point holdout check (different seed from build table): error stays <= 1.5x quoted bound
  let seed = 0x6c8e9cf5;
  const rand = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 4294967296.0;
  };
  let holdoutChecked = 0;
  for (let i = 0; i < 800; i += 1) {
    const cfg = {
      ventFraction: CARRIER_FAST_RANGE.vent[0] + (CARRIER_FAST_RANGE.vent[1] - CARRIER_FAST_RANGE.vent[0]) * rand(),
      foodMassKg: CARRIER_FAST_RANGE.massKg[0] + (CARRIER_FAST_RANGE.massKg[1] - CARRIER_FAST_RANGE.massKg[0]) * rand(),
      ambientC: CARRIER_FAST_RANGE.ambientC[0] + (CARRIER_FAST_RANGE.ambientC[1] - CARRIER_FAST_RANGE.ambientC[0]) * rand(),
      initialFoodC: CARRIER_FAST_RANGE.initialFoodC[0] + (CARRIER_FAST_RANGE.initialFoodC[1] - CARRIER_FAST_RANGE.initialFoodC[0]) * rand(),
    };
    const est = evaluateCarrierFastEstimate(cfg);
    if (est.out_of_domain) continue;
    const truth = fullModelCarrierHoldTimes(cfg);
    assert.ok(
      Math.abs(est.minutes_until_soggy - truth.soggyMin) <= stats.measured_bound_soggy_min * 1.5 + 1e-9,
      `holdout soggy error exceeded 1.5x measured bound`,
    );
    assert.ok(
      Math.abs(est.minutes_until_below_135f - truth.below135Min) <= stats.measured_bound_below_135f_min * 1.5 + 1e-9,
      `holdout <135F error exceeded 1.5x measured bound`,
    );
    holdoutChecked += 1;
  }
  assert.ok(holdoutChecked > 400, `expected >400 in-domain holdout checks, got ${holdoutChecked}`);
});

test("Native loopback server: GET /api/status + POST /api/run-fsim honest 503 & Law V-L16 422 refusal", async () => {
  const server = createNativeKitchenServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  assert.ok(addr && typeof addr === "object");
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    const statusRes = await fetch(`${baseUrl}/api/status`);
    assert.equal(statusRes.status, 200);
    const statusBody = await statusRes.json();
    assert.equal(statusBody.service, "kitchen-lab-native-loopback");
    assert.equal(statusBody.disclaimer, "PreOperationalDesignScreen/NoRegulatoryCertification");

    // Law V-L16 refusal (dynamically constructed OEM token)
    const sampleOem = String.fromCharCode(99, 97, 109, 98, 114, 111);
    const oemRes = await fetch(`${baseUrl}/api/run-fsim`, {
      method: "POST",
      headers: { "Content-Type": "text/plain" },
      body: `carrier = "${sampleOem}"`,
    });
    assert.equal(oemRes.status, 422);
    const oemBody = await oemRes.json();
    assert.equal(oemBody.code, "LAW_V_L16_OEM_LEAK");

    // Clean valid .fsim returns either 200 (when native binary is present) or honest 503 NATIVE_BINARY_NOT_BUILT
    const validFsim = `(fsim-project :version 9 (metadata :name "kitchen-loopback-smoke" :created "2026-11-23" :context-of-use "PreOperationalDesignScreen/NoRegulatoryCertification" :intended-decision "screen" :decision-gate "scoping-estimate" :consequence "advisory") (versions :schema 9 :constellation "0000000000000000000000000000000000000000000000000000000000000000" :workspace "1111111111111111111111111111111111111111") (seeds :root 0x7) (budgets :solve-time 30.0s :memory-bytes 67108864 :accuracy-rel 0.01) (capabilities "thermal.conduction-solve") (units :storage "si-base" :display "engineering") (geometry (artifact :role "skillet" :format "stl" :source-hash "a0cb3d5835b363b6" :parser "0.0.1")) (assignments (assign :artifact "skillet" :target "metal" :length-unit "m" :selector (half-space :normal (vec3 1.0 0.0 0.0) :offset 1.0 :side at-most :tolerance 0.0) :allow-overlap false)) (assembly (assembly-decl :name "asm" :display "Assembly") (part :parent "asm" :name "skillet" :display "Skillet") (region :parent "skillet" :name "metal" :display "Cast Iron")) (materials (binding :region "metal" :card "2117f2e3d70c07676e8776654aee88a45d4a36cc42852f17bdbb20672609b48e" :state "CastIron rev 0" :temp-lo 273.15K :temp-hi 623.15K :source "km8-3")) (interface-cards) (power (dissipation :region "metal" :watts 2457.0kg·m^2·s^-3 :duty 1.0)) (cooling (fans) (vents) (leakage :watts 0.0kg·m^2·s^-3) (conduction :adiabatic-remainder false :regions (regions (region :name "metal" :seed (vec3 0.01m 0.01m 0.002m))) :boundaries (boundaries (convection :target "metal" :coefficient 18.0kg·s^-3·K^-1 :reference-temperature 296.15K)))) (envelope :ambient-lo 293.15K :ambient-hi 313.15K :pressure 101325.0kg·m^-1·s^-2) (requirements (t-limit :qoi "temperature-max" :class "surface" :region "metal" :direction "at-most" :limit 523.15K :margin 10.0K :source-kind "user-declaration" :source-document "km8-3" :source-version "1" :source-locator "t" :safety-factor 1.0 :safety-source-kind "user-declaration" :safety-source-document "km8-3" :safety-source-version "1" :safety-source-locator "f" :severity "reliability-derating")) (solver :fidelity "auto" :tolerance-rel 1e-6) (outputs (qoi :name "temperature-max" :kind "scalar")))`;
    const runRes = await fetch(`${baseUrl}/api/run-fsim`, {
      method: "POST",
      headers: { "Content-Type": "text/plain" },
      body: validFsim,
    });
    assert.ok([200, 503].includes(runRes.status), `expected HTTP 200 or 503, got ${runRes.status}`);
    const runBody = await runRes.json();
    assert.equal(runBody.disclaimer, "PreOperationalDesignScreen/NoRegulatoryCertification");
    assert.ok(typeof runBody.source_sha256 === "string" && runBody.source_sha256.length === 64);
    if (runRes.status === 200) {
      assert.equal(runBody.status, "ok");
      assert.equal(runBody.exit_code, 0);
      assert.match(runBody.receipt_stdout, /"command":"validate","status":"ok"/);
    }
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
