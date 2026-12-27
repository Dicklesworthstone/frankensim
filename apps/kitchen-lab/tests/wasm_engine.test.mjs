/**
 * Built-Artifact WASM Physics, Acoustics & Determinism Parity Suite (`fs-kitchen-engine`).
 *
 * Loads the REAL compiled `public/live/wasm-pkg/fs_kitchen_engine.js` + `fs_kitchen_engine_bg.wasm`
 * directly inside Node/V8 (WASM Ten-Law Law #4: prove parity on the built `.wasm` artifact,
 * never a JS mock or uncompiled Rust file!) and asserts all 4 real FrankenSim physics labs,
 * First/Second Law ledger closure, 48 kHz acoustics, and cross-instance BLAKE3 determinism.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WASM_PKG_DIR = path.resolve(HERE, "../public/live/wasm-pkg");
const WASM_JS_PATH = path.join(WASM_PKG_DIR, "fs_kitchen_engine.js");
const WASM_BIN_PATH = path.join(WASM_PKG_DIR, "fs_kitchen_engine_bg.wasm");

let wasmModPromise = null;

async function loadWasmModule() {
  if (!wasmModPromise) {
    wasmModPromise = (async () => {
      assert.ok(existsSync(WASM_JS_PATH), `Missing wasm-bindgen JS glue at ${WASM_JS_PATH}`);
      assert.ok(existsSync(WASM_BIN_PATH), `Missing compiled .wasm artifact at ${WASM_BIN_PATH}`);
      const mod = await import(WASM_JS_PATH);
      const bytes = readFileSync(WASM_BIN_PATH);
      await mod.default({ module_or_path: bytes });
      return mod;
    })();
  }
  return wasmModPromise;
}

test("WASM artifact metadata, 10 embedded kitchen-v1 matdb packs, and Mode P Law 8 export", async () => {
  const { KitchenTwinSim } = await loadWasmModule();
  const sim = new KitchenTwinSim();
  try {
    assert.equal(typeof sim.step_frame, "function", "Mode P Law 8 requires step_frame export");
    const info = sim.engine_info();
    assert.match(info, /21 FrankenSim crates/);
    assert.match(info, /10 embedded kitchen-v1 matdb packs/);
    const catalogDigest = sim.matdb_catalog_digest();
    assert.ok(catalogDigest.length >= 16, `expected catalog BLAKE3 hex prefix, got "${catalogDigest}"`);
    assert.equal(sim.snapshot().length, 128);
    assert.equal(sim.porous_profiles().length, 116);
    assert.equal(sim.prep_spatial_detail().length, 20);
  } finally {
    sim.free();
  }
});

test("Lab 1 (WASM): Cast-iron induction, fs-system Ledger closure, Al & lift cutouts, Denver gas derating, NRTL wine deglaze", async () => {
  const { KitchenTwinSim } = await loadWasmModule();
  const sim = new KitchenTwinSim();
  try {
    // Sear a 25 mm (1-inch) steak for 180 s (3 min, realistic Fourier diffusion depth to core)
    for (let i = 0; i < 90; i++) {
      assert.ok(sim.step_frame(2.0) > 0);
    }
    const s = sim.snapshot();
    assert.ok(s[18] > 1800, `cast iron induction power must exceed 1.8 kW, got ${s[18]}`);
    assert.ok(s[23] > 0.05 && s[23] < 2.0, `cast iron skin depth mm out of range: ${s[23]}`);
    assert.ok(s[4] > 20.0, `10-cell ALE steak core must warm > 20 C, got ${s[4]}`);
    assert.ok(s[5] > s[4] + 20.0, `sear face (${s[5]}) must lead core (${s[4]})`);
    assert.ok(Math.abs(s[41]) < 1e-5, `fs-system::Ledger energy residual too large: ${s[41]}`);
    assert.ok(s[42] > 0.0, `Second-Law entropy generation must be > 0, got ${s[42]}`);
    assert.ok(s[43] < 1e-10 && s[44] < 1e-10, `porous defects too large: ${s[43]}, ${s[44]}`);
    assert.ok(s[37] > 0.5 && s[37] <= 1.0, `hood capture eff ${s[37]}`);
    assert.ok(s[39] > 15.0 && s[39] < 45.0, `indoor WBGT ${s[39]} C`);

    // 13% ABV wine NRTL + Schluender-Thome boiling quench
    const panBefore = s[3];
    sim.trigger_deglaze(120.0);
    for (let i = 0; i < 6; i++) sim.step_frame(0.5);
    const sDeg = sim.snapshot();
    assert.ok(sDeg[15] > 5.0, `deglaze vapor flash expected > 5 g, got ${sDeg[15]}`);
    assert.ok(sDeg[3] < panBefore, `deglaze must cool pan surface: ${sDeg[3]} vs ${panBefore}`);
    assert.ok(sDeg[35] < 0.9, `13% ABV wine NRTL must suppress nucleate boiling (<0.9), got ${sDeg[35]}`);

    // Pure Aluminum on Induction -> genuine CutoutLowImpedance (code 3, 0 W)
    sim.set_stove_config(0, "aluminum", "canola", 0.85, 220.0, 24.0, 101325.0, 4.0, 450.0, 0.15, true);
    for (let i = 0; i < 4; i++) sim.step_frame(0.5);
    const sAl = sim.snapshot();
    assert.equal(Math.round(sAl[22]), 3, `Pure Al must trip CutoutLowImpedance (3), got ${sAl[22]}`);
    assert.equal(sAl[18], 0.0, "Pure Al induction power must cut to 0 W");

    // 26 mm Pan Lift -> genuine CutoutPanLift (code 2, 0 W)
    sim.set_stove_config(0, "cast_iron", "canola", 0.85, 220.0, 24.0, 101325.0, 26.0, 450.0, 0.15, true);
    for (let i = 0; i < 4; i++) sim.step_frame(0.5);
    const sLift = sim.snapshot();
    assert.equal(Math.round(sLift[22]), 2, `26 mm lift must trip CutoutPanLift (2), got ${sLift[22]}`);
    assert.equal(sLift[18], 0.0, "Pan-lift cutout power must be 0 W");

    // GRI-Mech 3.0 Gas Burner: sea-level vs Denver 83.4 kPa altitude derating
    sim.set_stove_config(1, "cast_iron", "canola", 1.0, 220.0, 24.0, 101325.0, 4.0, 450.0, 0.15, true);
    sim.step_frame(0.5);
    const sSea = sim.snapshot();
    sim.set_stove_config(1, "cast_iron", "canola", 1.0, 220.0, 24.0, 83400.0, 4.0, 450.0, 0.15, true);
    sim.step_frame(0.5);
    const sDen = sim.snapshot();
    assert.ok(sSea[27] > 1400, `GRI-Mech 3.0 flame temp expected > 1400 C, got ${sSea[27]}`);
    assert.ok(sSea[28] > 0.2 && sSea[28] < 0.65, `emergent ASTM F1521 efficiency ${sSea[28]}`);
    assert.ok(sDen[18] < sSea[18], `Denver 83.4 kPa must derate gas pan power: ${sDen[18]} vs ${sSea[18]}`);
  } finally {
    sim.free();
  }
});

test("Lab 2 (WASM): 10-cell ALE yeast bread oven spring, ethanol closure, Colburn-Hougen condensation & 2.45 GHz EdgeFocusRefusal", async () => {
  const { KitchenTwinSim } = await loadWasmModule();
  const sim = new KitchenTwinSim();
  try {
    sim.select_lab(1);
    for (let i = 0; i < 25; i++) sim.step_frame(0.5);
    const o = sim.snapshot();
    assert.ok(o[57] > 1.01, `ALE yeast bread oven spring expected > 1.01x, got ${o[57]}`);
    assert.ok(o[62] > 0.0, `Yeast ethanol closure expected > 0 g, got ${o[62]}`);
    assert.ok(o[65] > 45.0, `Steamed combi h_eff expected > 45 W/m^2-K, got ${o[65]}`);
    assert.ok(o[74] < 1e-10 && o[75] < 1e-10, `oven porous defects: ${o[74]}, ${o[75]}`);

    // Narrow 3.5 cm tray at 2.45 GHz -> mandatory EdgeFocusRefusal
    sim.set_oven_config(215.0, 0.25, 0.7, 0.72, 850.0, 1200.0, false, 0.75, 0.035, 101325.0, true);
    sim.step_frame(0.5);
    assert.equal(sim.snapshot()[73], 1.0, "3.5 cm tray must trigger mandatory EdgeFocusRefusal");

    // Wide 18 cm tray at 2.45 GHz -> positive volumetric dielectric absorption
    sim.set_oven_config(215.0, 0.25, 0.7, 0.72, 850.0, 1200.0, false, 0.75, 0.18, 101325.0, true);
    sim.step_frame(0.5);
    const oOk = sim.snapshot();
    assert.equal(oOk[73], 0.0, "18 cm tray must satisfy L_edge/D_p >= 4.0");
    assert.ok(oOk[70] > 200.0, `2.45 GHz absorbed power expected > 200 W, got ${oOk[70]}`);
  } finally {
    sim.free();
  }
});

test("Lab 3 (WASM): Peng-Robinson R-448A glide, R-744 transcritical CO2, Gosney-Olama strip curtain & Q32 pure-i128 optimizer", async () => {
  const { KitchenTwinSim } = await loadWasmModule();
  const sim = new KitchenTwinSim();
  try {
    sim.select_lab(2);
    for (let i = 0; i < 12; i++) sim.step_frame(0.5);
    const c = sim.snapshot();
    assert.ok(c[88] > 1.5 && c[88] < c[89], `R-448A COP (${c[88]}) must lie in (1.5, Carnot ${c[89]})`);
    assert.ok(c[92] > 4.5 && c[92] < 7.5, `R-448A zeotropic glide expected ~6 K, got ${c[92]}`);
    assert.ok(c[84] > 200.0, `Gosney-Olama door infiltration expected > 200 W, got ${c[84]}`);
    assert.ok(c[95] > 41.0, `Naive 25x4in load must breach 41 F, got ${c[95]}`);

    // Compare the curtain before changing pan geometry resets the cold rig.
    sim.set_cold_config(25, 4.0, 38.0, 0.55, 0.12, true, 2, 0.0, 0.35, 22.0, 4.5, false, false);
    sim.step_frame(0.5);
    const cCo2 = sim.snapshot();
    assert.equal(cCo2[93], 1.0, "R-744 at 38 C ambient must run transcritical");
    assert.ok(cCo2[84] < c[84] * 0.4, "Vinyl strip curtain must cut Gosney-Olama infiltration > 60%");

    const load = (pans, depth) => {
      sim.set_cold_config(pans, depth, 29.0, 0.55, 0.12, false, 0, 0, 0, 22.0, 4.5, true, false);
      return Array.from(sim.walkin_screen());
    };
    const shallow = load(6, 2);
    assert.ok(shallow[5] > 0 && shallow[6] > 0, `observed stages: ${shallow}`);
    const screen = load(25, 4);
    assert.equal(screen.length, 20);
    assert.deepEqual(screen.slice(0, 5), [25, 40, 1490, 7, 12000]);
    assert.deepEqual(screen.slice(2, 5), screen.slice(12, 15));
    assert.equal(screen[6], -2, `second stage unfinished at eight hours: ${screen}`);
    assert.ok(screen[16] > 0, "the separate portion completed stage two");
    assert.equal(c[103], (screen[17] + screen[18]) / 10);
    assert.ok(c[103] > 0 && c[103] <= 41.0);
    assert.equal(c[100], 2.0);
    assert.deepEqual(Array.from(c.slice(101, 103)), [0, 0]);
    assert.deepEqual(load(35, 4), []);
    const refused = sim.snapshot();
    assert.equal(refused[99], 1);
    assert.ok(refused[97] < 0 && refused[103] < 0, "previous times and portion must clear");
    assert.deepEqual(load(6, 2), shallow);
    // Five shallow pans do not make an integer number of four-inch equivalents.
    assert.equal(load(5, 2).length, 10, "keep the requested load without rounding it down");
    assert.ok(sim.snapshot()[103] < 0);

  } finally {
    sim.free();
  }
});

test("Lab 4 (WASM), 48 kHz Acoustics, and Cross-Instance Deterministic BLAKE3 State Digest", async () => {
  const { KitchenTwinSim } = await loadWasmModule();
  const sim = new KitchenTwinSim();
  try {
    sim.select_lab(3);
    sim.set_prep_config(0, 0.0, 0, 3, 36.0);
    const sPush = sim.snapshot();
    assert.ok(sPush[118] < 1.0, `36 in aisle zero-interpenetration < 1.0 mm, got ${sPush[118]}`);
    assert.ok(sPush[115] > 3.5, `1->8 split Fourier speedup expected > 3.5x, got ${sPush[115]}`);
    assert.ok(sim.split_receipt_hex().length >= 16, "split BLAKE3 transfer digest missing");

    sim.set_prep_config(0, 4.0, 0, 3, 48.0);
    const sSlice = sim.snapshot();
    assert.ok(sSlice[111] < sPush[111], `Atkins F_push must fall with xi: ${sSlice[111]} vs ${sPush[111]}`);
    assert.ok(
      sSlice[116] < sPush[116] || sSlice[117] <= sPush[117],
      "48 in aisle must reduce congestion vs 36 in",
    );

    // 48 kHz acoustics (fs-modal + fs-aeroac + fs-psycho)
    sim.select_lab(0);
    sim.trigger_deglaze(120.0);
    sim.step_frame(0.5);
    const pcm = sim.render_audio_block(1024);
    assert.equal(pcm.length, 1024);
    let sq = 0;
    for (let i = 0; i < pcm.length; i++) {
      assert.ok(Number.isFinite(pcm[i]) && Math.abs(pcm[i]) <= 1.0);
      sq += pcm[i] * pcm[i];
    }
    const rms = Math.sqrt(sq / pcm.length);
    assert.ok(rms > 1e-4, `48 kHz WASM acoustics must be audible, rms=${rms}`);
    const snap = sim.snapshot();
    assert.ok(snap[120] > 30 && snap[121] > 0.1, `ISO 532-1 SPL=${snap[120]} dB, sone=${snap[121]}`);

    // Dedicated meter_probe must update SPL immediately & preserve knife-cut impulse for live WebAudio
    assert.equal(typeof sim.refresh_acoustics_meter, "function");
    sim.select_lab(3);
    const idlePcm = sim.render_audio_block(1024);
    let idleSq = 0;
    for (let i = 0; i < idlePcm.length; i++) idleSq += idlePcm[i] * idlePcm[i];
    const idleRms = Math.sqrt(idleSq / idlePcm.length);
    const splBeforeCut = sim.snapshot()[120];
    sim.trigger_knife_cut();
    const splAfterCut = sim.snapshot()[120];
    assert.ok(
      splAfterCut > splBeforeCut + 2.0,
      `trigger_knife_cut must immediately update unbiased meter SPL: ${splAfterCut} vs ${splBeforeCut}`,
    );
    const cutPcm = sim.render_audio_block(1024);
    let cutSq = 0;
    for (let i = 0; i < cutPcm.length; i++) cutSq += cutPcm[i] * cutPcm[i];
    const cutRms = Math.sqrt(cutSq / cutPcm.length);
    assert.ok(
      cutRms > idleRms * 2.0,
      `pending_knife_impulse must stay intact for live WebAudio: cutRms=${cutRms} vs idleRms=${idleRms}`,
    );

    // FFI NaN/Inf sanitization across all 4 labs + trigger_deglaze
    sim.set_stove_config(0, "cast_iron", "canola", Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN, Number.NaN, Number.NaN, Number.NaN, true);
    sim.trigger_deglaze(Number.NaN);
    sim.set_oven_config(Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN, Number.NaN, Number.NaN, false, Number.NaN, Number.NaN, Number.NaN, true);
    sim.set_cold_config(25, Number.NaN, Number.POSITIVE_INFINITY, Number.NaN, Number.NaN, false, 0, Number.NaN, Number.NaN, Number.NaN, Number.NaN, false, false);
    sim.set_prep_config(0, Number.NaN, 0, 3, Number.POSITIVE_INFINITY);
    sim.step_frame(Number.NaN);
    const sSan = sim.snapshot();
    assert.ok(Array.from(sSan).every((v) => Number.isFinite(v)), "all 128 snapshot floats must remain finite after NaN/Inf FFI inputs");
  } finally {
    sim.free();
  }

  // Exact bit-for-bit BLAKE3 state digest repeatability across two independent WASM instances
  const a = new KitchenTwinSim();
  const b = new KitchenTwinSim();
  try {
    for (let i = 0; i < 8; i++) {
      a.step_frame(0.5);
      b.step_frame(0.5);
    }
    const da = a.state_digest_hex();
    const db = b.state_digest_hex();
    assert.equal(da.length, 64);
    assert.equal(da, db, `BLAKE3 state digest must be bit-identical across runs: ${da} vs ${db}`);
  } finally {
    a.free();
    b.free();
  }
});
