import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import { getBlueprint, KITCHEN_ARCHETYPES } from "../src/sim/KitchenSpecs.ts";
import { ParamBus } from "../src/sim/ParamBus.ts";
import { KitchenPhysicsEngine } from "../src/sim/PhysicsModel.ts";
import { STUDIO_SNAP_IDX, StudioWasmAdapter } from "../src/sim/StudioWasmBridge.ts";
import { computeComparisonDiff } from "../src/controls/ComparisonEngine.ts";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WASM_PKG_DIR = path.resolve(HERE, "..", "public", "wasm-pkg");

let wasmModPromise = null;
async function loadWasmModule() {
  if (!wasmModPromise) {
    wasmModPromise = (async () => {
      const jsUrl = pathToFileURL(path.join(WASM_PKG_DIR, "fs_kitchen_engine.js")).href;
      const wasmBytes = readFileSync(path.join(WASM_PKG_DIR, "fs_kitchen_engine_bg.wasm"));
      const mod = await import(jsUrl);
      assert.equal(mod.KitchenTwinSim, undefined, "Studio should not bundle the four Lab rigs");
      await mod.default({ module_or_path: wasmBytes });
      return mod;
    })();
  }
  return wasmModPromise;
}

describe("Kitchen Studio Live 21-Crate FrankenSim WASM Kernel (StudioKitchenKernel)", () => {
  it("G3 resolves a small WBGT difference independently in the packaged live and What-If kernel", async () => {
    const mod = await loadWasmModule();
    const kernel = new mod.StudioKitchenKernel();
    const args = [false, 0.1, 16000, 0, 30, 101325, 0.15, 0, 25, 4, false, 90];
    const { LOWER_ZONE_WBGT_C: lower, UPPER_ZONE_WBGT_C: upper,
      COOK_GLOBE_TEMP_C: globe, COOK_WET_BULB_C: wet } = STUDIO_SNAP_IDX;
    try {
      const before = kernel.state_digest_hex();
      const trial = kernel.evaluate_whatif(...args);
      assert.equal(kernel.state_digest_hex(), before);
      kernel.set_params(...args);
      const live = kernel.evaluate_snapshot();
      assert.deepEqual(live.slice(lower, wet + 1), trial.slice(lower, wet + 1));
      assert.ok(Math.abs(live[lower] - (0.7 * live[wet] + 0.3 * live[globe])) < 1e-10);
      const gap = live[upper] - live[lower];
      assert.ok(gap > 0 && gap < 1.2 - 1e-10, `unexpected WBGT gap ${gap} K`);
    } finally {
      kernel.free();
    }
  });

  it("G5 seeks and rewinds to the same state as uninterrupted 60 Hz Rust steps", async () => {
    const mod = await loadWasmModule();
    const adapter = new StudioWasmAdapter(new mod.StudioKitchenKernel());
    const reference = new mod.StudioKitchenKernel();
    const control = new StudioWasmAdapter(reference);
    const engine = new KitchenPhysicsEngine("fast-casual-v1", null, "surrogate");
    const busy = { ...new ParamBus().snapshot(), walkin_door_duty_pct: 45, hood_cfm: 900 };
    const quiet = { ...busy, walkin_door_duty_pct: 0, hood_cfm: 5200 };
    const compare = (tick, params) => {
      const frame = engine.evaluateAt(tick / 60, tick, params);
      const actual = adapter.evaluateSnapshot();
      const expected = reference.evaluate_snapshot();
      assert.ok(Math.abs(actual[STUDIO_SNAP_IDX.SIM_TIME_S] - tick / 60) < 1e-9);
      for (const key of ["WALKIN_FROST_MASS_KG", "EPROC_LOG_E", "EPROC_ALARM"]) {
        assert.equal(actual[STUDIO_SNAP_IDX[key]], expected[STUDIO_SNAP_IDX[key]], key);
      }
      assert.equal(frame.plume.state_digest_hex, reference.state_digest_hex(), `tick ${tick}`);
    };
    const advance = (count) => {
      for (let i = 0; i < count; i++) reference.step(1 / 60);
    };
    try {
      control.syncBlueprint(engine.getBlueprint());
      control.syncParams(busy);
      engine.evaluateAt(15, 900, busy);
      engine.attachWasmKernel(adapter);
      advance(900);
      compare(900, busy);
      control.syncParams(quiet);
      compare(900, quiet);
      advance(4500);
      compare(5400, quiet);
      advance(5400);
      compare(10800, quiet);
      assert.throws(() => adapter.seekTick(10801, busy), RangeError);
      compare(10800, quiet);

      control.reset();
      control.syncParams(busy);
      advance(900);
      control.syncParams(quiet);
      advance(60);
      compare(960, quiet);
      control.reset();
      control.syncParams(busy);
      advance(300);
      control.syncParams(quiet);
      compare(300, quiet);
      advance(1);
      compare(301, quiet);
      adapter.step(0.5);
      compare(301, quiet);
      control.reset();
      compare(0, quiet);
    } finally {
      adapter.dispose();
      control.dispose();
    }
  });

  it("keeps live and What-If sensors in sync below display precision", async () => {
    const mod = await loadWasmModule();
    const adapter = new StudioWasmAdapter(new mod.StudioKitchenKernel());
    const bp = getBlueprint("fast-casual-v1");
    const base = { ...new ParamBus().snapshot(), ambient_temp_c: 25 };
    const changed = { ...base, ambient_temp_c: 25.001 };
    const { LOWER_ZONE_WBGT_C: lower, COOK_WET_BULB_C: wet } = STUDIO_SNAP_IDX;
    try {
      adapter.syncBlueprint(bp);
      adapter.syncParams(base);
      const before = adapter.evaluateSnapshot()[lower];
      const trial = adapter.evaluateWhatIf(bp, changed);
      assert.notEqual(trial[lower], before);
      assert.equal(adapter.evaluateSnapshot()[lower], before);
      adapter.syncParams(changed);
      assert.deepEqual(adapter.evaluateSnapshot().slice(lower, wet + 1), trial.slice(lower, wet + 1));
    } finally {
      adapter.dispose();
    }
  });

  it("verifies Mode P Law 8 callable step() -> Core Solve [WASM] and all 5 exemplars", async () => {
    const mod = await loadWasmModule();
    assert.equal(typeof mod.StudioKitchenKernel, "function", "StudioKitchenKernel export missing");
    const adapter = new StudioWasmAdapter(new mod.StudioKitchenKernel());

    const bus = new ParamBus();
    const engine = new KitchenPhysicsEngine("fast-casual-v1", null, "surrogate");
    assert.equal(engine.getOriginReport().badge, "Page Model [Not Validated]");

    const origin = engine.attachWasmKernel(adapter);
    assert.equal(origin.badge, "Core Solve [WASM]");
    assert.equal(origin.wasmExportVerified, true);
    assert.ok([2, 3].includes(adapter.schema_version()));
    assert.ok(adapter.getEngineInfo().includes("GRI-Mech 3.0"));

    for (const arch of KITCHEN_ARCHETYPES) {
      engine.setExemplar(arch.slug);
      bus.set("hood_cfm", arch.design_exhaust_cfm);
      const snap = engine.evaluateAt(15, 900, bus.snapshot());
      assert.equal(snap.origin.badge, "Core Solve [WASM]");
      assert.equal(adapter.getFallbackMask(), 0, `${arch.slug}: expected zero physics owner fallbacks`);
      assert.match(snap.plume.state_digest_hex ?? "", /^[0-9a-f]{64}$/);
      assert.ok(snap.plume.capture_efficiency >= 0.5 && snap.plume.capture_efficiency <= 0.99);
      assert.ok((snap.plume.baffle_grease_eff ?? 0) > 0.3 && (snap.plume.baffle_grease_eff ?? 0) <= 1.0);
      assert.ok(snap.plume.upper_zone_wbgt_c > snap.plume.lower_zone_wbgt_c);
      assert.ok(snap.clearance.min_clearance_mm > 0);
    }

    adapter.dispose();
  });

  it("executes real GRI-Mech 3.0 gas vs 25 kHz ferromagnetic induction and Denver/Phoenix Peng-Robinson R-744", async () => {
    const mod = await loadWasmModule();
    const adapter = new StudioWasmAdapter(new mod.StudioKitchenKernel());
    const engine = new KitchenPhysicsEngine("michelin-brigade-v1", adapter, "wasm");
    const bus = new ParamBus();
    bus.set("hood_cfm", 5200);
    bus.set("burner_firing_pct", 85);

    bus.set("fuel_mode", 0); // Gas
    const gas = engine.evaluateAt(30, 1800, bus.snapshot());
    bus.set("fuel_mode", 1); // Induction
    const ind = engine.evaluateAt(30, 1801, bus.snapshot());

    assert.ok((gas.plume.gas_flame_temp_c ?? 0) > 1400, `GRI-Mech flame temp ${gas.plume.gas_flame_temp_c}`);
    assert.ok((gas.plume.gas_pan_efficiency ?? 0) > 0.22 && (gas.plume.gas_pan_efficiency ?? 0) < 0.62);
    assert.ok(Array.isArray(gas.plume.hot_glow_rgb) && gas.plume.hot_glow_rgb.length === 3);
    assert.ok(gas.plume.hot_glow_rgb.every((c) => Number.isFinite(c) && c >= 0 && c <= 1));
    assert.ok((gas.plume.hot_glow_rgb[0] ?? 0) > (ind.plume.hot_glow_rgb?.[0] ?? 0));
    assert.equal(gas.plume.wasm_fallback_mask, 0);
    assert.ok((gas.plume.walkin_infil_sensible_w ?? 0) > 0);
    assert.ok((gas.plume.walkin_infil_latent_w ?? -1) >= 0);
    assert.ok(
      Math.abs((gas.plume.spl_db ?? 58) - 58) > 0.5,
      `ISO 532-1 SPL must compute live without audio streaming, got ${gas.plume.spl_db}`,
    );
    assert.ok((ind.plume.ind_skin_depth_mm ?? 0) > 0.05 && (ind.plume.ind_skin_depth_mm ?? 0) < 2.0);
    assert.ok((ind.plume.ind_coupling_eff ?? 0) > 0.78);
    assert.ok(ind.plume.convective_heat_kw < gas.plume.convective_heat_kw * 0.68);
    assert.ok((ind.plume.rtu_cooling_kw ?? 0) < (gas.plume.rtu_cooling_kw ?? 0) - 2.0);

    // Sea Level -> Denver 5,280 ft -> Phoenix 115 F
    bus.set("fuel_mode", 0);
    bus.set("climate_preset", 0);
    bus.set("ambient_temp_c", 23.9);
    const sea = engine.evaluateAt(30, 1802, bus.snapshot());

    bus.set("climate_preset", 1);
    bus.set("ambient_temp_c", 24.0);
    const den = engine.evaluateAt(30, 1803, bus.snapshot());
    assert.ok(Math.abs((den.plume.boiling_point_c ?? 0) - 94.64) < 0.25);
    assert.ok((den.plume.air_density_kg_m3 ?? 1.2) < (sea.plume.air_density_kg_m3 ?? 1.2) * 0.85);

    bus.set("climate_preset", 2);
    bus.set("ambient_temp_c", 46.1);
    const phx = engine.evaluateAt(30, 1804, bus.snapshot());
    assert.equal(adapter.getFallbackMask(), 0, "Phoenix 115 F must converge all real physics owners");
    assert.equal(phx.plume.r744_is_supercritical, true, "Phoenix 115 F must be transcritical CO2");
    assert.ok((phx.plume.r744_cop ?? 3) < (sea.plume.r744_cop ?? 3) * 0.75);
    assert.ok((phx.plume.ice_harvest_derate ?? 1) < 0.78);

    adapter.dispose();
  });

  it("runs real fs-surrogate Q32 i128 conformal bounds, fail-closed OOD, Split-Screen WASM diff, and 48 kHz audio", async () => {
    const mod = await loadWasmModule();
    const adapter = new StudioWasmAdapter(new mod.StudioKitchenKernel());
    const bus = new ParamBus();

    const btDiff = computeComparisonDiff("catering-commissary-v1", "walkin_btu_wall", bus.snapshot(), 45, 2700, adapter);
    assert.equal(btDiff.baseline.walkinPass41F, null);
    if (adapter.schema_version() === 2) {
      assert.equal(btDiff.candidate.walkinPass41F, null);
      assert.equal(btDiff.deltaPeakWalkinF, null);
      assert.match(btDiff.candidate.surrogate.escalate_reason, /actual load/);
    } else {
      const a = btDiff.baseline.surrogate;
      const b = btDiff.candidate.surrogate;
      assert.equal(a.decision, "partial");
      assert.equal(a.stage2_70_to_41_min, null);
      assert.equal(b.decision, "use_surrogate");
      assert.deepEqual(b.wave, { ...a.wave, hot_pans_count: 13, pan_depth_tenths_in: 20 });
      assert.equal(b.fda_box_air_pass, b.peak_box_air_decidegf + b.half_width_box_air_decidegf <= 410);
      assert.ok(btDiff.deltaPeakWalkinF < -4.0);
    }

    const fuelDiff = computeComparisonDiff("michelin-brigade-v1", "gas_vs_induction", bus.snapshot(), 45, 2700, adapter);
    assert.ok(fuelDiff.deltaRtuCoolingKw < -2.0);
    assert.ok(fuelDiff.deltaUpperWbgtC < -0.5);

    // Out-of-hull escalation (35 hot pans)
    const engine = new KitchenPhysicsEngine("catering-commissary-v1", adapter, "wasm");
    bus.set("walkin_hot_pans", 35);
    const oodSnap = engine.evaluateAt(45, 2701, bus.snapshot());
    assert.equal(oodSnap.surrogate?.decision, "escalate");
    assert.equal(oodSnap.surrogate?.in_validity_domain, false);
    const refused = computeComparisonDiff("catering-commissary-v1", "gas_vs_induction", bus.snapshot(), 45, 2701, adapter);
    assert.equal(refused.baseline.peakWalkinF, null);
    assert.equal(refused.candidate.walkinPass41F, null);
    assert.equal(refused.deltaPeakWalkinF, null);
    assert.ok(refused.deltaRtuCoolingKw < 0);
    assert.equal(adapter.getStateDigestHex(), oodSnap.plume.state_digest_hex);

    // 48 kHz acoustics + ISO 532-1 loudness: muted probe SPL must match continuous streaming within 2.5 dB
    const kAudio = new mod.StudioKitchenKernel();
    const mutedSpl = kAudio.evaluate_snapshot()[STUDIO_SNAP_IDX.SPL_DB];
    let sq = 0;
    for (let blk = 0; blk < 24; blk += 1) {
      const pcm = kAudio.render_audio_block(1024);
      assert.equal(pcm.length, 1024);
      for (let i = 0; i < pcm.length; i += 1) {
        assert.ok(Number.isFinite(pcm[i]) && Math.abs(pcm[i]) <= 1.0);
        if (blk === 23) sq += pcm[i] * pcm[i];
      }
    }
    const rms = Math.sqrt(sq / 1024);
    assert.ok(rms > 1e-4, `48 kHz kitchen audio must be audible, rms=${rms}`);
    const streamedSpl = kAudio.evaluate_snapshot()[STUDIO_SNAP_IDX.SPL_DB];
    assert.ok(
      Math.abs(mutedSpl - streamedSpl) < 2.5,
      `unbiased muted SPL (${mutedSpl.toFixed(2)} dB) must agree with 0.51 s streamed SPL (${streamedSpl.toFixed(2)} dB) within 2.5 dB`,
    );
    kAudio.free?.();

    // Deterministic BLAKE3 digest across independent kernel instances + NaN sanitization + reset()
    const k1 = new mod.StudioKitchenKernel();
    const k2 = new mod.StudioKitchenKernel();
    const frost0 = k1.evaluate_snapshot()[STUDIO_SNAP_IDX.WALKIN_FROST_MASS_KG];
    for (let i = 0; i < 6; i += 1) {
      k1.step(1 / 60);
      k2.step(1 / 60);
    }
    assert.equal(k1.state_digest_hex(), k2.state_digest_hex());
    assert.ok(k1.evaluate_snapshot()[STUDIO_SNAP_IDX.WALKIN_FROST_MASS_KG] > frost0, "frost mass must grow on forward step");
    k1.reset();
    assert.equal(k1.evaluate_snapshot()[STUDIO_SNAP_IDX.WALKIN_FROST_MASS_KG], frost0, "reset() must restore initial frost mass");
    k1.set_params(false, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN, Number.NaN, Number.NaN, Number.NaN, 25, Number.NaN, false, Number.NaN);
    assert.equal(k1.fallback_mask(), 0, "NaN/Inf inputs must sanitize safely with zero fallbacks");
    assert.ok(Array.from(k1.evaluate_snapshot()).every((v) => Number.isFinite(v)));
    k1.free?.();
    k2.free?.();
    adapter.dispose();
  });
});
