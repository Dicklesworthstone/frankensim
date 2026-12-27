/**
 * Live compiled Rust/WASM physics drivers for `apps/kitchen-web`.
 *
 * Bridges the interactive chapters (`stoveLab`, `ovenLab`, `coldChainLab`) and the
 * 5-kitchen fleet comparison matrix (`initFleetMatrix`) onto the compiled 21-crate
 * FrankenSim engine (`public/wasm/kitchen-engine/fs_kitchen_engine_bg.wasm`:
 * `KitchenTwinSim` + `StudioKitchenKernel`) without duplicating any Rust crate
 * or fabricating telemetry.
 */

import type { ExemplarId, ExemplarSpec } from "./exemplars";
import {
  FAT_PROPS,
  HACCP_COLD_LIMIT_C,
  HOT_HOLD_FLOOR_C,
  STEAK_SLICES,
  clamp,
  type CarrierConfig,
  type CarrierState,
  type OvenConfig,
  type OvenState,
  type StoveConfig,
  type StoveHeatSource,
  type StoveState,
  type WalkinConfig,
  type WalkinState,
} from "./physicsKernels";
import type {
  KitchenPhysicsRuntime,
  WasmKitchenTwinSim,
  WasmStudioKitchenKernel,
} from "./wasmBridge";

const STD_PRESSURE_PA = 101_325.0;
const WINE_G_PER_ML = 0.99;

export interface WasmStoveTelemetry {
  readonly engine: "rust-wasm";
  readonly inductionStatusCode: number;
  readonly inductionSkinDepthMm: number;
  readonly wineSuppressionFactor: number;
  readonly hoodCaptureEff: number;
  readonly cookWbgtC: number;
  readonly ledgerEnergyResidualJ: number;
  readonly ledgerEntropyGenJK: number;
  readonly porousMassDefect: number;
  readonly porousEnthalpyDefect: number;
  readonly matdbCatalogDigest: string;
  readonly stateDigestHex: string;
}

export interface WasmOvenTelemetry {
  readonly engine: "rust-wasm";
  readonly condensationHWM2K: number;
  readonly condensationFluxWM2: number;
  readonly dewPointC: number;
  readonly porousMassDefect: number;
  readonly porousEnthalpyDefect: number;
  readonly crustTgC: number;
  readonly matdbCatalogDigest: string;
  readonly stateDigestHex: string;
}

export interface WasmColdChainTelemetry {
  readonly engine: "rust-wasm";
  readonly cycleAvailable: boolean;
  readonly copCooling: number;
  readonly copCarnot: number;
  readonly pEvapBar: number;
  readonly pHighBar: number;
  readonly evapGlideK: number;
  readonly isSupercriticalCo2: boolean;
  /** Current-rate projections. The crust projection uses water fraction, not the 35% crispness event. */
  readonly remainingMinutesUntilSoggy: number | null;
  readonly remainingMinutesUntil135f: number | null;
  readonly matdbCatalogDigest: string;
  readonly stateDigestHex: string;
}

export interface WasmFleetRowMetrics {
  readonly engine: "rust-wasm";
  readonly thermalKw: number;
  readonly exhaustCfm: number;
  readonly hvacCoolingKw: number;
  readonly thermalComfortC: number;
  readonly minAisleIn: number;
  readonly minAisleM: number;
  readonly hoodCaptureEff: number;
  readonly r448aCop: number;
  readonly peakDemandKw: number;
  readonly fallbackMask: number;
}

export function stoveSourceCode(source: StoveHeatSource): number {
  if (source === "gas") return 1;
  if (source === "electric") return 2;
  return 0;
}

function stoveConfigKey(cfg: StoveConfig): string {
  return [
    cfg.source,
    cfg.pan,
    cfg.fat,
    cfg.powerFrac.toFixed(4),
    cfg.steakMassG.toFixed(1),
    (cfg.ambientC ?? 23.0).toFixed(1),
  ].join("|");
}

function ovenConfigKey(cfg: OvenConfig): string {
  return [
    cfg.cavityTempC.toFixed(1),
    cfg.steamRh.toFixed(4),
    cfg.fanSpeed.toFixed(4),
    cfg.hydration.toFixed(4),
    (cfg.initialMassG ?? 850.0).toFixed(1),
  ].join("|");
}

function coldChainConfigKey(
  walkin: WalkinConfig,
  carrier: CarrierConfig,
  refrigerantCode: number,
  stripCurtain: boolean,
  useSurrogate: boolean,
): string {
  return [
    Math.round(walkin.panCount),
    walkin.panDepthIn.toFixed(2),
    walkin.kitchenAmbientC.toFixed(1),
    walkin.doorOpenFrac.toFixed(4),
    refrigerantCode,
    stripCurtain ? 1 : 0,
    carrier.ventFraction.toFixed(4),
    (carrier.ambientC ?? 22.0).toFixed(1),
    (carrier.foodMassKg ?? 4.5).toFixed(2),
    useSurrogate ? 1 : 0,
  ].join("|");
}

function downsample10To8(profiles: Float64Array): number[] {
  const out = new Array<number>(STEAK_SLICES);
  for (let i = 0; i < STEAK_SLICES; i += 1) {
    const pos = (i * 9) / (STEAK_SLICES - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(9, lo + 1);
    const frac = pos - lo;
    const a = profiles[lo] ?? 14.0;
    const b = profiles[hi] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/**
 * Stateful compiled Rust/WASM driver for Chapter 2 ("The Flame & The Pan").
 * Uses `KitchenTwinSim` Lab 0 (21 FrankenSim crates + 10 embedded kitchen-v1 matdb packs).
 */
export class WasmStoveDriver {
  private readonly sim: WasmKitchenTwinSim;
  private readonly matdbDigest: string;
  private lastKey = "";
  private pendingDeglazeMl = 0;
  private disposed = false;

  constructor(runtime: KitchenPhysicsRuntime, cfg: StoveConfig) {
    this.sim = runtime.createKitchenTwin();
    this.matdbDigest = runtime.matdbCatalogDigest;
    this.sim.select_lab(0);
    this.syncConfig(cfg, true);
  }

  syncConfig(cfg: StoveConfig, reset: boolean): void {
    if (this.disposed) return;
    const key = stoveConfigKey(cfg);
    if (!reset && key === this.lastKey) return;
    this.lastKey = key;
    if (reset) {
      this.pendingDeglazeMl = 0;
    }
    this.sim.set_stove_config(
      stoveSourceCode(cfg.source),
      cfg.pan,
      cfg.fat,
      clamp(cfg.powerFrac, 0, 1),
      clamp(cfg.steakMassG, 100, 500),
      cfg.ambientC ?? 23.0,
      STD_PRESSURE_PA,
      4.0,
      450.0,
      0.15,
      reset,
    );
  }

  addDeglazeGrams(grams: number): void {
    if (this.disposed || !Number.isFinite(grams) || grams <= 0) return;
    this.pendingDeglazeMl += grams / WINE_G_PER_ML;
    if (this.pendingDeglazeMl >= 0.5) {
      const ml = this.pendingDeglazeMl;
      this.pendingDeglazeMl = 0;
      this.sim.trigger_deglaze(ml);
    }
  }

  step(dtS: number, cfg: StoveConfig, outState: StoveState): WasmStoveTelemetry {
    if (this.disposed) {
      throw new Error("WasmStoveDriver stepped after dispose()");
    }
    this.syncConfig(cfg, false);
    if (this.pendingDeglazeMl > 0.01) {
      const ml = this.pendingDeglazeMl;
      this.pendingDeglazeMl = 0;
      this.sim.trigger_deglaze(ml);
    }
    if (Number.isFinite(dtS) && dtS > 0) {
      let rem = dtS;
      while (rem > 1e-6) {
        const chunk = Math.min(rem, 2.0);
        const rc = this.sim.step_frame(chunk);
        if (rc < 0) {
          throw new Error(`KitchenTwinSim stove step failed: ${this.sim.last_error()}`);
        }
        rem -= chunk;
      }
    }
    return this.readInto(cfg, outState);
  }

  readInto(cfg: StoveConfig, outState: StoveState): WasmStoveTelemetry {
    const snap = this.sim.snapshot();
    const profiles = this.sim.porous_profiles();
    const fat = FAT_PROPS[cfg.fat] ?? FAT_PROPS.canola;

    outState.time_s = snap[1] ?? outState.time_s;
    outState.pan_bottom_c = snap[2] ?? outState.pan_bottom_c;
    outState.pan_surface_c = snap[3] ?? outState.pan_surface_c;
    outState.core_temp_c = snap[4] ?? outState.core_temp_c;
    outState.slice_temps_c = downsample10To8(profiles);
    outState.steak_mass_g = snap[6] ?? outState.steak_mass_g;
    outState.maillard_progress = snap[7] ?? outState.maillard_progress;
    outState.cook_yield_ppm = Math.round(snap[13] ?? outState.cook_yield_ppm);
    outState.deglaze_liquid_g = snap[14] ?? outState.deglaze_liquid_g;
    outState.vapor_released_g = snap[15] ?? outState.vapor_released_g;
    outState.fond_dissolved = snap[16] ?? outState.fond_dissolved;
    outState.energy_input_kj = snap[17] ?? outState.energy_input_kj;
    outState.net_power_in_w = snap[18] ?? outState.net_power_in_w;
    outState.smoking = (snap[19] ?? 0) > 0.5;
    outState.smoke_point_c = snap[20] || fat.smokeC;

    return {
      engine: "rust-wasm",
      inductionStatusCode: Math.round(snap[22] ?? 0),
      inductionSkinDepthMm: snap[23] ?? 0,
      wineSuppressionFactor: snap[35] ?? 1,
      hoodCaptureEff: snap[37] ?? 0,
      cookWbgtC: snap[39] ?? 0,
      ledgerEnergyResidualJ: snap[41] ?? 0,
      ledgerEntropyGenJK: snap[42] ?? 0,
      porousMassDefect: snap[43] ?? 0,
      porousEnthalpyDefect: snap[44] ?? 0,
      matdbCatalogDigest: this.matdbDigest,
      stateDigestHex: this.sim.state_digest_hex(),
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.sim.free();
  }
}

/**
 * Stateful compiled Rust/WASM driver for Chapter 3 ("The Cavity & The Crust").
 * Uses `KitchenTwinSim` Lab 1 (10-cell ALE sourdough boule + condensation + Maillard).
 */
export class WasmOvenDriver {
  private readonly sim: WasmKitchenTwinSim;
  private readonly matdbDigest: string;
  private lastKey = "";
  private disposed = false;

  constructor(runtime: KitchenPhysicsRuntime, cfg: OvenConfig) {
    this.sim = runtime.createKitchenTwin();
    this.matdbDigest = runtime.matdbCatalogDigest;
    this.sim.select_lab(1);
    this.syncConfig(cfg, true);
  }

  syncConfig(cfg: OvenConfig, reset: boolean): void {
    if (this.disposed) return;
    const key = ovenConfigKey(cfg);
    if (!reset && key === this.lastKey) return;
    this.lastKey = key;
    this.sim.set_oven_config(
      clamp(cfg.cavityTempC, 110, 285),
      clamp(cfg.steamRh, 0, 0.96),
      clamp(cfg.fanSpeed, 0.05, 1.0),
      clamp(cfg.hydration, 0.55, 0.85),
      clamp(cfg.initialMassG ?? 850.0, 350, 1500),
      0.0,
      false,
      0.5,
      0.25,
      STD_PRESSURE_PA,
      reset,
    );
  }

  step(dtS: number, cfg: OvenConfig, outState: OvenState): WasmOvenTelemetry {
    if (this.disposed) {
      throw new Error("WasmOvenDriver stepped after dispose()");
    }
    this.syncConfig(cfg, false);
    if (Number.isFinite(dtS) && dtS > 0) {
      // Lab 1 in `KitchenTwinSim::step_frame` advances `oven.step(dt_s * 4.0)` internally,
      // so pass `chunk / 4.0` to advance physical oven time by exactly `chunk` seconds.
      let rem = dtS;
      while (rem > 1e-6) {
        const chunk = Math.min(rem, 4.0);
        const rc = this.sim.step_frame(chunk / 4.0);
        if (rc < 0) {
          throw new Error(`KitchenTwinSim oven step failed: ${this.sim.last_error()}`);
        }
        rem -= chunk;
      }
    }
    return this.readInto(outState);
  }

  readInto(outState: OvenState): WasmOvenTelemetry {
    const snap = this.sim.snapshot();
    outState.time_s = snap[53] ?? outState.time_s;
    outState.crust_temp_c = snap[54] ?? outState.crust_temp_c;
    outState.core_temp_c = snap[55] ?? outState.core_temp_c;
    outState.mass_g = snap[56] ?? outState.mass_g;
    outState.oven_spring_ratio = snap[57] ?? outState.oven_spring_ratio;
    outState.crust_set_frac = snap[58] ?? outState.crust_set_frac;
    outState.maillard_progress = snap[59] ?? outState.maillard_progress;
    outState.cook_yield_ppm = Math.round(snap[64] ?? outState.cook_yield_ppm);
    outState.effective_h_w_m2_k = snap[65] ?? outState.effective_h_w_m2_k;

    return {
      engine: "rust-wasm",
      condensationHWM2K: snap[66] ?? 0,
      condensationFluxWM2: snap[67] ?? 0,
      dewPointC: snap[69] ?? 0,
      porousMassDefect: snap[74] ?? 0,
      porousEnthalpyDefect: snap[75] ?? 0,
      crustTgC: snap[76] ?? 0,
      matdbCatalogDigest: this.matdbDigest,
      stateDigestHex: this.sim.state_digest_hex(),
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.sim.free();
  }
}

export interface WasmColdChainOptions {
  readonly refrigerantCode?: number;
  readonly stripCurtain?: boolean;
  readonly useSurrogate?: boolean;
}

// KitchenTwinSim::set_cold_config silently saturates door time above this point.
export const MAX_WALKIN_DOOR_FRACTION = 0.55;

function checkDoorTime(fraction: number): void {
  if (!(fraction >= 0 && fraction <= MAX_WALKIN_DOOR_FRACTION)) {
    throw new RangeError("Walk-in door time must be between 0% and 55% of each hour.");
  }
}

/**
 * Stateful compiled Rust/WASM driver for Chapter 4 ("The Cold Chain").
 * Uses `KitchenTwinSim` Lab 2 (`fs-multiphase` Peng-Robinson cycle +
 * `fs-airflow` Gosney-Olama doorway infiltration + 6-cell `fs-porous` hotel pan
 * + Colburn-Hougen carrier lid condensation & Gordon-Taylor Tg).
 */
export class WasmColdChainDriver {
  private readonly sim: WasmKitchenTwinSim;
  private readonly matdbDigest: string;
  private lastKey = "";
  private pendingDtS = 0;
  private firstSoftMin: number | null = null;
  private firstBelowMin: number | null = null;
  private disposed = false;

  constructor(
    runtime: KitchenPhysicsRuntime,
    walkinCfg: WalkinConfig,
    carrierCfg: CarrierConfig,
    opts?: WasmColdChainOptions,
  ) {
    checkDoorTime(walkinCfg.doorOpenFrac);
    this.sim = runtime.createKitchenTwin();
    this.matdbDigest = runtime.matdbCatalogDigest;
    this.sim.select_lab(2);
    this.syncConfig(walkinCfg, carrierCfg, true, opts);
  }

  syncConfig(
    walkinCfg: WalkinConfig,
    carrierCfg: CarrierConfig,
    reset: boolean,
    opts?: WasmColdChainOptions,
  ): void {
    if (this.disposed) return;
    checkDoorTime(walkinCfg.doorOpenFrac);
    const refrigerantCode = opts?.refrigerantCode ?? 0; // 0 = R-448A, 1 = R-290, 2 = R-744 (CO2)
    const stripCurtain = opts?.stripCurtain ?? false;
    const useSurrogate = opts?.useSurrogate ?? false;
    const key = coldChainConfigKey(
      walkinCfg,
      carrierCfg,
      refrigerantCode,
      stripCurtain,
      useSurrogate,
    );
    if (!reset && key === this.lastKey) return;
    this.lastKey = key;
    if (reset) {
      this.pendingDtS = 0;
      this.firstSoftMin = null;
      this.firstBelowMin = null;
    }
    this.sim.set_cold_config(
      Math.round(clamp(walkinCfg.panCount, 1, 40)),
      clamp(walkinCfg.panDepthIn, 1.5, 6.0),
      clamp(walkinCfg.kitchenAmbientC, 16.0, 48.0),
      0.55,
      walkinCfg.doorOpenFrac,
      stripCurtain,
      refrigerantCode,
      0.0,
      clamp(carrierCfg.ventFraction, 0.0, 1.0),
      clamp(carrierCfg.ambientC ?? 22.0, 0.0, 45.0),
      clamp(carrierCfg.foodMassKg ?? 4.5, 1.0, 15.0),
      useSurrogate,
      reset,
    );
  }

  private advancePhysical(dtS: number): void {
    if (!Number.isFinite(dtS) || dtS <= 0) return;
    // Lab 2 in `KitchenTwinSim::step_frame` advances `cold.step(dt_s * 20.0)` and
    // clamps each substep to `[0.5, 45.0] s`. Accumulate tiny frames so sub-0.5 s
    // requests do not over-advance simulated time, and pass `chunk / 20.0`.
    this.pendingDtS += dtS;
    while (this.pendingDtS >= 0.5) {
      let chunk = Math.min(this.pendingDtS, 30.0);
      if (this.pendingDtS <= 45.0 && this.pendingDtS - chunk < 0.5) {
        chunk = this.pendingDtS;
      }
      const rc = this.sim.step_frame(chunk / 20.0);
      if (rc < 0) {
        throw new Error(`KitchenTwinSim cold-chain step failed: ${this.sim.last_error()}`);
      }
      this.pendingDtS -= chunk;
    }
  }

  stepWalkin(
    dtS: number,
    walkinCfg: WalkinConfig,
    carrierCfg: CarrierConfig,
    outState: WalkinState,
    opts?: WasmColdChainOptions,
  ): WasmColdChainTelemetry {
    if (this.disposed) {
      throw new Error("WasmColdChainDriver stepped after dispose()");
    }
    this.syncConfig(walkinCfg, carrierCfg, false, opts);
    this.advancePhysical(dtS);
    return this.readWalkinInto(outState);
  }

  stepCarrier(
    dtS: number,
    walkinCfg: WalkinConfig,
    carrierCfg: CarrierConfig,
    outState: CarrierState,
    opts?: WasmColdChainOptions,
  ): WasmColdChainTelemetry {
    if (this.disposed) {
      throw new Error("WasmColdChainDriver stepped after dispose()");
    }
    this.syncConfig(walkinCfg, carrierCfg, false, opts);
    this.advancePhysical(dtS);
    return this.readCarrierInto(outState);
  }

  readWalkinInto(outState: WalkinState): WasmColdChainTelemetry {
    const snap = this.sim.snapshot();
    outState.time_s = snap[78] ?? outState.time_s;
    outState.box_air_c = snap[79] ?? outState.box_air_c;
    outState.peak_box_air_c = snap[80] ?? outState.peak_box_air_c;
    outState.pan_core_c = snap[81] ?? outState.pan_core_c;
    outState.frost_mass_kg = snap[82] ?? outState.frost_mass_kg;
    outState.frost_ua_factor = snap[83] ?? outState.frost_ua_factor;
    outState.infiltration_w = snap[84] ?? outState.infiltration_w;
    outState.pan_load_w = snap[85] ?? outState.pan_load_w;
    outState.evap_cooling_w = snap[86] ?? outState.evap_cooling_w;
    outState.box_excursion_41f =
      (snap[87] ?? 0) > 0.5 || outState.peak_box_air_c > HACCP_COLD_LIMIT_C;
    return this.buildTelemetry(snap);
  }

  readCarrierInto(outState: CarrierState): WasmColdChainTelemetry {
    const snap = this.sim.snapshot();
    outState.time_s = snap[78] ?? outState.time_s;
    outState.food_temp_c = snap[104] ?? outState.food_temp_c;
    outState.headspace_rh = snap[105] ?? outState.headspace_rh;
    outState.crust_moisture_w = snap[106] ?? outState.crust_moisture_w;
    outState.crust_tg_c = snap[107] ?? outState.crust_tg_c;
    outState.crispness_index = snap[108] ?? outState.crispness_index;
    // Match CarrierState's first-observation semantics. Snapshot 109/110 are
    // extrapolations and even have placeholder values before the first step.
    if (outState.crispness_index <= 0.35) this.firstSoftMin ??= outState.time_s / 60;
    if (outState.food_temp_c < HOT_HOLD_FLOOR_C) this.firstBelowMin ??= outState.time_s / 60;
    outState.minutes_until_soggy = this.firstSoftMin;
    outState.minutes_until_below_135f = this.firstBelowMin;
    return this.buildTelemetry(snap);
  }

  private buildTelemetry(snap: Float64Array): WasmColdChainTelemetry {
    return {
      engine: "rust-wasm",
      // The current ABI has no status bit. Suppress the exact fallback tuple
      // returned by ColdChainRig::step on a failed refrigeration solve.
      cycleAvailable: snap[78]! > 0 && snap[88]! > 0 && snap[90]! > 0 && snap[91]! > snap[90]!
        && !(snap[88] === 2.9 && snap[89] === 7.2 && snap[90] === 4.2 && snap[91] === 15 && snap[92] === 5.8),
      copCooling: snap[88] ?? 0,
      copCarnot: snap[89] ?? 0,
      pEvapBar: snap[90] ?? 0,
      pHighBar: snap[91] ?? 0,
      evapGlideK: snap[92] ?? 0,
      isSupercriticalCo2: (snap[93] ?? 0) > 0.5,
      remainingMinutesUntilSoggy: snap[78]! > 0 && snap[109]! < 180 ? snap[109]! : null,
      remainingMinutesUntil135f: snap[78]! > 0 && snap[110]! < 240 ? snap[110]! : null,
      matdbCatalogDigest: this.matdbDigest,
      stateDigestHex: this.sim.state_digest_hex(),
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.sim.free();
  }
}

const EXEMPLAR_CODE: Record<ExemplarId, number> = {
  mall_qsr_400: 0,
  freestanding_qsr_1450: 1,
  fast_casual_1100: 2,
  fine_dining_950: 3,
  commissary_catering_3200: 4,
};

/**
 * Evaluate one row of the 5-kitchen fleet comparison matrix using the compiled
 * 21-crate `StudioKitchenKernel` (`fs-airflow` Heskestad/ASHRAE-154/ISO 7243 WBGT/Gosney-Olama,
 * `fs-multiphase` Peng-Robinson CO2 & R-448A, `fs-em` induction, `fs-gas` GRI-Mech 3.0).
 */
export function evaluateFleetRowWithWasm(
  kernel: WasmStudioKitchenKernel,
  spec: ExemplarSpec,
  loadMult: number,
  elecPct: number,
  ambC: number,
): WasmFleetRowMetrics {
  const floorAreaM2 = spec.areaSqFt * 0.09290304;
  const ceilingHeightM = spec.roomM[2];
  const hoodClearanceM = Math.min(2.15, Math.max(1.85, ceilingHeightM - 0.65));
  const swappableHotKw = spec.baseGasThermalKw;
  const fixedHotKw = spec.baseElectricKw * 0.45;
  const totalHotKw = swappableHotKw + fixedHotKw;
  const coldRatedKw = Math.max(2.0, spec.baseElectricKw * 0.30);
  const otherElecKw = Math.max(1.0, spec.baseElectricKw * 0.25);

  kernel.set_kitchen_spec(
    EXEMPLAR_CODE[spec.id],
    floorAreaM2,
    ceilingHeightM,
    hoodClearanceM,
    spec.baseExhaustCfm,
    totalHotKw,
    swappableHotKw,
    coldRatedKw,
    otherElecKw,
  );

  const fuelInduction = elecPct >= 50;
  const firingFrac = clamp(0.62 * loadMult, 0.25, 0.98);
  const exhaustCfm = spec.baseExhaustCfm * (fuelInduction ? 0.72 : 1.0) * (0.9 + 0.1 * loadMult);
  const rushOrders = clamp(spec.nominalOrdersPerHr * loadMult, 10, 300);

  const out = kernel.evaluate_whatif(
    fuelInduction,
    firingFrac,
    exhaustCfm,
    15.0,
    ambC,
    STD_PRESSURE_PA,
    0.50,
    0.15,
    10,
    4.0,
    true,
    rushOrders,
  );

  return {
    engine: "rust-wasm",
    thermalKw: (out[1] ?? 0) + (out[2] ?? 0),
    exhaustCfm,
    hvacCoolingKw: out[34] ?? 0,
    thermalComfortC: out[9] ?? ambC,
    minAisleIn: spec.minAisleClearM / 0.0254,
    minAisleM: spec.minAisleClearM,
    hoodCaptureEff: out[6] ?? 0,
    r448aCop: out[31] ?? 0,
    peakDemandKw: out[35] ?? 0,
    fallbackMask: kernel.fallback_mask(),
  };
}
