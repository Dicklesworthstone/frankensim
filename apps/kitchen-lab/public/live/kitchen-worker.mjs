/**
 * Content-hashed ES-module Web Worker (`public/live/kitchen-worker.mjs`) for apps/kitchen-lab.
 *
 * Loads and runs the REAL compiled 21-crate FrankenSim Rust->WASM engine
 * (`./wasm-pkg/fs_kitchen_engine.js` + `fs_kitchen_engine_bg.wasm`), verifying live
 * `typeof sim.step_frame === "function"` before reporting `Core Solve [WASM]`.
 * Falls back truthfully to `JS Conservation Mirror` ONLY if WASM fails to load.
 */

import {
  createInitialCarrierState,
  createInitialOvenState,
  createInitialStoveState,
  createInitialWalkinState,
  evaluateCarrierSurrogate,
  stepCarrierKernel,
  stepOvenKernel,
  stepStoveKernel,
  stepWalkinKernel,
} from "./physics-kernels.mjs";

const LAB_TO_CODE = { stove: 0, oven: 1, cold: 2, prep: 3 };
const SOURCE_TO_CODE = { induction: 0, gas: 1, electric: 2 };
const REF_TO_CODE = { r448a: 0, r290: 1, r744: 2 };
const FOOD_TO_CODE = { raw_carrot: 0, cooked_beef: 1, aged_cheddar: 2 };

let wasmSim = null;
let wasmEngineInfo = "";
let wasmLoadError = "";
let wasmInitPromise = null;
let stepTicksSinceAudio = 0;
let lastAudioBlockMs = 0;

function ensureWasmInit() {
  if (!wasmInitPromise) {
    wasmInitPromise = initFrankenSimWasm();
  }
  return wasmInitPromise;
}

let activeLab = "stove";
let useCertifiedSurrogate = false;

let stoveCfg = {
  source: "induction",
  pan: "cast_iron",
  fat: "canola",
  powerFrac: 0.78,
  steakMassG: 220,
  ambientC: 24.0,
  ambientPressurePa: 101325.0,
  panLiftMm: 4.0,
  hoodCfm: 450.0,
  crossdraftMS: 0.15,
};
let ovenCfg = {
  cavityTempC: 215,
  steamRh: 0.45,
  fanSpeed: 0.70,
  hydration: 0.72,
  initialMassG: 850,
  microwavePowerW: 0.0,
  microwavePulsed: false,
  microwaveDuty: 0.50,
  trayEdgeM: 0.16,
  ambientPressurePa: 101325.0,
};
let walkinCfg = {
  panCount: 25,
  panDepthIn: 4.0,
  kitchenAmbientC: 29.0,
  kitchenRh: 0.55,
  doorOpenFrac: 0.12,
  stripCurtain: false,
  refrigerant: "r448a",
  condenserFouling: 0.0,
  ratedEvapW: 3800,
};
let carrierCfg = {
  ventFraction: 0.0,
  initialFoodC: 84.0,
  ambientC: 22.0,
  foodMassKg: 4.5,
};
let prepCfg = {
  food: "raw_carrot",
  slicePushXi: 2.0,
  bladeWearCuts: 0,
  splitStages: 3,
  aisleWidthIn: 36.0,
};

// JS fallback states (used ONLY if WASM fails to instantiate)
let stoveState = createInitialStoveState(stoveCfg);
let ovenState = createInitialOvenState(ovenCfg);
let walkinState = createInitialWalkinState();
let carrierState = createInitialCarrierState(carrierCfg);

async function initFrankenSimWasm() {
  try {
    const jsUrl = new URL("./wasm-pkg/fs_kitchen_engine.js", import.meta.url);
    const wasmUrl = new URL("./wasm-pkg/fs_kitchen_engine_bg.wasm", import.meta.url);
    const mod = await import(jsUrl.href);
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} fetching ${wasmUrl.pathname}`);
    }
    const bytes = await resp.arrayBuffer();
    await mod.default({ module_or_path: bytes });
    const sim = new mod.KitchenTwinSim();
    if (typeof sim.step_frame !== "function") {
      throw new Error("Compiled WASM missing step_frame() export");
    }
    wasmSim = sim;
    wasmEngineInfo = typeof sim.engine_info === "function" ? sim.engine_info() : "fs-kitchen-engine WASM";
    pushAllConfigsToWasm(false);
    return true;
  } catch (err) {
    wasmLoadError = err instanceof Error ? err.message : String(err);
    wasmSim = null;
    return false;
  }
}

function pushStoveConfig(reset) {
  if (!wasmSim) return;
  wasmSim.set_stove_config(
    SOURCE_TO_CODE[stoveCfg.source] ?? 0,
    stoveCfg.pan,
    stoveCfg.fat,
    stoveCfg.powerFrac,
    stoveCfg.steakMassG,
    stoveCfg.ambientC,
    stoveCfg.ambientPressurePa,
    stoveCfg.panLiftMm,
    stoveCfg.hoodCfm,
    stoveCfg.crossdraftMS,
    reset,
  );
}

function pushOvenConfig(reset) {
  if (!wasmSim) return;
  wasmSim.set_oven_config(
    ovenCfg.cavityTempC,
    ovenCfg.steamRh,
    ovenCfg.fanSpeed,
    ovenCfg.hydration,
    ovenCfg.initialMassG,
    ovenCfg.microwavePowerW,
    Boolean(ovenCfg.microwavePulsed),
    ovenCfg.microwaveDuty,
    ovenCfg.trayEdgeM,
    ovenCfg.ambientPressurePa,
    reset,
  );
}

function pushColdConfig(reset) {
  if (!wasmSim) return;
  wasmSim.set_cold_config(
    Math.round(walkinCfg.panCount),
    walkinCfg.panDepthIn,
    walkinCfg.kitchenAmbientC,
    walkinCfg.kitchenRh,
    walkinCfg.doorOpenFrac,
    Boolean(walkinCfg.stripCurtain),
    REF_TO_CODE[walkinCfg.refrigerant] ?? 0,
    walkinCfg.condenserFouling,
    carrierCfg.ventFraction,
    carrierCfg.ambientC,
    carrierCfg.foodMassKg,
    useCertifiedSurrogate,
    reset,
  );
}

function pushPrepConfig() {
  if (!wasmSim) return;
  wasmSim.set_prep_config(
    FOOD_TO_CODE[prepCfg.food] ?? 0,
    prepCfg.slicePushXi,
    Math.round(prepCfg.bladeWearCuts),
    Math.round(prepCfg.splitStages),
    prepCfg.aisleWidthIn,
  );
}

function pushAllConfigsToWasm(reset) {
  if (!wasmSim) return;
  pushStoveConfig(reset);
  pushOvenConfig(reset);
  pushColdConfig(reset);
  pushPrepConfig();
  wasmSim.select_lab(LAB_TO_CODE[activeLab] ?? 0);
}

// Older binaries contain only the old schedule slots. Never infer the
// query or a completed stage from their values.
function walkinWave(details, offset) {
  if (!details || details.length < offset + 10) return undefined;
  const [pans, depth, entry, door, capacity, first, second, peak, width, load] =
    details.subarray(offset, offset + 10);
  const stage = (v) => v >= 0 ? v : v === -1 ? "not started" : v === -2 ? "unfinished at 8h" : "unresolved";
  return {
    pans, depthIn: depth / 10, entryF: entry / 10, doorMinPerHour: door,
    capacityBtuPerHour: capacity, stage1: stage(first), stage2: stage(second),
    peakF: peak / 10, widthF: width / 10, loadBtuPerHour: load,
  };
}

function buildWasmSnapshot() {
  const s = wasmSim.snapshot();
  const prof = wasmSim.porous_profiles();
  const prepDet = wasmSim.prep_spatial_detail();
  const stateDigestHex = wasmSim.state_digest_hex();
  const matdbDigestHex = wasmSim.matdb_catalog_digest();
  const splitReceiptHex = wasmSim.split_receipt_hex();

  const details = activeLab === "cold" && useCertifiedSurrogate ? wasmSim.walkin_screen?.() : undefined;
  const requested = walkinWave(details, 0);
  const portion = walkinWave(details, 10);

  let origin;
  if (activeLab === "cold" && useCertifiedSurrogate) {
    origin = {
      badge: requested ? "Walk-in estimate" : "Walk-in estimate unavailable",
      wasmVerified: true,
      surrogateMaxBoundMin: null,
      surrogatePeakAirHwF: requested?.widthF ?? null,
      outOfDomain: !requested,
      detail: requested
        ? "Reference room on 24 Nov 2026. The width describes a random model query. Room recovery, scheduling and safety are unverified."
        : "No current single-load estimate is available for these inputs and this engine.",
    };
  } else {
    origin = {
      badge: "Core Solve [WASM]",
      wasmVerified: true,
      surrogateMaxBoundMin: null,
      surrogatePeakAirHwF: null,
      outOfDomain: false,
      detail: `Verified live wasm32-unknown-unknown FrankenSim engine (${wasmEngineInfo}).`,
    };
  }

  const fittedParams =
    activeLab === "stove"
      ? ["oil.smoke_point_k", "maillard.k_ref_per_s", "protein.shrinkage_myosin_actin"]
      : activeLab === "oven"
        ? ["bread.dough_matrix_viscosity", "maillard.k_ref_per_s", "yeast.rosso_cardinal"]
        : activeLab === "cold"
          ? ["gordon_taylor.k_gt", "crust.moisture_tau_s", "pr_eos.peneloux_shifts"]
          : ["atkins.archard_wear_coeff", "mbd.lumbar_torque_proxy [Color::Estimated]"];

  const stove = {
    time_s: s[1],
    pan_bottom_c: s[2],
    pan_surface_c: s[3],
    core_temp_c: s[4],
    sear_face_temp_c: s[5],
    slice_temps_c: Array.from(prof.slice(0, 10)),
    slice_moisture_xw: Array.from(prof.slice(10, 20)),
    slice_myosin: Array.from(prof.slice(20, 30)),
    slice_actin: Array.from(prof.slice(30, 40)),
    slice_maillard: Array.from(prof.slice(40, 50)),
    steak_mass_g: s[6],
    maillard_progress: s[7],
    myosin_denat_core: s[8],
    actin_denat_core: s[9],
    collagen_gelatin_surf: s[10],
    usda_log10_reduction: s[11],
    volume_ratio: s[12],
    cook_yield_ppm: Math.round(s[13]),
    deglaze_liquid_g: s[14],
    vapor_released_g: s[15],
    fond_dissolved: s[16],
    energy_input_kj: s[17],
    net_power_in_w: s[18],
    smoking: s[19] > 0.5,
    smoke_point_c: s[20],
    oil_ffa_pct: s[21],
    induction_status_code: Math.round(s[22]),
    induction_skin_depth_mm: s[23],
    induction_reflected_ohm: s[24],
    induction_coupling_eff: s[25],
    induction_coil_temp_c: s[26],
    gas_flame_temp_c: s[27],
    gas_efficiency: s[28],
    gas_equiv_ratio: s[29],
    gas_co_ppm: s[30],
    boiling_regime_code: Math.round(s[31]),
    boiling_flux_kw_m2: s[32],
    boiling_chf_kw_m2: s[33],
    boiling_leidenfrost_c: s[34],
    wine_suppression_factor: s[35],
    plume_velocity_m_s: s[36],
    hood_capture_eff: s[37],
    baffle_grease_eff: s[38],
    cook_wbgt_c: s[39],
    cook_globe_c: s[40],
    ledger_energy_residual_j: s[41],
    ledger_entropy_gen_j_k: s[42],
    porous_mass_defect: s[43],
    porous_enthalpy_defect: s[44],
    eproc_log_e: s[45],
    eproc_alarm: s[46] > 0.5,
    burner_glow_rgb: [s[47], s[48], s[49]],
    pan_glow_rgb: [s[50], s[51], s[52]],
    fitted_params: ["oil.smoke_point_k", "maillard.k_ref_per_s"],
  };

  const oven = {
    time_s: s[53],
    crust_temp_c: s[54],
    core_temp_c: s[55],
    mass_g: s[56],
    oven_spring_ratio: s[57],
    crust_set_frac: s[58],
    maillard_progress: s[59],
    starch_gelatinization_core: s[60],
    yeast_viability_core: s[61],
    ethanol_retained_g: s[62],
    co2_retained_g: s[63],
    cook_yield_ppm: Math.round(s[64]),
    effective_h_w_m2_k: s[65],
    condensation_h_w_m2_k: s[66],
    condensation_flux_w_m2: s[67],
    condensation_regime_code: Math.round(s[68]),
    dew_point_c: s[69],
    microwave_absorbed_w: s[70],
    microwave_penetration_mm: s[71],
    microwave_reflected_frac: s[72],
    microwave_edge_refusal: s[73] > 0.5,
    porous_mass_defect: s[74],
    porous_enthalpy_defect: s[75],
    crust_tg_c: s[76],
    eproc_log_e: s[77],
    slice_temps_c: Array.from(prof.slice(50, 60)),
    slice_moisture_xw: Array.from(prof.slice(60, 70)),
    slice_starch_gel: Array.from(prof.slice(70, 80)),
    slice_maillard: Array.from(prof.slice(80, 90)),
    slice_gas_pressure_kpa: Array.from(prof.slice(90, 100)),
    slice_mw_watts: Array.from(prof.slice(100, 110)),
    fitted_params: ["bread.dough_matrix_viscosity", "maillard.k_ref_per_s"],
  };

  const walkin = {
    time_s: s[78],
    box_air_c: s[79],
    peak_box_air_c: s[80],
    pan_core_c: s[81],
    frost_mass_kg: s[82],
    frost_ua_factor: s[83],
    infiltration_w: s[84],
    pan_load_w: s[85],
    evap_cooling_w: s[86],
    box_excursion_41f: s[87] > 0.5,
    cop_cooling: s[88],
    cop_carnot: s[89],
    p_evap_bar: s[90],
    p_high_bar: s[91],
    evap_glide_k: s[92],
    is_supercritical_co2: s[93] > 0.5,
    fldt_stub_avg_btu_hr: s[94],
    requested,
    portion,
    pan_slice_temps_c: Array.from(prof.slice(110, 116)),
  };

  const carrier = {
    time_s: s[78],
    food_temp_c: s[104],
    headspace_rh: s[105],
    crust_moisture_w: s[106],
    crust_tg_c: s[107],
    crispness_index: s[108],
    minutes_until_soggy: s[109],
    minutes_until_below_135f: s[110],
    fitted_params: ["gordon_taylor.k_gt", "crust.moisture_tau_s"],
  };

  // In WASM mode, carrier horizon times come directly from live cold_chain_rig physics (exact ODE projection,
  // not a lookup-table surrogate and never conflated with Walk-In Q32 °F half-width s[96]).
  const carrierSurrogate = {
    minutes_until_soggy: s[109],
    minutes_until_below_135f: s[110],
    max_bound_min: 0.0,
    out_of_domain: false,
    refusal_reason: null,
    used_full_model_fallback: true,
  };

  const prep = {
    push_force_n: s[111],
    blade_edge_radius_um: s[112],
    blunt_crushing_regime: s[113] > 0.5,
    bruised_moisture_mg: s[114],
    cook_time_speedup_x: s[115],
    aisle_yield_s: s[116],
    door_infiltration_btu: s[117],
    max_penetration_mm: s[118],
    peak_lumbar_torque_nm: s[119],
    cook0_xy_yaw: [prepDet[0], prepDet[1], prepDet[2]],
    cook1_xy_yaw: [prepDet[3], prepDet[4], prepDet[5]],
    rack0_xy_yaw: [prepDet[6], prepDet[7], prepDet[8]],
    combi_door_open_frac: prepDet[9],
    aisle_width_in: prepDet[10],
    replay_cursor_s: prepDet[11],
    replay_duration_s: prepDet[12],
    critical_path_makespan_s: prepDet[13],
    door_conflict_dwell_s: prepDet[14],
    split_piece_count: Math.round(prepDet[15]),
    fracture_work_j: prepDet[16],
    friction_heat_j: prepDet[17],
    energy_closure_residual_j: prepDet[18],
    steps_per_100_meals: prepDet[19],
    split_receipt_hex: splitReceiptHex,
  };

  const acoustics = {
    spl_db: s[120],
    loudness_sone: s[121],
    loudness_phon: s[122],
    sharpness_acum: s[123],
  };

  return {
    type: "snapshot",
    activeLab,
    origin,
    fittedParams,
    stateDigestHex,
    matdbDigestHex,
    engineInfo: wasmEngineInfo,
    stove,
    oven,
    walkin,
    carrier,
    carrierSurrogate,
    prep,
    acoustics,
  };
}

function buildFallbackSnapshot() {
  const carrierSurrogate = evaluateCarrierSurrogate(carrierCfg);
  const origin =
    activeLab === "cold" && useCertifiedSurrogate
      ? {
          badge: "JS Conservation Mirror",
          wasmVerified: false,
          surrogateMaxBoundMin: null,
          outOfDomain: true,
          detail: `Walk-in estimate unavailable (${wasmLoadError || "WASM unavailable"}). Showing the JS simulation.`,
        }
      : {
          badge: "JS Conservation Mirror",
          wasmVerified: false,
          surrogateMaxBoundMin: null,
          outOfDomain: false,
          detail: `WASM unavailable (${wasmLoadError || "not loaded"}): running JS conservation fallback.`,
        };

  return {
    type: "snapshot",
    activeLab,
    origin,
    fittedParams:
      activeLab === "stove"
        ? stoveState.fitted_params
        : activeLab === "oven"
          ? ovenState.fitted_params
          : carrierState.fitted_params,
    stateDigestHex: "fallback-js",
    matdbDigestHex: "fallback-js",
    engineInfo: "JS Conservation Fallback",
    stove: stoveState,
    oven: ovenState,
    walkin: walkinState,
    carrier: carrierState,
    carrierSurrogate,
    prep: {
      push_force_n: 12.0,
      blade_edge_radius_um: 5.0,
      blunt_crushing_regime: false,
      bruised_moisture_mg: 4.0,
      cook_time_speedup_x: 4.0,
      aisle_yield_s: 0.0,
      door_infiltration_btu: 0.0,
      max_penetration_mm: 0.0,
      peak_lumbar_torque_nm: 38.0,
      cook0_xy_yaw: [3.45, 1.24, -1.57],
      cook1_xy_yaw: [0.55, 1.35, 0.0],
      rack0_xy_yaw: [1.05, 1.35, 0.0],
      combi_door_open_frac: 0.0,
      aisle_width_in: prepCfg.aisleWidthIn,
      replay_cursor_s: 0.0,
      replay_duration_s: 40.0,
      critical_path_makespan_s: 28.0,
      door_conflict_dwell_s: 0.0,
      split_piece_count: 8,
      fracture_work_j: 0.5,
      friction_heat_j: 0.2,
      energy_closure_residual_j: 0.0,
      steps_per_100_meals: 24.0,
      split_receipt_hex: "fallback",
    },
    acoustics: {
      spl_db: 55.0,
      loudness_sone: 3.0,
      loudness_phon: 56.0,
      sharpness_acum: 1.0,
    },
  };
}

function buildSnapshot() {
  return wasmSim ? buildWasmSnapshot() : buildFallbackSnapshot();
}

self.addEventListener("message", async (ev) => {
  const msg = ev.data ?? {};
  await ensureWasmInit();
  if (msg.type === "init") {
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "select_lab") {
    activeLab = msg.lab ?? "stove";
    if (wasmSim) {
      wasmSim.select_lab(LAB_TO_CODE[activeLab] ?? 0);
    }
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "set_surrogate") {
    useCertifiedSurrogate = Boolean(msg.enabled);
    if (wasmSim) pushColdConfig(false);
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "set_config") {
    if (msg.stove) stoveCfg = { ...stoveCfg, ...msg.stove };
    if (msg.oven) ovenCfg = { ...ovenCfg, ...msg.oven };
    if (msg.walkin) walkinCfg = { ...walkinCfg, ...msg.walkin };
    if (msg.carrier) carrierCfg = { ...carrierCfg, ...msg.carrier };
    if (msg.prep) prepCfg = { ...prepCfg, ...msg.prep };
    const doReset = Boolean(msg.reset);
    if (wasmSim) {
      if (msg.stove) pushStoveConfig(doReset);
      if (msg.oven) pushOvenConfig(doReset);
      if (msg.walkin || msg.carrier) pushColdConfig(doReset);
      if (msg.prep) pushPrepConfig();
      if (!msg.stove && !msg.oven && !msg.walkin && !msg.carrier && !msg.prep) {
        pushAllConfigsToWasm(doReset);
      }
    } else if (doReset) {
      const anySection = Boolean(msg.stove || msg.oven || msg.walkin || msg.carrier || msg.prep);
      if (msg.stove || !anySection) stoveState = createInitialStoveState(stoveCfg);
      if (msg.oven || !anySection) ovenState = createInitialOvenState(ovenCfg);
      if (msg.walkin || !anySection) walkinState = createInitialWalkinState();
      if (msg.carrier || !anySection) carrierState = createInitialCarrierState(carrierCfg);
    }
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "deglaze") {
    const ml = Number(msg.ml ?? 120.0);
    if (wasmSim) {
      wasmSim.trigger_deglaze(ml);
    } else if (Number.isFinite(ml) && ml > 0) {
      stoveState.deglaze_liquid_g += 0.99 * Math.min(ml, 500);
    }
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "knife_cut") {
    prepCfg = { ...prepCfg, bladeWearCuts: Math.min(5000, Math.round(prepCfg.bladeWearCuts) + 25) };
    if (wasmSim) {
      wasmSim.trigger_knife_cut();
    }
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "reset") {
    if (wasmSim) {
      wasmSim.reset();
      pushAllConfigsToWasm(true);
    } else {
      stoveState = createInitialStoveState(stoveCfg);
      ovenState = createInitialOvenState(ovenCfg);
      walkinState = createInitialWalkinState();
      carrierState = createInitialCarrierState(carrierCfg);
    }
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "step") {
    const dtS = Number(msg.dtS ?? 0.5);
    if (wasmSim) {
      if (wasmSim.step_frame(dtS) < 0) {
        const last = buildWasmSnapshot();
        last.origin.badge = "Step refused [WASM]";
        last.origin.detail = wasmSim.last_error();
        self.postMessage(last);
        return;
      }
      stepTicksSinceAudio += 1;
      const audioRecentlyStreamed = Date.now() - lastAudioBlockMs < 350;
      if (!audioRecentlyStreamed && stepTicksSinceAudio >= 4) {
        stepTicksSinceAudio = 0;
        if (typeof wasmSim.refresh_acoustics_meter === "function") {
          wasmSim.refresh_acoustics_meter();
        } else {
          wasmSim.render_audio_block(256);
        }
      }
    } else if (activeLab === "stove") {
      stepStoveKernel(stoveState, stoveCfg, dtS);
    } else if (activeLab === "oven") {
      stepOvenKernel(ovenState, ovenCfg, dtS * 4.0);
    } else if (activeLab === "cold") {
      stepWalkinKernel(walkinState, walkinCfg, dtS * 20.0);
      stepCarrierKernel(carrierState, carrierCfg, dtS * 20.0);
    }
    self.postMessage(buildSnapshot());
    return;
  }
  if (msg.type === "audio_block") {
    lastAudioBlockMs = Date.now();
    const frames = Math.max(256, Math.min(4096, Number(msg.frames ?? 1024)));
    if (wasmSim) {
      const pcm = wasmSim.render_audio_block(frames);
      const copy = new Float32Array(pcm);
      self.postMessage({ type: "audio_block", pcm: copy }, [copy.buffer]);
    }
  }
});
