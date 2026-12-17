import { getBlueprint, type ExemplarSlug } from "../sim/KitchenSpecs.ts";
import { type CanonicalParamKey } from "../sim/ParamBus.ts";
import { KitchenPhysicsEngine } from "../sim/PhysicsModel.ts";
import {
  STUDIO_SNAP_IDX,
  buildWalkInSurrogateFromWasm,
  type StudioWasmAdapter,
} from "../sim/StudioWasmBridge.ts";
import { evaluateWalkInSurrogatePack, type WalkInSurrogateResult } from "./SurrogatePackEvaluator.ts";

/**
 * Climate/Altitude Physical Presets & Side-by-Side Split-Screen Diff Engine (`KM10.9`).
 *
 * Provides cited atmospheric & refrigeration properties for:
 * - Sea Level 75°F (101.325 kPa, T_boil = 100.0°C, rho = 1.184 kg/m³)
 * - Denver 5,280 ft (83.5 kPa, T_boil = 94.6°C, rho = 0.977 kg/m³)
 * - Phoenix 115°F (97.6 kPa, 46.1°C ambient, ice-machine harvest derate 0.64, R-744 transcritical COP 1.72)
 *
 * And computes synchronized baseline-vs-candidate quantitative trajectory deltas
 * (peak walk-in °F, RTU cooling kW, peak 15-min demand kW, aisle wait s, WBGT °C).
 */

export interface ClimateAltitudeSpec {
  readonly presetId: 0 | 1 | 2;
  readonly label: string;
  readonly shortLabel: string;
  readonly altitudeFt: number;
  readonly ambientC: number;
  readonly ambientF: number;
  readonly pressureKpa: number;
  readonly boilingPointC: number;
  readonly airDensityKgM3: number;
  readonly iceHarvestDerate: number;
  readonly r744Cop: number;
}

export const CLIMATE_PRESETS: readonly ClimateAltitudeSpec[] = [
  {
    presetId: 0,
    label: "Sea Level 75°F",
    shortLabel: "Sea Level",
    altitudeFt: 0,
    ambientC: 23.9,
    ambientF: 75,
    pressureKpa: 101.325,
    boilingPointC: 100.0,
    airDensityKgM3: 1.184,
    iceHarvestDerate: 1.0,
    r744Cop: 3.15,
  },
  {
    presetId: 1,
    label: "Denver 5,280 ft",
    shortLabel: "Denver 5.3k ft",
    altitudeFt: 5280,
    ambientC: 24.0,
    ambientF: 75,
    pressureKpa: 83.5,
    boilingPointC: 94.6,
    airDensityKgM3: 0.977,
    iceHarvestDerate: 0.96,
    r744Cop: 3.05,
  },
  {
    presetId: 2,
    label: "Phoenix 115°F",
    shortLabel: "Phoenix 115°F",
    altitudeFt: 1086,
    ambientC: 46.1,
    ambientF: 115,
    pressureKpa: 97.6,
    boilingPointC: 99.0,
    airDensityKgM3: 1.066,
    iceHarvestDerate: 0.64,
    r744Cop: 1.72,
  },
] as const;

export function getClimateSpec(presetNum: number): ClimateAltitudeSpec {
  if (presetNum >= 2) return CLIMATE_PRESETS[2]!;
  if (presetNum >= 1) return CLIMATE_PRESETS[1]!;
  return CLIMATE_PRESETS[0]!;
}

export type ComparisonPresetId = "walkin_btu_wall" | "gas_vs_induction" | "sea_vs_phoenix";

export interface ComparisonScenarioSide {
  readonly label: string;
  readonly badge: string;
  readonly params: Readonly<Record<CanonicalParamKey, number>>;
  readonly peakWalkinF: number | null;
  readonly walkinPass41F: boolean | null;
  readonly rtuCoolingKw: number;
  readonly peakDemand15MinKw: number;
  readonly aisleWaitSec: number;
  readonly upperWbgtC: number;
  readonly captureEfficiencyPct: number;
  readonly surrogate: WalkInSurrogateResult | {
    readonly decision: "escalate";
    readonly in_validity_domain: false;
    readonly escalate_reason: string | null;
  };
}

export interface ComparisonDiffReport {
  readonly presetId: ComparisonPresetId;
  readonly title: string;
  readonly simTimeSec: number;
  readonly baseline: ComparisonScenarioSide;
  readonly candidate: ComparisonScenarioSide;
  readonly deltaPeakWalkinF: number | null;
  readonly deltaRtuCoolingKw: number;
  readonly deltaPeakDemand15MinKw: number;
  readonly deltaAisleWaitSec: number;
  readonly deltaUpperWbgtC: number;
}

export const COMPARISON_PRESETS: readonly {
  readonly id: ComparisonPresetId;
  readonly label: string;
  readonly title: string;
  readonly baselineLabel: string;
  readonly candidateLabel: string;
  readonly baselinePatch: Partial<Record<CanonicalParamKey, number>>;
  readonly candidatePatch: Partial<Record<CanonicalParamKey, number>>;
}[] = [
  {
    id: "walkin_btu_wall",
    label: "25-Pan BTU Wall vs T-1/T-0",
    title: 'Walk-In BTU Wall: 25-Pan 4" Dump vs Certified T-1/T-0 2" Schedule',
    baselineLabel: 'Baseline: 25-Pan 4" Unmitigated Dump',
    candidateLabel: 'Candidate: Certified T-1/T-0 2" Schedule',
    baselinePatch: {
      walkin_hot_pans: 25,
      pan_depth_in: 4,
      walkin_stagger_mode: 0,
      walkin_door_duty_pct: 15,
    },
    candidatePatch: {
      walkin_hot_pans: 25,
      pan_depth_in: 2,
      walkin_stagger_mode: 1,
      walkin_door_duty_pct: 10,
    },
  },
  {
    id: "gas_vs_induction",
    label: "Gas vs Induction Suite",
    title: "Cookline Electrification: Open Gas Suite vs Ferromagnetic Induction Suite",
    baselineLabel: "Baseline: Open Gas Suite (GRI-Mech 3.0)",
    candidateLabel: "Candidate: Induction Suite (25 kHz EM)",
    baselinePatch: {
      fuel_mode: 0,
      burner_firing_pct: 85,
      mua_crossdraft_pct: 10,
    },
    candidatePatch: {
      fuel_mode: 1,
      burner_firing_pct: 85,
      mua_crossdraft_pct: 10,
    },
  },
  {
    id: "sea_vs_phoenix",
    label: "Sea Level vs Phoenix 115°F",
    title: "Climate Stress: Sea Level 75°F vs Phoenix 115°F (Peng-Robinson R-744 & Ice Harvest)",
    baselineLabel: "Baseline: Sea Level 75°F (R-744 ~80 bar)",
    candidateLabel: "Candidate: Phoenix 115°F (Extreme Transcritical R-744)",
    baselinePatch: {
      climate_preset: 0,
      ambient_temp_c: 23.9,
    },
    candidatePatch: {
      climate_preset: 2,
      ambient_temp_c: 46.1,
    },
  },
];

function evaluateSide(
  slug: ExemplarSlug,
  simTimeSec: number,
  tickIndex: number,
  params: Readonly<Record<CanonicalParamKey, number>>,
  label: string,
  wasmAdapter?: StudioWasmAdapter | null,
): ComparisonScenarioSide {
  const engine = new KitchenPhysicsEngine(slug, null, "surrogate");
  const snap = engine.evaluateAt(simTimeSec, tickIndex, params);

  let surrogate: WalkInSurrogateResult;
  let rtuCoolingKw: number;
  let peakDemand15MinKw: number;
  let upperWbgtC: number;
  let captureEfficiencyPct: number;

  if (wasmAdapter?.isReady()) {
    const w = wasmAdapter.evaluateWhatIf(getBlueprint(slug), params);
    surrogate = buildWalkInSurrogateFromWasm(w, params);
    rtuCoolingKw = w[STUDIO_SNAP_IDX.RTU_COOLING_KW]!;
    peakDemand15MinKw = w[STUDIO_SNAP_IDX.PEAK_DEMAND_15MIN_KW]!;
    upperWbgtC = w[STUDIO_SNAP_IDX.UPPER_ZONE_WBGT_C]!;
    captureEfficiencyPct = w[STUDIO_SNAP_IDX.CAPTURE_EFFICIENCY]! * 100;
  } else {
    const climate = getClimateSpec(params.climate_preset);
    const evapBtuHr = Math.round(12000 * (climate.r744Cop / 3.15) * 0.4 + 12000 * 0.6);

    surrogate = evaluateWalkInSurrogatePack({
      hot_pans_count: params.walkin_hot_pans,
      pan_depth_tenths_in: params.pan_depth_in * 10,
      prechill_temp_decidegf: 1600,
      door_open_min_per_hr: Math.max(2, Math.round((params.walkin_door_duty_pct / 100) * 60)),
      evap_capacity_btu_hr: Math.max(9000, Math.min(18000, evapBtuHr)),
      staggered_t1_t0: params.walkin_stagger_mode >= 0.5,
    });
    rtuCoolingKw = snap.plume.rtu_cooling_kw ?? snap.plume.convective_heat_kw * 0.45;
    peakDemand15MinKw = snap.plume.peak_demand_15min_kw ?? snap.plume.convective_heat_kw * 0.85;
    upperWbgtC = snap.plume.upper_zone_wbgt_c;
    captureEfficiencyPct = snap.plume.capture_efficiency * 100;
  }

  // Both solvers can return a clamped preview for an out-of-domain query.
  // Comparing those boundary values can make two refused scenarios look equal.
  const admitted = surrogate.in_validity_domain && surrogate.decision === "use_surrogate";
  const peakWalkinF = admitted ? surrogate.peak_box_air_decidegf / 10 : null;
  const walkinPass41F = admitted ? surrogate.fda_box_air_pass : null;
  const aisleWaitSec = snap.clearance.aisle_wait_sec ?? Math.round(snap.clearance.aisle_congestion_index * 18);

  const badge = peakWalkinF === null
    ? "Outside model range"
    : walkinPass41F
      ? `${peakWalkinF.toFixed(1)}°F PASS`
      : `${peakWalkinF.toFixed(1)}°F FAIL`;

  return {
    label,
    badge,
    params,
    peakWalkinF,
    walkinPass41F,
    rtuCoolingKw,
    peakDemand15MinKw,
    aisleWaitSec,
    upperWbgtC,
    captureEfficiencyPct,
    surrogate: admitted ? surrogate : {
      decision: "escalate",
      in_validity_domain: false,
      escalate_reason: surrogate.escalate_reason,
    },
  };
}

/**
 * Evaluate both sides of a synchronized Split-Screen / Diff comparison preset at the
 * exact active simulation timestamp `simTimeSec` (backed by live WASM when available).
 */
export function computeComparisonDiff(
  slug: ExemplarSlug,
  presetId: ComparisonPresetId,
  baseParams: Readonly<Record<CanonicalParamKey, number>>,
  simTimeSec: number,
  tickIndex: number,
  wasmAdapter?: StudioWasmAdapter | null,
): ComparisonDiffReport {
  const preset = COMPARISON_PRESETS.find((p) => p.id === presetId) ?? COMPARISON_PRESETS[0]!;
  const baselineParams: Record<CanonicalParamKey, number> = { ...baseParams, ...preset.baselinePatch };
  const candidateParams: Record<CanonicalParamKey, number> = { ...baseParams, ...preset.candidatePatch };

  const baseline = evaluateSide(slug, simTimeSec, tickIndex, baselineParams, preset.baselineLabel, wasmAdapter);
  const candidate = evaluateSide(slug, simTimeSec, tickIndex, candidateParams, preset.candidateLabel, wasmAdapter);

  return {
    presetId: preset.id,
    title: preset.title,
    simTimeSec,
    baseline,
    candidate,
    deltaPeakWalkinF: candidate.peakWalkinF === null || baseline.peakWalkinF === null
      ? null
      : candidate.peakWalkinF - baseline.peakWalkinF,
    deltaRtuCoolingKw: candidate.rtuCoolingKw - baseline.rtuCoolingKw,
    deltaPeakDemand15MinKw: candidate.peakDemand15MinKw - baseline.peakDemand15MinKw,
    deltaAisleWaitSec: candidate.aisleWaitSec - baseline.aisleWaitSec,
    deltaUpperWbgtC: candidate.upperWbgtC - baseline.upperWbgtC,
  };
}
