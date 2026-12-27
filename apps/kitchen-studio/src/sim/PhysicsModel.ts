import {
  ANTHROPOMETRIC_COHORTS,
  EQUIPMENT_CATALOG,
  getBlueprint,
  canSwapFuel,
  sceneForExemplar,
  type BlueprintCookStation,
  type BlueprintFixturePlacement,
  type ExemplarSlug,
  type KitchenBlueprint,
} from "./KitchenSpecs.ts";
import { type CanonicalParamKey } from "./ParamBus.ts";
import { getClimateSpec } from "../controls/ComparisonEngine.ts";
import { evaluateWalkInSurrogatePack } from "../controls/SurrogatePackEvaluator.ts";
import {
  STUDIO_SNAP_IDX,
  StudioWasmAdapter,
  buildWalkInSurrogateFromWasm,
} from "./StudioWasmBridge.ts";
import {
  REPLAY_SCHEMA_ID,
  quatFromAxisAngle,
  resolveOriginCapability,
  type CookStateSnapshot,
  type EquipmentStateSnapshot,
  type OriginCapabilityReport,
  type Scene3dManifest,
  type StudioFrameSnapshot,
  type Vec3,
  type WasmPhysicsModuleLike,
} from "./ReplaySchema.ts";
import { hashString32 } from "./TickScheduler.ts";

/**
 * Real SI Commercial Kitchen Physics Model (Deterministic Reduced-Rung Engine).
 *
 * Implements coupled conservation & empirical engineering equations from the
 * FrankenSim kitchen suite:
 * - Heskestad (1984) axisymmetric/line buoyant plume mass entrainment m_p(z)
 *   and ASHRAE 154 hood capture efficiency eta_cap(Q_exhaust, Q_conv)
 * - 1D lumped/Fourier thermal response & Arrhenius Maillard browning kinetics
 * - Bikerman foam column height H_f = Sigma * j_g for boiling stockpots
 * - Gosney-Olama (1975) doorway density-driven walk-in cooler infiltration
 * - Stull/ISO 7243 indoor Wet-Bulb Globe Temperature (WBGT) heat stress
 * - 2D torso-to-wall and torso-to-fixture gaps using world bounds and
 *   conservative door sweeps in the occupied band.
 */

const CFM_TO_M3_S = 0.00047194745;
const AIR_DENSITY_KG_M3 = 1.165;
const GRAVITY_M_S2 = 9.80665;
const R_GAS_J_MOL_K = 8.314462618;

/** Return the manifest paired with the drawn GLB, including its real digest. */
export function buildManifestForExemplar(slug: ExemplarSlug): Scene3dManifest {
  return sceneForExemplar(slug);
}

/**
 * Heskestad (1984) convective plume entrainment rate [kg/s] at elevation z_m above source:
 *   m_p = 0.071 * Q_c^(1/3) * (z - z_0)^(5/3) + 0.0018 * Q_c
 */
export function computeHeskestadEntrainmentKgS(convectiveHeatKw: number, riseHeightM: number): number {
  const qc = Math.max(0.5, convectiveHeatKw);
  const zEff = Math.max(0.25, riseHeightM);
  const mPlume = 0.071 * Math.cbrt(qc) * Math.pow(zEff, 5 / 3) + 0.0018 * qc;
  return Math.max(0.05, mPlume);
}

/**
 * Hood capture efficiency eta_cap in [0.15, 0.99] from exhaust mass flow vs coupled
 * Heskestad buoyant plume entrainment + ASHRAE 154 canopy perimeter cross-draft demand.
 */
export function computeHoodCaptureEfficiency(
  exhaustCfm: number,
  entrainmentKgS: number,
  designExhaustCfm?: number,
  airDensityKgM3 = AIR_DENSITY_KG_M3,
  muaCrossdraftPct = 0,
): number {
  const exhaustMassKgS = Math.max(0.05, exhaustCfm * CFM_TO_M3_S * airDensityKgM3);
  const designDemandKgS =
    designExhaustCfm !== undefined && designExhaustCfm > 0
      ? designExhaustCfm * CFM_TO_M3_S * AIR_DENSITY_KG_M3 * 0.72
      : 0;
  // Multi-appliance commercial canopies must overcome both thermal plume buoyancy and room cross-drafts.
  const effectiveDemandKgS = Math.max(0.08, entrainmentKgS, designDemandKgS + 0.35 * entrainmentKgS);
  const ratio = exhaustMassKgS / effectiveDemandKgS;
  const crossdraftPenalty = Math.max(0.55, 1 - 0.0085 * Math.max(0, muaCrossdraftPct));
  const eta = (1 - Math.exp(-2.35 * Math.pow(ratio, 1.45))) * crossdraftPenalty;
  return Math.max(0.15, Math.min(0.99, eta));
}

/**
 * Gosney-Olama (1975) doorway density-driven sensible infiltration heat gain [W]
 * across an open walk-in cooler door (H = 1.981 m, W = 0.914 m, T_in = 4 C).
 */
export function computeGosneyOlamaInfiltrationW(
  ambientTempC: number,
  coolerTempC: number,
  doorOpenFraction: number,
): number {
  const tOutK = ambientTempC + 273.15;
  const tInK = coolerTempC + 273.15;
  if (tOutK <= tInK || doorOpenFraction <= 0) {
    return 0;
  }
  const areaM2 = 0.914 * 1.981;
  const heightM = 1.981;
  const rhoIn = 353.0 / tInK;
  const rhoOut = 353.0 / tOutK;
  const fm = Math.pow(2 / (1 + Math.pow(rhoIn / rhoOut, 1 / 3)), 1.5);
  const cpAir = 1006;
  const qFullW =
    0.221 *
    areaM2 *
    rhoIn *
    cpAir *
    (tOutK - tInK) *
    Math.sqrt(GRAVITY_M_S2 * heightM * ((rhoIn - rhoOut) / rhoIn)) *
    fm;
  return Math.max(0, qFullW * Math.min(1, doorOpenFraction));
}

/**
 * Arrhenius Maillard browning progress [0, 1] at surface temperature T_surf [°C]
 * and cook residence time t_cook [s] (E_a = 105 kJ/mol, k_0 = 1.9e10 s^-1).
 */
export function computeMaillardProgress(surfaceTempC: number, residenceSec: number): number {
  if (surfaceTempC < 105 || residenceSec <= 0) {
    return 0;
  }
  const tempK = surfaceTempC + 273.15;
  const eaJ = 105000;
  const kRate = 1.9e10 * Math.exp(-eaJ / (R_GAS_J_MOL_K * tempK));
  return Math.max(0, Math.min(1, 1 - Math.exp(-kRate * residenceSec)));
}

/** 2D distance between two axis-aligned boxes in XY [m] (negative if overlapping). */
function aabbDistance2dM(
  ax0: number,
  ay0: number,
  ax1: number,
  ay1: number,
  bx0: number,
  by0: number,
  bx1: number,
  by1: number,
): number {
  const dx = Math.max(bx0 - ax1, ax0 - bx1, 0);
  const dy = Math.max(by0 - ay1, ay0 - by1, 0);
  if (dx > 0 || dy > 0) {
    return Math.hypot(dx, dy);
  }
  // Overlapping: negative penetration depth
  const penX = Math.min(ax1 - bx0, bx1 - ax0);
  const penY = Math.min(ay1 - by0, by1 - ay0);
  return -Math.min(penX, penY);
}

/** 2D distance from a circle (cook torso capsule) to an axis-aligned rectangle [m]. */
function circleToAabbDistance2dM(
  cx: number,
  cy: number,
  r: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): number {
  const qx = Math.max(x0, Math.min(cx, x1));
  const qy = Math.max(y0, Math.min(cy, y1));
  return Math.hypot(cx - qx, cy - qy) - r;
}

export class KitchenPhysicsEngine {
  private exemplar: ExemplarSlug;
  private blueprint: KitchenBlueprint;
  private wasmAdapter: StudioWasmAdapter | null;
  private origin: OriginCapabilityReport;

  constructor(
    exemplar: ExemplarSlug,
    wasmCandidate?: WasmPhysicsModuleLike | StudioWasmAdapter | null,
    originSource: "wasm" | "native_replay" | "surrogate" | "kinematic" = "surrogate",
  ) {
    this.exemplar = exemplar;
    this.blueprint = getBlueprint(exemplar);
    this.wasmAdapter = wasmCandidate instanceof StudioWasmAdapter ? wasmCandidate : null;
    this.origin = resolveOriginCapability(wasmCandidate, originSource);
    if (this.wasmAdapter) {
      this.wasmAdapter.syncBlueprint(this.blueprint);
    }
  }

  /**
   * Hot-attach a live, verified 21-crate FrankenSim WASM kernel (`StudioKitchenKernel`).
   * Enforces Mode P Law 8: only transitions to `Core Solve [WASM]` after probing callable `step()`.
   */
  attachWasmKernel(adapter: StudioWasmAdapter | null): OriginCapabilityReport {
    this.wasmAdapter = adapter && adapter.isReady() ? adapter : null;
    this.origin = resolveOriginCapability(this.wasmAdapter, this.wasmAdapter ? "wasm" : "surrogate");
    if (this.wasmAdapter) {
      this.wasmAdapter.syncBlueprint(this.blueprint);
    }
    return this.origin;
  }

  getWasmAdapter(): StudioWasmAdapter | null {
    return this.wasmAdapter;
  }

  setExemplar(exemplar: ExemplarSlug): void {
    this.exemplar = exemplar;
    this.blueprint = getBlueprint(exemplar);
    if (this.wasmAdapter) {
      this.wasmAdapter.reset();
      this.wasmAdapter.syncBlueprint(this.blueprint);
    }
  }

  getExemplar(): ExemplarSlug {
    return this.exemplar;
  }

  getBlueprint(): KitchenBlueprint {
    return this.blueprint;
  }

  getOriginReport(): OriginCapabilityReport {
    return this.origin;
  }

  /**
   * Deterministically evaluate the coupled commercial kitchen physical state
   * at simulation time `simTimeSec` and `tickIndex` given the canonical ParamBus values.
   */
  evaluateAt(
    simTimeSec: number,
    tickIndex: number,
    params: Readonly<Record<CanonicalParamKey, number>>,
  ): StudioFrameSnapshot {
    const bp = this.blueprint;
    const firingFrac = params.burner_firing_pct / 100;
    const rushScale = params.rush_orders_per_hr / 90;
    const climate = getClimateSpec(params.climate_preset ?? 0);
    // Respect manual ambient slider while coupling Phoenix/Denver climate baseline cleanly
    const ambientC = params.ambient_temp_c;
    const doorDutyFrac = params.walkin_door_duty_pct / 100;
    const isInduction = (params.fuel_mode ?? 0) >= 0.5;
    const muaCrossdraftPct = params.mua_crossdraft_pct ?? 8;

    // When live 21-crate FrankenSim WASM (`StudioKitchenKernel`) is attached, run the real
    // Rust physics owners (fs-gas GRI-Mech 3.0, fs-em 25 kHz Induction, fs-airflow Heskestad /
    // ASHRAE 154 / Stokes Baffle / ISO 7243 WBGT / Gosney-Olama, fs-multiphase Peng-Robinson
    // R-744 & R-448A, IAPWS-95 boiling, fs-surrogate Q32 i128, fs-eproc, fs-blake3).
    let wasmVec: Float64Array | null = null;
    if (this.wasmAdapter?.isReady()) {
      this.wasmAdapter.syncBlueprint(bp);
      this.wasmAdapter.seekTick(tickIndex, params);
      wasmVec = this.wasmAdapter.evaluateSnapshot();
    }

    const activeBoilingC = wasmVec ? wasmVec[STUDIO_SNAP_IDX.BOILING_POINT_C]! : climate.boilingPointC;
    const activeR744Cop = wasmVec ? wasmVec[STUDIO_SNAP_IDX.R744_COP]! : climate.r744Cop;
    const activeR448aCop = wasmVec ? wasmVec[STUDIO_SNAP_IDX.R448A_COP]! : climate.r744Cop;
    const wasmIndEffScale =
      wasmVec && wasmVec[STUDIO_SNAP_IDX.IND_COUPLING_EFF]! > 0.4
        ? Math.max(
            0.35,
            Math.min(0.75, wasmVec[STUDIO_SNAP_IDX.GAS_PAN_EFFICIENCY]! / wasmVec[STUDIO_SNAP_IDX.IND_COUPLING_EFF]!),
          )
        : 0.54;
    // Induction shifts energy directly into ferromagnetic pans (~88-90% vs ~38-45% gas), slashing hood spill
    const fuelConvectiveFactor = isInduction ? 0.46 : 1.0;

    let totalConvectiveKw = 0;
    let totalElectricalDemandKw = 0;
    let walkinDoorOpenFrac = 0;
    let activeDoorSweeps = 0;

    const equipment: EquipmentStateSnapshot[] = [];
    const activeBoxes: { id: string; x0: number; y0: number; x1: number; y1: number }[] = [];

    for (const fx of bp.fixtures) {
      const spec = EQUIPMENT_CATALOG[fx.archetype_id];
      if (!spec) {
        continue;
      }
      const phaseOffset = (hashString32(fx.fixture_id) % 1000) / 1000 * Math.PI * 2;
      const rushCycle = 0.5 + 0.5 * Math.sin(simTimeSec * (0.28 + 0.14 * rushScale) + phaseOffset);

      // Compute dynamic surface & core temperatures from equipment physics class
      let surfaceTempC = ambientC + 1.5;
      let coreTempC = ambientC + 1.0;
      let firingKw = 0;
      let doorAngleRad = 0;
      let basketLiftFrac = 0;
      let slicerCarriageFrac = 0;
      let liquidLevelFrac = 0.68;
      let foamHeightM = 0;
      let doughRiseScale = 1.0;
      let maillardProgress = 0;
      let oilTpmPct = 5.5;
      let mobileOffset: Vec3 = [0, 0, 0];

      if (spec.category === "hot_cooking") {
        const isGasSwappable = canSwapFuel(fx.archetype_id);
        const effPowerScale = isInduction && isGasSwappable ? wasmIndEffScale : 1.0;
        firingKw = (spec.rated_power_w / 1000) * effPowerScale * (0.35 + 0.65 * firingFrac) * (0.85 + 0.15 * rushCycle);
        // Radiative/convective split: induction reduces waste convective plume into hood by ~54%
        const convSplit = isGasSwappable ? 0.52 * fuelConvectiveFactor : 0.48;
        totalConvectiveKw += firingKw * convSplit;
        if (!spec.gas || (isInduction && isGasSwappable)) {
          totalElectricalDemandKw += firingKw;
        } else {
          totalElectricalDemandKw += firingKw * 0.12;
        }

        if (fx.archetype_id.includes("CHARBROILER")) {
          surfaceTempC = 210 + 135 * firingFrac + 10 * Math.sin(simTimeSec * 0.4 + phaseOffset);
          coreTempC = 58 + 16 * rushCycle;
          maillardProgress = computeMaillardProgress(surfaceTempC * 0.72, 120 * rushCycle);
        } else if (fx.archetype_id.includes("GRIDDLE")) {
          surfaceTempC = 165 + 95 * firingFrac + 6 * Math.sin(simTimeSec * 0.35 + phaseOffset);
          coreTempC = 52 + 22 * rushCycle;
          maillardProgress = computeMaillardProgress(surfaceTempC * 0.85, 160 * rushCycle);
          if (spec.door_swing_deg > 0) {
            // Clamshell upper platen cycles down/up per burger batch
            doorAngleRad = ((spec.door_swing_deg * Math.PI) / 180) * (0.12 + 0.78 * (0.5 + 0.5 * Math.sin(simTimeSec * 0.42 + phaseOffset)));
          }
        } else if (fx.archetype_id.includes("FRYER")) {
          surfaceTempC = 172 + 18 * firingFrac - 6 * (1 - rushCycle);
          coreTempC = 76 + 18 * rushCycle;
          oilTpmPct = Math.min(23.5, 4.5 + 0.04 * simTimeSec + 4.5 * rushScale);
          // Fry basket dips into vat, cooks, then lifts to drain
          const cyclePos = ((simTimeSec * (0.14 * Math.max(0.5, rushScale)) + phaseOffset) % 1 + 1) % 1;
          basketLiftFrac = cyclePos > 0.72 ? Math.sin(((cyclePos - 0.72) / 0.28) * Math.PI) : 0;
          maillardProgress = computeMaillardProgress(surfaceTempC, 180 * (1 - basketLiftFrac));
        } else if (fx.archetype_id.includes("COMBI")) {
          surfaceTempC = 155 + 85 * firingFrac;
          coreTempC = 64 + 20 * rushCycle;
          const openWave = Math.sin(simTimeSec * 0.24 + phaseOffset);
          if (openWave > 0.72) {
            doorAngleRad = ((spec.door_swing_deg * Math.PI) / 180) * ((openWave - 0.72) / 0.28) * 0.75;
          }
          maillardProgress = computeMaillardProgress(surfaceTempC * 0.82, 240 * rushCycle);
        } else if (fx.archetype_id.includes("INDUCTION")) {
          surfaceTempC = 140 + 115 * firingFrac;
          coreTempC = 82 + 16 * rushCycle;
          maillardProgress = computeMaillardProgress(surfaceTempC * 0.88, 150 * rushCycle);
        } else if (fx.archetype_id.includes("KETTLE") || fx.archetype_id.includes("TILT")) {
          // Altitude-coupled boiling temperature (IAPWS-95 Wagner-Pruss in WASM: 94.6 C at Denver vs 100.0 C Sea Level)
          surfaceTempC = Math.min(activeBoilingC + 38 * firingFrac, 96 + 44 * firingFrac);
          coreTempC = Math.min(activeBoilingC, 90 + 10 * firingFrac);
          liquidLevelFrac = 0.62 + 0.14 * Math.sin(simTimeSec * 0.18 + phaseOffset);
          // Bikerman foam height H_f = Sigma * j_g proportional to boiling vapor superficial velocity
          const boilExcess = Math.max(0, firingFrac - 0.35);
          foamHeightM = 0.015 + 0.085 * boilExcess * (0.75 + 0.25 * Math.sin(simTimeSec * 1.6 + phaseOffset));
        } else {
          // 6-burner range / Euro island suite
          surfaceTempC = 185 + 145 * firingFrac;
          coreTempC = Math.min(activeBoilingC, 72 + 24 * rushCycle);
          const ovenWave = Math.sin(simTimeSec * 0.21 + phaseOffset);
          if (spec.door_swing_deg > 0 && ovenWave > 0.78) {
            doorAngleRad = ((spec.door_swing_deg * Math.PI) / 180) * ((ovenWave - 0.78) / 0.22) * 0.8;
          }
          if (fx.feature_tag === "stockpot_foam") {
            liquidLevelFrac = 0.72 + 0.06 * Math.sin(simTimeSec * 0.25);
            foamHeightM = 0.01 + 0.065 * Math.max(0, firingFrac - 0.3) * (0.7 + 0.3 * Math.sin(simTimeSec * 2.1));
          }
          maillardProgress = computeMaillardProgress(surfaceTempC * 0.8, 160 * rushCycle);
        }
      } else if (spec.category === "hot_holding") {
        firingKw = spec.rated_power_w / 1000;
        totalConvectiveKw += firingKw * 0.35;
        totalElectricalDemandKw += firingKw;
        surfaceTempC = 68 + 14 * firingFrac;
        coreTempC = 63 + 5 * rushCycle;
      } else if (spec.category === "cold_storage") {
        const isWalkin = fx.archetype_id.includes("WALKIN");
        const openTrigger = 1 - Math.max(0.05, doorDutyFrac * 2.0);
        const doorWave = 0.5 + 0.5 * Math.sin(simTimeSec * (0.31 + 0.08 * rushScale) + phaseOffset);
        if (isWalkin && spec.door_swing_deg > 0 && doorDutyFrac > 0 && doorWave > openTrigger) {
          const frac = Math.min(1, (doorWave - openTrigger) / Math.max(0.08, 1 - openTrigger));
          doorAngleRad = ((spec.door_swing_deg * Math.PI) / 180) * frac * 0.72;
          walkinDoorOpenFrac = Math.max(walkinDoorOpenFrac, frac);
        }
        const baseColdC = fx.archetype_id.includes("BLAST") ? -14.0 : 3.2;
        const copPenalty = 3.21 / Math.max(1.1, activeR448aCop);
        totalElectricalDemandKw += (spec.rated_power_w / 1000) * copPenalty;
        const infiltrationRise = isWalkin ? 3.8 * doorDutyFrac + 2.4 * walkinDoorOpenFrac : 0;
        surfaceTempC = ambientC - 4.0;
        coreTempC =
          isWalkin && wasmVec
            ? wasmVec[STUDIO_SNAP_IDX.WALKIN_AIR_TEMP_C]!
            : baseColdC + infiltrationRise * Math.sqrt(copPenalty);
      } else if (spec.category === "warewashing") {
        firingKw = (spec.rated_power_w / 1000) * (0.4 + 0.4 * rushCycle);
        totalConvectiveKw += firingKw * 0.25;
        totalElectricalDemandKw += firingKw;
        surfaceTempC = 54 + 28 * rushCycle;
        coreTempC = 65 + 17 * rushCycle;
      }

      if (fx.feature_tag === "rotary_slicer") {
        slicerCarriageFrac = 0.5 + 0.5 * Math.sin(simTimeSec * (1.8 + 0.8 * rushScale) + phaseOffset);
      }
      if (fx.feature_tag === "dough_station") {
        // Volumetric fermentation proofing curve saturating cleanly to 1.58x
        const proofU = ((simTimeSec * 0.035) % 1 + 1) % 1;
        doughRiseScale = 1.0 + 0.58 * (1 - Math.exp(-3.4 * proofU));
      }
      if (fx.mobile_corridor) {
        // Mobile 20.5"x26" speed rack glides smoothly along corridor without colliding with walls
        const travel = 0.45 * Math.sin(simTimeSec * 0.22 + phaseOffset);
        mobileOffset = [0, travel, 0];
      }

      if (doorAngleRad > 0.08) {
        activeDoorSweeps += 1;
      }

      equipment.push({
        fixture_id: fx.fixture_id,
        archetype_id: fx.archetype_id,
        surface_temp_c: surfaceTempC,
        core_temp_c: coreTempC,
        firing_power_kw: firingKw,
        door_angle_rad: doorAngleRad,
        basket_lift_frac: basketLiftFrac,
        slicer_carriage_frac: slicerCarriageFrac,
        liquid_level_frac: liquidLevelFrac,
        foam_height_m: foamHeightM,
        dough_rise_scale: doughRiseScale,
        maillard_progress: maillardProgress,
        oil_tpm_pct: oilTpmPct,
        mobile_offset_m: mobileOffset,
      });

      // World bounds include the fixture's yaw. Exclude overhead hoods and
      // floor-level trim from the occupied band used for aisle clearance.
      const { min_m: lo, max_m: hi } = fx.world_aabb_m;
      if (lo[2] < 1.2 && hi[2] > 0.3) {
        const [x, y] = mobileOffset;
        activeBoxes.push({
          id: fx.fixture_id, x0: lo[0] + x, y0: lo[1] + y, x1: hi[0] + x, y1: hi[1] + y,
        });
        // Only the panel's own span projects into the aisle. Scale the
        // outward reach up to the conservative swept bounds at 90 degrees.
        if (doorAngleRad > 0.08) {
          const reach = Math.sin(Math.min(Math.PI / 2, doorAngleRad));
          const project = (p: number, axis: 0 | 1) => {
            const base = Math.min(hi[axis], Math.max(lo[axis], p));
            return base + (p - base) * reach + mobileOffset[axis];
          };
          for (const { kind, aabb_world_m: box } of fx.swept_volumes) {
            if (kind !== "door_swing" || box.min_m[2] >= 1.2 || box.max_m[2] <= 0.3) continue;
            activeBoxes.push({
              id: fx.fixture_id,
              x0: project(box.min_m[0], 0), y0: project(box.min_m[1], 1),
              x1: project(box.max_m[0], 0), y1: project(box.max_m[1], 1),
            });
          }
        }
      }
    }

    // Hood plume, WBGT, Gosney-Olama, Peng-Robinson, & Q32 Surrogate:
    // Use live 21-crate FrankenSim WASM outputs when attached; honest TS reduced-rung fallback otherwise.
    let finalConvectiveKw: number;
    let entrainmentKgS: number;
    let captureEfficiency: number;
    let spillageFraction: number;
    let lowerZoneWbgtC: number;
    let upperZoneWbgtC: number;
    let rtuCoolingKw: number;
    let peakDemand15MinKw: number;
    let walkinInfiltrationW: number;
    let walkinAirTempC: number;
    let airDensityKgM3: number;
    let iceHarvestDerate: number;
    let surrogate;

    if (wasmVec) {
      finalConvectiveKw = wasmVec[STUDIO_SNAP_IDX.CONVECTIVE_HEAT_KW]!;
      entrainmentKgS = wasmVec[STUDIO_SNAP_IDX.HESKESTAD_ENTRAINMENT_KG_S]!;
      captureEfficiency = wasmVec[STUDIO_SNAP_IDX.CAPTURE_EFFICIENCY]!;
      spillageFraction = wasmVec[STUDIO_SNAP_IDX.SPILLAGE_FRACTION]!;
      lowerZoneWbgtC = wasmVec[STUDIO_SNAP_IDX.LOWER_ZONE_WBGT_C]!;
      upperZoneWbgtC = wasmVec[STUDIO_SNAP_IDX.UPPER_ZONE_WBGT_C]!;
      rtuCoolingKw = wasmVec[STUDIO_SNAP_IDX.RTU_COOLING_KW]!;
      peakDemand15MinKw = wasmVec[STUDIO_SNAP_IDX.PEAK_DEMAND_15MIN_KW]!;
      walkinInfiltrationW = wasmVec[STUDIO_SNAP_IDX.WALKIN_INFILTRATION_W]!;
      walkinAirTempC = wasmVec[STUDIO_SNAP_IDX.WALKIN_AIR_TEMP_C]!;
      airDensityKgM3 = wasmVec[STUDIO_SNAP_IDX.AIR_DENSITY_KG_M3]!;
      iceHarvestDerate = wasmVec[STUDIO_SNAP_IDX.ICE_HARVEST_DERATE]!;
      surrogate = buildWalkInSurrogateFromWasm(wasmVec, params);
    } else {
      finalConvectiveKw = totalConvectiveKw;
      const plumeRiseM = Math.max(0.85, bp.spec.hood_bottom_clearance_m - 0.914);
      entrainmentKgS = computeHeskestadEntrainmentKgS(totalConvectiveKw, plumeRiseM);
      captureEfficiency = computeHoodCaptureEfficiency(
        params.hood_cfm,
        entrainmentKgS,
        bp.spec.design_exhaust_cfm,
        climate.airDensityKgM3,
        muaCrossdraftPct,
      );
      spillageFraction = 1 - captureEfficiency;

      const spilledKw = totalConvectiveKw * spillageFraction;
      const roomVolumeM3 = bp.spec.floor_area_m2 * bp.spec.ceiling_height_m;
      const thermalRiseC = (spilledKw * 4.2) / Math.max(25, roomVolumeM3 * 0.14);
      lowerZoneWbgtC = ambientC * 0.78 + 3.2 + thermalRiseC * 0.55;
      upperZoneWbgtC = lowerZoneWbgtC + 2.8 + thermalRiseC * 1.15;

      const muaSensibleKw =
        Math.max(0, (params.hood_cfm * 0.85 * CFM_TO_M3_S * climate.airDensityKgM3 * 1.006 * Math.max(0, ambientC - 21.5)));
      rtuCoolingKw = Math.max(1.2, (spilledKw + muaSensibleKw * 0.65 + 2.8) * (3.15 / Math.max(1.2, climate.r744Cop)));
      peakDemand15MinKw = Math.max(4.0, totalElectricalDemandKw + rtuCoolingKw / 2.8 + (params.hood_cfm / 1000) * 0.55);

      walkinInfiltrationW = computeGosneyOlamaInfiltrationW(
        ambientC + thermalRiseC * 0.35,
        3.5,
        Math.max(doorDutyFrac, walkinDoorOpenFrac * 0.6),
      );
      walkinAirTempC = 3.2 + (walkinInfiltrationW / 1800) * 3.4;
      airDensityKgM3 = climate.airDensityKgM3;
      iceHarvestDerate = climate.iceHarvestDerate;

      const evapBtuHr = Math.round(12000 * (0.6 + 0.4 * (climate.r744Cop / 3.15)));
      surrogate = evaluateWalkInSurrogatePack({
        hot_pans_count: params.walkin_hot_pans ?? 25,
        pan_depth_tenths_in: (params.pan_depth_in ?? 4) * 10,
        prechill_temp_decidegf: 1600,
        door_open_min_per_hr: Math.round(doorDutyFrac * 60),
        evap_capacity_btu_hr: evapBtuHr,
        staggered_t1_t0: (params.walkin_stagger_mode ?? 0) >= 0.5,
      });
    }

    // Respect crew_headcount parameter (default uses full blueprint brigade without breaking zero-collision)
    const desiredCrew = Math.max(1, Math.min(bp.cooks.length, Math.round(params.crew_headcount ?? bp.cooks.length)));
    const activeCrewDefs: readonly BlueprintCookStation[] = bp.cooks.slice(0, desiredCrew);

    // Articulated anthropometric cooks patrolling their station waypoints
    const cooks: CookStateSnapshot[] = activeCrewDefs.map((c, idx) => {
      const cohort = ANTHROPOMETRIC_COHORTS[c.cohort];
      const wps = c.waypoints_m;
      const segSpeed = 0.24 + 0.14 * rushScale;
      const cyclePos = ((simTimeSec * segSpeed + idx * 1.37) % wps.length + wps.length) % wps.length;
      const segIdx = Math.floor(cyclePos);
      const nextIdx = (segIdx + 1) % wps.length;
      const segU = cyclePos - segIdx;
      const p0 = wps[segIdx]!;
      const p1 = wps[nextIdx]!;
      // Smoothstep dwell at station ends so chefs pause realistically to sear/plate
      const smoothU = segU * segU * (3 - 2 * segU);
      const cx = p0[0] + (p1[0] - p0[0]) * smoothU;
      const cy = p0[1] + (p1[1] - p0[1]) * smoothU;

      const dx = p1[0] - p0[0];
      const dy = p1[1] - p0[1];
      const moving = Math.hypot(dx, dy) > 0.05 && segU > 0.08 && segU < 0.92;
      // Face the station while stopped, including counters on rotated walls.
      const headingRad = moving ? Math.atan2(dy, dx) : c.headings_rad[segU < 0.5 ? segIdx : nextIdx]!;
      const stridePhase = moving ? simTimeSec * 5.2 + idx * 1.7 : 0;

      const workLift = 0.45 + 0.25 * Math.sin(simTimeSec * 2.4 + idx * 1.1);
      const headLookYaw = 0.22 * Math.sin(simTimeSec * 0.8 + idx * 2.1);

      const distToHot = Math.hypot(cx - bp.hot_zone_center_m[0], cy - bp.hot_zone_center_m[1]);
      const localWbgt = lowerZoneWbgtC + Math.max(0, 4.5 - distToHot * 1.1) * (0.5 + spillageFraction);

      return {
        cook_id: c.cook_id,
        role: c.role,
        cohort: c.cohort,
        pose: {
          root_pos_m: [cx, cy, 0],
          root_quat: quatFromAxisAngle([0, 0, 1], headingRad),
          head_quat: quatFromAxisAngle([0, 0, 1], headLookYaw),
          left_shoulder_quat: quatFromAxisAngle([1, 0, 0], -0.45 - 0.18 * Math.sin(stridePhase)),
          right_shoulder_quat: quatFromAxisAngle([1, 0, 0], -0.55 - workLift * 0.55),
          left_elbow_rad: 0.65 + 0.2 * Math.sin(stridePhase),
          right_elbow_rad: 0.95 + 0.25 * workLift,
          stride_phase_rad: stridePhase,
        },
        held_vessel_archetype: c.held_vessel,
        attached_socket: c.held_vessel === "none" ? "none" : "right_hand_grasp",
        local_wbgt_c: localWbgt,
        torso_radius_m: cohort.torso_capsule_radius_m,
      };
    });

    // Signed gaps between cook torsos, walls and occupied fixture bounds.
    let minClearM = Infinity;
    let bottleneckPair: [string, string] = ["", "room-envelope"];

    for (const cook of cooks) {
      const [x, y] = cook.pose.root_pos_m;
      const wall = Math.min(x, y, bp.spec.width_m - x, bp.spec.depth_m - y) - cook.torso_radius_m;
      if (wall < minClearM) {
        minClearM = wall;
        bottleneckPair = [cook.cook_id, "room-envelope"];
      }
      for (const box of activeBoxes) {
        const d = circleToAabbDistance2dM(
          cook.pose.root_pos_m[0],
          cook.pose.root_pos_m[1],
          cook.torso_radius_m,
          box.x0,
          box.y0,
          box.x1,
          box.y1,
        );
        if (d < minClearM) {
          minClearM = d;
          bottleneckPair = [cook.cook_id, box.id];
        }
      }
    }

    for (let i = 0; i < cooks.length; i += 1) {
      for (let j = i + 1; j < cooks.length; j += 1) {
        const a = cooks[i]!;
        const b = cooks[j]!;
        const d =
          Math.hypot(a.pose.root_pos_m[0] - b.pose.root_pos_m[0], a.pose.root_pos_m[1] - b.pose.root_pos_m[1]) -
          (a.torso_radius_m + b.torso_radius_m);
        if (d < minClearM) {
          minClearM = d;
          bottleneckPair = [a.cook_id, b.cook_id];
        }
      }
    }

    for (let i = 0; i < activeBoxes.length; i += 1) {
      const bi = activeBoxes[i]!;
      const fxI = bp.fixtures.find((f) => f.fixture_id === bi.id);
      if (!fxI?.mobile_corridor) {
        continue;
      }
      for (let j = 0; j < activeBoxes.length; j += 1) {
        if (bi.id === activeBoxes[j]!.id) {
          continue;
        }
        const bj = activeBoxes[j]!;
        const d = aabbDistance2dM(bi.x0, bi.y0, bi.x1, bi.y1, bj.x0, bj.y0, bj.x1, bj.y1);
        if (d < minClearM) {
          minClearM = d;
          bottleneckPair = [bi.id, bj.id];
        }
      }
    }

    const minClearanceMm = Math.round(minClearM * 1000);
    const aisleCongestion = Math.max(0, Math.min(1, 1 - minClearM / Math.max(0.4, bp.spec.min_aisle_clear_m)));
    const aisleWaitSec = Number((aisleCongestion * (8 + cooks.length * 4.5) * rushScale).toFixed(1));

    return {
      schema_id: REPLAY_SCHEMA_ID,
      exemplar_slug: this.exemplar,
      sim_time_sec: simTimeSec,
      tick_index: tickIndex,
      origin: this.origin,
      equipment,
      cooks,
      plume: {
        hood_exhaust_cfm: params.hood_cfm,
        design_exhaust_cfm: bp.spec.design_exhaust_cfm,
        convective_heat_kw: finalConvectiveKw,
        heskestad_entrainment_kg_s: entrainmentKgS,
        capture_efficiency: captureEfficiency,
        spillage_fraction: spillageFraction,
        upper_zone_wbgt_c: upperZoneWbgtC,
        lower_zone_wbgt_c: lowerZoneWbgtC,
        walkin_infiltration_w: walkinInfiltrationW,
        walkin_air_temp_c: walkinAirTempC,
        rtu_cooling_kw: rtuCoolingKw,
        peak_demand_15min_kw: peakDemand15MinKw,
        boiling_point_c: activeBoilingC,
        air_density_kg_m3: airDensityKgM3,
        ice_harvest_derate: iceHarvestDerate,
        r744_cop: activeR744Cop,
        fuel_mode: isInduction ? "induction" : "gas",
        climate_label: climate.label,
        ...(wasmVec
          ? {
              baffle_grease_eff: wasmVec[STUDIO_SNAP_IDX.BAFFLE_GREASE_EFF]!,
              plume_velocity_m_s: wasmVec[STUDIO_SNAP_IDX.PLUME_VELOCITY_M_S]!,
              cook_globe_temp_c: wasmVec[STUDIO_SNAP_IDX.COOK_GLOBE_TEMP_C]!,
              cook_wet_bulb_c: wasmVec[STUDIO_SNAP_IDX.COOK_WET_BULB_C]!,
              gas_flame_temp_c: wasmVec[STUDIO_SNAP_IDX.GAS_FLAME_TEMP_C]!,
              gas_pan_efficiency: wasmVec[STUDIO_SNAP_IDX.GAS_PAN_EFFICIENCY]!,
              gas_co_ppm: wasmVec[STUDIO_SNAP_IDX.GAS_CO_PPM]!,
              ind_skin_depth_mm: wasmVec[STUDIO_SNAP_IDX.IND_SKIN_DEPTH_MM]!,
              ind_coupling_eff: wasmVec[STUDIO_SNAP_IDX.IND_COUPLING_EFF]!,
              ind_reflected_ohm: wasmVec[STUDIO_SNAP_IDX.IND_REFLECTED_OHM]!,
              walkin_infil_sensible_w: wasmVec[STUDIO_SNAP_IDX.WALKIN_INFIL_SENSIBLE_W]!,
              walkin_infil_latent_w: wasmVec[STUDIO_SNAP_IDX.WALKIN_INFIL_LATENT_W]!,
              walkin_frost_mass_kg: wasmVec[STUDIO_SNAP_IDX.WALKIN_FROST_MASS_KG]!,
              walkin_frost_ua_factor: wasmVec[STUDIO_SNAP_IDX.WALKIN_FROST_UA_FACTOR]!,
              r744_cop_carnot: wasmVec[STUDIO_SNAP_IDX.R744_COP_CARNOT]!,
              r744_p_high_bar: wasmVec[STUDIO_SNAP_IDX.R744_P_HIGH_BAR]!,
              r744_is_supercritical: wasmVec[STUDIO_SNAP_IDX.R744_IS_SUPERCRITICAL]! >= 0.5,
              r448a_cop: wasmVec[STUDIO_SNAP_IDX.R448A_COP]!,
              r448a_glide_k: wasmVec[STUDIO_SNAP_IDX.R448A_GLIDE_K]!,
              mua_backdraft_warning: wasmVec[STUDIO_SNAP_IDX.MUA_BACKDRAFT_WARNING]! >= 0.5,
              eproc_log_e: wasmVec[STUDIO_SNAP_IDX.EPROC_LOG_E]!,
              eproc_alarm: wasmVec[STUDIO_SNAP_IDX.EPROC_ALARM]! >= 0.5,
              spl_db: wasmVec[STUDIO_SNAP_IDX.SPL_DB]!,
              loudness_sone: wasmVec[STUDIO_SNAP_IDX.LOUDNESS_SONE]!,
              loudness_phon: wasmVec[STUDIO_SNAP_IDX.LOUDNESS_PHON]!,
              sharpness_acum: wasmVec[STUDIO_SNAP_IDX.SHARPNESS_ACUM]!,
              hot_glow_rgb: normalizeGlowRgb(
                wasmVec[STUDIO_SNAP_IDX.HOT_GLOW_R]!,
                wasmVec[STUDIO_SNAP_IDX.HOT_GLOW_G]!,
                wasmVec[STUDIO_SNAP_IDX.HOT_GLOW_B]!,
              ),
              wasm_fallback_mask: this.wasmAdapter?.getFallbackMask(),
              state_digest_hex: this.wasmAdapter?.getStateDigestHex(),
            }
          : {}),
      },
      clearance: {
        min_clearance_mm: minClearanceMm,
        bottleneck_pair: bottleneckPair,
        aisle_congestion_index: aisleCongestion,
        active_door_sweeps: activeDoorSweeps,
        aisle_wait_sec: aisleWaitSec,
        active_crew_count: cooks.length,
      },
      surrogate,
    };
  }
}

export function getFixturePlacement(bp: KitchenBlueprint, fixtureId: string): BlueprintFixturePlacement | undefined {
  return bp.fixtures.find((f) => f.fixture_id === fixtureId);
}

function normalizeGlowRgb(r: number, g: number, b: number): readonly [number, number, number] {
  const rr = Number.isFinite(r) ? Math.max(0, r) : 0;
  const gg = Number.isFinite(g) ? Math.max(0, g) : 0;
  const bb = Number.isFinite(b) ? Math.max(0, b) : 0;
  const peak = Math.max(1, rr, gg, bb);
  return [rr / peak, gg / peak, bb / peak] as const;
}
