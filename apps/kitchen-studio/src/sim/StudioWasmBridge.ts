import { EQUIPMENT_CATALOG, type ExemplarSlug, type KitchenBlueprint } from "./KitchenSpecs.ts";
import { type CanonicalParamKey } from "./ParamBus.ts";
import { type WasmPhysicsModuleLike } from "./ReplaySchema.ts";
import { RUSH_TICKS, STUDIO_DT_SEC } from "./TickScheduler.ts";
import {
  SURROGATE_SCHEMA_ID,
  type WalkInSurrogateResult,
  unavailableWalkIn,
} from "../controls/SurrogatePackEvaluator.ts";

/**
 * Live 21-Crate FrankenSim Rust->WASM Physics Bridge for `apps/kitchen-studio`.
 *
 * Loads `StudioKitchenKernel` from `/wasm-pkg/fs_kitchen_engine.js` +
 * `/wasm-pkg/fs_kitchen_engine_bg.wasm` (the Studio build of the shared Rust
 * engine), verifies live callable `step()` export per
 * Mode P Law 8 before reporting `Core Solve [WASM]`, and provides:
 * - Coupled physics snapshots (`fs-gas`, `fs-em`, `fs-airflow`,
 *   `fs-multiphase`, `fs-porous`, `fs-surrogate` Q32 `i128`, `fs-eproc`, `fs-render`)
 * - Stateless What-If scenario evaluation for Split-Screen Diff Comparison
 * - Live `fs-blake3` canonical state digest
 * - Real-time 48 kHz `fs-modal` + `fs-aeroac` + `fs-psycho` WebAudio soundscape.
 */

export const STUDIO_SNAPSHOT_LEN = 60;

export const STUDIO_SNAP_IDX = {
  SIM_TIME_S: 0,
  CONVECTIVE_HEAT_KW: 1,
  RADIANT_HEAT_KW: 2,
  ELECTRICAL_DEMAND_KW: 3,
  HESKESTAD_ENTRAINMENT_KG_S: 4,
  PLUME_VELOCITY_M_S: 5,
  CAPTURE_EFFICIENCY: 6,
  SPILLAGE_FRACTION: 7,
  BAFFLE_GREASE_EFF: 8,
  LOWER_ZONE_WBGT_C: 9,
  UPPER_ZONE_WBGT_C: 10,
  COOK_GLOBE_TEMP_C: 11,
  COOK_WET_BULB_C: 12,
  BOILING_POINT_C: 13,
  AIR_DENSITY_KG_M3: 14,
  GAS_FLAME_TEMP_C: 15,
  GAS_PAN_EFFICIENCY: 16,
  GAS_CO_PPM: 17,
  IND_SKIN_DEPTH_MM: 18,
  IND_COUPLING_EFF: 19,
  IND_REFLECTED_OHM: 20,
  WALKIN_INFILTRATION_W: 21,
  WALKIN_INFIL_SENSIBLE_W: 22,
  WALKIN_INFIL_LATENT_W: 23,
  WALKIN_AIR_TEMP_C: 24,
  WALKIN_FROST_MASS_KG: 25,
  WALKIN_FROST_UA_FACTOR: 26,
  R744_COP: 27,
  R744_COP_CARNOT: 28,
  R744_P_HIGH_BAR: 29,
  R744_IS_SUPERCRITICAL: 30,
  R448A_COP: 31,
  R448A_GLIDE_K: 32,
  ICE_HARVEST_DERATE: 33,
  RTU_COOLING_KW: 34,
  PEAK_DEMAND_15MIN_KW: 35,
  SUR_IN_DOMAIN: 36,
  SUR_PEAK_BOX_DECIDEGF: 37,
  SUR_STAGE1_MIN: 38,
  SUR_STAGE2_MIN: 39,
  SUR_PEAK_LOAD_BTU_HR: 40,
  SUR_HW_BOX_DECIDEGF: 41,
  SUR_HW_STAGE1_MIN: 42,
  SUR_FDA_BOX_PASS: 43,
  SUR_FDA_STAGE1_PASS: 44,
  SUR_EFFECTIVE_WAVE_PANS: 45,
  EPROC_LOG_E: 46,
  EPROC_ALARM: 47,
  SPL_DB: 48,
  LOUDNESS_SONE: 49,
  LOUDNESS_PHON: 50,
  SHARPNESS_ACUM: 51,
  HOT_GLOW_R: 52,
  HOT_GLOW_G: 53,
  HOT_GLOW_B: 54,
  MUA_BACKDRAFT_WARNING: 55,
  SUR_DEPTH_TENTHS_IN: 56,
  SUR_ENTRY_DECIDEGF: 57,
  SUR_DOOR_MIN_HR: 58,
  SUR_EVAP_BTU_HR: 59,
} as const;

export interface StudioWasmKernelHandle {
  schema_version(): number;
  fallback_mask?(): number;
  engine_info(): string;
  reset(): void;
  set_kitchen_spec(
    exemplar_code: number,
    floor_area_m2: number,
    ceiling_height_m: number,
    hood_bottom_clearance_m: number,
    design_exhaust_cfm: number,
    total_hot_rated_kw: number,
    swappable_hot_rated_kw: number,
    cold_rated_kw: number,
    other_elec_rated_kw: number,
  ): void;
  set_params(
    fuel_induction: boolean,
    burner_firing_frac: number,
    hood_cfm: number,
    mua_crossdraft_pct: number,
    ambient_c: number,
    barometric_pressure_pa: number,
    ambient_rh: number,
    walkin_door_duty_frac: number,
    walkin_hot_pans: number,
    pan_depth_in: number,
    walkin_staggered: boolean,
    rush_orders_per_hr: number,
  ): void;
  step(dt_s: number): number;
  evaluate_snapshot(): Float64Array;
  evaluate_whatif(
    fuel_induction: boolean,
    burner_firing_frac: number,
    hood_cfm: number,
    mua_crossdraft_pct: number,
    ambient_c: number,
    barometric_pressure_pa: number,
    ambient_rh: number,
    walkin_door_duty_frac: number,
    walkin_hot_pans: number,
    pan_depth_in: number,
    walkin_staggered: boolean,
    rush_orders_per_hr: number,
  ): Float64Array;
  render_audio_block(frames: number): Float32Array;
  state_digest_hex(): string;
  matdb_catalog_digest(): string;
  free?: () => void;
}

export interface StudioWasmStatus {
  readonly ready: boolean;
  readonly engineInfo: string;
  readonly schemaVersion: number;
  readonly stateDigestHex: string;
  readonly matdbCatalogDigest: string;
  readonly error: string | null;
}

const EXEMPLAR_CODE_MAP: Readonly<Record<ExemplarSlug, number>> = {
  "mall-qsr-v1": 0,
  "freestanding-qsr-v1": 1,
  "fast-casual-v1": 2,
  "michelin-brigade-v1": 3,
  "catering-commissary-v1": 4,
};

export function climatePresetToAtmosphere(presetNum: number): {
  readonly pressurePa: number;
  readonly rh: number;
} {
  if (presetNum >= 2) {
    return { pressurePa: 97_600.0, rh: 0.22 }; // Phoenix 115 F (1,086 ft)
  }
  if (presetNum >= 1) {
    return { pressurePa: 83_500.0, rh: 0.40 }; // Denver 5,280 ft
  }
  return { pressurePa: 101_325.0, rh: 0.50 }; // Sea Level 75 F
}

function kernelParams(
  params: Readonly<Record<CanonicalParamKey, number>>,
): Parameters<StudioWasmKernelHandle["set_params"]> {
  const atmo = climatePresetToAtmosphere(params.climate_preset ?? 0);
  return [
    (params.fuel_mode ?? 0) >= 0.5,
    (params.burner_firing_pct ?? 78) / 100,
    params.hood_cfm ?? 4800,
    params.mua_crossdraft_pct ?? 8,
    params.ambient_temp_c ?? 25,
    atmo.pressurePa,
    atmo.rh,
    (params.walkin_door_duty_pct ?? 15) / 100,
    Math.round(params.walkin_hot_pans ?? 25),
    params.pan_depth_in ?? 4,
    (params.walkin_stagger_mode ?? 0) >= 0.5,
    params.rush_orders_per_hr ?? 90,
  ];
}

function summarizeBlueprintLoads(bp: KitchenBlueprint): {
  totalHotKw: number;
  swappableHotKw: number;
  coldKw: number;
  otherElecKw: number;
} {
  let totalHotKw = 0;
  let swappableHotKw = 0;
  let coldKw = 0;
  let otherElecKw = 0;

  for (const fx of bp.fixtures) {
    const spec = EQUIPMENT_CATALOG[fx.archetype_id];
    if (!spec) continue;
    const kw = spec.rated_power_w / 1000;
    if (spec.category === "hot_cooking") {
      totalHotKw += kw;
      const isSwappable =
        fx.archetype_id.includes("RANGE") ||
        fx.archetype_id.includes("EURO-ISLAND") ||
        fx.archetype_id.includes("GRIDDLE") ||
        fx.archetype_id.includes("CHARBROILER");
      if (isSwappable) {
        swappableHotKw += kw;
      }
    } else if (spec.category === "cold_storage") {
      coldKw += kw;
    } else if (spec.category === "hot_holding" || spec.category === "warewashing") {
      otherElecKw += kw;
    }
  }

  return {
    totalHotKw: Math.max(8.0, totalHotKw),
    swappableHotKw,
    coldKw: Math.max(1.5, coldKw),
    otherElecKw,
  };
}

export function buildWalkInSurrogateFromWasm(
  w: Float64Array,
  params: Readonly<Record<CanonicalParamKey, number>>,
): WalkInSurrogateResult {
  const i = STUDIO_SNAP_IDX;
  if (params.walkin_hot_pans > 30) return unavailableWalkIn("More than 30 pans exceeds model range.");
  if (w.length < STUDIO_SNAPSHOT_LEN) {
    return unavailableWalkIn("This engine does not report the actual load and observed crossings.");
  }
  if (w[i.SUR_IN_DOMAIN] !== 1 || !w.subarray(37, 46).every(Number.isFinite) ||
      !w.subarray(56, 60).every(Number.isFinite) || w[i.SUR_PEAK_BOX_DECIDEGF]! < 0) {
    return unavailableWalkIn("Walk-in inputs or estimate unavailable for this pack.");
  }
  const first = w[i.SUR_STAGE1_MIN]!;
  const second = w[i.SUR_STAGE2_MIN]!;
  const complete = first >= 0 && second >= 0;
  const effWavePans = w[i.SUR_EFFECTIVE_WAVE_PANS]!;
  const timing = (n: number) => n === -1 ? "did not start" : n === -2 ? "unfinished at 8h" : "unresolved";
  return {
    schema_id: SURROGATE_SCHEMA_ID,
    decision: complete ? "use_surrogate" : "partial",
    in_validity_domain: true,
    escalate_reason: complete ? null : [
      first < 0 ? `135→70°F ${timing(first)}` : "",
      second < 0 ? `70→41°F ${timing(second)}` : "",
    ].filter(Boolean).join(" · "),
    wave: {
      hot_pans_count: effWavePans, pan_depth_tenths_in: w[i.SUR_DEPTH_TENTHS_IN]!,
      prechill_temp_decidegf: w[i.SUR_ENTRY_DECIDEGF]!, door_open_min_per_hr: w[i.SUR_DOOR_MIN_HR]!,
      evap_capacity_btu_hr: w[i.SUR_EVAP_BTU_HR]!,
    },
    peak_box_air_decidegf: w[i.SUR_PEAK_BOX_DECIDEGF]!,
    stage1_135_to_70_min: first >= 0 ? first : null,
    stage2_70_to_41_min: second >= 0 ? second : null,
    peak_stage1_load_btu_hr: w[i.SUR_PEAK_LOAD_BTU_HR]!,
    half_width_box_air_decidegf: w[i.SUR_HW_BOX_DECIDEGF]!,
    half_width_stage1_min: first >= 0 ? w[i.SUR_HW_STAGE1_MIN]! : null,
    fda_box_air_pass: complete ? w[i.SUR_FDA_BOX_PASS] === 1 : null,
    fda_stage1_pass: complete ? w[i.SUR_FDA_STAGE1_PASS] === 1 : null,
    effective_wave_pans: effWavePans,
  };
}

/**
 * Verified Mode P Law 8 WASM Physics Adapter wrapping `StudioKitchenKernel`.
 */
export class StudioWasmAdapter implements WasmPhysicsModuleLike {
  private readonly kernel: StudioWasmKernelHandle;
  private activeBlueprint: KitchenBlueprint | null = null;
  private lastParams: ReturnType<typeof kernelParams> | null = null;
  private needsReplay: boolean;
  // One span per distinct setting used to advance the solver, never per paint.
  private readonly spans: { end: number; inputs: ReturnType<typeof kernelParams> }[] = [];
  private cachedSnapshot: Float64Array;
  private cachedDigest: string;
  private disposed = false;

  constructor(kernel: StudioWasmKernelHandle) {
    if (typeof kernel.step !== "function" || typeof kernel.evaluate_snapshot !== "function") {
      throw new Error("StudioWasmAdapter requires live callable step() & evaluate_snapshot() WASM exports");
    }
    this.kernel = kernel;
    this.cachedSnapshot = kernel.evaluate_snapshot();
    this.needsReplay = this.cachedSnapshot[STUDIO_SNAP_IDX.SIM_TIME_S] !== 0;
    this.cachedDigest = kernel.state_digest_hex();
  }

  isReady(): boolean {
    return !this.disposed;
  }

  schema_version(): number {
    return this.disposed ? 0 : this.kernel.schema_version();
  }

  getFallbackMask(): number {
    if (this.disposed) return 0;
    return typeof this.kernel.fallback_mask === "function" ? this.kernel.fallback_mask() : 0;
  }

  step(dtSec: number): number {
    if (this.disposed) return 0;
    // A caller may step by an arbitrary dt outside the fixed-rate timeline.
    this.needsReplay = true;
    const t = this.kernel.step(dtSec);
    this.cachedSnapshot = this.kernel.evaluate_snapshot();
    this.cachedDigest = this.kernel.state_digest_hex();
    return t;
  }

  reset(): void {
    if (this.disposed) return;
    // Rust reset keeps the kitchen and controls but clears the dynamic state.
    this.kernel.reset();
    this.spans.length = 0;
    this.needsReplay = false;
    this.cachedSnapshot = this.kernel.evaluate_snapshot();
    this.cachedDigest = this.kernel.state_digest_hex();
  }

  private applyBlueprintToKernel(bp: KitchenBlueprint): void {
    const loads = summarizeBlueprintLoads(bp);
    this.kernel.set_kitchen_spec(
      EXEMPLAR_CODE_MAP[bp.spec.slug] ?? 2,
      bp.spec.floor_area_m2,
      bp.spec.ceiling_height_m,
      bp.spec.hood_bottom_clearance_m,
      bp.spec.design_exhaust_cfm,
      loads.totalHotKw,
      loads.swappableHotKw,
      loads.coldKw,
      loads.otherElecKw,
    );
    this.activeBlueprint = bp;
  }

  syncBlueprint(bp: KitchenBlueprint): void {
    if (this.disposed) return;
    if (this.activeBlueprint?.spec.slug === bp.spec.slug) {
      return;
    }
    this.applyBlueprintToKernel(bp);
    this.cachedSnapshot = this.kernel.evaluate_snapshot();
    this.cachedDigest = this.kernel.state_digest_hex();
  }

  syncParams(params: Readonly<Record<CanonicalParamKey, number>>): void {
    if (this.disposed) return;
    const previous = this.lastParams;
    if (this.applyInputs(kernelParams(params)) === previous) return;
    this.cachedSnapshot = this.kernel.evaluate_snapshot();
    this.cachedDigest = this.kernel.state_digest_hex();
  }

  private applyInputs(next: ReturnType<typeof kernelParams>): ReturnType<typeof kernelParams> {
    const previous = this.lastParams;
    if (previous && next.every((value, i) => Object.is(value, previous[i]))) return previous;
    this.kernel.set_params(...next);
    this.lastParams = next;
    return next;
  }

  /** Replay only the fixed solver steps. A rewind discards the future and
   * leaves the selected controls in effect at the new cursor. */
  seekTick(target: number, params: Readonly<Record<CanonicalParamKey, number>>): void {
    if (this.disposed) return;
    if (!Number.isInteger(target) || target < 0 || target > RUSH_TICKS) {
      throw new RangeError("Tick outside the 180 s kitchen service");
    }
    let cursor = this.spans.at(-1)?.end ?? 0;
    if (target === cursor && !this.needsReplay) {
      this.syncParams(params);
      return;
    }
    if (target < cursor || this.needsReplay) {
      this.kernel.reset();
      cursor = 0;
      let keep = 0;
      for (const span of this.spans) {
        if (cursor === target) break;
        this.applyInputs(span.inputs);
        span.end = Math.min(span.end, target);
        for (; cursor < span.end; cursor++) this.kernel.step(STUDIO_DT_SEC);
        keep++;
      }
      this.spans.length = keep;
      this.needsReplay = false;
    }
    const inputs = this.applyInputs(kernelParams(params));
    if (target > cursor) {
      const previous = this.spans.at(-1);
      for (; cursor < target; cursor++) this.kernel.step(STUDIO_DT_SEC);
      if (previous?.inputs === inputs) previous.end = target;
      else this.spans.push({ end: target, inputs });
    }
    this.cachedSnapshot = this.kernel.evaluate_snapshot();
    this.cachedDigest = this.kernel.state_digest_hex();
  }

  evaluateSnapshot(): Float64Array {
    return this.cachedSnapshot;
  }

  evaluateWhatIf(
    bp: KitchenBlueprint,
    params: Readonly<Record<CanonicalParamKey, number>>,
  ): Float64Array {
    if (this.disposed) {
      return new Float64Array(STUDIO_SNAPSHOT_LEN);
    }
    const prevBp = this.activeBlueprint;
    const needTempSwitch = prevBp?.spec.slug !== bp.spec.slug;
    if (needTempSwitch) {
      this.applyBlueprintToKernel(bp);
    }
    try {
      return this.kernel.evaluate_whatif(...kernelParams(params));
    } finally {
      if (needTempSwitch && prevBp) {
        this.applyBlueprintToKernel(prevBp);
      }
    }
  }

  renderAudioBlock(frames: number): Float32Array {
    if (this.disposed) {
      return new Float32Array(frames);
    }
    const pcm = this.kernel.render_audio_block(frames);
    this.cachedSnapshot = this.kernel.evaluate_snapshot();
    return pcm;
  }

  getStateDigestHex(): string {
    return this.cachedDigest;
  }

  getEngineInfo(): string {
    return this.disposed ? "disposed" : this.kernel.engine_info();
  }

  getStatus(): StudioWasmStatus {
    return {
      ready: !this.disposed,
      engineInfo: this.getEngineInfo(),
      schemaVersion: this.schema_version(),
      stateDigestHex: this.cachedDigest,
      matdbCatalogDigest: this.disposed ? "" : this.kernel.matdb_catalog_digest(),
      error: null,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.kernel.free?.();
  }
}

/**
 * Load and probe the compiled 21-crate FrankenSim WASM engine from `/wasm-pkg/`.
 * Returns `null` (never throwing uncaught errors) if unavailable so the Studio
 * falls back to its own equations and shows `Page Model [Not Validated]`.
 */
export async function loadStudioWasmAdapter(
  baseUrl?: string,
): Promise<{ readonly adapter: StudioWasmAdapter | null; readonly error: string | null }> {
  try {
    const rootHref =
      baseUrl ?? (typeof window !== "undefined" ? window.location.href : "http://127.0.0.1/");
    const jsUrl = new URL("./wasm-pkg/fs_kitchen_engine.js", rootHref);
    const wasmUrl = new URL("./wasm-pkg/fs_kitchen_engine_bg.wasm", rootHref);

    const mod = (await import(/* @vite-ignore */ jsUrl.href)) as {
      default: (opts: { module_or_path: ArrayBuffer | URL }) => Promise<unknown>;
      StudioKitchenKernel?: new () => StudioWasmKernelHandle;
    };
    if (typeof mod.StudioKitchenKernel !== "function") {
      return { adapter: null, error: "Loaded WASM module does not export StudioKitchenKernel" };
    }
    const resp = await fetch(wasmUrl.href);
    if (!resp.ok) {
      return { adapter: null, error: `HTTP ${resp.status} fetching ${wasmUrl.pathname}` };
    }
    const bytes = await resp.arrayBuffer();
    await mod.default({ module_or_path: bytes });
    const kernel = new mod.StudioKitchenKernel();
    if (typeof kernel.step !== "function") {
      return { adapter: null, error: "StudioKitchenKernel missing callable step() export" };
    }
    return { adapter: new StudioWasmAdapter(kernel), error: null };
  } catch (err) {
    return {
      adapter: null,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

/**
 * Zero-deprecation 48 kHz WebAudio streaming player fed directly by
 * `StudioKitchenKernel::render_audio_block` (`fs-modal` + `fs-aeroac` + `fs-psycho`).
 */
export class StudioAudioPlayer {
  private ctx: AudioContext | null = null;
  private timerId: number | null = null;
  private nextStartTime = 0;
  private active = false;
  private adapter: StudioWasmAdapter | null = null;

  setAdapter(adapter: StudioWasmAdapter | null): void {
    this.adapter = adapter;
  }

  isPlaying(): boolean {
    return this.active;
  }

  toggle(): boolean {
    if (this.active) {
      this.stop();
      return false;
    }
    return this.start();
  }

  start(): boolean {
    if (this.active || !this.adapter?.isReady()) {
      return false;
    }
    const Ctor =
      typeof window !== "undefined"
        ? (window.AudioContext ??
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext)
        : typeof AudioContext !== "undefined"
          ? AudioContext
          : undefined;
    if (!Ctor) {
      return false;
    }
    try {
      const ctx = new Ctor({ sampleRate: 48_000 });
      if (ctx.state === "suspended") {
        void ctx.resume();
      }
      this.ctx = ctx;
      this.active = true;
      this.nextStartTime = ctx.currentTime + 0.04;
      const chunkFrames = 4096; // ~85 ms per chunk
      const schedule = (): void => {
        if (!this.active || !this.ctx || !this.adapter?.isReady()) {
          return;
        }
        if (this.ctx.state === "closed") {
          this.stop();
          return;
        }
        if (this.ctx.state !== "running") {
          if (this.ctx.state === "suspended") {
            void this.ctx.resume();
          }
          return;
        }
        const now = this.ctx.currentTime;
        if (this.nextStartTime < now || this.nextStartTime > now + 0.5) {
          this.nextStartTime = now + 0.02;
        }
        while (this.nextStartTime < now + 0.22) {
          const pcm = this.adapter.renderAudioBlock(chunkFrames);
          if (pcm.length === 0) {
            break;
          }
          const buf = this.ctx.createBuffer(1, pcm.length, 48_000);
          buf.getChannelData(0).set(pcm);
          const src = this.ctx.createBufferSource();
          src.buffer = buf;
          src.connect(this.ctx.destination);
          src.start(this.nextStartTime);
          this.nextStartTime += pcm.length / 48_000;
        }
      };
      schedule();
      this.timerId = window.setInterval(schedule, 60);
      return true;
    } catch {
      this.stop();
      return false;
    }
  }

  stop(): void {
    this.active = false;
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }

  dispose(): void {
    this.stop();
    this.adapter = null;
  }
}
