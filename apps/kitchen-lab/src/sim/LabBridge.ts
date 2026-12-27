/**
 * Web Worker Bridge, Deterministic LCG/Scheduler, Law V-L16 OEM Guard,
 * Truthful Origin-Disclosure Probing, 48 kHz WASM WebAudio Player,
 * and Native `.fsim` Loopback Client.
 */

export type LabId = "stove" | "oven" | "cold" | "prep";

export type LabOriginBadge =
  | "Walk-in estimate"
  | "Walk-in estimate unavailable"
  | "Core Solve [WASM]"
  | "Step refused [WASM]"
  | "Certified Surrogate [Reduced Rung]"
  | "Native Loopback"
  | "JS Conservation Mirror";

export interface LabOriginReport {
  readonly badge: LabOriginBadge;
  readonly wasmVerified: boolean;
  readonly surrogateMaxBoundMin: number | null;
  readonly surrogatePeakAirHwF?: number | null;
  readonly outOfDomain: boolean;
  readonly detail: string;
}

export interface StoveSnapshot {
  readonly time_s: number;
  readonly pan_bottom_c: number;
  readonly pan_surface_c: number;
  readonly slice_temps_c: readonly number[];
  readonly slice_moisture_xw?: readonly number[];
  readonly slice_myosin?: readonly number[];
  readonly slice_actin?: readonly number[];
  readonly slice_maillard?: readonly number[];
  readonly steak_mass_g: number;
  readonly maillard_progress: number;
  readonly myosin_denat_core?: number;
  readonly actin_denat_core?: number;
  readonly collagen_gelatin_surf?: number;
  readonly usda_log10_reduction?: number;
  readonly volume_ratio?: number;
  readonly deglaze_liquid_g: number;
  readonly vapor_released_g: number;
  readonly energy_input_kj: number;
  readonly smoking: boolean;
  readonly fond_dissolved: number;
  readonly net_power_in_w: number;
  readonly core_temp_c: number;
  readonly sear_face_temp_c?: number;
  readonly cook_yield_ppm: number;
  readonly smoke_point_c: number;
  readonly oil_ffa_pct?: number;
  readonly induction_status_code?: number;
  readonly induction_skin_depth_mm?: number;
  readonly induction_reflected_ohm?: number;
  readonly induction_coupling_eff?: number;
  readonly induction_coil_temp_c?: number;
  readonly gas_flame_temp_c?: number;
  readonly gas_efficiency?: number;
  readonly gas_equiv_ratio?: number;
  readonly gas_co_ppm?: number;
  readonly boiling_regime_code?: number;
  readonly boiling_flux_kw_m2?: number;
  readonly boiling_chf_kw_m2?: number;
  readonly boiling_leidenfrost_c?: number;
  readonly wine_suppression_factor?: number;
  readonly plume_velocity_m_s?: number;
  readonly hood_capture_eff?: number;
  readonly baffle_grease_eff?: number;
  readonly cook_wbgt_c?: number;
  readonly cook_globe_c?: number;
  readonly ledger_energy_residual_j?: number;
  readonly ledger_entropy_gen_j_k?: number;
  readonly porous_mass_defect?: number;
  readonly porous_enthalpy_defect?: number;
  readonly eproc_log_e?: number;
  readonly eproc_alarm?: boolean;
  readonly burner_glow_rgb?: readonly [number, number, number];
  readonly pan_glow_rgb?: readonly [number, number, number];
  readonly fitted_params: readonly string[];
}

export interface OvenSnapshot {
  readonly time_s: number;
  readonly crust_temp_c: number;
  readonly core_temp_c: number;
  readonly mass_g: number;
  readonly oven_spring_ratio: number;
  readonly crust_set_frac: number;
  readonly maillard_progress: number;
  readonly starch_gelatinization_core?: number;
  readonly yeast_viability_core?: number;
  readonly ethanol_retained_g?: number;
  readonly co2_retained_g?: number;
  readonly cook_yield_ppm: number;
  readonly effective_h_w_m2_k: number;
  readonly condensation_h_w_m2_k?: number;
  readonly condensation_flux_w_m2?: number;
  readonly condensation_regime_code?: number;
  readonly dew_point_c?: number;
  readonly microwave_absorbed_w?: number;
  readonly microwave_penetration_mm?: number;
  readonly microwave_reflected_frac?: number;
  readonly microwave_edge_refusal?: boolean;
  readonly porous_mass_defect?: number;
  readonly porous_enthalpy_defect?: number;
  readonly crust_tg_c?: number;
  readonly eproc_log_e?: number;
  readonly slice_temps_c?: readonly number[];
  readonly slice_moisture_xw?: readonly number[];
  readonly slice_starch_gel?: readonly number[];
  readonly slice_maillard?: readonly number[];
  readonly slice_gas_pressure_kpa?: readonly number[];
  readonly slice_mw_watts?: readonly number[];
  readonly fitted_params: readonly string[];
}

interface WalkInWave {
  readonly pans: number;
  readonly depthIn: number;
  readonly entryF: number;
  readonly doorMinPerHour: number;
  readonly capacityBtuPerHour: number;
  readonly stage1: number | string;
  readonly stage2: number | string;
  readonly peakF: number;
  readonly widthF: number;
  readonly loadBtuPerHour: number;
}

export interface WalkInSnapshot {
  readonly time_s: number;
  readonly box_air_c: number;
  readonly pan_core_c: number;
  readonly peak_box_air_c: number;
  readonly frost_mass_kg: number;
  readonly frost_ua_factor: number;
  readonly infiltration_w: number;
  readonly pan_load_w: number;
  readonly evap_cooling_w: number;
  readonly box_excursion_41f: boolean;
  readonly cop_cooling?: number;
  readonly cop_carnot?: number;
  readonly p_evap_bar?: number;
  readonly p_high_bar?: number;
  readonly evap_glide_k?: number;
  readonly is_supercritical_co2?: boolean;
  readonly fldt_stub_avg_btu_hr?: number;
  readonly requested?: WalkInWave;
  readonly portion?: WalkInWave;
  readonly pan_slice_temps_c?: readonly number[];
}

export interface CarrierSnapshot {
  readonly time_s: number;
  readonly food_temp_c: number;
  readonly headspace_rh: number;
  readonly crust_moisture_w: number;
  readonly crust_tg_c: number;
  readonly crispness_index: number;
  readonly minutes_until_soggy: number | null;
  readonly minutes_until_below_135f: number | null;
  readonly fitted_params: readonly string[];
}

export interface CarrierSurrogateSummary {
  readonly minutes_until_soggy: number;
  readonly minutes_until_below_135f: number;
  readonly max_bound_min: number;
  readonly measured_bound_soggy_min?: number;
  readonly measured_bound_below_135f_min?: number;
  readonly checked_points?: number;
  readonly out_of_domain: boolean;
  readonly refusal_reason?: "range" | "edge" | null;
  readonly used_full_model_fallback?: boolean;
}

export interface PrepSpatialSnapshot {
  readonly push_force_n: number;
  readonly blade_edge_radius_um: number;
  readonly blunt_crushing_regime: boolean;
  readonly bruised_moisture_mg: number;
  readonly cook_time_speedup_x: number;
  readonly aisle_yield_s: number;
  readonly door_infiltration_btu: number;
  readonly max_penetration_mm: number;
  readonly peak_lumbar_torque_nm: number;
  readonly cook0_xy_yaw: readonly [number, number, number];
  readonly cook1_xy_yaw: readonly [number, number, number];
  readonly rack0_xy_yaw: readonly [number, number, number];
  readonly combi_door_open_frac: number;
  readonly aisle_width_in: number;
  readonly replay_cursor_s: number;
  readonly replay_duration_s: number;
  readonly critical_path_makespan_s: number;
  readonly door_conflict_dwell_s: number;
  readonly split_piece_count: number;
  readonly fracture_work_j: number;
  readonly friction_heat_j: number;
  readonly energy_closure_residual_j: number;
  readonly steps_per_100_meals: number;
  readonly split_receipt_hex: string;
}

export interface AcousticsSnapshot {
  readonly spl_db: number;
  readonly loudness_sone: number;
  readonly loudness_phon: number;
  readonly sharpness_acum: number;
}

export interface LabSnapshot {
  readonly activeLab: LabId;
  readonly origin: LabOriginReport;
  readonly fittedParams: readonly string[];
  readonly stateDigestHex?: string;
  readonly matdbDigestHex?: string;
  readonly engineInfo?: string;
  readonly stove: StoveSnapshot;
  readonly oven: OvenSnapshot;
  readonly walkin: WalkInSnapshot;
  readonly carrier: CarrierSnapshot;
  readonly carrierSurrogate: CarrierSurrogateSummary;
  readonly prep?: PrepSpatialSnapshot;
  readonly acoustics?: AcousticsSnapshot;
}

export interface SeededLcg {
  nextU32(): number;
  nextUnit(): number;
}

export function createLcg(seed: number): SeededLcg {
  let s = (seed >>> 0) || 0x9e3779b9;
  const nextU32 = (): number => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    let x = s;
    x ^= x >>> 16;
    x = Math.imul(x, 0x7feb352d) >>> 0;
    x ^= x >>> 15;
    x = Math.imul(x, 0x846ca68b) >>> 0;
    x ^= x >>> 16;
    return x >>> 0;
  };
  return {
    nextU32,
    nextUnit: (): number => nextU32() / 4294967296,
  };
}

export function hashString32(input: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < input.length; i += 1) {
    h ^= input.charCodeAt(i) & 0xff;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

/** Former Law V-L16 OEM token hash set, now empty: the owner lifted V-L16 on 2026-11-28 so equipment can be named by make and model. */
const OEM_TOKEN_HASHES: ReadonlySet<number> = new Set<number>();

export function findOemBrandLeak(text: string): string | null {
  const lower = text.toLowerCase();
  const hyphenTokens = lower.match(/[a-z0-9]+(?:-[a-z0-9]+)*/g) ?? [];
  for (const tok of hyphenTokens) {
    if (OEM_TOKEN_HASHES.has(hashString32(tok))) {
      return tok;
    }
  }
  const words = lower.match(/[a-z0-9]+/g) ?? [];
  for (let i = 0; i < words.length; i += 1) {
    const w = words[i]!;
    if (OEM_TOKEN_HASHES.has(hashString32(w))) {
      return w;
    }
    if (i + 1 < words.length) {
      const bi = `${w} ${words[i + 1]!}`;
      if (OEM_TOKEN_HASHES.has(hashString32(bi))) {
        return bi;
      }
    }
  }
  return null;
}

export interface WasmExportLike {
  readonly step_frame?: (dtS: number) => number;
}

/**
 * Mode P Law 8: Verify live WASM export `typeof mod.step_frame === "function"`
 * before claiming `Core Solve [WASM]`; otherwise report fallback truthfully.
 */
export function resolveLabOrigin(
  wasmExports: WasmExportLike | null | undefined,
  mode: "wasm" | "surrogate" | "native",
  surrogateBoundMin: number | null = null,
  outOfDomain = false,
): LabOriginReport {
  const verifiedWasm =
    wasmExports !== null &&
    wasmExports !== undefined &&
    typeof wasmExports.step_frame === "function";

  if (mode === "surrogate") {
    const boundLabel =
      surrogateBoundMin !== null && Number.isFinite(surrogateBoundMin)
        ? `worst measured ±${surrogateBoundMin.toFixed(2)} min`
        : "bound measured at runtime";
    return {
      badge: "Certified Surrogate [Reduced Rung]",
      wasmVerified: verifiedWasm,
      surrogateMaxBoundMin: surrogateBoundMin,
      outOfDomain,
      detail: outOfDomain
        ? `Out-of-domain / cliff refusal: escalated to full conservation model (${boundLabel}).`
        : `Reduced-rung surrogate active (${boundLabel}).`,
    };
  }
  if (mode === "native") {
    return {
      badge: "Native Loopback",
      wasmVerified: false,
      surrogateMaxBoundMin: null,
      outOfDomain: false,
      detail: "Native frankensim loopback binary executed on raw .fsim input.",
    };
  }
  if (verifiedWasm) {
    return {
      badge: "Core Solve [WASM]",
      wasmVerified: true,
      surrogateMaxBoundMin: null,
      outOfDomain: false,
      detail: "Live wasm32-unknown-unknown export step_frame() verified and running.",
    };
  }
  return {
    badge: "JS Conservation Mirror",
    wasmVerified: false,
    surrogateMaxBoundMin: null,
    outOfDomain: false,
    detail: "WASM binary absent (fallback active): running bit-matched conservation kernel in Web Worker.",
  };
}

/** Fixed-dt scheduler with maxCatchup = 3 and tab-switch re-anchor (> 0.25 s jump). */
export class LabTickScheduler {
  readonly fixedDtSec: number;
  readonly maxCatchup: number;
  private accumSec: number;
  private lastHostMs: number | null;

  constructor(fixedDtSec = 1 / 60, maxCatchup = 3) {
    this.fixedDtSec = fixedDtSec;
    this.maxCatchup = maxCatchup;
    this.accumSec = 0;
    this.lastHostMs = null;
  }

  reset(): void {
    this.accumSec = 0;
    this.lastHostMs = null;
  }

  advanceHostFrame(hostNowMs: number, onTick: (dtSec: number) => void): number {
    if (this.lastHostMs === null) {
      this.lastHostMs = hostNowMs;
      return 0;
    }
    const rawSec = (hostNowMs - this.lastHostMs) / 1000;
    this.lastHostMs = hostNowMs;
    if (!Number.isFinite(rawSec) || rawSec < 0 || rawSec > 0.25) {
      this.accumSec = 0;
      return 0;
    }
    this.accumSec = Math.min(this.accumSec + rawSec, this.fixedDtSec * this.maxCatchup);
    let steps = 0;
    while (this.accumSec >= this.fixedDtSec - 1e-12 && steps < this.maxCatchup) {
      this.accumSec = Math.max(0, this.accumSec - this.fixedDtSec);
      onTick(this.fixedDtSec);
      steps += 1;
    }
    return steps;
  }
}

/** Resolve content-hashed worker URL (`live/<hash>/kitchen-worker.mjs` in prod, `live/kitchen-worker.mjs` in dev). */
export function resolveLiveWorkerUrl(): string {
  const ver = (import.meta.env?.VITE_LIVE_VERSION as string | undefined) ?? "";
  return ver ? `./live/${ver}/kitchen-worker.mjs` : "./live/kitchen-worker.mjs";
}

export class KitchenWorkerClient {
  private readonly worker: Worker;
  private readonly onMessageBound: (ev: MessageEvent) => void;
  private readonly onErrorBound: (ev: ErrorEvent) => void;
  private latestSnapshot: LabSnapshot | null;
  /** Messages the worker has not answered yet; it answers each of them but the audio requests with one snapshot. */
  private unanswered = 0;
  private readonly onSnapshot: (snap: LabSnapshot) => void;
  private readonly onAudioBlock?: (pcm: Float32Array) => void;

  constructor(onSnapshot: (snap: LabSnapshot) => void, onAudioBlock?: (pcm: Float32Array) => void) {
    this.onSnapshot = onSnapshot;
    this.onAudioBlock = onAudioBlock;
    this.latestSnapshot = null;
    this.worker = new Worker(resolveLiveWorkerUrl(), { type: "module" });
    this.onMessageBound = (ev: MessageEvent) => {
      const data = ev.data as { type?: string; pcm?: Float32Array } & Partial<LabSnapshot>;
      if (data && data.type === "audio_block" && data.pcm instanceof Float32Array) {
        this.onAudioBlock?.(data.pcm);
        return;
      }
      if (data && typeof data === "object" && "activeLab" in data) {
        this.unanswered -= 1;
        this.latestSnapshot = data as LabSnapshot;
        this.onSnapshot(data as LabSnapshot);
      }
    };
    this.onErrorBound = (ev: ErrorEvent) => {
      ev.preventDefault();
    };
    this.worker.addEventListener("message", this.onMessageBound);
    this.worker.addEventListener("error", this.onErrorBound);
    this.ask({ type: "init" });
  }

  private ask(message: Record<string, unknown>): void {
    this.unanswered += 1;
    this.worker.postMessage(message);
  }

  getLatest(): LabSnapshot | null {
    return this.latestSnapshot;
  }

  selectLab(lab: LabId): void {
    this.ask({ type: "select_lab", lab });
  }

  setSurrogate(enabled: boolean): void {
    this.ask({ type: "set_surrogate", enabled });
  }

  updateConfig(patch: Record<string, unknown>, reset = false): void {
    this.ask({ type: "set_config", ...patch, reset });
  }

  triggerDeglaze(ml = 120): void {
    this.ask({ type: "deglaze", ml });
  }

  triggerKnifeCut(): void {
    this.ask({ type: "knife_cut" });
  }

  requestAudioBlock(frames = 2048): void {
    this.worker.postMessage({ type: "audio_block", frames });
  }

  resetSim(): void {
    this.ask({ type: "reset" });
  }

  /** A machine slower than the clock runs the experiment slower: queued steps would hold up every click behind them. */
  step(dtS: number): void {
    if (this.unanswered < 2) this.ask({ type: "step", dtS });
  }

  dispose(): void {
    this.worker.removeEventListener("message", this.onMessageBound);
    this.worker.removeEventListener("error", this.onErrorBound);
    this.worker.terminate();
  }
}

/** Lightweight 48 kHz WebAudio playback queue driven directly by WASM `render_audio_block` PCM. */
export class KitchenAudioPlayer {
  private ctx: AudioContext | null = null;
  private nextStartTime = 0;
  private enabled = false;
  private timerId: number | null = null;
  private readonly requestChunk: (frames: number) => void;

  constructor(requestChunk: (frames: number) => void) {
    this.requestChunk = requestChunk;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  toggle(): boolean {
    if (this.enabled) {
      this.stop();
      return false;
    }
    const Ctor = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return false;
    try {
      this.ctx = new Ctor({ sampleRate: 48_000 });
      if (this.ctx.state === "suspended") {
        void this.ctx.resume();
      }
      this.nextStartTime = this.ctx.currentTime + 0.04;
      this.enabled = true;
      if (this.ctx.state === "running") {
        this.requestChunk(2048);
      }
      this.timerId = window.setInterval(() => {
        if (!this.enabled || !this.ctx) return;
        if (this.ctx.state === "suspended") {
          void this.ctx.resume();
          return;
        }
        const now = this.ctx.currentTime;
        if (this.nextStartTime > now + 0.5) {
          this.nextStartTime = now + 0.02;
        }
        if (this.nextStartTime < now + 0.14) {
          this.requestChunk(2048);
        }
      }, 35);
      return true;
    } catch {
      this.stop();
      return false;
    }
  }

  enqueuePcm(pcm: Float32Array): void {
    if (!this.enabled || !this.ctx || pcm.length === 0) return;
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
      return;
    }
    const buf = this.ctx.createBuffer(1, pcm.length, 48_000);
    buf.getChannelData(0).set(pcm);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    const now = this.ctx.currentTime;
    if (this.nextStartTime < now + 0.01 || this.nextStartTime > now + 0.5) {
      this.nextStartTime = now + 0.02;
    }
    src.start(this.nextStartTime);
    this.nextStartTime += buf.duration;
  }

  stop(): void {
    this.enabled = false;
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}

export interface NativeLoopbackResult {
  readonly ok: boolean;
  readonly status: number;
  readonly mode: "native_receipt" | "unavailable" | "refused";
  readonly summary: string;
  readonly rawJson: string;
}

/** Default canonical `fs-ir` `.fsim` study editable in the local Native Loopback drawer. */
export const DEFAULT_FSIM_SNIPPET =
  '(fsim-project :version 9 (metadata :name "kitchen-stovetop-skillet" :created "2026-11-23" :context-of-use "Commercial kitchen cast-iron skillet preheat & sear screen (PreOperationalDesignScreen/NoRegulatoryCertification)" :intended-decision "Screen induction coupling & pan thermal stability" :decision-gate "scoping-estimate" :consequence "advisory") (versions :schema 9 :constellation "0000000000000000000000000000000000000000000000000000000000000000" :workspace "1111111111111111111111111111111111111111") (seeds :root 0x741083) (budgets :solve-time 30.0s :memory-bytes 67108864 :accuracy-rel 0.01) (capabilities "thermal.conduction-solve") (units :storage "si-base" :display "engineering") (geometry (artifact :role "skillet" :format "stl" :source-hash "a0cb3d5835b363b6" :parser "0.0.1")) (assignments (assign :artifact "skillet" :target "cast_iron_base" :length-unit "m" :selector (half-space :normal (vec3 1.0 0.0 0.0) :offset 1.0 :side at-most :tolerance 0.0) :allow-overlap false)) (assembly (assembly-decl :name "kitchen_hob" :display "Commercial Induction Hob Assembly") (part :parent "kitchen_hob" :name "skillet" :display "NSF 12-inch Cast Iron Skillet") (region :parent "skillet" :name "cast_iron_base" :display "Cast Iron Pan Base")) (materials (binding :region "cast_iron_base" :card "2117f2e3d70c07676e8776654aee88a45d4a36cc42852f17bdbb20672609b48e" :state "CastIron/seasoned rev 0" :temp-lo 273.15K :temp-hi 623.15K :source "kitchen-lab-km8-3")) (interface-cards) (power (dissipation :region "cast_iron_base" :watts 2457.0kg·m^2·s^-3 :duty 1.0)) (cooling (fans) (vents) (leakage :watts 0.0kg·m^2·s^-3) (conduction :adiabatic-remainder false :regions (regions (region :name "cast_iron_base" :seed (vec3 0.01m 0.01m 0.004m))) :boundaries (boundaries (convection :target "cast_iron_base" :coefficient 18.0kg·s^-3·K^-1 :reference-temperature 296.15K)))) (envelope :ambient-lo 293.15K :ambient-hi 313.15K :pressure 101325.0kg·m^-1·s^-2) (requirements (t-limit :qoi "temperature-max" :class "surface" :region "cast_iron_base" :direction "at-most" :limit 523.15K :margin 10.0K :source-kind "user-declaration" :source-document "kitchen-lab-km8-3" :source-version "1" :source-locator "pan-surface-limit" :safety-factor 1.0 :safety-source-kind "user-declaration" :safety-source-document "kitchen-lab-km8-3" :safety-source-version "1" :safety-source-locator "factor" :severity "reliability-derating")) (solver :fidelity "auto" :tolerance-rel 1e-6) (outputs (qoi :name "temperature-max" :kind "scalar")))';

export async function runNativeLoopbackFsim(fsimSource: string, baseUrl = ""): Promise<NativeLoopbackResult> {
  const oemLeak = findOemBrandLeak(fsimSource);
  if (oemLeak !== null) {
    return {
      ok: false,
      status: 422,
      mode: "refused",
      summary: `Refused under Law V-L16: OEM brand token "${oemLeak}" detected in .fsim input.`,
      rawJson: JSON.stringify({ error: "OEM_BRAND_LEAK", token: oemLeak }),
    };
  }
  try {
    const statusResp = await fetch(`${baseUrl}/api/status`);
    if (statusResp.ok) {
      const statusText = await statusResp.text();
      const statusData = JSON.parse(statusText) as { native_binary_available?: boolean };
      if (!statusData.native_binary_available) {
        return {
          ok: false,
          status: 503,
          mode: "unavailable",
          summary:
            "Native loopback server reached, but native frankensim binary is not built yet (build `fs-cli` or set FSIM_NATIVE_BIN).",
          rawJson: statusText,
        };
      }
    }
    const resp = await fetch(`${baseUrl}/api/run-fsim`, {
      method: "POST",
      headers: { "Content-Type": "text/plain; charset=utf-8" },
      body: fsimSource,
    });
    const text = await resp.text();
    if (resp.ok) {
      return {
        ok: true,
        status: resp.status,
        mode: "native_receipt",
        summary: "Native loopback returned conservation receipt.",
        rawJson: text,
      };
    }
    return {
      ok: false,
      status: resp.status,
      mode: resp.status === 503 ? "unavailable" : "refused",
      summary: `Native loopback responded HTTP ${resp.status} (start tools/serve-native-kitchen.mjs with native frankensim binary for native solve).`,
      rawJson: text,
    };
  } catch {
    return {
      ok: false,
      status: 0,
      mode: "unavailable",
      summary: "Native loopback server not reachable at /api/run-fsim (run `npm run serve:native` locally for native .fsim authoring).",
      rawJson: JSON.stringify({ status: "offline", hint: "npm run serve:native" }),
    };
  }
}
