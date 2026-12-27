/* tslint:disable */
/* eslint-disable */

/**
 * Top-level unified FrankenSim Commercial Kitchen Digital Twin exported to native Rust & WASM.
 */
export class KitchenTwinSim {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Current simulated time [s] of the active lab.
     */
    active_time_s(): number;
    /**
     * Engine version and crate inventory string.
     */
    engine_info(): string;
    /**
     * Last solver error string (empty when healthy).
     */
    last_error(): string;
    /**
     * Embedded `data/matdb/kitchen-v1` catalog BLAKE3 prefix digest.
     */
    matdb_catalog_digest(): string;
    /**
     * Construct a fresh unified 4-lab FrankenSim Commercial Kitchen Digital Twin.
     */
    constructor();
    /**
     * Flat 10-cell porous depth profiles (116 floats):
     * - `[0..10]` stove steak T [°C] (0 = sear face, 5 = core, 9 = top)
     * - `[10..20]` stove steak dry-basis moisture X_w
     * - `[20..30]` stove steak myosin denaturation `[0..1]`
     * - `[30..40]` stove steak actin denaturation `[0..1]`
     * - `[40..50]` stove steak Maillard progress `[0..1]`
     * - `[50..60]` oven dough T [°C] (0 = crumb core, 9 = outer crust)
     * - `[60..70]` oven dough dry-basis moisture X_w
     * - `[70..80]` oven dough starch gelatinization `[0..1]`
     * - `[80..90]` oven dough Maillard `[0..1]`
     * - `[90..100]` oven dough pore gas pressure [kPa]
     * - `[100..110]` oven microwave volumetric absorption [W/cell]
     * - `[110..116]` walk-in 6-cell hotel pan T [°C] (0 = pan core, 5 = surface)
     */
    porous_profiles(): Float64Array;
    /**
     * Live spatial animation pose vector `[cook0_x, cook0_y, cook0_yaw, cook1_x, cook1_y, cook1_yaw, rack0_x, rack0_y, rack0_yaw, door_open, aisle_in, cursor_s, dur_s, makespan_s, door_conflict_s, split_pieces, fracture_j, friction_j, closure_res_j, steps_per_100]`.
     */
    prep_spatial_detail(): Float64Array;
    /**
     * Recompute unbiased ISO 532-1 SPL / loudness / sharpness on the dedicated probe synth
     * without disturbing the live WebAudio stream or consuming `pending_knife_impulse`.
     */
    refresh_acoustics_meter(): void;
    /**
     * Render `frames` mono 48 kHz PCM audio samples driven live by active kitchen physics
     * (`fs-modal` + `fs-aeroac` + `fs-psycho`) and update SPL/loudness/sharpness telemetry!
     */
    render_audio_block(frames: number): Float32Array;
    /**
     * Reset all 4 labs to initial conditions while retaining current user configurations.
     */
    reset(): void;
    /**
     * Select active lab (`0 = stove`, `1 = oven`, `2 = cold`, `3 = prep/spatial`).
     */
    select_lab(lab: number): void;
    set_cold_config(pan_count: number, pan_depth_in: number, kitchen_ambient_c: number, kitchen_rh: number, door_open_frac: number, strip_curtain: boolean, refrigerant_code: number, condenser_fouling: number, carrier_vent_fraction: number, carrier_ambient_c: number, carrier_food_mass_kg: number, use_surrogate: boolean, reset: boolean): void;
    set_oven_config(cavity_temp_c: number, steam_rh: number, fan_speed: number, hydration: number, initial_mass_g: number, microwave_power_w: number, microwave_pulsed: boolean, microwave_duty: number, tray_edge_m: number, ambient_pressure_pa: number, reset: boolean): void;
    set_prep_config(food_code: number, slice_push_xi: number, blade_wear_cuts: number, split_stages: number, aisle_width_in: number): void;
    set_stove_config(source_code: number, pan_id: string, fat_id: string, power_frac: number, steak_mass_g: number, ambient_c: number, ambient_pressure_pa: number, pan_lift_mm: number, hood_cfm: number, crossdraft_m_s: number, reset: boolean): void;
    /**
     * Flat 128-field `f64` telemetry vector across all 4 labs + ledger + acoustics + Planck RGB.
     */
    snapshot(): Float64Array;
    /**
     * BLAKE3 digest of the most recent `EpochTopologicalSplit` cutting work transfer record.
     */
    split_receipt_hex(): string;
    /**
     * Canonical BLAKE3 hex digest of the current 128-field physics state (native <-> WASM parity).
     */
    state_digest_hex(): string;
    /**
     * Step all 3 thermal labs simultaneously (useful for multi-lab parity tests).
     */
    step_all(dt_stove_s: number, dt_oven_s: number, dt_cold_s: number): void;
    /**
     * Advance the active lab by `dt_s` seconds (clock-free deterministic FrankenSim solve).
     * Also exported under `step_frame(dt_s)` for Mode P Law 8 origin verification!
     */
    step_frame(dt_s: number): number;
    /**
     * Pour `ml` mL of 13% ABV wine into the skillet (triggers real NRTL Nukiyama deglaze quench!).
     */
    trigger_deglaze(ml: number): void;
    trigger_knife_cut(): void;
    /**
     * Requested load followed by the optional isolated portion. Each
     * record contains five query axes, two encoded stages, peak air and
     * width in tenths F, then peak load in Btu/h. Empty on refusal.
     */
    walkin_screen(): Float64Array;
}

/**
 * Top-level coupled commercial kitchen physics engine exported to `apps/kitchen-studio`.
 */
export class StudioKitchenKernel {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Engine provenance string listing active FrankenSim physics owners.
     */
    engine_info(): string;
    /**
     * Return the current telemetry. Schema 3 appends four walk-in inputs
     * to the original 56 fields. The evaluated pan count remains at 45.
     */
    evaluate_snapshot(): Float64Array;
    /**
     * Stateless What-If evaluation using the exact same live FrankenSim physics owners
     * without mutating active studio frost / e-process / acoustic state (used by Split-Screen Diff).
     */
    evaluate_whatif(fuel_induction: boolean, burner_firing_frac: number, hood_cfm: number, mua_crossdraft_pct: number, ambient_c: number, barometric_pressure_pa: number, ambient_rh: number, walkin_door_duty_frac: number, walkin_hot_pans: number, pan_depth_in: number, walkin_staggered: boolean, rush_orders_per_hr: number): Float64Array;
    /**
     * Bitmask of physics owners that fell back instead of converging (`0` = all real owners converged).
     */
    fallback_mask(): number;
    /**
     * Embedded `data/matdb/kitchen-v1` catalog BLAKE3 digest.
     */
    matdb_catalog_digest(): string;
    /**
     * Construct a fresh deterministic `StudioKitchenKernel` backed by real FrankenSim owners.
     */
    constructor();
    /**
     * Render `frames` mono 48 kHz PCM audio samples from `KitchenAcousticSynth`
     * (`fs-modal` + `fs-aeroac` Curle dipole + `fs-psycho` ISO 532-1 loudness/sharpness).
     */
    render_audio_block(frames: number): Float32Array;
    /**
     * Reset dynamic accumulators (sim time, frost mass, e-process, acoustics) while keeping spec & params.
     */
    reset(): void;
    /**
     * Schema version exported for Mode P Law 8 WASM capability probing.
     */
    schema_version(): number;
    /**
     * Configure the active commercial kitchen archetype physical geometry and installed equipment load.
     */
    set_kitchen_spec(exemplar_code: number, floor_area_m2: number, ceiling_height_m: number, hood_bottom_clearance_m: number, design_exhaust_cfm: number, total_hot_rated_kw: number, swappable_hot_rated_kw: number, cold_rated_kw: number, other_elec_rated_kw: number): void;
    /**
     * Push canonical ParamBus operating parameters into the live WASM kernel.
     */
    set_params(fuel_induction: boolean, burner_firing_frac: number, hood_cfm: number, mua_crossdraft_pct: number, ambient_c: number, barometric_pressure_pa: number, ambient_rh: number, walkin_door_duty_frac: number, walkin_hot_pans: number, pan_depth_in: number, walkin_staggered: boolean, rush_orders_per_hr: number): void;
    /**
     * Canonical `fs-blake3` 64-character hex digest of the active coupled physics state.
     */
    state_digest_hex(): string;
    /**
     * Mode P Law 8 callable `step(dt_s)` export: advances the stateful coupled kitchen
     * kernel deterministically by `dt_s` seconds and returns the updated simulation time [s].
     */
    step(dt_s: number): number;
}

/**
 * Install a structured panic hook once at WASM module initialization (WASM Ten-Law Law #3).
 */
export function wasm_init(): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_kitchentwinsim_free: (a: number, b: number) => void;
    readonly __wbg_studiokitchenkernel_free: (a: number, b: number) => void;
    readonly kitchentwinsim_active_time_s: (a: number) => number;
    readonly kitchentwinsim_engine_info: (a: number) => [number, number];
    readonly kitchentwinsim_last_error: (a: number) => [number, number];
    readonly kitchentwinsim_matdb_catalog_digest: (a: number) => [number, number];
    readonly kitchentwinsim_new: () => number;
    readonly kitchentwinsim_porous_profiles: (a: number) => [number, number];
    readonly kitchentwinsim_prep_spatial_detail: (a: number) => [number, number];
    readonly kitchentwinsim_refresh_acoustics_meter: (a: number) => void;
    readonly kitchentwinsim_render_audio_block: (a: number, b: number) => [number, number];
    readonly kitchentwinsim_reset: (a: number) => void;
    readonly kitchentwinsim_select_lab: (a: number, b: number) => void;
    readonly kitchentwinsim_set_cold_config: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => void;
    readonly kitchentwinsim_set_oven_config: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => void;
    readonly kitchentwinsim_set_prep_config: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly kitchentwinsim_set_stove_config: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => void;
    readonly kitchentwinsim_snapshot: (a: number) => [number, number];
    readonly kitchentwinsim_split_receipt_hex: (a: number) => [number, number];
    readonly kitchentwinsim_state_digest_hex: (a: number) => [number, number];
    readonly kitchentwinsim_step_all: (a: number, b: number, c: number, d: number) => void;
    readonly kitchentwinsim_step_frame: (a: number, b: number) => number;
    readonly kitchentwinsim_trigger_deglaze: (a: number, b: number) => void;
    readonly kitchentwinsim_trigger_knife_cut: (a: number) => void;
    readonly kitchentwinsim_walkin_screen: (a: number) => [number, number];
    readonly studiokitchenkernel_engine_info: (a: number) => [number, number];
    readonly studiokitchenkernel_evaluate_snapshot: (a: number) => [number, number];
    readonly studiokitchenkernel_evaluate_whatif: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => [number, number, number, number];
    readonly studiokitchenkernel_fallback_mask: (a: number) => number;
    readonly studiokitchenkernel_matdb_catalog_digest: (a: number) => [number, number];
    readonly studiokitchenkernel_new: () => number;
    readonly studiokitchenkernel_render_audio_block: (a: number, b: number) => [number, number];
    readonly studiokitchenkernel_reset: (a: number) => void;
    readonly studiokitchenkernel_schema_version: (a: number) => number;
    readonly studiokitchenkernel_set_kitchen_spec: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number];
    readonly studiokitchenkernel_set_params: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => [number, number];
    readonly studiokitchenkernel_state_digest_hex: (a: number) => [number, number];
    readonly studiokitchenkernel_step: (a: number, b: number) => number;
    readonly wasm_init: () => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
