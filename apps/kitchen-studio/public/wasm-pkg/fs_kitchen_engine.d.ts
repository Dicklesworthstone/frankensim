/* tslint:disable */
/* eslint-disable */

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
     * Return the current 56-field flat `Float64Array` telemetry vector.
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
    readonly __wbg_studiokitchenkernel_free: (a: number, b: number) => void;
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
