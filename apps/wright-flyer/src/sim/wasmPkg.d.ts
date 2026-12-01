// The wasm pkg is a DERIVED artifact (npm run wasm builds it from
// crates/fs-flyer-wasm via wasm-pack --target web; gitignored). This
// declaration is the typed boundary the worker compiles against.
declare module "*/wasm-pkg/fs_flyer_wasm.js" {
  export default function init(input?: unknown): Promise<unknown>;
  // The 6-DOF worker's surface in crates/fs-flyer-wasm/src/lib.rs.
  export enum FlyerScenario {
    KittyHawkDec17 = 0,
    Huffman1904Catapult = 1,
    AirborneTrim = 2,
  }
  export class FlyerDynamicAircraft {
    constructor(scenario: FlyerScenario, headwind_mps: number);
    readonly trim_canard_rad: number;
    advance(dt_s: number, steps: number): number;
    snapshot_into(out: Float64Array): void;
    card_json(): string;
    set_assist(on: boolean): void;
    set_controls(canard_offset_rad: number, warp_cmd_rad: number, throttle: number,
      wind_x_mps: number, wind_y_mps: number, wind_z_mps: number): void;
    set_gusts(seed: bigint, sigma_x_mps: number, sigma_y_mps: number, sigma_z_mps: number,
      tau_x_s: number, tau_y_s: number, tau_z_s: number): void;
    free(): void;
  }
  export function flyer_engine_init(
    seed: bigint,
    rho_kg_m3: number,
    headwind_mps: number,
    mode: number,
    member: number,
    rail_length_m: number,
    max_ticks: bigint,
    assist: boolean,
    catapult: boolean,
  ): string;
  export function flyer_engine_step(
    has_input: boolean,
    lever_force_n: number,
    warp_cmd_rad: number,
  ): string;
  export function flyer_engine_init_spatial_wind(
    seed: bigint,
    rho_kg_m3: number,
    headwind_mps: number,
    mode: number,
    member: number,
    rail_length_m: number,
    max_ticks: bigint,
    assist: boolean,
    catapult: boolean,
    distributed: boolean,
    z0_m: number,
    displacement_m: number,
    reference_height_m: number,
    sigma_mps: number,
    length_m: number,
    advection_mps: number,
    correlation_times_s: Float64Array,
  ): string;
  export function flyer_engine_digest(): string;
  export function flyer_engine_init_material_air(
    seed: bigint, temperature_k: number, pressure_pa: number, relative_humidity: number,
    headwind_mps: number, mode: number, member: number, rail_length_m: number,
    max_ticks: bigint, assist: boolean, catapult: boolean, distributed: boolean,
    z0_m: number, displacement_m: number, reference_height_m: number, sigma_mps: number,
    length_m: number, advection_mps: number, correlation_times_s: Float64Array,
  ): string;
  export function flyer_engine_checkpoint(): string;
  export function flyer_modes_json(): string;
}
