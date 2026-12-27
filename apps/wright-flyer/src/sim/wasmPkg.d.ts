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
  export enum FlyerSlipstreamCoupling {
    Disabled = 0,
    Prescribed = 1,
    Reciprocal = 2,
  }
  export class FlyerDynamicAircraft {
    constructor(scenario: FlyerScenario, headwind_mps: number);
    static with_design(scenario: FlyerScenario, headwind_mps: number, design: Float64Array): FlyerDynamicAircraft;
    static with_options(
      scenario: FlyerScenario,
      headwind_mps: number,
      design: Float64Array,
      coupling: FlyerSlipstreamCoupling,
    ): FlyerDynamicAircraft;
    static with_physics_options(
      scenario: FlyerScenario,
      headwind_mps: number,
      design: Float64Array,
      coupling: FlyerSlipstreamCoupling,
      airframe_strikes: boolean,
      realistic_engine: boolean,
      prelaunch_settle: boolean,
      added_mass: boolean,
      unsteady_wake: boolean,
    ): FlyerDynamicAircraft;
    readonly slipstream_coupling: FlyerSlipstreamCoupling;
    readonly trim_canard_rad: number;
    advance(dt_s: number, steps: number): number;
    snapshot_into(out: Float64Array): void;
    readonly air_len: number;
    air_into(out: Float64Array): void;
    card_json(): string;
    set_assist(on: boolean): void;
    set_wing_leveler(on: boolean): void;
    set_controls(canard_offset_rad: number, warp_cmd_rad: number, throttle: number,
      wind_x_mps: number, wind_y_mps: number, wind_z_mps: number): void;
    set_gusts(seed: bigint, sigma_x_mps: number, sigma_y_mps: number, sigma_z_mps: number,
      tau_x_s: number, tau_y_s: number, tau_z_s: number): void;
    clear_gusts(): void;
    set_canard_linkage(
      enabled: boolean,
      hinge_axis_pct_chord: number,
      cable_stiffness_nm_per_rad: number,
      coulomb_nm: number,
      lever_released: boolean,
    ): void;
    set_lever_released(released: boolean): void;
    readonly canard_linkage_enabled: boolean;
    readonly lever_released: boolean;
    readonly canard_hinge_moment_nm: number;
    readonly canard_pilot_force_n: number;
    readonly canard_energy_residual_j: number;
    set_boundary_layer_wind(
      headwind_mps: number,
      z0_m: number,
      ref_height_m: number,
      has_mann_seed: boolean,
      mann_seed: bigint,
      mann_length_m: number,
    ): void;
    clear_boundary_layer_wind(): void;
    set_engine_failure(mode: number, power_fraction: number, at_time_s: number): void;
    readonly impact_any_strike: boolean;
    readonly impact_first_part: number;
    readonly impact_first_time_s: number;
    readonly impact_wingtip_normal_n: number;
    readonly impact_wingtip_friction_n: number;
    readonly impact_strike_yaw_moment_nm: number;
    readonly impact_blade_struck: boolean;
    readonly impact_min_prop_clearance_m: number;
    impact_summary(): string;
    free(): void;
  }
  /** The air around a flying or recorded aircraft; places and vectors are north, east, down. */
  export class FlyerAirView {
    constructor(scenario: FlyerScenario, design: Float64Array);
    readonly record_len: number;
    show(record: Float64Array): void;
    to_world(arms: Float64Array): Float64Array;
    probe(x: number, y: number, z: number): Float64Array;
    velocities(at: Float64Array, seen: number): Float64Array;
    wing_check(): Float64Array;
    streamlines(seeds: Float64Array, step_m: number, count: number): Float64Array;
    carry(smoke: Float64Array): boolean;
    vortex_lines(leg_m: number): Float64Array;
    forces(): Float64Array;
    free(): void;
  }
  export function flyer_design_ranges(year: number): string;
  export function flyer_pitch_stability(design: Float64Array): string;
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
