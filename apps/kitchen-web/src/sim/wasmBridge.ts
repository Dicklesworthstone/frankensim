/**
 * Compiled Rust/WASM physics bridge for `apps/kitchen-web` (bead `.28.18`).
 *
 * Reuses the exact compiled FrankenSim WASM binaries produced by sibling
 * `apps/kitchen-lab/engine-kitchen` (`fs_kitchen_engine_bg.wasm`: `KitchenTwinSim`
 * + `StudioKitchenKernel`, 21 FrankenSim crates + 10 embedded `kitchen-v1` matdb
 * packs) and `apps/kitchen-lab/engine-run` (`fs_kitchen_run_bg.wasm`: `kitchenRun`
 * + `kitchenWhatIf` compiled unchanged from `crates/fs-cli/src/kitchen_*.rs`) —
 * zero duplicate WASM crate, zero JS physics mock.
 */

export interface WasmKitchenTwinSim {
  free(): void;
  active_time_s(): number;
  engine_info(): string;
  last_error(): string;
  matdb_catalog_digest(): string;
  porous_profiles(): Float64Array;
  prep_spatial_detail(): Float64Array;
  refresh_acoustics_meter(): void;
  render_audio_block(frames: number): Float32Array;
  reset(): void;
  select_lab(lab: number): void;
  set_cold_config(
    pan_count: number,
    pan_depth_in: number,
    kitchen_ambient_c: number,
    kitchen_rh: number,
    door_open_frac: number,
    strip_curtain: boolean,
    refrigerant_code: number,
    condenser_fouling: number,
    carrier_vent_fraction: number,
    carrier_ambient_c: number,
    carrier_food_mass_kg: number,
    use_surrogate: boolean,
    reset: boolean,
  ): void;
  set_oven_config(
    cavity_temp_c: number,
    steam_rh: number,
    fan_speed: number,
    hydration: number,
    initial_mass_g: number,
    microwave_power_w: number,
    microwave_pulsed: boolean,
    microwave_duty: number,
    tray_edge_m: number,
    ambient_pressure_pa: number,
    reset: boolean,
  ): void;
  set_prep_config(
    food_code: number,
    slice_push_xi: number,
    blade_wear_cuts: number,
    split_stages: number,
    aisle_width_in: number,
  ): void;
  set_stove_config(
    source_code: number,
    pan_id: string,
    fat_id: string,
    power_frac: number,
    steak_mass_g: number,
    ambient_c: number,
    ambient_pressure_pa: number,
    pan_lift_mm: number,
    hood_cfm: number,
    crossdraft_m_s: number,
    reset: boolean,
  ): void;
  snapshot(): Float64Array;
  split_receipt_hex(): string;
  state_digest_hex(): string;
  step_all(dt_stove_s: number, dt_oven_s: number, dt_cold_s: number): void;
  step_frame(dt_s: number): number;
  trigger_deglaze(ml: number): void;
  trigger_knife_cut(): void;
}

export interface WasmStudioKitchenKernel {
  free(): void;
  engine_info(): string;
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
  fallback_mask(): number;
  matdb_catalog_digest(): string;
  render_audio_block(frames: number): Float32Array;
  reset(): void;
  schema_version(): number;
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
  state_digest_hex(): string;
  step(dt_s: number): number;
}

export interface WasmWhatIfReport {
  readonly json: string;
  readonly html: string;
  free(): void;
}

interface RawEngineModule {
  default(input: { module_or_path: ArrayBuffer | Uint8Array | URL | string }): Promise<unknown>;
  wasm_init(): void;
  KitchenTwinSim: new () => WasmKitchenTwinSim;
  StudioKitchenKernel: new () => WasmStudioKitchenKernel;
}

interface RawRunModule {
  default(input: { module_or_path: ArrayBuffer | Uint8Array | URL | string }): Promise<unknown>;
  kitchenRun(request: string): string;
  kitchenWhatIf(request: string, changes: string): WasmWhatIfReport;
}

export interface KitchenPhysicsRuntime {
  readonly engineInfo: string;
  readonly matdbCatalogDigest: string;
  readonly studioSchemaVersion: number;
  readonly studioFallbackMask: number;
  createKitchenTwin(): WasmKitchenTwinSim;
  createStudioKernel(): WasmStudioKitchenKernel;
}

export interface KitchenBillingRuntime {
  runKitchenScreen(requestJson: string): string;
  runKitchenWhatIf(requestJson: string, changesJson: string): { json: string; html: string };
}

export type KitchenWasmRuntime = KitchenPhysicsRuntime & KitchenBillingRuntime;

let physics: Promise<KitchenPhysicsRuntime> | undefined;
let billing: Promise<KitchenBillingRuntime> | undefined;
let cachedRuntimePromise: Promise<KitchenWasmRuntime> | null = null;

function isBrowserEnv(): boolean {
  // Both the page and chapter workers have a location. Bun loads from disk.
  return typeof location !== "undefined" && location.protocol !== "file:";
}

async function importDynamicModule<T>(specifier: string): Promise<T> {
  // Use an indirect dynamic import so Vite/tsc does not bundle public/wasm JS glue into src/.
  const dynamicImport = new Function("s", "return import(s)") as (s: string) => Promise<T>;
  return dynamicImport(specifier);
}

async function loadRawEngineModule(): Promise<RawEngineModule> {
  if (isBrowserEnv()) {
    // Under the site's base (/kitchen-lab/ when published), where Vite copies public/wasm.
    const base = new URL(`${import.meta.env?.BASE_URL ?? "/"}wasm/kitchen-engine/`, location.origin);
    const mod = await importDynamicModule<RawEngineModule>(
      new URL("fs_kitchen_engine.js", base).href,
    );
    await mod.default({
      module_or_path: new URL("fs_kitchen_engine_bg.wasm", base),
    });
    mod.wasm_init();
    return mod;
  }

  const fsMod = await importDynamicModule<{ readFileSync(p: URL): Uint8Array }>("node:fs");
  const jsUrl = new URL("../../public/wasm/kitchen-engine/fs_kitchen_engine.js", import.meta.url);
  const wasmUrl = new URL(
    "../../public/wasm/kitchen-engine/fs_kitchen_engine_bg.wasm",
    import.meta.url,
  );
  const mod = await importDynamicModule<RawEngineModule>(jsUrl.href);
  const bytes = fsMod.readFileSync(wasmUrl);
  await mod.default({ module_or_path: bytes });
  mod.wasm_init();
  return mod;
}

async function loadRawRunModule(): Promise<RawRunModule> {
  if (isBrowserEnv()) {
    const base = new URL(`${import.meta.env?.BASE_URL ?? "/"}wasm/kitchen-run/`, location.origin);
    const mod = await importDynamicModule<RawRunModule>(
      new URL("fs_kitchen_run.js", base).href,
    );
    await mod.default({
      module_or_path: new URL("fs_kitchen_run_bg.wasm", base),
    });
    return mod;
  }

  const fsMod = await importDynamicModule<{ readFileSync(p: URL): Uint8Array }>("node:fs");
  const jsUrl = new URL("../../public/wasm/kitchen-run/fs_kitchen_run.js", import.meta.url);
  const wasmUrl = new URL(
    "../../public/wasm/kitchen-run/fs_kitchen_run_bg.wasm",
    import.meta.url,
  );
  const mod = await importDynamicModule<RawRunModule>(jsUrl.href);
  const bytes = fsMod.readFileSync(wasmUrl);
  await mod.default({ module_or_path: bytes });
  return mod;
}

/** A chapter worker needs only the physical models, even if billing is offline. */
export function loadKitchenPhysics(): Promise<KitchenPhysicsRuntime> {
  return physics ??= loadRawEngineModule().then((engine) => {
    const twin = new engine.KitchenTwinSim();
    let studio: WasmStudioKitchenKernel | undefined;
    try {
      studio = new engine.StudioKitchenKernel();
      return {
        engineInfo: twin.engine_info(),
        matdbCatalogDigest: twin.matdb_catalog_digest(),
        studioSchemaVersion: studio.schema_version(),
        studioFallbackMask: studio.fallback_mask(),
        createKitchenTwin: () => new engine.KitchenTwinSim(),
        createStudioKernel: () => new engine.StudioKitchenKernel(),
      };
    } finally {
      twin.free();
      studio?.free();
    }
  });
}

export function loadKitchenBilling(): Promise<KitchenBillingRuntime> {
  return billing ??= loadRawRunModule().then((run): KitchenBillingRuntime => ({
    runKitchenScreen: (request) => run.kitchenRun(request),
    runKitchenWhatIf(request, changes) {
      const report = run.kitchenWhatIf(request, changes);
      try {
        return { json: report.json, html: report.html };
      } finally {
        report.free();
      }
    },
  }));
}

/** Combined API for callers that need both modules. */
export function loadKitchenWasmRuntime(): Promise<KitchenWasmRuntime> {
  return cachedRuntimePromise ??= Promise.all([loadKitchenPhysics(), loadKitchenBilling()])
    .then(([models, bills]) => ({ ...models, ...bills }));
}
