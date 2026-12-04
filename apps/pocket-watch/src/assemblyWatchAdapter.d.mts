import type { WatchSnapshot } from './snapshotLayout';

export type AssemblyWatchRegimeId = 'nominal_323k' | 'hot_pallet_473k' | 'cold_oil_293k';

export interface AssemblyWatchRegime {
  readonly id: AssemblyWatchRegimeId;
  readonly label: string;
  readonly detail: string;
  readonly oilTempK: number;
  readonly palletTempK: number;
  readonly ambientTempK: number;
  readonly statusShort: string;
}

export declare const ASSEMBLY_WATCH_FREE_FREQUENCY_HZ: number;
export declare const ASSEMBLY_WATCH_NOMINAL_BEAT_S: number;
export declare const ASSEMBLY_WATCH_REGIMES: readonly AssemblyWatchRegime[];

export declare function applyAssemblyWatchRegime(
  baseFsimText: string,
  regimeId: AssemblyWatchRegimeId | string,
): { fsimText: string; regime: AssemblyWatchRegime };

export declare class AssemblyWatchAdapter {
  constructor(
    WasmRuntimeClass: unknown,
    baseFsimText: string,
    packs: readonly Uint8Array[],
    options?: { regimeId?: AssemblyWatchRegimeId | string },
  );

  isAssemblyEngine(): boolean;
  regime(): AssemblyWatchRegime;
  assemblyName(): string;
  nominalBeatS(): number;
  freeFrequencyHz(): number;
  setRegime(regimeId: AssemblyWatchRegimeId | string): void;
  step(dtRealS: number): void;
  reset(): void;
  dispose(): void;
  observedFrequencyHz(): number | null;
  observedAmplitudeRad(): number;
  watchSnapshot(): WatchSnapshot;

  status_label(): string;
  state_digest_hex(): string;
  ledger_energy_residual_j(): number;
  ledger_entropy_generated_j_per_k(): number;
  ledger_dissipated_j(): number;
  ledger_steps(): bigint;
  ledger_component_count(): number;
  mechanical_heat_w(): number;
  render_audio_block(frames: number): Float32Array;
  mic_spl_db(): number;
  mic_loudness_sone(): number;
  mic_sharpness_acum(): number;
  rate_sensitivity_s_day_per_k(): number;
  rate_interval_lo_s_day(): number;
  rate_interval_hi_s_day(): number;
  cosc_e_value(): number;
  balance_aero_drag_s_inv(): number;
  click_lever_angle_rad(): number;
  crown_wheel_angle_rad(): number;

  set_blowtorch(power: number, xMm: number, yMm: number, zMm: number): void;
  set_liquid_nitrogen(rate: number, xMm: number, yMm: number, zMm: number): void;
  set_oil_pour(rate: number, xMm: number, yMm: number, zMm: number): void;
  set_magnet(on: boolean, strength: number, xMm: number, yMm: number, zMm: number): void;
  set_air_jet(power: number, xMm: number, yMm: number, zMm: number): void;
  set_ambient_pressure_atm(atm: number): void;
  set_gravity_vector(gx: number, gy: number, gz: number): void;
  set_microphone(xMm: number, yMm: number, zMm: number, gain: number): void;
  set_compensated_hairspring(compensated: boolean): void;
  wind_crown(turns: number): void;
  trigger_mechanical_shock(gPeak: number): void;
  clean_excess_oil(): void;
  trigger_degauss(): void;
}

export declare function loadBrowserAssemblyWatch(
  baseUrl?: string,
  options?: { regimeId?: AssemblyWatchRegimeId | string },
): Promise<AssemblyWatchAdapter>;
