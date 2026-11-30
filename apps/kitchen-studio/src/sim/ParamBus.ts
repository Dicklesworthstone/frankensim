/**
 * Unified canonical parameter bus for FrankenSim Kitchen Studio (`KM10.7` + `KM10.9`).
 *
 * Mode P Law 3 & Law 8: Single source of truth for simulation parameters, What-If
 * scenario customizer controls (Fuel Swap, Climate/Altitude, Hood/MUA Cross-Draft,
 * Crew Headcount, Pan Depth, T-1/T-0 Walk-In Stagger), HUD sliders, replay metadata,
 * and inspector readouts, with explicit canonical aliases and hard bounds.
 */

export type CanonicalParamKey =
  | "hood_cfm"
  | "ambient_temp_c"
  | "burner_firing_pct"
  | "rush_orders_per_hr"
  | "walkin_door_duty_pct"
  | "playback_speed"
  | "fuel_mode"
  | "climate_preset"
  | "mua_crossdraft_pct"
  | "crew_headcount"
  | "pan_depth_in"
  | "walkin_stagger_mode"
  | "walkin_hot_pans";

export interface ParamSpec {
  readonly key: CanonicalParamKey;
  readonly label: string;
  readonly unit: string;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly defaultValue: number;
  readonly aliases: readonly string[];
}

export const STUDIO_PARAM_SPECS: readonly ParamSpec[] = [
  {
    key: "hood_cfm",
    label: "Hood Exhaust Flow",
    unit: "CFM",
    min: 600,
    max: 14000,
    step: 100,
    defaultValue: 4800,
    aliases: ["exhaust_cfm", "hoodExhaustCfm", "q_exhaust_cfm"],
  },
  {
    key: "ambient_temp_c",
    label: "Kitchen Ambient",
    unit: "°C",
    min: 18,
    max: 48,
    step: 0.5,
    defaultValue: 25.0,
    aliases: ["t_ambient_c", "room_temp_c", "ambientTempC"],
  },
  {
    key: "burner_firing_pct",
    label: "Cookline Firing",
    unit: "%",
    min: 10,
    max: 100,
    step: 5,
    defaultValue: 75,
    aliases: ["firing_rate", "burner_pct", "cooklineFiringPct"],
  },
  {
    key: "rush_orders_per_hr",
    label: "Rush Ticket Rate",
    unit: "ord/h",
    min: 10,
    max: 240,
    step: 5,
    defaultValue: 95,
    aliases: ["orders_per_hr", "ticket_rate", "rushOrdersPerHr"],
  },
  {
    key: "walkin_door_duty_pct",
    label: "Walk-In Door Open Duty",
    unit: "%",
    min: 0,
    max: 45,
    step: 1,
    defaultValue: 12,
    aliases: ["door_open_pct", "walkin_duty", "walkinDoorDutyPct"],
  },
  {
    key: "playback_speed",
    label: "Playback Speed",
    unit: "x",
    min: 0.25,
    max: 16.0,
    step: 0.25,
    defaultValue: 1.0,
    aliases: ["speed", "time_scale", "playbackSpeed"],
  },
  {
    key: "fuel_mode",
    label: "Cookline Fuel (0=Gas, 1=Induction)",
    unit: "mode",
    min: 0,
    max: 1,
    step: 1,
    defaultValue: 0,
    aliases: ["fuel_swap", "is_induction", "cookline_fuel"],
  },
  {
    key: "climate_preset",
    label: "Climate / Altitude (0=Sea, 1=Denver, 2=Phoenix)",
    unit: "preset",
    min: 0,
    max: 2,
    step: 1,
    defaultValue: 0,
    aliases: ["climate", "altitude_preset", "site_climate"],
  },
  {
    key: "mua_crossdraft_pct",
    label: "MUA Cross-Draft Disturbance",
    unit: "%",
    min: 0,
    max: 40,
    step: 2,
    defaultValue: 8,
    aliases: ["crossdraft_pct", "mua_draft", "makeup_air_draft"],
  },
  {
    key: "crew_headcount",
    label: "Active Crew Headcount",
    unit: "chefs",
    min: 1,
    max: 6,
    step: 1,
    defaultValue: 3,
    aliases: ["crew_count", "staff_count", "brigade_size"],
  },
  {
    key: "pan_depth_in",
    label: "Hotel Pan Depth",
    unit: "in",
    min: 2,
    max: 4,
    step: 2,
    defaultValue: 4,
    aliases: ["hotel_pan_depth_in", "pan_depth"],
  },
  {
    key: "walkin_stagger_mode",
    label: "Walk-In T-1/T-0 Stagger",
    unit: "mode",
    min: 0,
    max: 1,
    step: 1,
    defaultValue: 0,
    aliases: ["stagger_t1_t0", "walkin_stagger"],
  },
  {
    key: "walkin_hot_pans",
    label: "Hot Walk-In Pans Loaded",
    unit: "pans",
    min: 4,
    max: 36,
    step: 1,
    defaultValue: 25,
    aliases: ["hot_pans_count", "pan_count"],
  },
] as const;

export type ParamListener = (key: CanonicalParamKey, value: number, all: Readonly<Record<CanonicalParamKey, number>>) => void;

export class ParamBus {
  private readonly specByKey: Map<CanonicalParamKey, ParamSpec>;
  private readonly aliasMap: Map<string, CanonicalParamKey>;
  private readonly values: Record<CanonicalParamKey, number>;
  private readonly listeners: Set<ParamListener>;

  constructor(initialOverrides?: Partial<Record<CanonicalParamKey, number>>) {
    this.specByKey = new Map();
    this.aliasMap = new Map();
    this.listeners = new Set();

    const vals = {} as Record<CanonicalParamKey, number>;
    for (const spec of STUDIO_PARAM_SPECS) {
      this.specByKey.set(spec.key, spec);
      this.aliasMap.set(spec.key, spec.key);
      for (const alias of spec.aliases) {
        this.aliasMap.set(alias, spec.key);
      }
      const override = initialOverrides?.[spec.key];
      vals[spec.key] = this.clamp(spec, override ?? spec.defaultValue);
    }
    this.values = vals;
  }

  resolveKey(name: string): CanonicalParamKey | null {
    return this.aliasMap.get(name) ?? null;
  }

  getSpec(name: string): ParamSpec | null {
    const key = this.resolveKey(name);
    return key ? (this.specByKey.get(key) ?? null) : null;
  }

  get(name: string): number {
    const key = this.resolveKey(name);
    if (!key) {
      throw new Error(`ParamBus: unknown parameter or alias "${name}"`);
    }
    return this.values[key];
  }

  set(name: string, rawValue: number): number {
    const key = this.resolveKey(name);
    if (!key) {
      throw new Error(`ParamBus: unknown parameter or alias "${name}"`);
    }
    const spec = this.specByKey.get(key);
    if (!spec) {
      throw new Error(`ParamBus: missing spec for "${key}"`);
    }
    const clamped = this.clamp(spec, rawValue);
    if (clamped !== this.values[key]) {
      this.values[key] = clamped;
      const snap = this.snapshot();
      for (const listener of this.listeners) {
        listener(key, clamped, snap);
      }
    }
    return clamped;
  }

  applyBatch(patch: Record<string, number>): void {
    for (const [k, v] of Object.entries(patch)) {
      if (this.resolveKey(k)) {
        this.set(k, v);
      }
    }
  }

  resetDefaults(overrides?: Partial<Record<CanonicalParamKey, number>>): void {
    for (const spec of STUDIO_PARAM_SPECS) {
      this.set(spec.key, overrides?.[spec.key] ?? spec.defaultValue);
    }
  }

  snapshot(): Readonly<Record<CanonicalParamKey, number>> {
    return { ...this.values };
  }

  subscribe(listener: ParamListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private clamp(spec: ParamSpec, v: number): number {
    if (!Number.isFinite(v)) {
      return spec.defaultValue;
    }
    const bounded = Math.max(spec.min, Math.min(spec.max, v));
    const steps = Math.round((bounded - spec.min) / spec.step);
    const snapped = spec.min + steps * spec.step;
    return Number(Math.max(spec.min, Math.min(spec.max, snapped)).toFixed(6));
  }
}
