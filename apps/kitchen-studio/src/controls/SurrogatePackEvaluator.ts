/**
 * Browser illustration of walk-in peak air and load (`KM7.1` / `KM10.9`).
 *
 * Uses pure `BigInt` checked-integer multilinear interpolation over the canonical
 * 5D Wave-1 Walk-In Stage-1 BTU Wall rectilinear lattice (`6 x 4 x 4 x 3 x 4` domain):
 *   x0: hot_pans_count         in [1, 30]
 *   x1: pan_depth_tenths_in    in [20, 40] (2.0" .. 4.0")
 *   x2: prechill_temp_decidegf in [900, 1650] (90.0°F .. 165.0°F)
 *   x3: door_open_min_per_hr   in [2, 18]
 *   x4: evap_capacity_btu_hr   in [9000, 18000]
 *
 * These local formulas have no cooling trajectory or calibration data.
 * Only the shared Rust engine supplies event times and model widths.
 */

export const SURROGATE_SCHEMA_ID = "fldt.physics.surrogate_pack.v1" as const;
export const FDA_BOX_AIR_MAX_DECIDEGF = 410; // 41.0 °F
export const FDA_STAGE1_MAX_MIN = 120; // 135°F -> 70°F <= 2h

export interface WalkInSurrogateQuery {
  readonly hot_pans_count: number;
  readonly pan_depth_tenths_in: number;
  readonly prechill_temp_decidegf: number;
  readonly door_open_min_per_hr: number;
  readonly evap_capacity_btu_hr: number;
  readonly staggered_t1_t0: boolean;
}

export interface WalkInSurrogateResult {
  readonly schema_id: typeof SURROGATE_SCHEMA_ID;
  readonly decision: "use_surrogate" | "partial" | "illustration" | "escalate";
  readonly in_validity_domain: boolean;
  readonly escalate_reason: string | null;
  readonly wave: Omit<WalkInSurrogateQuery, "staggered_t1_t0"> | null;
  readonly peak_box_air_decidegf: number | null;
  readonly stage1_135_to_70_min: number | null;
  readonly stage2_70_to_41_min: number | null;
  readonly peak_stage1_load_btu_hr: number | null;
  readonly half_width_box_air_decidegf: number | null;
  readonly half_width_stage1_min: number | null;
  /** Individual model cutoffs for one load. No schedule or compliance claim. */
  readonly fda_box_air_pass: boolean | null;
  readonly fda_stage1_pass: boolean | null;
  readonly effective_wave_pans: number | null;
}

export function unavailableWalkIn(reason: string): WalkInSurrogateResult {
  return {
    schema_id: SURROGATE_SCHEMA_ID, decision: "escalate", in_validity_domain: false,
    escalate_reason: reason, wave: null, effective_wave_pans: null,
    peak_box_air_decidegf: null, peak_stage1_load_btu_hr: null,
    stage1_135_to_70_min: null, stage2_70_to_41_min: null,
    half_width_box_air_decidegf: null, half_width_stage1_min: null,
    fda_box_air_pass: null, fda_stage1_pass: null,
  };
}

const DOMAIN_MIN = [1n, 20n, 900n, 2n, 9000n] as const;
const DOMAIN_MAX = [30n, 40n, 1650n, 18n, 18000n] as const;

const AXES: readonly (readonly bigint[])[] = [
  [1n, 6n, 12n, 18n, 24n, 30n],
  [20n, 26n, 33n, 40n],
  [900n, 1150n, 1400n, 1650n],
  [2n, 10n, 18n],
  [9000n, 12000n, 15000n, 18000n],
];

const Q32_SHIFT = 32n;
const Q32_ONE = 1n << Q32_SHIFT;

/** Exact round-half-to-even integer division `numer / denom` for `denom > 0n` (zero floats). */
export function roundHalfToEvenDiv(numer: bigint, denom: bigint): bigint {
  const neg = numer < 0n;
  const mag = neg ? -numer : numer;
  const q = mag / denom;
  const rem = mag % denom;
  const twiceRem = rem * 2n;
  const roundUp = twiceRem > denom || (twiceRem === denom && (q & 1n) === 1n);
  const rounded = roundUp ? q + 1n : q;
  return neg ? -rounded : rounded;
}

/** Local peak and load illustration at a grid knot. */
function knotValueInteger(x: readonly bigint[]): readonly [bigint, bigint] {
  const pans = x[0]!;
  const depthTenths = x[1]!; // 20..40 (2.0" .. 4.0")
  const entryDecidegF = x[2]!; // 900..1650 (90°F .. 165°F)
  const doorMinHr = x[3]!; // 2..18 min/hr
  const evapBtuHr = x[4]!; // 9000..18000 Btu/hr

  // Per-pan instantaneous Stage-1 load scales with temp delta above 38 F and shallow-pan Biot coupling:
  const deltaF = entryDecidegF > 380n ? entryDecidegF - 380n : 0n; // decideg F
  // Shallow 2" pans have higher UA per kg but half the total mass -> ~0.64x peak sensible load per pan vs 4"
  const depthLoadNum = 44n + (depthTenths * 14n) / 10n; // 20 -> 72, 40 -> 100
  const perPanBtuHr = (deltaF * depthLoadNum * 58n) / 10000n;
  const doorLoadBtuHr = doorMinHr * 185n;
  const wallLoadBtuHr = 1250n;
  const peakLoadBtuHr = pans * perPanBtuHr + doorLoadBtuHr + wallLoadBtuHr;

  // Peak box air in DecidegF (base thermostat 375 DecidegF = 37.5 F):
  // Proportional rise under load + sharp BTU-wall excursion whenever peakLoad > evapBtuHr
  const utilRise = (peakLoadBtuHr * 28n) / evapBtuHr;
  const wallDeficit = peakLoadBtuHr > evapBtuHr ? peakLoadBtuHr - evapBtuHr : 0n;
  const wallSpike = (wallDeficit * 115n) / 10000n;
  const peakBoxDecidegF = 375n + utilRise + wallSpike;

  return [peakBoxDecidegF, peakLoadBtuHr];
}

/** Exact-integer 5D multilinear interpolation (`2^5 = 32` cell corners, zero floats). */
function evaluateRectilinearBigInt(x: readonly bigint[]): readonly [bigint, bigint] {
  const loIdx: number[] = [];
  const hiIdx: number[] = [];
  const tQ32: bigint[] = [];

  for (let d = 0; d < 5; d += 1) {
    const ax = AXES[d]!;
    const v = x[d]!;
    let idx = 0;
    while (idx + 1 < ax.length - 1 && v > ax[idx + 1]!) {
      idx += 1;
    }
    const x0 = ax[idx]!;
    const x1 = ax[idx + 1]!;
    loIdx.push(idx);
    hiIdx.push(idx + 1);
    const span = x1 - x0;
    const t = span === 0n ? 0n : roundHalfToEvenDiv((v - x0) * Q32_ONE, span);
    tQ32.push(t);
  }

  let acc0 = 0n;
  let acc1 = 0n;

  for (let mask = 0; mask < 32; mask += 1) {
    let wQ32 = Q32_ONE;
    const corner: bigint[] = [];
    for (let d = 0; d < 5; d += 1) {
      const bit = (mask >> d) & 1;
      const ax = AXES[d]!;
      corner.push(ax[bit === 1 ? hiIdx[d]! : loIdx[d]!]!);
      const f = bit === 1 ? tQ32[d]! : Q32_ONE - tQ32[d]!;
      wQ32 = roundHalfToEvenDiv(wQ32 * f, Q32_ONE);
    }
    const vals = knotValueInteger(corner);
    acc0 += wQ32 * vals[0];
    acc1 += wQ32 * vals[1];
  }

  return [
    roundHalfToEvenDiv(acc0, Q32_ONE),
    roundHalfToEvenDiv(acc1, Q32_ONE),
  ];
}

/** Evaluate a single load, keeping entry temperature, traffic and capacity fixed. */
export function evaluateWalkInSurrogatePack(query: WalkInSurrogateQuery): WalkInSurrogateResult {
  const effectiveWavePans = query.staggered_t1_t0
    ? Math.ceil(query.hot_pans_count / 2)
    : Math.round(query.hot_pans_count);

  const vec: readonly bigint[] = [
    BigInt(Math.round(effectiveWavePans)),
    BigInt(Math.round(query.pan_depth_tenths_in)),
    BigInt(Math.round(query.prechill_temp_decidegf)),
    BigInt(Math.round(query.door_open_min_per_hr)),
    BigInt(Math.round(query.evap_capacity_btu_hr)),
  ];

  // Check exact box bounds (fail-closed validity domain)
  const axisNames = [
    "hot_pans_count (1..30)",
    "pan_depth_tenths_in (20..40)",
    "prechill_temp_decidegf (900..1650)",
    "door_open_min_per_hr (2..18)",
    "evap_capacity_btu_hr (9000..18000)",
  ] as const;

  let oodReason: string | null = null;
  for (let d = 0; d < 5; d += 1) {
    if (vec[d]! < DOMAIN_MIN[d]! || vec[d]! > DOMAIN_MAX[d]!) {
      oodReason = `Out-of-hull query on ${axisNames[d]}: value ${vec[d]!.toString()} outside [${DOMAIN_MIN[d]!.toString()}, ${DOMAIN_MAX[d]!.toString()}]`;
      break;
    }
  }
  // The requested load must also fit the domain.
  if (!oodReason && query.hot_pans_count > 30) {
    oodReason = `Requested ${query.hot_pans_count} pans exceeds the 30-pan model limit.`;
  }

  if (oodReason !== null) return unavailableWalkIn(oodReason);
  const [peak, load] = evaluateRectilinearBigInt(vec);
  return {
    ...unavailableWalkIn("Local illustration has no calibrated intervals or crossing times."),
    decision: "illustration",
    in_validity_domain: true,
    wave: {
      hot_pans_count: effectiveWavePans, pan_depth_tenths_in: Number(vec[1]),
      prechill_temp_decidegf: Number(vec[2]), door_open_min_per_hr: Number(vec[3]),
      evap_capacity_btu_hr: Number(vec[4]),
    },
    peak_box_air_decidegf: Number(peak),
    peak_stage1_load_btu_hr: Number(load),
    effective_wave_pans: effectiveWavePans,
  };
}
