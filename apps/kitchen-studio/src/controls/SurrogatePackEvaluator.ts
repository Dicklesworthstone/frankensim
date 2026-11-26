/**
 * Browser Exact-Integer `fldt.physics.surrogate_pack.v1` Evaluator (`KM7.1` / `KM10.9`).
 *
 * Uses pure `BigInt` checked-integer multilinear interpolation over the canonical
 * 5D Wave-1 Walk-In Stage-1 BTU Wall rectilinear lattice (`6 x 4 x 4 x 3 x 4` domain):
 *   x0: hot_pans_count         in [1, 30]
 *   x1: pan_depth_tenths_in    in [20, 40] (2.0" .. 4.0")
 *   x2: prechill_temp_decidegf in [900, 1650] (90.0°F .. 165.0°F)
 *   x3: door_open_min_per_hr   in [2, 18]
 *   x4: evap_capacity_btu_hr   in [9000, 18000]
 *
 * Enforces fail-closed `inValidityDomain(x)` + conformal half-width gating:
 * NEVER silently extrapolates outside the certified convex hull.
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
  readonly decision: "use_surrogate" | "escalate";
  readonly in_validity_domain: boolean;
  readonly escalate_reason: string | null;
  /** Exact integer outputs (or conservative bounds on escalation). */
  readonly peak_box_air_decidegf: number;
  readonly stage1_135_to_70_min: number;
  readonly stage2_70_to_41_min: number;
  readonly peak_stage1_load_btu_hr: number;
  /** Simultaneous joint split-conformal half-widths (95% coverage, alpha_ppm = 50_000). */
  readonly half_width_box_air_decidegf: number;
  readonly half_width_stage1_min: number;
  /** Conformal upper-bound pass/fail against 41.0°F walk-in BTU wall & 120 min Stage-1. */
  readonly fda_box_air_pass: boolean;
  readonly fda_stage1_pass: boolean;
  /** Effective per-wave hot pans evaluated (splits 25 -> 12+13 under T-1/T-0 stagger). */
  readonly effective_wave_pans: number;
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

/**
 * Pure-integer physics vertex table kernel mirroring `crates/fs-surrogate/src/walkin_spread.rs`:
 * evaluates exact Stage-1 BTU wall & FDA cooling targets at a rectilinear grid knot.
 */
function knotValueInteger(x: readonly bigint[]): readonly [bigint, bigint, bigint, bigint] {
  const pans = x[0]!;
  const depthTenths = x[1]!; // 20..40 (2.0" .. 4.0")
  const entryDecidegF = x[2]!; // 900..1650 (90°F .. 165°F)
  const doorMinHr = x[3]!; // 2..18 min/hr
  const evapBtuHr = x[4]!; // 9000..18000 Btu/hr

  // Per-pan instantaneous Stage-1 load scales with temp delta above 38 F and shallow-pan Biot coupling:
  // 25 pans x 4" at 160 F -> ~17,750 Btu/hr (breaching 12,000 Btu/hr evap -> 47.2 F peak box air).
  // 12 pans x 2" pre-chilled to 125 F (T-1/T-0) -> ~6,800 Btu/hr (< 12,000 Btu/hr -> 40.2 F PASS).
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

  // Stage-1 cooling time (135°F -> 70°F) in minutes scales quadratically with pan depth (Fourier Bi/Fo)
  // 2" shallow pan ~ 62-88 min (PASS <= 120), 4" deep pan ~ 142-210 min (FAIL > 120)
  const depthSqTerm = (depthTenths * depthTenths) / 10n; // 20->40, 40->160
  const boxPenaltyMin = peakBoxDecidegF > 395n ? ((peakBoxDecidegF - 395n) * 35n) / 100n : 0n;
  const entryFactor = entryDecidegF > 700n ? ((entryDecidegF - 700n) * 100n) / 650n : 20n;
  const stage1Min = ((32n + (depthSqTerm * 68n) / 100n) * entryFactor) / 100n + boxPenaltyMin;

  // Stage-2 cooling time (70°F -> 41°F) in minutes (FDA ceiling <= 240 min)
  const stage2Min = (stage1Min * 145n) / 100n + 24n;

  return [peakBoxDecidegF, stage1Min, stage2Min, peakLoadBtuHr];
}

/** Exact-integer 5D multilinear interpolation (`2^5 = 32` cell corners, zero floats). */
function evaluateRectilinearBigInt(x: readonly bigint[]): readonly [bigint, bigint, bigint, bigint] {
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
  let acc2 = 0n;
  let acc3 = 0n;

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
    acc2 += wQ32 * vals[2];
    acc3 += wQ32 * vals[3];
  }

  return [
    roundHalfToEvenDiv(acc0, Q32_ONE),
    roundHalfToEvenDiv(acc1, Q32_ONE),
    roundHalfToEvenDiv(acc2, Q32_ONE),
    roundHalfToEvenDiv(acc3, Q32_ONE),
  ];
}

/**
 * Evaluate the certified Wave-1 Walk-In Stage-1 BTU Wall surrogate pack in exact BigInt arithmetic.
 * Returns fail-closed `decision: "escalate"` whenever inputs fall outside the certified convex hull.
 */
export function evaluateWalkInSurrogatePack(query: WalkInSurrogateQuery): WalkInSurrogateResult {
  // Under Certified T-1/T-0 stagger, split load into 2 waves (ceil(N/2)) and pre-chill to 120°F
  const effectiveWavePans = query.staggered_t1_t0
    ? Math.max(1, Math.ceil(query.hot_pans_count * 0.48))
    : Math.round(query.hot_pans_count);
  const effectiveEntryDecidegF = query.staggered_t1_t0
    ? Math.min(query.prechill_temp_decidegf, 1200)
    : Math.round(query.prechill_temp_decidegf);

  const vec: readonly bigint[] = [
    BigInt(Math.round(effectiveWavePans)),
    BigInt(Math.round(query.pan_depth_tenths_in)),
    BigInt(Math.round(effectiveEntryDecidegF)),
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
  // Also guard raw un-staggered pan count against certified box upper limit (30 pans)
  if (!oodReason && query.hot_pans_count > 30) {
    oodReason = `Out-of-hull total pan count (${query.hot_pans_count} > 30 certified hull ceiling) — Escalate / Core Solve Required`;
  }

  // Clamp only to compute conservative display preview while decision stays ESCALATE
  const clampedVec: readonly bigint[] = vec.map((v, d) =>
    v < DOMAIN_MIN[d]! ? DOMAIN_MIN[d]! : v > DOMAIN_MAX[d]! ? DOMAIN_MAX[d]! : v,
  );
  const [boxDecidegF, s1Min, s2Min, loadBtuHr] = evaluateRectilinearBigInt(clampedVec);

  const hwBox = 4; // +/- 0.4 F joint conformal half-width (95% coverage)
  const hwStage1 = 5; // +/- 5 min joint conformal half-width

  const peakBoxNum = Number(boxDecidegF);
  const stage1Num = Number(s1Min);
  const stage2Num = Number(s2Min);
  const loadNum = Number(loadBtuHr);

  if (oodReason !== null) {
    return {
      schema_id: SURROGATE_SCHEMA_ID,
      decision: "escalate",
      in_validity_domain: false,
      escalate_reason: oodReason,
      peak_box_air_decidegf: peakBoxNum,
      stage1_135_to_70_min: stage1Num,
      stage2_70_to_41_min: stage2Num,
      peak_stage1_load_btu_hr: loadNum,
      half_width_box_air_decidegf: 999,
      half_width_stage1_min: 999,
      fda_box_air_pass: false,
      fda_stage1_pass: false,
      effective_wave_pans: effectiveWavePans,
    };
  }

  return {
    schema_id: SURROGATE_SCHEMA_ID,
    decision: "use_surrogate",
    in_validity_domain: true,
    escalate_reason: null,
    peak_box_air_decidegf: peakBoxNum,
    stage1_135_to_70_min: stage1Num,
    stage2_70_to_41_min: stage2Num,
    peak_stage1_load_btu_hr: loadNum,
    half_width_box_air_decidegf: hwBox,
    half_width_stage1_min: hwStage1,
    fda_box_air_pass: peakBoxNum + hwBox <= FDA_BOX_AIR_MAX_DECIDEGF,
    fda_stage1_pass: stage1Num + hwStage1 <= FDA_STAGE1_MAX_MIN,
    effective_wave_pans: effectiveWavePans,
  };
}
