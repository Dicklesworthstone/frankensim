/**
 * Strict deterministic PRNG and fixed-timestep scheduler for FrankenSim Kitchen Studio.
 *
 * Mode P Determinism Law:
 * - Zero non-seeded RNG, zero wall-clock reads, zero legacy animation clocks.
 * - Fixed dt = 1/60 s with maxCatchup = 3 and tab-switch re-anchor (> 0.25 s jump).
 */

export interface SeededPrng {
  /** Next unsigned 32-bit integer in [0, 2^32 - 1]. */
  nextU32(): number;
  /** Next deterministic uniform float in [0, 1). */
  nextUnit(): number;
  /** Next deterministic float in [min, max). */
  nextRange(min: number, max: number): number;
  /** Current internal 32-bit state for reproducibility inspection. */
  state(): number;
}

/**
 * Deterministic 32-bit LCG (Numerical Recipes constants: a = 1664525, c = 1013904223)
 * whitened with xorshift output permutation for clean low-bit distribution.
 */
export function createLcg(seed: number): SeededPrng {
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
    nextRange: (min: number, max: number): number => min + (nextU32() / 4294967296) * (max - min),
    state: (): number => s,
  };
}

/** Deterministic FNV-1a 32-bit hash of a UTF-8/ASCII string for reproducible per-entity seeds. */
export function hashString32(input: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < input.length; i += 1) {
    h ^= input.charCodeAt(i) & 0xff;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

export const STUDIO_DT_SEC = 1 / 60;
export const RUSH_SECONDS = 180;
export const RUSH_TICKS = Math.round(RUSH_SECONDS / STUDIO_DT_SEC);

export interface TickSchedulerOptions {
  /** Fixed simulation timestep in seconds (default 1/60 s). */
  readonly fixedDtSec?: number;
  /** Maximum elapsed host ticks to catch up before applying playback speed (default 3). */
  readonly maxCatchup?: number;
  /** Wall-clock gap threshold in seconds that triggers a tab-switch re-anchor (default 0.25 s). */
  readonly reanchorGapSec?: number;
  /** Optional inclusive last tick. The following step starts a new run. */
  readonly cycleTicks?: number;
}

export interface TickAdvanceResult {
  readonly stepsExecuted: number;
  readonly reanchored: boolean;
  readonly alpha: number;
  readonly simTimeSec: number;
  readonly tickIndex: number;
}

export class TickScheduler {
  readonly fixedDtSec: number;
  readonly maxCatchup: number;
  readonly reanchorGapSec: number;
  private readonly cycleTicks: number;

  private accumulatorSec: number;
  private lastHostTimeMs: number | null;
  private simTimeSecValue: number;
  private tickCount: number;
  private pausedState: boolean;
  private speedScale: number;

  constructor(options: TickSchedulerOptions = {}) {
    this.fixedDtSec = options.fixedDtSec ?? STUDIO_DT_SEC;
    this.cycleTicks = options.cycleTicks ?? Infinity;
    this.maxCatchup = Math.max(1, Math.floor(options.maxCatchup ?? 3));
    this.reanchorGapSec = options.reanchorGapSec ?? 0.25;
    this.accumulatorSec = 0;
    this.lastHostTimeMs = null;
    this.simTimeSecValue = 0;
    this.tickCount = 0;
    this.pausedState = false;
    this.speedScale = 1.0;
  }

  get simTimeSec(): number {
    return this.simTimeSecValue;
  }

  get tickIndex(): number {
    return this.tickCount;
  }

  get paused(): boolean {
    return this.pausedState;
  }

  get speed(): number {
    return this.speedScale;
  }

  setPaused(paused: boolean): void {
    this.pausedState = paused;
    if (!paused) {
      // Force clean re-anchor on resume so paused dwell never floods catchup ticks.
      this.lastHostTimeMs = null;
    }
  }

  setSpeed(speed: number): void {
    if (!Number.isFinite(speed)) {
      return;
    }
    this.speedScale = Math.max(0.1, Math.min(16.0, speed));
  }

  seek(targetTimeSec: number): void {
    if (!Number.isFinite(targetTimeSec)) {
      return;
    }
    this.tickCount = Math.min(this.cycleTicks, Math.round(Math.max(0, targetTimeSec) / this.fixedDtSec));
    this.simTimeSecValue = this.tickCount * this.fixedDtSec;
    this.accumulatorSec = 0;
    this.lastHostTimeMs = null;
  }

  reset(): void {
    this.accumulatorSec = 0;
    this.lastHostTimeMs = null;
    this.simTimeSecValue = 0;
    this.tickCount = 0;
  }

  /**
   * Advance from a host frame timestamp (e.g., requestAnimationFrame `nowMs`).
   * Never calls wall-clock globals internally; callers pass the frame timestamp explicitly.
   */
  advanceHostFrame(
    hostNowMs: number,
    onStep?: (fixedDtSec: number, simTimeSec: number, tickIndex: number) => void,
  ): TickAdvanceResult {
    if (this.lastHostTimeMs === null) {
      this.lastHostTimeMs = hostNowMs;
      return {
        stepsExecuted: 0,
        reanchored: true,
        alpha: this.accumulatorSec / this.fixedDtSec,
        simTimeSec: this.simTimeSecValue,
        tickIndex: this.tickCount,
      };
    }

    const rawDeltaSec = (hostNowMs - this.lastHostTimeMs) / 1000;
    this.lastHostTimeMs = hostNowMs;

    if (!Number.isFinite(rawDeltaSec) || rawDeltaSec < 0 || rawDeltaSec > this.reanchorGapSec) {
      // Tab switch or clock discontinuity: re-anchor cleanly without spiral catchup.
      this.accumulatorSec = 0;
      return {
        stepsExecuted: 0,
        reanchored: true,
        alpha: 0,
        simTimeSec: this.simTimeSecValue,
        tickIndex: this.tickCount,
      };
    }

    if (this.pausedState) {
      return {
        stepsExecuted: 0,
        reanchored: false,
        alpha: this.accumulatorSec / this.fixedDtSec,
        simTimeSec: this.simTimeSecValue,
        tickIndex: this.tickCount,
      };
    }

    return this.advanceElapsed(rawDeltaSec, this.speedScale, onStep);
  }

  /**
   * Pure deterministic advance by an explicit delta in seconds (used by tests & headless steppers).
   */
  advanceFixedDelta(
    deltaSec: number,
    onStep?: (fixedDtSec: number, simTimeSec: number, tickIndex: number) => void,
  ): TickAdvanceResult {
    return this.advanceElapsed(deltaSec, 1, onStep);
  }

  private advanceElapsed(
    deltaSec: number,
    rate: number,
    onStep?: (fixedDtSec: number, simTimeSec: number, tickIndex: number) => void,
  ): TickAdvanceResult {
    if (!Number.isFinite(deltaSec) || deltaSec <= 0) {
      return {
        stepsExecuted: 0,
        reanchored: false,
        alpha: this.accumulatorSec / this.fixedDtSec,
        simTimeSec: this.simTimeSecValue,
        tickIndex: this.tickCount,
      };
    }

    // Cap delayed host time, preserving fractional ticks already earned.
    // At 16× a normal 60 Hz frame owes 16 solver ticks, not three.
    const elapsed = Math.min(deltaSec, this.fixedDtSec * this.maxCatchup);
    this.accumulatorSec += elapsed * rate;
    const maxSteps = Math.ceil(this.maxCatchup * rate);

    let steps = 0;
    while (this.accumulatorSec >= this.fixedDtSec - 1e-12 && steps < maxSteps) {
      this.accumulatorSec = Math.max(0, this.accumulatorSec - this.fixedDtSec);
      this.tickCount = this.tickCount === this.cycleTicks ? 1 : this.tickCount + 1;
      this.simTimeSecValue = this.tickCount * this.fixedDtSec;
      onStep?.(this.fixedDtSec, this.simTimeSecValue, this.tickCount);
      steps += 1;
    }

    return {
      stepsExecuted: steps,
      reanchored: false,
      alpha: Math.min(1, Math.max(0, this.accumulatorSec / this.fixedDtSec)),
      simTimeSec: this.simTimeSecValue,
      tickIndex: this.tickCount,
    };
  }
}
