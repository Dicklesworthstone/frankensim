/**
 * Click-free sub-range looping, `[` / `]` / `l` keyboard shortcuts,
 * playhead-preserving A/B swap helpers, and JSON parameter export for
 * `apps/instrument-lab` (bead `frankensim-brass-realism-qbn7x.4`).
 */

export const DEFAULT_LOOP_FADE_SAMPLES = 256;
export const DEFAULT_MIN_LOOP_SEC = 0.05;

export interface LoopRange {
  startSec: number;
  endSec: number;
}

export interface LoopState {
  enabled: boolean;
  range: LoopRange | null;
}

/** Clamp and validate a candidate loop range within `[0, durationSec]`. */
export function clampLoopRange(
  startSec: number,
  endSec: number,
  durationSec: number,
  minSpanSec = DEFAULT_MIN_LOOP_SEC,
): LoopRange | null {
  if (!(durationSec > 0 && Number.isFinite(durationSec))) return null;
  if (!(Number.isFinite(startSec) && Number.isFinite(endSec))) return null;
  const minSpan = Math.min(Math.max(0, minSpanSec), durationSec);
  let a = Math.max(0, Math.min(startSec, durationSec));
  let b = Math.max(0, Math.min(endSec, durationSec));
  if (b < a) [a, b] = [b, a];
  if (b - a < minSpan) {
    if (a + minSpan <= durationSec) b = a + minSpan;
    else {
      b = durationSec;
      a = Math.max(0, durationSec - minSpan);
    }
  }
  return { startSec: a, endSec: b };
}

/** Move loop start to `playheadSec` (the `[` key action). */
export function setLoopStart(
  current: LoopRange | null,
  playheadSec: number,
  durationSec: number,
  minSpanSec = DEFAULT_MIN_LOOP_SEC,
): LoopRange | null {
  if (!(durationSec > 0 && Number.isFinite(durationSec))) return null;
  const start = Math.max(0, Math.min(playheadSec, Math.max(0, durationSec - minSpanSec)));
  const end = current ? Math.max(current.endSec, start + minSpanSec) : durationSec;
  return clampLoopRange(start, end, durationSec, minSpanSec);
}

/** Move loop end to `playheadSec` (the `]` key action). */
export function setLoopEnd(
  current: LoopRange | null,
  playheadSec: number,
  durationSec: number,
  minSpanSec = DEFAULT_MIN_LOOP_SEC,
): LoopRange | null {
  if (!(durationSec > 0 && Number.isFinite(durationSec))) return null;
  const end = Math.max(Math.min(minSpanSec, durationSec), Math.min(playheadSec, durationSec));
  const start = current ? Math.min(current.startSec, end - minSpanSec) : 0;
  return clampLoopRange(start, end, durationSec, minSpanSec);
}

/** Map current `playheadSec` across an A/B clip switch while preserving loop bounds. */
export function preservePlayheadOnSwap(
  playheadSec: number,
  newDurationSec: number,
  loop: LoopState,
): { offsetSec: number; loop: LoopState } {
  if (!(newDurationSec > 0 && Number.isFinite(newDurationSec))) {
    return { offsetSec: 0, loop: { enabled: false, range: null } };
  }
  const clampedRange = loop.range
    ? clampLoopRange(loop.range.startSec, loop.range.endSec, newDurationSec)
    : null;
  let offset = Math.max(0, Math.min(playheadSec, newDurationSec));
  if (loop.enabled && clampedRange) {
    if (offset < clampedRange.startSec || offset >= clampedRange.endSec) {
      offset = clampedRange.startSec;
    }
  } else if (offset >= newDurationSec - 0.01) {
    offset = 0;
  }
  return {
    offsetSec: offset,
    loop: { enabled: loop.enabled && clampedRange !== null, range: clampedRange },
  };
}

/**
 * Copy `[startSample, endSample)` from `src` and apply symmetric linear
 * edge fades (`fadeSamples` on each side, default `256`) so wraparound
 * looping never produces a step discontinuity / audible click.
 */
export function buildCrossfadedLoopSlice(
  src: Float32Array,
  startSample: number,
  endSample: number,
  fadeSamples = DEFAULT_LOOP_FADE_SAMPLES,
): Float32Array<ArrayBuffer> {
  const lo = Math.max(0, Math.min(Math.floor(startSample), src.length));
  const hi = Math.max(lo, Math.min(Math.floor(endSample), src.length));
  const out = new Float32Array(new ArrayBuffer((hi - lo) * Float32Array.BYTES_PER_ELEMENT));
  out.set(src.subarray(lo, hi));
  applyLoopEdgeFade(out, fadeSamples);
  return out;
}

/** In-place symmetric linear edge fade on a loop buffer (`out[0] === 0`, `out[n-1] === 0` when `fade >= 1`). */
export function applyLoopEdgeFade(
  buffer: Float32Array,
  fadeSamples = DEFAULT_LOOP_FADE_SAMPLES,
): void {
  const n = buffer.length;
  if (n === 0 || fadeSamples <= 0) return;
  const fade = Math.min(Math.floor(fadeSamples), Math.floor(n / 2));
  if (fade <= 0) return;
  for (let i = 0; i < fade; i++) {
    const w = i / fade;
    buffer[i] = (buffer[i] ?? 0) * w;
    buffer[n - 1 - i] = (buffer[n - 1 - i] ?? 0) * w;
  }
}

export interface LoopShortcutHandlers {
  onSetStart: () => void;
  onSetEnd: () => void;
  onToggleLoop: () => void;
  /** Optional predicate to ignore keys when another widget holds focus. */
  isActive?: () => boolean;
}

/** Install `[` (set loop start), `]` (set loop end), and `l` (toggle loop) shortcuts. */
export function installLoopKeyboardShortcuts(handlers: LoopShortcutHandlers): () => void {
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.tagName === "SELECT" ||
        target.isContentEditable)
    ) {
      return;
    }
    if (handlers.isActive && !handlers.isActive()) return;
    if (event.key === "[") {
      event.preventDefault();
      handlers.onSetStart();
    } else if (event.key === "]") {
      event.preventDefault();
      handlers.onSetEnd();
    } else if (event.key === "l" || event.key === "L") {
      event.preventDefault();
      handlers.onToggleLoop();
    }
  };
  window.addEventListener("keydown", onKeyDown);
  return () => window.removeEventListener("keydown", onKeyDown);
}

/** Deterministic pretty-printed JSON copy helper for slider/session state. */
export function formatParamsJson(params: Record<string, unknown>): string {
  const sorted: Record<string, unknown> = {};
  for (const key of Object.keys(params).sort()) {
    sorted[key] = params[key];
  }
  return JSON.stringify(sorted, null, 2) + "\n";
}

export async function copyParamsJson(params: Record<string, unknown>): Promise<string> {
  const json = formatParamsJson(params);
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(json);
  }
  return json;
}
