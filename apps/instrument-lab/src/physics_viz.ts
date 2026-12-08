/**
 * Real-waveform physics visualizations for `apps/instrument-lab`
 * (bead `frankensim-brass-realism-qbn7x.4`).
 *
 * Every curve rendered here comes strictly from actual simulated or recorded
 * PCM samples and measured f0(t) trajectories — zero synthetic harmonics or
 * fitted envelopes.
 *
 * Two complementary views adapted from `benwaffle/instrument-sim` (`index.html`):
 *   1. Self-occluding receding waveform ridges (`destination-out` offscreen
 *      canvas per voice so newer cycles hide only that voice's own history),
 *      paired with a dimensionless shock/steepening index
 *      `max(|dp/dt|) / (2π f0 · p_rms)` (`= sqrt(2) ≈ 1.414` for a pure sine,
 *      climbing sharply as brass nonlinear N-wave steepening develops).
 *   2. Exaggerated pitch-microstructure ribbon splitting moving-average steady
 *      pitch from clamped (`±clampSemi`), amplified (`3×`) instantaneous
 *      deviation, revealing emergent lip-bore lock-in, onset sag, and vibrato.
 */

export interface PeriodSlice {
  /** Time of the slice anchor in seconds. */
  timeSec: number;
  /** Resampled waveform over `cycles` nominal periods (`length === points + 1`). */
  waveform: Float32Array;
  /** Peak absolute amplitude [Pa or normalized] inside the extracted window. */
  peak: number;
  /** RMS amplitude inside the extracted window. */
  rms: number;
  /**
   * Dimensionless waveform steepening ratio `max(|dp/dt|) / (2π f0 · rms)`.
   * Pure sinusoid -> `sqrt(2) ≈ 1.4142`; brassy shock/N-wave -> `>> 2`.
   * Zero when the window is silent (`rms <= 1e-12`).
   */
  steepeningIndex: number;
}

export interface ExtractSliceOptions {
  /** Seconds between consecutive ridge slices (default `0.1`). */
  stepSec?: number;
  /** Nominal periods per displayed slice (default `2`). */
  cycles?: number;
  /** Intervals across each slice; output has `points + 1` samples (default `160`). */
  points?: number;
  /** Optional start/end times in seconds (defaults to full clip). */
  startSec?: number;
  endSec?: number;
  /** Minimum RMS required to compute a non-zero steepening index. */
  silenceRms?: number;
}

export interface PitchMicrostructure {
  /** Sample timestamps [s]. */
  timesSec: Float64Array;
  /** Raw pitch in MIDI semitones (`69 + 12 log2(f / 440)`), `NaN` when unvoiced. */
  rawSemi: Float64Array;
  /** Centered moving-average steady pitch [semitones], `NaN` when unvoiced. */
  steadySemi: Float64Array;
  /** Clamped instantaneous deviation `clamp(raw - steady, -clampSemi, +clampSemi)`. */
  wiggleSemi: Float64Array;
  /** Display pitch `steady + amplify * wiggle` [semitones]. */
  displaySemi: Float64Array;
}

export interface RidgeVoice {
  label: string;
  color: string;
  slices: readonly PeriodSlice[];
  /** Normalization peak across the voice (computed automatically if omitted). */
  peakScale?: number;
  muted?: boolean;
  badge?: string;
}

export interface RidgeRenderOptions {
  /** Seconds of history receding behind `nowSec` (default `3.0`). */
  spanSec?: number;
  /** Degrees from vertical that history leans (`+` right, default `30`). */
  angleDeg?: number;
  /** Vertical lane spacing in voice units (`1` = isolated, `< 1` = overlap, default `0.42`). */
  spacing?: number;
  /** Top offset in CSS pixels reserved for a header or pitch ribbon (default `0`). */
  topOffsetPx?: number;
  /** Background colour (default `#0d0b16`). */
  background?: string;
  /** Device pixel ratio applied to both canvases (default `1`). */
  dpr?: number;
}

export interface PitchRibbonVoice {
  label: string;
  color: string;
  track: PitchMicrostructure;
  /** Optional RMS loudness aligned with `track.timesSec` (normalized `0..1`). */
  loudness?: ArrayLike<number>;
  muted?: boolean;
}

export interface PitchRibbonOptions {
  behindSec?: number;
  aheadSec?: number;
  barTimesSec?: readonly number[];
  leftPx?: number;
  rightPx?: number;
  topPx?: number;
  bottomPx?: number;
  lowSemi?: number;
  highSemi?: number;
}

function clamp01(x: number): number {
  return x <= 0 ? 0 : x >= 1 ? 1 : x;
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function linearAt(samples: ArrayLike<number>, pos: number): number {
  const n = samples.length;
  if (n === 0) return 0;
  if (pos <= 0) return samples[0] ?? 0;
  if (pos >= n - 1) return samples[n - 1] ?? 0;
  const i = Math.floor(pos);
  const f = pos - i;
  const a = samples[i] ?? 0;
  const b = samples[i + 1] ?? a;
  return a + (b - a) * f;
}

/** Find fractional index of a positive-going zero crossing nearest `center` within `±halfSearch`. */
function findRisingZeroCrossing(
  samples: ArrayLike<number>,
  center: number,
  halfSearch: number,
): number {
  const n = samples.length;
  if (n < 2) return center;
  const lo = Math.max(0, Math.floor(center - halfSearch));
  const hi = Math.min(n - 2, Math.ceil(center + halfSearch));
  let best = center;
  let bestDist = Infinity;
  for (let i = lo; i <= hi; i++) {
    const a = samples[i] ?? 0;
    const b = samples[i + 1] ?? 0;
    if (a <= 0 && b > 0) {
      const denom = b - a;
      const frac = denom > 0 ? -a / denom : 0;
      const cross = i + frac;
      const dist = Math.abs(cross - center);
      if (dist < bestDist) {
        bestDist = dist;
        best = cross;
      }
    }
  }
  return best;
}

/**
 * Extract period-locked waveform slices from actual PCM samples.
 * `f0AtTime` may be a constant positive frequency [Hz] or a callback returning
 * measured local `f0` [Hz] (non-finite / `<= 0` falls back to silent slice).
 */
export function extractPeriodSlices(
  samples: ArrayLike<number>,
  sampleRate: number,
  f0AtTime: number | ((timeSec: number) => number),
  opts: ExtractSliceOptions = {},
): PeriodSlice[] {
  if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
    throw new RangeError(`sampleRate must be positive finite, got ${sampleRate}`);
  }
  const stepSec = opts.stepSec ?? 0.1;
  const cycles = opts.cycles ?? 2;
  const points = opts.points ?? 160;
  const silenceRms = opts.silenceRms ?? 1e-12;
  if (!(stepSec > 0 && Number.isFinite(stepSec))) {
    throw new RangeError(`stepSec must be positive finite, got ${stepSec}`);
  }
  if (!(cycles > 0 && Number.isFinite(cycles))) {
    throw new RangeError(`cycles must be positive finite, got ${cycles}`);
  }
  if (!Number.isInteger(points) || points < 8) {
    throw new RangeError(`points must be an integer >= 8, got ${points}`);
  }
  const durationSec = samples.length / sampleRate;
  const startSec = Math.max(0, opts.startSec ?? 0);
  const endSec = Math.min(durationSec, opts.endSec ?? durationSec);
  const f0Fn = typeof f0AtTime === "function" ? f0AtTime : () => f0AtTime;

  const slices: PeriodSlice[] = [];
  if (endSec < startSec) return slices;
  const maxStep = Math.floor((endSec - startSec + 1e-12) / stepSec);
  for (let step = 0; step <= maxStep; step++) {
    const t = startSec + step * stepSec;
    const wf = new Float32Array(points + 1);
    const f0 = f0Fn(t);
    if (!(f0 > 0 && Number.isFinite(f0))) {
      slices.push({ timeSec: t, waveform: wf, peak: 0, rms: 0, steepeningIndex: 0 });
      continue;
    }
    const periodSamples = sampleRate / f0;
    const spanSamples = periodSamples * cycles;
    const anchor = findRisingZeroCrossing(samples, t * sampleRate, 0.55 * periodSamples);
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i <= points; i++) {
      const v = linearAt(samples, anchor + (i / points) * spanSamples);
      wf[i] = v;
      const av = Math.abs(v);
      if (av > peak) peak = av;
      if (i < points) sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / points);
    let steepeningIndex = 0;
    if (rms > silenceRms) {
      // Measure true sample-domain max |dp/dt| across the extracted span (avoids resampling smoothing).
      const i0 = Math.max(0, Math.floor(anchor));
      const i1 = Math.min(samples.length - 2, Math.ceil(anchor + spanSamples));
      let maxDiff = 0;
      for (let i = i0; i <= i1; i++) {
        const d = Math.abs((samples[i + 1] ?? 0) - (samples[i] ?? 0));
        if (d > maxDiff) maxDiff = d;
      }
      const maxSlope = maxDiff * sampleRate;
      const omega = 2 * Math.PI * f0;
      steepeningIndex = maxSlope / (omega * rms);
    }
    slices.push({ timeSec: t, waveform: wf, peak, rms, steepeningIndex });
  }
  return slices;
}

/**
 * Estimate local fundamental frequency [Hz] from real PCM via normalized
 * autocorrelation over `[minHz, maxHz]`. Returns `NaN` on silent/aperiodic windows.
 */
export function estimateLocalF0Hz(
  samples: ArrayLike<number>,
  sampleRate: number,
  centerSec: number,
  minHz = 45,
  maxHz = 1600,
): number {
  if (!(sampleRate > 0 && minHz > 0 && maxHz > minHz)) return Number.NaN;
  const lagMin = Math.max(2, Math.floor(sampleRate / maxHz));
  const lagMax = Math.ceil(sampleRate / minHz);
  const win = lagMax;
  const start = Math.max(0, Math.min(Math.floor(centerSec * sampleRate) - Math.floor(win / 2), samples.length - win - lagMax));
  if (start < 0 || start + win + lagMax > samples.length) return Number.NaN;
  let mean = 0;
  for (let i = 0; i < win; i++) mean += samples[start + i] ?? 0;
  mean /= win;
  let e0 = 0;
  for (let i = 0; i < win; i++) {
    const d = (samples[start + i] ?? 0) - mean;
    e0 += d * d;
  }
  if (e0 <= 1e-18) return Number.NaN;
  // Step by 2 samples on large windows (> 1000) to keep browser interaction instantaneous.
  const stride = win > 1000 ? 2 : 1;
  const corrs = new Float32Array(lagMax - lagMin + 1);
  let maxCorr = 0;
  for (let lag = lagMin; lag <= lagMax; lag++) {
    let num = 0;
    let e1 = 0;
    let eRef = 0;
    for (let i = 0; i < win; i += stride) {
      const a = (samples[start + i] ?? 0) - mean;
      const b = (samples[start + i + lag] ?? 0) - mean;
      num += a * b;
      eRef += a * a;
      e1 += b * b;
    }
    const denom = Math.sqrt(eRef * e1);
    const corr = denom > 0 ? num / denom : 0;
    corrs[lag - lagMin] = corr;
    if (corr > maxCorr) maxCorr = corr;
  }
  if (maxCorr < 0.35) return Number.NaN;
  // Pick the first local peak >= 0.92 * maxCorr to avoid octave-down subharmonic locking.
  const thresh = 0.92 * maxCorr;
  for (let k = 1; k + 1 < corrs.length; k++) {
    const c = corrs[k]!;
    if (c >= thresh && c >= corrs[k - 1]! && c >= corrs[k + 1]!) {
      return sampleRate / (lagMin + k);
    }
  }
  for (let k = 0; k < corrs.length; k++) {
    if (corrs[k]! >= maxCorr - 1e-9) return sampleRate / (lagMin + k);
  }
  return Number.NaN;
}

/** Convert frequency [Hz] to MIDI semitones (`A4 = 440 Hz -> 69`), or `NaN`. */
export function hzToSemitones(hz: number): number {
  return hz > 0 && Number.isFinite(hz) ? 69 + 12 * Math.log2(hz / 440) : Number.NaN;
}

/**
 * Decompose an instantaneous frequency trace `(timesSec, freqsHz)` into its
 * slow moving-average steady pitch and clamped, amplified microstructure wiggle
 * (`clamp(raw - steady, ±clampSemi) * amplify`).
 */
export function decomposePitchMicrostructure(
  timesSec: ArrayLike<number>,
  freqsHz: ArrayLike<number>,
  windowSec = 1 / 4.9,
  clampSemi = 0.4,
  amplify = 3.0,
): PitchMicrostructure {
  const n = Math.min(timesSec.length, freqsHz.length);
  const outTimes = new Float64Array(n);
  const raw = new Float64Array(n);
  const steady = new Float64Array(n);
  const wiggle = new Float64Array(n);
  const display = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    outTimes[i] = timesSec[i] ?? 0;
    raw[i] = hzToSemitones(freqsHz[i] ?? Number.NaN);
  }
  const half = Math.max(0, 0.5 * windowSec);
  let lo = 0;
  let hi = 0;
  for (let i = 0; i < n; i++) {
    const ti = outTimes[i] ?? 0;
    const ri = raw[i] ?? Number.NaN;
    if (!Number.isFinite(ri)) {
      steady[i] = Number.NaN;
      wiggle[i] = Number.NaN;
      display[i] = Number.NaN;
      continue;
    }
    if (hi < i) hi = i;
    while (lo < i && (outTimes[lo] ?? 0) < ti - half) lo++;
    while (hi + 1 < n && (outTimes[hi + 1] ?? 0) <= ti + half) hi++;
    let sum = 0;
    let count = 0;
    for (let j = lo; j <= hi; j++) {
      const rj = raw[j] ?? Number.NaN;
      if (Number.isFinite(rj)) {
        sum += rj;
        count++;
      }
    }
    const mean = count > 0 ? sum / count : ri;
    const dev = clamp(ri - mean, -clampSemi, clampSemi);
    steady[i] = mean;
    wiggle[i] = dev;
    display[i] = mean + amplify * dev;
  }
  return { timesSec: outTimes, rawSemi: raw, steadySemi: steady, wiggleSemi: wiggle, displaySemi: display };
}

/**
 * Render self-occluding receding waveform ridges across `voices`.
 * Uses `offscreen` with `globalCompositeOperation = "destination-out"` so each
 * voice hides only its own older history and never obscures adjacent voices.
 */
export function renderWaveformRidges(
  ctx: CanvasRenderingContext2D,
  offscreen: HTMLCanvasElement,
  widthCss: number,
  heightCss: number,
  voices: readonly RidgeVoice[],
  nowSec: number,
  opts: RidgeRenderOptions = {},
): void {
  const spanSec = opts.spanSec ?? 3.0;
  const leanRad = ((opts.angleDeg ?? 30) * Math.PI) / 180;
  const spacing = opts.spacing ?? 0.42;
  const topOffset = opts.topOffsetPx ?? 0;
  const background = opts.background ?? "#0d0b16";
  const dpr = opts.dpr ?? 1;
  if (!(spanSec > 0 && widthCss > 0 && heightCss > topOffset && dpr > 0)) return;

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = background;
  ctx.fillRect(0, topOffset, widthCss, heightCss - topOffset);

  const rows = voices.length;
  if (rows === 0) {
    ctx.restore();
    return;
  }
  const layerCtx = offscreen.getContext("2d");
  if (!layerCtx) {
    ctx.restore();
    return;
  }
  const targetW = Math.max(1, Math.round(widthCss * dpr));
  const targetH = Math.max(1, Math.round(heightCss * dpr));
  if (offscreen.width !== targetW || offscreen.height !== targetH) {
    offscreen.width = targetW;
    offscreen.height = targetH;
  }

  const unit = Math.max(8, (heightCss - topOffset - 22) / ((rows - 1) * spacing + 1.6));
  const reach = unit * 0.75;
  const tall = unit * 0.66;
  const frontOf = (v: number): number =>
    heightCss - 14 - unit * 0.36 - (rows - 1 - v) * unit * spacing;
  const slide = reach * Math.sin(leanRad);
  const climb = reach * Math.cos(leanRad);
  const left = Math.max(92, widthCss * 0.14) + Math.max(0, -slide);
  const right = widthCss - Math.max(14, widthCss * 0.04) - Math.max(0, slide);
  const laneWidth = Math.max(16, right - left);

  for (let v = 0; v < rows; v++) {
    const voice = voices[v]!;
    if (voice.muted) continue;
    let peakScale = voice.peakScale ?? 0;
    if (!(peakScale > 0)) {
      for (const s of voice.slices) if (s.peak > peakScale) peakScale = s.peak;
    }
    if (!(peakScale > 0)) peakScale = 1;

    layerCtx.setTransform(1, 0, 0, 1, 0, 0);
    layerCtx.clearRect(0, 0, targetW, targetH);
    layerCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    layerCtx.lineJoin = "round";

    const front = frontOf(v);
    const minT = nowSec - spanSec;
    // Slices are assumed ascending by `timeSec`; draw oldest -> newest.
    let newestIdx = -1;
    for (let i = 0; i < voice.slices.length; i++) {
      const s = voice.slices[i]!;
      if (s.timeSec >= minT && s.timeSec <= nowSec) newestIdx = i;
    }
    for (let i = 0; i <= newestIdx; i++) {
      const s = voice.slices[i]!;
      if (s.timeSec < minT) continue;
      const age = nowSec - s.timeSec;
      const depth = clamp01(age / spanSec);
      const base = front - depth * climb;
      const x0 = left + depth * slide;
      const wf = s.waveform;
      const pts = wf.length - 1;
      if (pts < 1) continue;

      const trace = (): void => {
        layerCtx.beginPath();
        for (let k = 0; k <= pts; k++) {
          const x = x0 + (k / pts) * laneWidth;
          const y = base - ((wf[k] ?? 0) / peakScale) * tall;
          if (k === 0) layerCtx.moveTo(x, y);
          else layerCtx.lineTo(x, y);
        }
      };

      trace();
      layerCtx.lineTo(x0 + laneWidth, heightCss);
      layerCtx.lineTo(x0, heightCss);
      layerCtx.closePath();
      layerCtx.globalCompositeOperation = "destination-out";
      layerCtx.globalAlpha = 1;
      layerCtx.fill();

      layerCtx.globalCompositeOperation = "source-over";
      trace();
      const isFront = i === newestIdx;
      const sounding = 0.5 + 0.5 * clamp01((s.peak / peakScale) * 4);
      layerCtx.strokeStyle = voice.color;
      layerCtx.globalAlpha = isFront ? sounding : sounding * (0.22 + 0.5 * (1 - depth) ** 1.8);
      layerCtx.lineWidth = isFront ? 2.2 : 1.0;
      layerCtx.stroke();
    }
    ctx.drawImage(offscreen, 0, 0, widthCss, heightCss);
  }

  ctx.font = '600 10px "JetBrains Mono", ui-monospace, Menlo, monospace';
  for (let v = 0; v < rows; v++) {
    const voice = voices[v]!;
    const front = frontOf(v);
    ctx.globalAlpha = voice.muted ? 0.35 : 1;
    ctx.fillStyle = voice.color;
    ctx.fillText(voice.label.toUpperCase(), 12, front + 3);
    if (voice.badge && !voice.muted) {
      ctx.globalAlpha = 0.72;
      ctx.fillText(voice.badge, 12, front + 16);
    }
  }
  ctx.restore();
}

/**
 * Render an exaggerated pitch-microstructure ribbon aligned to a fixed playhead.
 */
export function renderPitchRibbon(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  voices: readonly PitchRibbonVoice[],
  nowSec: number,
  opts: PitchRibbonOptions = {},
): void {
  const behind = opts.behindSec ?? 3.5;
  const ahead = opts.aheadSec ?? 6.5;
  const left = opts.leftPx ?? Math.max(92, widthCss * 0.14);
  const right = opts.rightPx ?? widthCss - Math.max(14, widthCss * 0.04);
  const top = opts.topPx ?? 6;
  const bottom = opts.bottomPx ?? heightCss - 6;

  let lo = opts.lowSemi ?? Infinity;
  let hi = opts.highSemi ?? -Infinity;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    for (const v of voices) {
      const disp = v.track.displaySemi;
      for (let i = 0; i < disp.length; i++) {
        const p = disp[i] ?? Number.NaN;
        if (Number.isFinite(p)) {
          if (p < lo) lo = p;
          if (p > hi) hi = p;
        }
      }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
  }
  if (hi - lo < 2) {
    const mid = 0.5 * (lo + hi);
    lo = mid - 1;
    hi = mid + 1;
  }
  if (!(behind + ahead > 0 && right > left && bottom > top)) return;

  const perSec = (right - left) / (behind + ahead);
  const nowX = left + behind * perSec;
  const perSemi = Math.max(1e-3, (bottom - top - 20) / (hi - lo));
  const yOf = (semi: number): number => bottom - 8 - (semi - lo) * perSemi;
  const fadeAt = (t: number): number =>
    clamp01(t < nowSec ? 1 - (nowSec - t) / behind : 1 - (t - nowSec) / ahead);

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();

  if (opts.barTimesSec) {
    ctx.font = '10px "JetBrains Mono", ui-monospace, Menlo, monospace';
    for (let b = 0; b < opts.barTimesSec.length; b++) {
      const bt = opts.barTimesSec[b]!;
      const x = Math.round(nowX + (bt - nowSec) * perSec);
      if (x < left || x > right) continue;
      ctx.globalAlpha = fadeAt(bt);
      ctx.fillStyle = "rgba(255,255,255,0.12)";
      ctx.fillRect(x, top + 12, 1, bottom - top - 12);
      ctx.fillStyle = "rgba(255,255,255,0.45)";
      ctx.fillText(String(b + 1), x + 4, top + 9);
    }
  }

  ctx.lineCap = "round";
  for (let vi = voices.length - 1; vi >= 0; vi--) {
    const voice = voices[vi]!;
    const { timesSec, displaySemi } = voice.track;
    for (let i = 0; i + 1 < timesSec.length; i++) {
      const t0 = timesSec[i]!;
      const t1 = timesSec[i + 1]!;
      if (t1 < nowSec - behind || t0 > nowSec + ahead) continue;
      const p0 = displaySemi[i]!;
      const p1 = displaySemi[i + 1]!;
      if (!Number.isFinite(p0) || !Number.isFinite(p1)) continue;
      const loud = voice.loudness ? clamp01(voice.loudness[i] ?? 0.5) : 0.6;
      const played = t0 <= nowSec && !voice.muted;
      ctx.strokeStyle = played ? voice.color : "#8d8298";
      ctx.globalAlpha = fadeAt(t0) * (played ? 0.95 : voice.muted ? 0.2 : 0.5);
      ctx.lineWidth = played ? 1 + 4.2 * loud : 1.2;
      ctx.beginPath();
      ctx.moveTo(nowX + (t0 - nowSec) * perSec, yOf(p0));
      ctx.lineTo(nowX + (t1 - nowSec) * perSec, yOf(p1));
      ctx.stroke();
    }
  }

  ctx.globalAlpha = 0.6;
  ctx.fillStyle = "#e4572e";
  ctx.fillRect(Math.round(nowX) - 1, top, 2, bottom - top);
  ctx.restore();
}
