// music_render voice --glottal-trace writes one little-endian row after each
// mechanics step. Read the actual gap and flow, independent of microphone gain.
export const TRACE_LIMIT = 16 * 1024 * 1024;
export const TRACE_HEADER_LIMIT = 4096;
export const TRACE_RESULT = 'frankensim-voice-glottal-result-v1';
const columns = ['gap_m', 'flow_m3_s', 'x_lower_m', 'x_upper_m'];
const stride = columns.length * 4;

/** Bound the solver's retained trace before launching the native executable. */
export function voiceTracePlan(source) {
  const rows = source.split(/\r?\n/).map(line => line.trim());
  if (rows.some(line => /^glottal_orifice\s/.test(line)))
    throw new Error('A fixed glottal orifice has no moving fold to trace.');
  const audio = rows.filter(line => /^audio\s/.test(line));
  const match = audio.length === 1 && /^audio\s+(\+?\d+)\s+(\+?\d+)\s+(\+?\d+)$/.exec(audio[0]);
  if (!match || Number(match[1]) !== 48000 || Number(match[2]) < 1 || !(Number(match[3]) >= 1 && Number(match[3]) <= 16))
    throw new Error('A fold trace needs the sung voice audio clock, sample count and mechanics ratio.');
  const count = Number(match[2]) * Number(match[3]);
  if (count > TRACE_LIMIT / stride) throw new Error('The fold trace exceeds 16 MiB. Shorten the performance or render without a trace.');
  return {rows:count, rate:48000 * Number(match[3])};
}

export function readVoiceTrace(headerBytes, bytes, plan) {
  if (!headerBytes.length || headerBytes.length > TRACE_HEADER_LIMIT) throw new Error('Invalid fold trace header size.');
  let header;
  try { header = JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(headerBytes)); }
  catch { throw new Error('Choose the JSON header written alongside the native .f32 trace.'); }
  const digest = text => typeof text === 'string' && /^[a-f0-9]{64}$/.test(text);
  if (header?.schema !== 'frankensim-voice-glottal-trace-v1' || header.dtype !== 'f32le'
      || !Array.isArray(header.columns) || header.columns.length !== columns.length
      || !columns.every((name, index) => header.columns[index] === name)
      || !Number.isSafeInteger(header.rows) || header.rows <= 0 || bytes.length > TRACE_LIMIT
      || header.rows * stride !== bytes.length || !Number.isInteger(header.rate_hz) || header.rate_hz % 48000 !== 0
      || header.rate_hz < 48000 || header.rate_hz > 16 * 48000
      || !Number.isFinite(header.fold_length_m) || header.fold_length_m <= 0
      || !digest(header.wav_blake3) || !digest(header.input_blake3)
      || (plan && (header.rate_hz !== plan.rate || header.rows !== plan.rows)))
    throw new Error('Fold trace data, columns or mechanics clock do not match the native format and performance.');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < bytes.length; i += stride) {
    const lower = view.getFloat32(i + 8, true), upper = view.getFloat32(i + 12, true);
    // One-mass folds emit NaN for both displacement channels.
    if (!Number.isFinite(view.getFloat32(i, true)) || !Number.isFinite(view.getFloat32(i + 4, true))
        || !((Number.isFinite(lower) && Number.isFinite(upper)) || (Number.isNaN(lower) && Number.isNaN(upper))))
      throw new Error('Invalid fold trace values at mechanics step ' + (i / stride + 1) + '.');
  }
  return {header, headerBytes, bytes};
}

/** End-of-step timestamps in (start, end]. Count crossings at full resolution.
 * The plot alone is reduced, keeping both extrema of each signal per bucket. */
export function voiceTraceWindow({header, bytes}, start, end) {
  const rate = header.rate_hz, duration = header.rows / rate;
  if (!(Number.isFinite(start) && start >= 0 && end > start && end <= duration && Number.isFinite(end)))
    throw new Error('Choose an increasing time interval within the trace.');
  const steps = time => {
    const nearest = Math.round(time * rate);
    return nearest / rate === time ? nearest : Math.floor(time * rate);
  };
  const from = steps(start), to = steps(end), count = to - from;
  if (count < 2) throw new Error('Select at least two mechanics steps.');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const gap = i => view.getFloat32(i * stride, true), flow = i => view.getFloat32(i * stride + 4, true);
  let last = -1, first = -1, sumSquares = 0, longest = 0;
  const intervals = [], seconds = [], gapMm = [], flowMlS = [];
  const bucket = Math.ceil(count / 1200);
  for (let lo = from; lo < to; lo += bucket) {
    const hi = Math.min(lo + bucket, to);
    let gMin = lo, gMax = lo, fMin = lo, fMax = lo;
    for (let i = lo; i < hi; i++) {
      const g = gap(i), f = flow(i);
      if (g < gap(gMin)) gMin = i;
      if (g > gap(gMax)) gMax = i;
      if (f < flow(fMin)) fMin = i;
      if (f > flow(fMax)) fMax = i;
      sumSquares += f * f;
      if (i > 0 && g <= 0 && gap(i - 1) > 0) {
        if (last >= 0) {
          intervals.push(i - last);
          longest = Math.max(longest, i - last);
        } else first = i;
        last = i;
      }
    }
    for (const i of [...new Set([lo, gMin, gMax, fMin, fMax, hi - 1])].sort((a, b) => a - b)) {
      seconds.push((i + 1) / rate);
      gapMm.push(gap(i) * 1000);
      flowMlS.push(flow(i) * 1e6);
    }
  }
  intervals.sort((a, b) => a - b);
  const n = intervals.length;
  const median = n ? (intervals[Math.floor(n / 2)] + intervals[Math.floor((n - 1) / 2)]) / 2 : null;
  return {seconds, gapMm, flowMlS, count, flowRms:Math.sqrt(sumSquares / count),
    crossings:first < 0 ? 0 : n + 1, firstSeconds:first < 0 ? null : (first + 1) / rate,
    lastSeconds:last < 0 ? null : (last + 1) / rate, longestSeconds:n ? longest / rate : null,
    cycleHz:n ? rate / median : null};
}
