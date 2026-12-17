// One reader for the native service and calibrated browser comparisons.
// This observes the native PCM result; it never normalizes or synthesizes sound.
export const NATIVE_WAVE_LIMIT = 16 * 1024 * 1024;
export const PRESSURE_RECEIPT_HEADER = 'X-Native-Pressure-Receipt';
export const VOICE_RIG_HEADER = 'X-Native-Voice-Rig';
export const PRESSURE_RECEIPT_FORMAT = 'frankensim-native-pressure-v1';

// The unbound reader admits the union needed for inspecting retained WAVs.
// A native response and its receipt additionally enforce their own performer:
// material_strings owns audio RATE in 1..384000 and optionally decimates to
// 48000. Lip and the research voice rig retain their authored clocks.
// Music_render voice and the other site routes still require 48000.
function supportedClock(rate, renderer) {
  if (!Number.isSafeInteger(rate)) return false;
  if (renderer === undefined || renderer === 'strings') return rate > 0 && rate <= 384000;
  if (renderer === 'lip' || renderer === 'voice-rig') return rate >= 8000 && rate <= 192000;
  return ['wind', 'resolved', 'finite-gas-string', 'voice', 'plate'].includes(renderer) && rate === 48000;
}

export function inspectNativeWave(bytes, limit = NATIVE_WAVE_LIMIT, renderer, decimate = false) {
  const bad = () => { throw new Error('Native renderer did not produce a complete mono PCM16 WAV on its supported output clock.'); };
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 44 || bytes.byteLength > limit) bad();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = at => view.getUint32(at, false);
  if (tag(0) !== 0x52494646 || tag(8) !== 0x57415645 || view.getUint32(4, true) + 8 !== bytes.byteLength) bad();
  let position = 12, format = false, sampleRateHz = 0, dataOffset = -1, dataBytes = 0;
  while (position + 8 <= bytes.byteLength) {
    const name = tag(position), size = view.getUint32(position + 4, true), start = position + 8;
    const end = start + size;
    if (end > bytes.byteLength) bad();
    if (name === 0x666d7420) {
      if (size < 16) bad();
      sampleRateHz = view.getUint32(start + 4, true);
      if (format || size < 16 || view.getUint16(start, true) !== 1
          || view.getUint16(start + 2, true) !== 1 || !supportedClock(sampleRateHz, renderer)
          || (decimate && sampleRateHz !== 48000)
          || view.getUint32(start + 8, true) !== 2 * sampleRateHz || view.getUint16(start + 12, true) !== 2
          || view.getUint16(start + 14, true) !== 16) bad();
      format = true;
    } else if (name === 0x64617461) {
      if (dataOffset !== -1 || size === 0 || size % 2 !== 0) bad();
      dataOffset = start; dataBytes = size;
    }
    position = end + (size & 1);
  }
  if (position !== bytes.byteLength || !format || dataOffset === -1) bad();
  return Object.freeze({sampleRateHz, samples:dataBytes / 2, dataOffset, dataBytes});
}

// The rig reports measurements but supplies no PCM full-scale calibration.
// Never turn its summary into a pressure receipt.
export function voiceRigSummary(text, info) {
  const error = () => new Error('Native voice rig measurements do not match the WAV.');
  if (!text || text.length > 2048) throw error();
  let report;
  try { report = JSON.parse(text); } catch { throw error(); }
  if (report?.suite !== 'voice-rig' || report.site_clip !== false
      || report.output_rate_hz !== info.sampleRateHz || report.samples !== info.samples
      || !Number.isInteger(report.clipped) || report.clipped < 0 || report.clipped > info.samples
      || !Number.isFinite(report.rms_pa) || report.rms_pa < 0
      || !(report.mean_glottal_flow_last_2_s_m3_s === null || Number.isFinite(report.mean_glottal_flow_last_2_s_m3_s)))
    throw error();
  const {suite, site_clip, output_rate_hz, samples, clipped, rms_pa, mean_glottal_flow_last_2_s_m3_s} = report;
  return {suite, site_clip, output_rate_hz, samples, clipped, rms_pa, mean_glottal_flow_last_2_s_m3_s};
}

/** Calibration is emitted by the native writer, never guessed from input text. */
export function validatePressureReceipt(value, info, renderer) {
  const shell = value?.dryShell;
  if (!value || value.format !== PRESSURE_RECEIPT_FORMAT
      || !['wind', 'strings', 'resolved', 'finite-gas-string', 'lip', 'voice', 'plate'].includes(value.renderer)
      || (renderer !== undefined && value.renderer !== renderer)
      || value.sampleRateHz !== info.sampleRateHz || value.samples !== info.samples
      || !supportedClock(info.sampleRateHz, value.renderer)
      || (value.receiverBandHz !== undefined && (!['wind', 'strings', 'lip', 'plate'].includes(value.renderer)
        || !Number.isFinite(value.receiverBandHz) || value.receiverBandHz <= 0))
      || (value.reedGridDelaySeconds !== undefined && (value.renderer !== 'wind'
        || !Number.isFinite(value.reedGridDelaySeconds) || value.reedGridDelaySeconds < 0))
      || (shell !== undefined && (value.renderer !== 'strings' || !Number.isSafeInteger(shell?.modes)
        || shell.modes < 1 || !Number.isFinite(shell.minHz) || shell.minHz < 0
        || !Number.isFinite(shell.maxHz) || shell.maxHz < shell.minHz))
      || !Number.isFinite(value.fullScalePa) || value.fullScalePa <= 0
      || !Number.isSafeInteger(value.clippedSamples) || value.clippedSamples < 0
      || value.clippedSamples > info.samples
      || typeof value.wavSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(value.wavSha256)) {
    throw new Error('Native pressure calibration does not match the returned WAV.');
  }
  return Object.freeze({format:PRESSURE_RECEIPT_FORMAT, renderer:value.renderer,
    sampleRateHz:info.sampleRateHz, samples:info.samples, fullScalePa:value.fullScalePa,
    ...(value.receiverBandHz === undefined ? {} : {receiverBandHz:value.receiverBandHz}),
    ...(shell === undefined ? {} : {dryShell:Object.freeze({modes:shell.modes, minHz:shell.minHz, maxHz:shell.maxHz})}),
    ...(value.reedGridDelaySeconds === undefined ? {} : {reedGridDelaySeconds:value.reedGridDelaySeconds}),
    clippedSamples:value.clippedSamples, wavSha256:value.wavSha256});
}

export async function verifyPressureReceipt(value, bytes, renderer) {
  const receipt = validatePressureReceipt(value, inspectNativeWave(bytes), renderer);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  const actual = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
  if (actual !== receipt.wavSha256) throw new Error('Native pressure calibration belongs to different WAV bytes.');
  return receipt;
}

/** Decode original integers for playback, without browser decodeAudioData resampling. */
export function nativePcmSamples(bytes) {
  const info = inspectNativeWave(bytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset + info.dataOffset, info.dataBytes);
  const samples = new Float32Array(info.samples);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(2 * i, true) / 32768;
  return samples;
}

// Explorer's level_motion.py on the native simulation clock. No onset shift
// or resampling. A constant pressure scale cancels with the dB intercept.
function levelVariation(av, bv, rate, samples, first = 6 * (rate / 20)) {
  const block = rate / 20;
  if (!Number.isInteger(block) || block < 3 || samples < first + 10 * block) return null;
  const window = Float64Array.from({length:block}, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (block - 1)));
  const residual = view => {
    const levels = [];
    for (let start = first; start < first + 10 * block; start += block) {
      let power = 0;
      for (let i = 0; i < block; i++) power += (view.getInt16(2 * (start + i), true) * window[i]) ** 2;
      if (!power) return null;
      levels.push(10 * Math.log10(power));
    }
    // Centre the ten block times to remove a least-squares linear trend.
    const mean = levels.reduce((sum, y) => sum + y, 0) / levels.length;
    const times = levels.map((_, i) => i - (levels.length - 1) / 2);
    const slope = levels.reduce((sum, y, i) => sum + times[i] * (y - mean), 0)
      / times.reduce((sum, t) => sum + t ** 2, 0);
    return Math.sqrt(levels.reduce((sum, y, i) => sum + (y - mean - slope * times[i]) ** 2, 0) / levels.length);
  };
  const a = residual(av), b = residual(bv);
  return a === null || b === null ? null : Object.freeze({a, b});
}

function calibratedPair(aBytes, aReceipt, bBytes, bReceipt) {
  const aInfo = inspectNativeWave(aBytes), bInfo = inspectNativeWave(bBytes);
  const a = validatePressureReceipt(aReceipt, aInfo), b = validatePressureReceipt(bReceipt, bInfo);
  if (a.sampleRateHz !== b.sampleRateHz) {
    throw new Error('Use the same native output sample rate for A and B, then render again. The comparison does not resample either result.');
  }
  if (a.fullScalePa !== b.fullScalePa) {
    throw new Error('Use the same native full-scale pressure for A and B, then render again. No automatic level matching is applied.');
  }
  if (a.clippedSamples || b.clippedSamples) {
    throw new Error('A or B clipped in the native encoder. Render both at the same larger full-scale pressure; playback gain cannot restore lost pressure.');
  }
  const samples = Math.min(a.samples, b.samples);
  const av = new DataView(aBytes.buffer, aBytes.byteOffset + aInfo.dataOffset, aInfo.dataBytes);
  const bv = new DataView(bBytes.buffer, bBytes.byteOffset + bInfo.dataOffset, bInfo.dataBytes);
  return {a, b, samples, av, bv};
}

/** Pin both measurements to one native frame, without changing playback. */
export function compareLevelAt(aBytes, aReceipt, bBytes, bReceipt, seconds) {
  const {a, samples, av, bv} = calibratedPair(aBytes, aReceipt, bBytes, bReceipt);
  const rate = a.sampleRateHz;
  if (rate % 20 !== 0 || rate < 60) throw new Error('This sample rate cannot represent the 50 ms Hann windows.');
  const first = Math.round(seconds * rate);
  if (!Number.isFinite(seconds) || seconds < 0 || first + rate / 2 > samples)
    throw new Error('Choose a start with at least 500 ms left in both renders.');
  const result = levelVariation(av, bv, rate, samples, first);
  if (!result) throw new Error('At least one 50 ms block is silent. Choose another interval.');
  return {startSeconds:first / rate, ...result};
}

// The solver and PCM readers share the same Hann window, bin edges and
// one-sided normalization. Keep each signal on its original sample grid.
export function hannBands(count, rate, upperHz, sample) {
  if (!Number.isSafeInteger(count) || count < 3 || !(upperHz > rate / count && upperHz <= rate / 2))
    throw new Error('The common band is too narrow or outside the sampled range.');
  const n = 2 ** Math.ceil(Math.log2(count));
  const re = new Float64Array(n), im = new Float64Array(n);
  let weight = 0;
  for (let i = 0; i < count; i++) {
    const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (count - 1));
    re[i] = w * sample(i);
    weight += w * w;
  }
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) [re[i], re[j]] = [re[j], re[i]];
  }
  for (let width = 2; width <= n; width *= 2) {
    const half = width / 2;
    for (let k = 0; k < half; k++) {
      const angle = -2 * Math.PI * k / width;
      const c = Math.cos(angle), s = Math.sin(angle);
      for (let i = k; i < n; i += width) {
        const j = i + half;
        const x = c * re[j] - s * im[j], y = s * re[j] + c * im[j];
        re[j] = re[i] - x; im[j] = im[i] - y;
        re[i] += x; im[i] += y;
      }
    }
  }
  // One-sided Parseval sum on [0, upperHz). DC counts once, Nyquist is
  // excluded. Zero padding changes bin spacing, never the window energy.
  let total = 0, high = 0;
  for (let k = 0; k * rate < upperHz * n; k++) {
    const power = (k === 0 ? 1 : 2) * (re[k] ** 2 + im[k] ** 2);
    total += power;
    if (k * rate >= 4000 * n) high += power;
  }
  if (!Number.isFinite(total)) throw new Error('Window power is outside the numeric range.');
  const rms = power => Math.sqrt(power / (n * weight));
  // Require at least one independent frequency interval, even if a
  // zero-padded bin happens to fall in a narrower sliver above 4 kHz.
  const hasHigh = upperHz - 4000 >= rate / count;
  return Object.freeze({rms:rms(total), high:hasHigh ? rms(high) : null,
    highShare:hasHigh && total > 0 ? high / total : null});
}

/** One unshifted 150 ms window on the shared output clock. */
export function compareAttackAt(aBytes, aReceipt, bBytes, bReceipt, seconds) {
  const {a, b, av, bv, samples} = calibratedPair(aBytes, aReceipt, bBytes, bReceipt);
  const rate = a.sampleRateHz, count = rate * 3 / 20;
  const first = Math.round(seconds * rate);
  if (!a.receiverBandHz || !b.receiverBandHz) throw new Error('Both renders need a declared receiver band.');
  if (!Number.isInteger(count)) throw new Error('This sample rate cannot represent a 150 ms window.');
  if (!Number.isFinite(seconds) || seconds < 0 || first + count > samples)
    throw new Error('Choose a start with at least 150 ms left in both renders.');
  const upperHz = Math.min(12000, rate / 2, a.receiverBandHz, b.receiverBandHz);
  if (upperHz <= rate / count) throw new Error('The common band is too narrow for a 150 ms window.');
  const measure = view => {
    const {rms, high, highShare} = hannBands(count, rate, upperHz, i => view.getInt16(2 * (first + i), true));
    const pa = value => value / 32767 * a.fullScalePa;
    return Object.freeze({rmsPa:pa(rms), highPa:high === null ? null : pa(high), highShare});
  };
  const left = measure(av), right = measure(bv);
  if (!Number.isFinite(left.rmsPa) || !Number.isFinite(right.rmsPa))
    throw new Error('Window pressure is not representable at this native scale.');
  return Object.freeze({startSeconds:first / rate, upperHz, a:left, b:right});
}

/** Pa reconstructed from the native encoder's i16::MAX scale, after quantization. */
export function compareNativePressure(aBytes, aReceipt, bBytes, bReceipt) {
  const {a, b, samples, av, bv} = calibratedPair(aBytes, aReceipt, bBytes, bReceipt);
  let aSquared = 0, bSquared = 0, differenceSquared = 0, aPeak = 0, bPeak = 0;
  for (let i = 0; i < samples; i++) {
    const x = av.getInt16(i * 2, true), y = bv.getInt16(i * 2, true);
    aSquared += x * x; bSquared += y * y; differenceSquared += (y - x) * (y - x);
    aPeak = Math.max(aPeak, Math.abs(x)); bPeak = Math.max(bPeak, Math.abs(y));
  }
  const toPa = value => value / 32767 * a.fullScalePa;
  const rms = sum => toPa(Math.sqrt(sum / samples));
  const rmsA = rms(aSquared), rmsB = rms(bSquared), rmsDifference = rms(differenceSquared);
  const peakA = toPa(aPeak), peakB = toPa(bPeak);
  if (![rmsA, rmsB, rmsDifference, peakA, peakB].every(Number.isFinite)) {
    throw new Error('PCM pressure comparison is not representable at this native scale.');
  }
  return Object.freeze({samples, sampleRateHz:a.sampleRateHz, durationSeconds:samples / a.sampleRateHz,
    truncated:a.samples !== b.samples, fullScalePa:a.fullScalePa,
    rmsA, rmsB, rmsDifference, peakA, peakB,
    levelVariationDb:levelVariation(av, bv, a.sampleRateHz, samples),
    // Null, rather than Infinity/NaN, keeps silent references honest in the UI.
    levelDifferenceDb:aSquared > 0 && bSquared > 0 ? 10 * Math.log10(bSquared / aSquared) : null,
    identical:differenceSquared === 0});
}
