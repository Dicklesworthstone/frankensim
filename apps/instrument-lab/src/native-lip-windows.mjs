// music_render lip writes these diagnostics alongside the microphone WAV.
// Preserve the native bytes, including fields added by newer lip models.
export const LIP_RESULT = 'frankensim-native-lip-result-v1';
export const LIP_PROVENANCE_LIMIT = 4 * 1024 * 1024;

export function readLipWindows(bytes, receipt) {
  if (!bytes.length || bytes.length > LIP_PROVENANCE_LIMIT) throw new Error('Choose a brass provenance file up to 4 MiB.');
  let source;
  try { source = JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(bytes)); }
  catch { throw new Error('The brass provenance file must contain UTF-8 JSON.'); }
  const digest = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
  if (source?.schema !== 'frankensim-music-render-provenance-v1' || source.fixture !== 'lip-input'
      || source.lip_input?.schema !== 'frankensim-lip-performance-v1'
      || !digest(source.lip_input.blake3) || !digest(source.wav_blake3))
    throw new Error('Choose the .provenance.json file from music_render lip.');
  const {sample_rate_hz:rate, samples, lip_windows_0p1s:windows} = source;
  // Same limits as the audio row in brass_loop::performance::LipDescription.
  if (!Number.isSafeInteger(rate) || rate < 8000 || rate > 192000
      || !Number.isSafeInteger(samples) || samples <= 0 || samples > 600 * rate
      || (receipt && (receipt.renderer !== 'lip' || rate !== receipt.sampleRateHz || samples !== receipt.samples
        || source.full_scale_pa !== receipt.fullScalePa || source.clipped_samples !== receipt.clippedSamples)))
    throw new Error('Brass diagnostics have an invalid clock or disagree with the native WAV calibration.');
  if (!Array.isArray(windows) || !windows.length) throw new Error('This render contains no lip windows.');
  // LipPerformance assigns each control chunk to its starting window. A
  // partial last window or a window with no new chunk need not have a row.
  const stride = Math.max(1, Math.floor(rate / 10));
  let previous = -1;
  for (const [index, row] of windows.entries()) {
    const frame = Math.round(row?.start_s * rate);
    const work = row?.lip_tension_work_j;
    if (!row || !Number.isSafeInteger(frame) || frame <= previous || frame >= samples
        || (index === 0 && frame !== 0) || frame % stride !== 0 || frame / rate !== row.start_s
        || ![row.bore_mean_pa, row.bore_ac_rms_pa, row.bore_ac_peak_pa, row.gap_min_m, row.gap_mean_m,
          row.gap_max_m, row.closed_chunk_fraction].every(Number.isFinite)
        || row.bore_ac_rms_pa < 0 || row.bore_ac_peak_pa < 0 || row.gap_min_m < 0
        || row.gap_mean_m < 0 || row.gap_max_m < row.gap_min_m || !Number.isFinite(row.gap_max_m * 1000)
        || row.gap_mean_m < row.gap_min_m - 1e-12 || row.gap_mean_m > row.gap_max_m + 1e-12
        || row.closed_chunk_fraction < 0 || row.closed_chunk_fraction > 1
        || (work !== undefined && (!Array.isArray(work) || work.length !== 2 || !work.every(Number.isFinite))))
      throw new Error('Invalid pressure, gap, work or clock in brass window ' + (index + 1) + '.');
    previous = frame;
  }
  return {bytes, rate, samples, windows, wavDigest:source.wav_blake3};
}
