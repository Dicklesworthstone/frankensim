// Read the native writer's result, not a parallel performance/physics parser.
import {open} from 'node:fs/promises';
import {constants} from 'node:fs';
import {createHash} from 'node:crypto';
import {basename, dirname, extname, join} from 'node:path';
import {inspectNativeWave, validatePressureReceipt, PRESSURE_RECEIPT_FORMAT} from '../src/native-wave.mjs';
import {LIP_PROVENANCE_LIMIT} from '../src/native-lip-windows.mjs';

export const MAX_PRESSURE_SIDECAR_BYTES = LIP_PROVENANCE_LIMIT;
const invalid = () => new Error('Native pressure calibration is invalid or does not match the WAV.');

function receiverBand(source) {
  switch (source.fixture) {
    case 'reed-input': return source.reed_input?.outlet_receiver?.maximum_frequency_hz;
    case 'flue-input': return source.flue_input?.receiver_band_hz;
    case 'lip-input': return source.lip_input?.microphone?.resolved_band_hz;
    case 'plate-input': return source.plate_input?.spatial_observer?.maximum_frequency_hz;
  }
}

async function windSummary(output, trace, windTrace) {
  let file;
  try {
    file = await open(join(dirname(output), basename(output, extname(output)) + '.provenance.json'),
      constants.O_RDONLY | (constants.O_NOFOLLOW || 0) | (constants.O_NONBLOCK || 0));
    const info = await file.stat();
    if (!info.isFile() || info.size > MAX_PRESSURE_SIDECAR_BYTES) throw invalid();
    // Read a bounded prefix even if a faulty producer changes its file after stat.
    const bytes = Buffer.alloc(Math.min(info.size + 1, MAX_PRESSURE_SIDECAR_BYTES + 1));
    let length = 0;
    while (length < bytes.length) {
      const read = await file.read(bytes, length, bytes.length - length, length);
      if (!read.bytesRead) break;
      length += read.bytesRead;
    }
    if (length !== info.size) throw invalid();
    const source = JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(bytes.subarray(0, length)));
    if (source.schema !== 'frankensim-music-render-provenance-v1') throw invalid();
    if (windTrace && (source.fixture !== windTrace.kind + '-input' || source.samples !== windTrace.samples
        || (windTrace.kind === 'reed' && source.reed_input?.massive_reed !== true)
        || source.observation?.mechanics_sample_rate_hz !== windTrace.rate
        || source.observation.mechanics_samples !== windTrace.rows
        || source.observation.output_sample_rate_hz !== source.sample_rate_hz)) throw invalid();
    if (trace && (source.fixture !== 'voice-input' || source.wav_blake3 !== trace.wav_blake3
        || source.voice_input?.blake3 !== trace.input_blake3 || source.voice_input.mechanics_rate_hz !== trace.rate_hz
        || source.samples * (trace.rate_hz / source.sample_rate_hz) !== trace.rows)) throw invalid();
    const outlet = source.fixture === 'reed-input' ? source.reed_input?.outlet_receiver : undefined;
    return {lipProvenance:source.fixture === 'lip-input' && source.lip_windows_0p1s !== undefined
      ? bytes.subarray(0, length) : undefined,
      receiverBandHz:receiverBand(source),
      // This observer latency is separate from travel time and any rate conversion.
      reedGridDelaySeconds:outlet?.pre_arrival_latency_compensated === false ? outlet.pre_arrival_latency_s
        : outlet?.pre_arrival_latency_compensated === true ? 0 : undefined,
      sampleRateHz:source.sample_rate_hz, samples:source.samples,
      fullScalePa:source.full_scale_pa, clippedSamples:source.clipped_samples};
  } catch (error) {
    // Old executables may provide WAV only. Such audio is playable but is NOT
    // eligible for calibrated comparisons; missing calibration never means 1 Pa.
    if (error.code === 'ENOENT') return null;
    if (windTrace) throw new Error(`The ${windTrace.kind} trace clock or calibration does not match the native render.`);
    if (trace) throw new Error('The native fold trace and pressure calibration do not match the voice render.');
    throw invalid();
  } finally { await file?.close(); }
}

function stringSummary(stderr) {
  const records = stderr.split(/\r?\n/);
  const lines = records.filter(line => line.startsWith('samples='));
  if (!lines.length) return null;
  if (lines.length !== 1) throw invalid();
  const match = /^samples=(\d+); rate_Hz=(\d+); clips=(\d+); full_scale_Pa=(\S+)$/.exec(lines[0]);
  if (!match) throw invalid();
  // Only the emitted finite-distance observer owns this limit. Compact
  // pressure, mode counts and a shell's taper stop give no pass band.
  const observers = records.filter(line => /^(plate|shell|one_way)_observer=/.test(line));
  const observer = observers.length === 1 ? observers[0] : undefined;
  const field = observer?.startsWith('plate_observer=') ? 'maximum_Hz=' : 'pass_Hz=';
  const limits = observer?.split('; ').filter(item => item.startsWith(field));
  const receiverBandHz = limits?.length === 1 ? Number(limits[0].slice(field.length)) : undefined;
  // material_strings reports the retained dry basis separately from the
  // coupled observer. Older writers have no structural frequency record.
  const modes = records.filter(line => line.startsWith('retained_shell_modes='));
  const range = modes.length === 1 &&
    /^retained_shell_modes=(\d+); dry_structural_min_Hz=(\S+); dry_structural_max_Hz=(\S+)$/.exec(modes[0]);
  if (modes.length && !range) throw invalid();
  const dryShell = range ? {modes:Number(range[1]), minHz:Number(range[2]), maxHz:Number(range[3])} : undefined;
  return {samples:Number(match[1]), sampleRateHz:Number(match[2]), receiverBandHz, dryShell,
    clippedSamples:Number(match[3]), fullScalePa:Number(match[4])};
}

/** Read the calibration and any lip windows from the same bounded snapshot. */
export async function nativePressureResult(renderer, output, diagnostics, wave, trace, windTrace) {
  const source = renderer === 'strings' || renderer === 'finite-gas-string'
    ? stringSummary(diagnostics.stderr) : await windSummary(output, trace, windTrace);
  if (!source) return {receipt:null};
  const {lipProvenance, ...pressure} = source;
  const receipt = validatePressureReceipt({format:PRESSURE_RECEIPT_FORMAT, renderer, ...pressure,
    wavSha256:createHash('sha256').update(wave).digest('hex')}, inspectNativeWave(wave), renderer);
  return {receipt, lipProvenance:renderer === 'lip' ? lipProvenance : undefined};
}
