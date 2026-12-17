// Manufactured PCM and explicit subprocess fixtures. No native physics claim.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp, writeFile, mkdir, open} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {inspectNativeWave, validatePressureReceipt, verifyPressureReceipt, nativePcmSamples,
  compareAttackAt, compareLevelAt, compareNativePressure, PRESSURE_RECEIPT_FORMAT, PRESSURE_RECEIPT_HEADER} from '../src/native-wave.mjs';
import {nativePressureResult, MAX_PRESSURE_SIDECAR_BYTES} from '../tools/native-pressure-receipt.mjs';
import {readLipWindows} from '../src/native-lip-windows.mjs';
import {createNativeWindServer} from '../tools/serve-native-wind.mjs';
import {validateWave} from '../tools/native-wind-protocol.mjs';
import {nativeWindStatus, renderNativePerformance, renderNativeWindBundle} from '../src/native-wind-client.mjs';

function wave(samples = [8000, -8000, 4000, -4000], junk = false, rate = 48000) {
  const extra = junk ? 10 : 0, out = Buffer.alloc(44 + extra + samples.length * 2);
  out.write('RIFF'); out.writeUInt32LE(out.length - 8, 4); out.write('WAVE', 8);
  let pos = 12;
  if (junk) { out.write('JUNK', pos); out.writeUInt32LE(1, pos + 4); out[pos + 8] = 255; pos += 10; }
  out.write('fmt ', pos); out.writeUInt32LE(16, pos + 4); out.writeUInt16LE(1, pos + 8);
  out.writeUInt16LE(1, pos + 10); out.writeUInt32LE(rate, pos + 12);
  out.writeUInt32LE(2 * rate, pos + 16); out.writeUInt16LE(2, pos + 20); out.writeUInt16LE(16, pos + 22);
  pos += 24; out.write('data', pos); out.writeUInt32LE(samples.length * 2, pos + 4);
  samples.forEach((sample, i) => out.writeInt16LE(sample, pos + 8 + 2 * i));
  return out;
}
function receipt(bytes, changes = {}) {
  return {format:PRESSURE_RECEIPT_FORMAT, renderer:'wind', sampleRateHz:inspectNativeWave(bytes).sampleRateHz,
    samples:inspectNativeWave(bytes).samples, fullScalePa:200, clippedSamples:0,
    wavSha256:createHash('sha256').update(bytes).digest('hex'), ...changes};
}
const close = (a, b) => assert.ok(Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(b)), `${a} != ${b}`);
const scratch = () => mkdtemp(join(tmpdir(), 'frankensim-pressure-test-'));
const nativePressureReceipt = async (...args) => (await nativePressureResult(...args)).receipt;

test('one WAV reader handles padded chunks and offset byte views without altering native PCM', () => {
  for (const junk of [false, true]) {
    const bytes = wave([32767, -32768, 0, 12], junk), padded = Buffer.concat([Buffer.from([1, 2, 3]), bytes]);
    const view = padded.subarray(3), info = inspectNativeWave(view);
    assert.equal(info.samples, 4); assert.equal(info.dataOffset, junk ? 54 : 44);
    assert.equal(validateWave(view), view);
    assert.deepEqual([...nativePcmSamples(view)], [32767 / 32768, -1, 0, 12 / 32768]);
    assert.deepEqual(view, bytes);
  }
});

test('lip pressure measurements retain the native source clock and refuse cross-rate comparisons', async () => {
  for (const rate of [8000, 16000, 24000, 44100, 192000]) {
    const a = wave([1000, -1000], false, rate), b = wave([500, -500], false, rate);
    const aReceipt = receipt(a, {renderer:'lip'}), bReceipt = receipt(b, {renderer:'lip'});
    assert.equal(inspectNativeWave(a).sampleRateHz, rate);
    assert.equal(validateWave(a, 1024, 'lip'), a);
    assert.deepEqual(await verifyPressureReceipt(aReceipt, a, 'lip'), aReceipt);
    const comparison = compareNativePressure(a, aReceipt, b, bReceipt);
    assert.equal(comparison.durationSeconds, 2 / rate);
    close(comparison.rmsB / comparison.rmsA, 0.5);
    assert.throws(() => validateWave(a), /output clock/);
    assert.throws(() => validatePressureReceipt(receipt(a), inspectNativeWave(a)), /calibration/);
    const other = wave([1000, -1000], false, 48000);
    assert.throws(() => compareNativePressure(a, aReceipt, other, receipt(other)), /same native output sample rate/);
  }
  for (const rate of [0, 7999, 192001]) assert.throws(() => inspectNativeWave(wave([1], false, rate), 1024, 'lip'), /WAV/);
});

test('material strings retain authored output clocks and calibration while explicit decimation remains 48 kHz', async () => {
  for (const rate of [1, 4000, 44100, 96000, 192000, 384000]) {
    const a = wave([1000, -1000], false, rate), b = wave([500, -500], false, rate);
    const aReceipt = receipt(a, {renderer:'strings'}), bReceipt = receipt(b, {renderer:'strings'});
    assert.equal(validateWave(a, 1024, 'strings'), a);
    assert.deepEqual(await verifyPressureReceipt(aReceipt, a, 'strings'), aReceipt);
    assert.deepEqual([...nativePcmSamples(a)], [1000 / 32768, -1000 / 32768]);
    const comparison = compareNativePressure(a, aReceipt, b, bReceipt);
    assert.equal(comparison.sampleRateHz, rate); assert.equal(comparison.durationSeconds, 2 / rate);
    close(comparison.rmsB / comparison.rmsA, 0.5);
    assert.throws(() => validateWave(a, 1024, 'strings', true), /output clock/);
    for (const renderer of ['wind', 'resolved', 'plate', 'voice', 'finite-gas-string']) {
      assert.throws(() => validateWave(a, 1024, renderer), /output clock/);
      assert.throws(() => validatePressureReceipt({...aReceipt, renderer}, inspectNativeWave(a)), /calibration/);
    }
    const other = wave([1000, -1000]);
    assert.throws(() => compareNativePressure(a, aReceipt, other, receipt(other, {renderer:'strings'})), /same native output sample rate/);
  }
  const decimated = wave();
  assert.equal(validateWave(decimated, 1024, 'strings', true), decimated);
  for (const rate of [0, 384001]) assert.throws(() => validateWave(wave([1], false, rate), 1024, 'strings'), /output clock/);
});

test('G3 attack pressure keeps physical gain and excludes energy outside the common receiver band', () => {
  // Equal clock, 1:2 in-band amplitudes, plus a stronger 8 kHz tone above A's limit.
  const tone = (i, hz) => Math.sin(2 * Math.PI * i * hz / 48000);
  const pcm = Array.from({length:7200}, (_, i) =>
    Math.round(2000 * tone(i, 800) + 4000 * tone(i, 4400) + 8000 * tone(i, 8000)));
  const a = wave(pcm, true), b = wave(pcm.map(x => x * 2));
  const ar = receipt(a, {receiverBandHz:4800, reedGridDelaySeconds:4096 / 48000});
  const br = receipt(b, {renderer:'strings', receiverBandHz:14000});
  const result = compareAttackAt(a, ar, b, br, 0);
  assert.equal(result.upperHz, 4800);
  assert.ok(Math.abs(result.a.highShare - 0.8) < 0.0001);
  assert.ok(Math.abs(result.a.highPa - 4000 / Math.SQRT2 / 32767 * 200) < 0.001);
  close(result.a.highShare, result.b.highShare);
  close(result.b.rmsPa, 2 * result.a.rmsPa);
  close(result.b.highPa, 2 * result.a.highPa);
  assert.deepEqual(compareAttackAt(b, br, a, ar, 0).b, result.a);
  const wider = compareAttackAt(b, br, b, br, 0);
  assert.equal(wider.upperHz, 12000);
  assert.ok(Math.abs(wider.a.highShare - 20 / 21) < 0.0001);
});

test('G3 attack windows stay on the shared raw clock and distinguish silence from missing bandwidth', () => {
  const a = wave([...Array(7200).fill(0), ...Array(7200).fill(32767)]);
  const b = wave(Array(14401).fill(32767));
  const ar = receipt(a, {receiverBandHz:4800}), br = receipt(b, {receiverBandHz:4800});
  const first = compareAttackAt(a, ar, b, br, 0);
  assert.deepEqual(first.a, {rmsPa:0, highPa:0, highShare:null});
  close(first.b.rmsPa, 200); // DC counts once, padding does not dilute the RMS.
  const later = compareAttackAt(a, ar, b, br, 0.149999);
  assert.equal(later.startSeconds, 0.15);
  assert.deepEqual(later.a, first.b);
  for (const receiverBandHz of [2800, 4000, 4001]) {
    const narrow = compareAttackAt(a, ar, b, {...br, receiverBandHz}, 0);
    assert.equal(narrow.b.highPa, null); assert.equal(narrow.b.highShare, null);
  }
  assert.throws(() => compareAttackAt(a, receipt(a), b, br, 0), /declared receiver band/);
  for (const time of [-1, NaN, 0.15 + 1 / 48000]) assert.throws(() => compareAttackAt(a, ar, b, br, time), /150 ms/);
  const strings = wave(Array(2400).fill(2000), false, 16000);
  const sr = receipt(strings, {renderer:'strings', receiverBandHz:12000});
  assert.equal(compareAttackAt(strings, sr, strings, sr, 0).upperHz, 8000);
  assert.throws(() => compareAttackAt(strings, sr, b, br, 0), /same native output sample rate/);
});

test('G3 native level variation removes gain and linear dB drift on the original clock', () => {
  // Symmetric, zero-mean octave offsets are orthogonal to the time trend.
  const offsets = [1, -1, -1, 1, 0, 0, 1, -1, -1, 1];
  for (const rate of [12000, 19200, 24000, 44100, 48000]) {
    const block = rate / 20, renderer = rate === 44100 ? 'strings' : 'lip';
    const make = (gain, drift, motion) => wave(Array.from({length:16 * block}, (_, i) => {
      const k = Math.floor(i / block) - 6;
      return k < 0 ? 0 : gain * 2 ** (1 + drift * k + motion * offsets[k]);
    }), true, rate);
    const compare = (a, b) => compareNativePressure(a, receipt(a, {renderer}), b, receipt(b, {renderer})).levelVariationDb;
    const steady = make(2, 1, 0), varying = make(4, 1, 1);
    const result = compare(steady, varying);
    close(result.a, 0);
    close(result.b, 20 * Math.log10(2) * Math.sqrt(0.8));
    close(compare(make(1, 0, 1), varying).a, result.b);
    const at = time => compareLevelAt(steady, receipt(steady, {renderer}), varying, receipt(varying, {renderer}), time);
    assert.deepEqual(at(0.3), {startSeconds:0.3, ...result});
    assert.throws(() => at(0), /silent/);
    assert.throws(() => at(0.3 + 1 / rate), /500 ms/);
    assert.equal(compare(steady, wave(new Array(16 * block - 1).fill(1), false, rate)), null);
    varying.fill(0, varying.length - 2 * block);
    assert.equal(compare(steady, varying), null);
  }
  const fractional = wave(new Array(9000).fill(1), false, 8001);
  const lip = receipt(fractional, {renderer:'lip'});
  assert.equal(compareNativePressure(fractional, lip, fractional, lip).levelVariationDb, null);
  assert.throws(() => compareLevelAt(fractional, lip, fractional, lip, 0), /50 ms/);
});

test('G3 later half-second measurements use the same rounded sample in A and B and stop at the shorter WAV', () => {
  const a = wave(new Array(96000).fill(100)), b = wave(new Array(72000).fill(200));
  const selected = compareLevelAt(a, receipt(a), b, receipt(b), 0.999999);
  assert.equal(selected.startSeconds, 1);
  close(selected.a, 0); close(selected.b, 0);
  assert.throws(() => compareLevelAt(a, receipt(a), b, receipt(b), 1.001), /500 ms/);
  assert.throws(() => compareLevelAt(a, receipt(a), b, receipt(b, {clippedSamples:1}), 1), /clipped/);
});

test('service and browser share refusal of incomplete or non-native PCM', () => {
  const good = wave(), variants = [Buffer.alloc(0), good.subarray(0, 43), Buffer.concat([good, Buffer.from([0])]), wave([])];
  for (const [offset, value, bits] of [[20, 3, 16], [22, 2, 16], [24, 44100, 32],
    [28, 12345, 32], [32, 4, 16], [34, 24, 16], [40, 9999999, 32]]) {
    const bad = Buffer.from(good); bad[bits === 16 ? 'writeUInt16LE' : 'writeUInt32LE'](value, offset); variants.push(bad);
  }
  const duplicate = Buffer.concat([good, good.subarray(36)]); duplicate.writeUInt32LE(duplicate.length - 8, 4); variants.push(duplicate);
  for (const bytes of variants) {
    assert.throws(() => inspectNativeWave(bytes), /WAV/);
    assert.throws(() => validateWave(bytes), /WAV/);
  }
  assert.throws(() => inspectNativeWave(good, good.length - 1), /WAV/);
});

test('pressure receipt is bound to native output dimensions, performer and exact WAV bytes', async () => {
  const bytes = wave(), source = receipt(bytes), original = Buffer.from(bytes);
  assert.deepEqual(await verifyPressureReceipt(source, bytes, 'wind'), source);
  assert.ok(Object.isFrozen(validatePressureReceipt(source, inspectNativeWave(bytes))));
  for (const changes of [{format:'other'}, {renderer:'piano'}, {samples:5}, {sampleRateHz:96000},
    {fullScalePa:0}, {fullScalePa:Infinity}, {fullScalePa:NaN}, {clippedSamples:-1},
    {clippedSamples:5}, {clippedSamples:0.5}, {wavSha256:'missing'}, {receiverBandHz:0},
    {receiverBandHz:Infinity}, {receiverBandHz:'4800'}, {reedGridDelaySeconds:-1}]) {
    assert.throws(() => validatePressureReceipt({...source, ...changes}, inspectNativeWave(bytes)), /calibration/);
  }
  await assert.rejects(verifyPressureReceipt(source, bytes, 'strings'), /calibration/);
  const changed = Buffer.from(bytes); changed[44] ^= 1;
  await assert.rejects(verifyPressureReceipt(source, changed), /different WAV/);
  assert.deepEqual(bytes, original);
});

test('comparison retains a fourfold amplitude change at one native pressure scale', () => {
  const a = wave(), b = wave([2000, -2000, 1000, -1000]);
  const result = compareNativePressure(a, receipt(a), b, receipt(b));
  close(result.rmsB / result.rmsA, 0.25); close(result.peakB / result.peakA, 0.25);
  close(result.rmsDifference / result.rmsA, 0.75);
  close(result.levelDifferenceDb, 20 * Math.log10(0.25));
  close(result.peakA, 8000 / 32767 * 200);
  assert.equal(result.identical, false); assert.equal(result.truncated, false);
  assert.equal(compareNativePressure(a, receipt(a), a, receipt(a)).identical, true);
});

test('comparison keeps original time zero and explicitly bounds unequal durations', () => {
  const a = wave([100, 0, 0, 0]), b = wave([0, 100, 0]);
  const result = compareNativePressure(a, receipt(a), b, receipt(b));
  assert.equal(result.samples, 3); assert.equal(result.truncated, true);
  assert.equal(result.durationSeconds, 3 / 48000); assert.ok(result.rmsDifference > 0);
  close(result.levelDifferenceDb, 0);
  const silent = wave([0, 0, 0]);
  assert.equal(compareNativePressure(silent, receipt(silent), b, receipt(b)).levelDifferenceDb, null);
});

test('no hidden calibration conversion and no calibrated comparison of clipped signals', () => {
  const a = wave(), b = wave();
  assert.throws(() => compareNativePressure(a, receipt(a), b, receipt(b, {fullScalePa:100})), /same native full-scale/);
  for (const side of ['a', 'b']) {
    assert.throws(() => compareNativePressure(a, receipt(a, {clippedSamples:side === 'a' ? 1 : 0}),
      b, receipt(b, {clippedSamples:side === 'b' ? 1 : 0})), /clipped/);
  }
});

test('music_render calibration comes from the native sidecar and strings from the output-clock summary', async () => {
  const dir = await scratch(), output = join(dir, 'result.wav'), bytes = wave();
  assert.equal(await nativePressureReceipt('wind', output, {stderr:''}, bytes), null);
  const native = {schema:'frankensim-music-render-provenance-v1', sample_rate_hz:48000,
    samples:4, full_scale_pa:200, clipped_samples:0};
  await writeFile(join(dir, 'result.provenance.json'), JSON.stringify(native));
  assert.deepEqual(await nativePressureReceipt('wind', output, {stderr:'irrelevant'}, bytes), receipt(bytes));
  assert.deepEqual(await nativePressureReceipt('resolved', output, {stderr:'irrelevant'}, bytes),
    receipt(bytes, {renderer:'resolved'}));
  assert.deepEqual(await nativePressureReceipt('plate', output, {stderr:'irrelevant'}, bytes),
    receipt(bytes, {renderer:'plate'}));
  assert.deepEqual(await nativePressureReceipt('strings', output,
    {stderr:'unrelated\nsamples=4; rate_Hz=48000; clips=0; full_scale_Pa=200\nobstacle_resolves=0\n'}, bytes),
    receipt(bytes, {renderer:'strings'}));
  assert.equal(await nativePressureReceipt('strings', output, {stderr:'legacy output'}, bytes), null);
  await writeFile(join(dir, 'result.provenance.json'), JSON.stringify({...native, samples:8}));
  await assert.rejects(nativePressureReceipt('wind', output, {stderr:''}, bytes), /calibration/);
});

test('receiver limits come from native observation records, never a taper stop or an unrelated load', async () => {
  const dir = await scratch(), output = join(dir, 'result.wav'), bytes = wave();
  const read = async (fields, renderer = 'wind') => {
    await writeFile(join(dir, 'result.provenance.json'), JSON.stringify({
      schema:'frankensim-music-render-provenance-v1', sample_rate_hz:48000,
      samples:4, full_scale_pa:200, clipped_samples:0, ...fields}));
    return verifyPressureReceipt(await nativePressureReceipt(renderer, output, {}, bytes), bytes, renderer);
  };
  for (const compensated of [false, true]) {
    const reed = await read({fixture:'reed-input', reed_input:{outlet_receiver:{maximum_frequency_hz:4800,
      pre_arrival_latency_compensated:compensated, pre_arrival_latency_s:4096 / 48000}}});
    assert.equal(reed.receiverBandHz, 4800);
    assert.equal(reed.reedGridDelaySeconds, compensated ? 0 : 4096 / 48000);
  }
  assert.equal((await read({fixture:'flue-input', flue_input:{phase_band_hz:3000, receiver_band_hz:2800}})).receiverBandHz, 2800);
  assert.equal((await read({fixture:'reed-input', reed_input:{pressure_point:'bore-jet-proxy'}})).receiverBandHz, undefined);
  assert.equal((await read({fixture:'plate-input',
    plate_input:{spatial_observer:{maximum_frequency_hz:5300}}}, 'plate')).receiverBandHz, 5300);
  assert.equal((await read({fixture:'lip-input',
    lip_input:{microphone:{resolved_band_hz:6900}}}, 'lip')).receiverBandHz, 6900);
  const strings = async line => (await nativePressureReceipt('strings', output,
    {stderr:line + '\nsamples=4; rate_Hz=48000; clips=0; full_scale_Pa=200\n'}, bytes)).receiverBandHz;
  for (const kind of ['one_way', 'shell']) {
    assert.equal(await strings(`${kind}_observer=[0, 0, 1]; pass_Hz=1623.5; taper_stop_Hz=2400; more`), 1623.5);
  }
  assert.equal(await strings('plate_observer=[0, 0, 1]; maximum_Hz=6200; more'), 6200);
  assert.equal(await strings('shell_observer=[0, 0, 1]; taper_stop_Hz=2400'), undefined);
});

test('retained dry shell modes survive compact and spatial renders independently of receiver limits', async () => {
  const bytes = wave();
  const record = 'retained_shell_modes=256; dry_structural_min_Hz=94.8; dry_structural_max_Hz=1623.5';
  const read = line => nativePressureReceipt('strings', 'out.wav',
    {stderr:line + '\nsamples=4; rate_Hz=48000; clips=0; full_scale_Pa=200\n'}, bytes);
  const compact = await verifyPressureReceipt(await read(record), bytes, 'strings');
  assert.deepEqual(compact.dryShell, {modes:256,minHz:94.8,maxHz:1623.5});
  assert.equal(compact.receiverBandHz, undefined);
  const spatial = await read(record + '\nshell_observer=[0, 0, 1]; pass_Hz=1200; taper_stop_Hz=1500');
  assert.equal(spatial.receiverBandHz, 1200);
  assert.deepEqual(spatial.dryShell, compact.dryShell);
  for (const bad of [record + '\n' + record, record.replace('256','0'), record.replace('94.8','2000'),
    record.replace('1623.5','NaN')]) await assert.rejects(read(bad), /calibration/);
});

test('malformed emitted calibration refuses instead of silently becoming uncalibrated', async () => {
  const dir = await scratch(), output = join(dir, 'result.wav'), path = join(dir, 'result.provenance.json'), bytes = wave();
  for (const text of ['not JSON', '{}', '{"schema":"other"}', '\xff']) {
    await writeFile(path, text); await assert.rejects(nativePressureReceipt('wind', output, {stderr:''}, bytes), /calibration/);
  }
  const file = await open(path, 'w'); await file.truncate(MAX_PRESSURE_SIDECAR_BYTES + 1); await file.close();
  await assert.rejects(nativePressureReceipt('wind', output, {stderr:''}, bytes), /calibration/);
  for (const stderr of ['samples=4; rate_Hz=96000; clips=0; full_scale_Pa=200',
    'samples=4; rate_Hz=48000; clips=0; full_scale_Pa=NaN', 'samples=4; incomplete',
    'samples=4; rate_Hz=48000; clips=0; full_scale_Pa=200\nsamples=4; rate_Hz=48000; clips=0; full_scale_Pa=200']) {
    await assert.rejects(nativePressureReceipt('strings', output, {stderr}, bytes), /calibration/);
  }
});

const lipWindow = {start_s:0, bore_mean_pa:-8, bore_ac_rms_pa:350, bore_ac_peak_pa:500,
  gap_min_m:0, gap_mean_m:0.0006, gap_max_m:0.001, closed_chunk_fraction:0.25, lip_tension_work_j:[-0.001, 0]};
const lipFields = {fixture:'lip-input', lip_input:{schema:'frankensim-lip-performance-v1', blake3:'b'.repeat(64)},
  wav_blake3:'a'.repeat(64), lip_windows_0p1s:[lipWindow]};

test('G0 brass measurements use native window starts and retain missing versus signed work', () => {
  const {lip_tension_work_j, ...legacy} = lipWindow;
  const source = {schema:'frankensim-music-render-provenance-v1', ...lipFields, sample_rate_hz:19201,
    samples:1921, lip_windows_0p1s:[legacy, {...lipWindow, start_s:1920 / 19201}]};
  const read = value => readLipWindows(Buffer.from(JSON.stringify(value)));
  assert.deepEqual(read(source).windows, source.lip_windows_0p1s);
  for (const invalid of [{start_s:0.1}, {start_s:0}, {bore_ac_rms_pa:null},
    {gap_min_m:0.1}, {closed_chunk_fraction:1.01}, {lip_tension_work_j:[0]}]) {
    assert.throws(() => read({...source, lip_windows_0p1s:[legacy, {...source.lip_windows_0p1s[1], ...invalid}]}), /brass window/);
  }
  assert.throws(() => read({...source, fixture:'voice-input'}), /music_render lip/);
  assert.throws(() => read({...source, samples:source.sample_rate_hz * 601}), /clock/);
  assert.throws(() => readLipWindows(Buffer.from(JSON.stringify(source)), receipt(wave(), {renderer:'lip'})), /calibration/);
});

async function server(t) {
  const dir = await scratch(), dist = join(dir, 'dist'), engine = join(dir, 'fixture.mjs');
  await mkdir(dist);
  const bytes = wave();
  await writeFile(engine, `#!${process.execPath}
// Explicit synthetic native-output fixture, not a physical simulation.
import {readFileSync, writeFileSync} from 'node:fs';
import {dirname, join} from 'node:path';
const args = process.argv.slice(2), strings = !['wind', 'resolved', 'lip'].includes(args[0]), offset = strings ? 0 : 1;
const text = readFileSync(args[offset], 'utf8'), output = args[offset + 1];
writeFileSync(output, Buffer.from('${bytes.toString('base64')}', 'base64'));
if (!text.includes('no-receipt')) {
  const count = text.includes('wrong-receipt') ? 99 : 4;
  const clips = text.includes('clipped-receipt') ? 1 : 0;
  if (strings) {
    process.stderr.write('samples=' + count + '; rate_Hz=48000; ');
    await new Promise(resolve => setTimeout(resolve, 5));
    process.stdout.write('separate stdout must not corrupt the stderr summary\\n');
    process.stderr.write('clips=' + clips + '; full_scale_Pa=200\\n');
  } else writeFileSync(join(dirname(output), 'output.provenance.json'), JSON.stringify({
    schema:'frankensim-music-render-provenance-v1', sample_rate_hz:48000,
    ...(args[0] === 'lip' && !text.includes('legacy') ? ${JSON.stringify(lipFields)} : {}),
    samples:count, clipped_samples:clips, full_scale_pa:200}));
}
`, {mode:0o700});
  const app = createNativeWindServer({engine, stringsEngine:engine, dist, tempRoot:dir});
  t.after(() => app.shutdown());
  await new Promise((accept, reject) => { app.server.once('error', reject); app.server.listen(0, '127.0.0.1', accept); });
  const url = `http://127.0.0.1:${app.server.address().port}`;
  const request = (path, init) => fetch(url + path, init);
  const status = await nativeWindStatus(undefined, request);
  const ready = async () => {
    for (let i = 0; i < 200; i++) {
      if (!(await nativeWindStatus(undefined, request)).busy) return;
      await new Promise(resolve => setTimeout(resolve, 5));
    }
    throw new Error('fixture cleanup did not finish');
  };
  return {request, status, bytes, ready};
}

test('lip render transports the original WAV and sidecar, with audio fallback for old servers and clients', {skip:process.platform === 'win32'}, async t => {
  const app = await server(t), source = 'frankensim-lip-performance-v1\n';
  const render = (input, request) => renderNativePerformance(input, [], app.status, {renderer:'lip'}, undefined, request);
  const result = await render(source, app.request);
  assert.deepEqual(Buffer.from(await result.wave.arrayBuffer()), app.bytes);
  assert.deepEqual(result.receipt, receipt(app.bytes, {renderer:'lip'}));
  assert.deepEqual(result.lipWindows.windows, [lipWindow]);
  assert.equal(Buffer.from(result.lipWindows.bytes).toString(), JSON.stringify({
    schema:'frankensim-music-render-provenance-v1', sample_rate_hz:48000, ...lipFields,
    samples:4, clipped_samples:0, full_scale_pa:200}));
  await app.ready();
  const legacy = await render(source + 'legacy\n', app.request);
  assert.equal(legacy.lipWindows, undefined);
  assert.deepEqual(legacy.receipt, result.receipt);
  await app.ready();
  const audio = await render(source, (url, options) => {
    delete options.headers['X-Native-Lip-Windows'];
    return app.request(url, options);
  });
  assert.equal(audio.lipWindows, undefined);
  assert.deepEqual(Buffer.from(await audio.wave.arrayBuffer()), app.bytes);
});

for (const renderer of ['wind', 'strings', 'resolved']) {
  test(`${renderer}: native service and client preserve WAV and expose matching pressure calibration`, {skip:process.platform === 'win32'}, async t => {
    const app = await server(t), header = {wind:'frankensim-reed-performance-v1',
      strings:'frankensim-material-strings-v3', resolved:'frankensim-resolved-dg-performance-v1'}[renderer];
    assert.equal(app.status.supportsPressureReceipts, true);
    const result = await renderNativePerformance(header + '\n', [], app.status, {renderer}, undefined, app.request);
    assert.deepEqual(Buffer.from(await result.wave.arrayBuffer()), app.bytes);
    assert.deepEqual(result.receipt, receipt(app.bytes, {renderer}));
    await app.ready();
    const legacy = await renderNativePerformance(header + '\nno-receipt\n', [], app.status, {renderer}, undefined, app.request);
    assert.equal(legacy.receipt, null); assert.deepEqual(Buffer.from(await legacy.wave.arrayBuffer()), app.bytes);
    await app.ready();
    const blob = await renderNativeWindBundle(header + '\n', [], app.status, {renderer}, undefined, app.request);
    assert.ok(blob instanceof Blob); assert.deepEqual(Buffer.from(await blob.arrayBuffer()), app.bytes);
    await app.ready();
    await assert.rejects(renderNativePerformance(header + '\nwrong-receipt\n', [], app.status,
      {renderer}, undefined, app.request), /calibration/);
    await app.ready();
    const clipped = await renderNativePerformance(header + '\nclipped-receipt\n', [], app.status,
      {renderer}, undefined, app.request);
    assert.equal(clipped.receipt.clippedSamples, 1);
  });
}

test('client refuses a corrupt or mismatched calibration header even on otherwise valid WAV', async () => {
  const bytes = wave(), status = {available:true, token:'test', maximumSourceBytes:1000, maximumOutputBytes:1000};
  for (const header of ['not JSON', 'x'.repeat(2049), JSON.stringify(receipt(bytes, {wavSha256:'0'.repeat(64)})),
    JSON.stringify(receipt(bytes, {renderer:'strings'}))]) {
    const request = async () => new Response(bytes, {headers:{'Content-Type':'audio/wav', [PRESSURE_RECEIPT_HEADER]:header}});
    await assert.rejects(renderNativePerformance('source', [], status, {}, undefined, request), /calibration/);
  }
});
