import test from 'node:test';
import assert from 'node:assert/strict';
import {readVoiceTrace, voiceTracePlan, voiceTraceWindow} from '../src/native-voice-trace.mjs';

const rate = 96000;
const header = (rows, extra = {}) => Buffer.from(JSON.stringify({
  schema:'frankensim-voice-glottal-trace-v1', columns:['gap_m','flow_m3_s','x_lower_m','x_upper_m'],
  dtype:'f32le', rate_hz:rate, rows, fold_length_m:0.014, input_blake3:'a'.repeat(64), wav_blake3:'b'.repeat(64), ...extra,
}));

test('G0 end-of-step crossing counts, median intervals and RMS use every native row, including narrow windows', () => {
  const gap = [1, 0, -1, 1, 0, 1, 1, 1, -1, 1];
  const data = Buffer.alloc(gap.length * 16);
  gap.forEach((g, i) => {
    data.writeFloatLE(g * 0.001, i * 16);
    data.writeFloatLE(0.0002, i * 16 + 4);
    data.writeFloatLE(NaN, i * 16 + 8);
    data.writeFloatLE(NaN, i * 16 + 12);
  });
  const trace = readVoiceTrace(header(gap.length), data);
  const result = voiceTraceWindow(trace, 1 / rate, 9 / rate);
  assert.equal(result.count, 8);
  assert.equal(result.crossings, 3);
  assert.equal(result.firstSeconds, 2 / rate);
  assert.equal(result.lastSeconds, 9 / rate);
  assert.equal(result.longestSeconds, 4 / rate);
  assert.equal(result.cycleHz, rate / 3.5);
  assert.equal(result.flowRms, Math.fround(0.0002));
  assert.equal(voiceTraceWindow(trace, 2 / rate, 5 / rate).cycleHz, null);
  assert.equal(voiceTraceWindow(trace, 5 / rate, 8 / rate).crossings, 0);
  assert.throws(() => voiceTraceWindow(trace, 0, 11 / rate), /interval/);
  assert.throws(() => voiceTraceWindow(trace, 0, 1 / rate), /two mechanics/);
});

test('plot reduction keeps single-step extrema of both signals and retains full-resolution RMS', () => {
  const rows = 48000, data = Buffer.alloc(rows * 16);
  data.writeFloatLE(0.001, 91 * 16);
  data.writeFloatLE(-0.001, 92 * 16);
  data.writeFloatLE(0.0004, 93 * 16 + 4);
  const result = voiceTraceWindow(readVoiceTrace(header(rows), data), 0, rows / rate);
  assert.ok(result.seconds.length < rows);
  assert.equal(result.crossings, 1);
  assert.equal(result.firstSeconds, 93 / rate);
  assert.equal(Math.min(...result.gapMm), Math.fround(-0.001) * 1000);
  assert.equal(Math.max(...result.gapMm), Math.fround(0.001) * 1000);
  assert.equal(Math.max(...result.flowMlS), Math.fround(0.0004) * 1e6);
  assert.ok(Math.abs(result.flowRms - Math.fround(0.0004) / Math.sqrt(rows)) < 1e-18);
});

test('trace admission refuses wrong clocks, fixed holes, partial data, nonfinite flow and oversized requests', () => {
  const plan = voiceTracePlan('audio 48000 2 2\n');
  assert.deepEqual(plan, {rows:4, rate});
  assert.throws(() => voiceTracePlan('audio 48000 2 2\nglottal_orifice 0.001'), /fixed/);
  assert.throws(() => voiceTracePlan('audio 48000 900000 2'), /16 MiB/);
  const data = Buffer.alloc(64);
  for (const fields of [{rows:5}, {columns:['flow_m3_s']}, {rate_hz:48000}, {rate_hz:'96000'}, {dtype:'f32be'}])
    assert.throws(() => readVoiceTrace(header(4, fields), data, plan));
  data.writeFloatLE(NaN, 4);
  assert.throws(() => readVoiceTrace(header(4), data), /step 1/);
});
