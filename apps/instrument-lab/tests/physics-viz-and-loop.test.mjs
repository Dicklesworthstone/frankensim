import assert from "node:assert/strict";
import test from "node:test";
import {
  decomposePitchMicrostructure,
  estimateLocalF0Hz,
  extractPeriodSlices,
  hzToSemitones,
  renderPitchRibbon,
  renderWaveformRidges,
} from "../src/physics_viz.ts";
import {
  DEFAULT_LOOP_FADE_SAMPLES,
  applyLoopEdgeFade,
  buildCrossfadedLoopSlice,
  clampLoopRange,
  formatParamsJson,
  preservePlayheadOnSwap,
  setLoopEnd,
  setLoopStart,
} from "../src/loop_control.ts";

test("extractPeriodSlices aligns rising zero crossings and distinguishes pure sine vs steepened N-wave", () => {
  const sr = 48_000;
  const f0 = 240; // exact 200 samples/period
  const n = Math.floor(sr * 0.5);
  const sine = new Float32Array(n);
  const nwave = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const phase = ((i * f0) / sr) % 1;
    sine[i] = Math.sin(2 * Math.PI * phase);
    // Asymmetric brassy N-wave: steep upward rise over 4% of period, slow decay over 96%.
    nwave[i] = phase < 0.04 ? -1 + (2 * phase) / 0.04 : 1 - (2 * (phase - 0.04)) / 0.96;
  }
  const sineSlices = extractPeriodSlices(sine, sr, f0, {
    startSec: 0.1,
    endSec: 0.3,
    stepSec: 0.1,
    cycles: 2,
    points: 160,
  });
  const nSlices = extractPeriodSlices(nwave, sr, f0, {
    startSec: 0.1,
    endSec: 0.3,
    stepSec: 0.1,
    cycles: 2,
    points: 160,
  });
  assert.equal(sineSlices.length, 3);
  for (const s of sineSlices) {
    assert.equal(s.waveform.length, 161);
    assert.ok(Math.abs(s.waveform[0]) < 0.05, `expected rising zero crossing, got ${s.waveform[0]}`);
    assert.ok(s.waveform[5] > 0, "expected positive slope at rising zero crossing");
    // Analytical steepening index for pure sine is sqrt(2) ~= 1.4142.
    assert.ok(
      Math.abs(s.steepeningIndex - Math.SQRT2) < 0.03,
      `sine steepening=${s.steepeningIndex}`,
    );
  }
  for (const s of nSlices) {
    assert.ok(
      s.steepeningIndex > 10.0,
      `expected sharp steepening index for N-wave, got ${s.steepeningIndex}`,
    );
  }
  // Silent input yields zero steepening.
  const silent = extractPeriodSlices(new Float32Array(4800), sr, f0, { stepSec: 0.05 });
  for (const s of silent) assert.equal(s.steepeningIndex, 0);
});

test("extractPeriodSlices rejects invalid parameters fail-closed", () => {
  const buf = new Float32Array(100);
  assert.throws(() => extractPeriodSlices(buf, 0, 220), RangeError);
  assert.throws(() => extractPeriodSlices(buf, 48000, 220, { stepSec: -1 }), RangeError);
  assert.throws(() => extractPeriodSlices(buf, 48000, 220, { points: 4 }), RangeError);
});

test("decomposePitchMicrostructure amplifies vibrato and clamps octave steps cleanly", () => {
  assert.ok(Math.abs(hzToSemitones(440) - 69) < 1e-12);
  assert.ok(Number.isNaN(hzToSemitones(0)));

  const rate = 60;
  const n = 120;
  const times = Float64Array.from({ length: n }, (_, i) => i / rate);
  const vibHz = Float64Array.from({ length: n }, (_, i) => {
    const semi = 69 + 0.15 * Math.sin(2 * Math.PI * 5 * (i / rate));
    return 440 * 2 ** ((semi - 69) / 12);
  });
  const dec = decomposePitchMicrostructure(times, vibHz, 1 / 5, 0.4, 3.0);
  // Interior vibrato peak (~0.15 st) is amplified ~3x (~0.45 st) around steady 69.
  let maxDisp = 0;
  for (let i = 20; i < 100; i++) {
    assert.ok(Math.abs(dec.steadySemi[i] - 69) < 0.03);
    maxDisp = Math.max(maxDisp, Math.abs(dec.displaySemi[i] - 69));
  }
  assert.ok(maxDisp > 0.38 && maxDisp < 0.52, `maxDisp=${maxDisp}`);

  // Octave jump: wiggle must be clamped strictly to +-0.4 st so no huge spike appears.
  const stepHz = Float64Array.from({ length: n }, (_, i) => (i < 60 ? 220 : 440));
  const decStep = decomposePitchMicrostructure(times, stepHz, 0.2, 0.4, 3.0);
  for (let i = 0; i < n; i++) {
    assert.ok(Math.abs(decStep.wiggleSemi[i]) <= 0.4 + 1e-12);
  }
});

test("renderWaveformRidges uses destination-out self-occlusion and renderPitchRibbon executes cleanly", () => {
  const ops = [];
  const makeCtx = () => ({
    save() {},
    restore() {},
    setTransform() {},
    clearRect() {},
    fillRect() {},
    beginPath() {},
    rect() {},
    clip() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    fill() { ops.push(this.globalCompositeOperation); },
    stroke() {},
    drawImage() {},
    fillText() {},
    globalCompositeOperation: "source-over",
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "miter",
    lineCap: "butt",
    font: "",
  });
  const mainCtx = makeCtx();
  const layerCtx = makeCtx();
  const offscreen = { width: 10, height: 10, getContext: () => layerCtx };
  const slices = extractPeriodSlices(
    Float32Array.from({ length: 12000 }, (_, i) => Math.sin((2 * Math.PI * 220 * i) / 48000)),
    48000,
    220,
    { stepSec: 0.05, points: 32 },
  );
  renderWaveformRidges(mainCtx, offscreen, 640, 320, [
    { label: "trumpet 1", color: "#ff5d8f", slices, badge: "Bb4" },
  ], 0.2);
  assert.ok(ops.includes("destination-out"), "expected destination-out self-occlusion pass");

  const track = decomposePitchMicrostructure([0, 0.1, 0.2], [440, 442, 439]);
  renderPitchRibbon(mainCtx, 640, 100, [{ label: "trumpet 1", color: "#ff5d8f", track }], 0.1, {
    barTimesSec: [0, 0.15],
  });
  // Degenerate custom lowSemi === highSemi and spanSec === 0 must not throw or divide by zero.
  renderPitchRibbon(mainCtx, 640, 100, [{ label: "t", color: "#fff", track }], 0.1, {
    lowSemi: 60,
    highSemi: 60,
  });
  renderWaveformRidges(mainCtx, offscreen, 640, 320, [], 0.1, { spanSec: 0 });
  // Real-PCM autocorrelation f0 estimator identifies a 240 Hz wave accurately and returns NaN on silence.
  const sr = 48_000;
  const wave240 = Float32Array.from({ length: 12000 }, (_, i) => Math.sin((2 * Math.PI * 240 * i) / sr));
  const fEst = estimateLocalF0Hz(wave240, sr, 0.12);
  assert.ok(Math.abs(fEst - 240) < 2.0, `fEst=${fEst}`);
  assert.ok(Number.isNaN(estimateLocalF0Hz(new Float32Array(12000), sr, 0.12)));
});

test("loop_control enforces valid ranges, click-free 256-sample edge fades, and A/B playhead preservation", () => {
  assert.equal(clampLoopRange(0, 1, 0), null);
  assert.deepEqual(clampLoopRange(5, 2, 10), { startSec: 2, endSec: 5 });
  const r1 = setLoopStart(null, 3.0, 10.0);
  assert.deepEqual(r1, { startSec: 3.0, endSec: 10.0 });
  const r2 = setLoopEnd(r1, 6.5, 10.0);
  assert.deepEqual(r2, { startSec: 3.0, endSec: 6.5 });
  // Setting end before start shifts start cleanly while maintaining minimum span.
  const r3 = setLoopEnd(r2, 2.0, 10.0, 0.25);
  assert.ok(r3 && r3.endSec === 2.0 && r3.endSec - r3.startSec >= 0.25 - 1e-12);

  // Playhead stays inside loop across an A/B clip swap to a shorter clip.
  const swapped = preservePlayheadOnSwap(5.0, 4.0, {
    enabled: true,
    range: { startSec: 2.0, endSec: 6.0 },
  });
  assert.deepEqual(swapped.loop, { enabled: true, range: { startSec: 2.0, endSec: 4.0 } });
  assert.equal(swapped.offsetSec, 2.0);

  const src = new Float32Array(2048).fill(1.0);
  const sliced = buildCrossfadedLoopSlice(src, 100, 1100, DEFAULT_LOOP_FADE_SAMPLES);
  assert.equal(sliced.length, 1000);
  assert.equal(sliced[0], 0);
  assert.equal(sliced[sliced.length - 1], 0);
  assert.equal(sliced[500], 1.0);
  assert.ok(sliced[128] > 0.49 && sliced[128] < 0.51);

  // Short slice clamps fade cleanly to floor(n / 2).
  const tiny = new Float32Array(10).fill(2.0);
  applyLoopEdgeFade(tiny, 256);
  assert.equal(tiny[0], 0);
  assert.equal(tiny[9], 0);
  assert.ok(tiny[4] > 0);

  // Deterministic sorted-key JSON export.
  assert.equal(formatParamsJson({ z: 1, a: 2 }), '{\n  "a": 2,\n  "z": 1\n}\n');
});
