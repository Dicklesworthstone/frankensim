// Real end-to-end Node integration tests proving `apps/instrument-lab`'s generic
// assembly runtime binding (`src/live/assemblyRuntime.mjs`) drives the drum and diaphragm
// through the compiled `fs-runtime-wasm` (`WasmRuntime`) with zero bespoke engine
// crate and zero hard-coded snapshot offsets (bead frankensim-rc-1109-root-3gc12.11.9).

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import {
  AssemblyRuntimeError,
  AssemblyRuntimeSession,
  DRUM_STRIKE_ASSETS,
  SNAPSHOT_DESCRIPTOR_SCHEMA,
  WINDOW_LEDGER_SCHEMA,
  framePacks,
  parseRuntimeRefusal,
  resolveDrumEngineMode,
} from '../src/live/assemblyRuntime.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../../..');
const nodePkg = path.resolve(repoRoot, 'crates/fs-runtime-wasm/pkg');
const webPkg = path.resolve(here, '../public/live/assembly');
// A normal web build should exercise the integration tests even on a
// checkout without a Node build. A half-installed pair must fail loudly.
const hasBinding = dir => ['fs_runtime_wasm.js', 'fs_runtime_wasm_bg.wasm']
  .some(file => fs.existsSync(path.join(dir, file)));
const selected = process.env.FS_RUNTIME_WASM_WEB || process.env.FS_RUNTIME_WASM_PKG
  || [nodePkg, webPkg].find(hasBinding);
const pkgDir = path.resolve(selected || nodePkg);

const require = createRequire(import.meta.url);
const wasmJsPath = path.join(pkgDir, 'fs_runtime_wasm.js');
const hasWasmPkg = Boolean(selected);
// A web build needs explicit initialization. The Node binding initializes itself.
// A missing explicitly selected build is a test failure, never a skipped check.
const api = hasWasmPkg ? require(wasmJsPath) : null;
if (api?.initSync) {
  api.initSync({ module: fs.readFileSync(path.join(pkgDir, 'fs_runtime_wasm_bg.wasm')) });
}

function loadDrumAssets() {
  const fsim = new Uint8Array(fs.readFileSync(path.join(repoRoot, DRUM_STRIKE_ASSETS.assembly)));
  const packs = DRUM_STRIKE_ASSETS.packs.map(
    (rel) => new Uint8Array(fs.readFileSync(path.join(repoRoot, rel))),
  );
  return { fsim, packs };
}

const f64Bits = (v) => {
  const buf = new ArrayBuffer(8);
  new Float64Array(buf)[0] = v;
  return new BigUint64Array(buf)[0];
};

const f32Bits = (arr, idx) => new Uint32Array(arr.buffer, arr.byteOffset, arr.length)[idx];

test('framePacks and engine mode resolution behave cleanly', () => {
  const a = new Uint8Array([1, 2, 3]);
  const b = new Uint8Array([4, 5]);
  const { bytes, lengths } = framePacks([a, b]);
  assert.deepEqual([...lengths], [3, 2]);
  assert.deepEqual([...bytes], [1, 2, 3, 4, 5]);
  assert.equal(parseRuntimeRefusal('{"code":"invalid-dt","stage":"step","message":"bad"}').code, 'invalid-dt');
  assert.equal(resolveDrumEngineMode(''), 'legacy');
  assert.equal(resolveDrumEngineMode('?engine=assembly'), 'assembly');
  assert.equal(resolveDrumEngineMode('?drumEngine=ASSEMBLY'), 'assembly');
  assert.equal(resolveDrumEngineMode('?engine=legacy'), 'legacy');
});

test(
  'paired microphones on the pressure actuator agree with both independent native renders at four steps per frame',
  { skip: !hasWasmPkg && `fs_runtime_wasm.js not built at ${wasmJsPath}; set FS_RUNTIME_WASM_PKG` },
  () => {
    const { WasmRuntime } = api;
    const bytes = (rel) => new Uint8Array(fs.readFileSync(path.join(repoRoot, rel)));
    const session = AssemblyRuntimeSession.load(WasmRuntime,
      bytes('examples/assemblies/diaphragm_pressure_step.fsim'),
      [bytes('crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk')]);
    try {
      const dt = 1 / 192000;
      const planar = new Float32Array(3072);
      const near = planar.subarray(0, 1536), far = planar.subarray(1536);
      if (typeof WasmRuntime.prototype.microphone_clock === 'function') {
        const expected = { dtS: dt, substeps: 4, sampleRateHz: 48000 };
        assert.deepEqual(session.microphoneClock('near'), expected);
        assert.deepEqual(session.microphoneClock('far'), expected);
        for (const stride of [1, 8]) {
          planar.fill(1);
          const bad = session.renderDualProbeBlock('near', 'far', dt, near, far, 1, stride);
          assert.equal(bad.refusal?.code, 'microphone-substeps-mismatch');
          assert.equal(bad.frames, 0);
          assert.ok(planar.every(p => p === 0));
          assert.equal(session.steps(), 0n);
        }
      }
      assert.throws(() => session.renderDualProbeBlock('near', 'far', dt,
        near, planar.subarray(1, 1537), 1, 4), /overlap/);
      assert.throws(() => session.renderDualProbeBlock('near', 'far', dt,
        near, far, Number.MIN_VALUE, 4), { code: 'invalid-full-scale' });
      assert.throws(() => session.renderAudioBlock('near', dt, 4,
        near, Number.MIN_VALUE), { code: 'invalid-full-scale' });
      assert.equal(session.steps(), 0n);
      // The drum clock must still refuse this assembly before any motion.
      const wrong = session.renderDualProbeBlock('near', 'far', 1 / 48000, near, far);
      assert.equal(wrong.refusal?.code, 'microphone-dt-mismatch');
      session.retrigger();
      for (let i = 0; i < near.length; i += 128) {
        const block = session.renderDualProbeBlock('near', 'far', dt,
          near.subarray(i, i + 128), far.subarray(i, i + 128), 1, 4);
        assert.equal(block.refusal, null);
        assert.equal(block.frames, 128);
      }
      assert.equal(session.steps(), 6144n);
      for (const [name, trace, distance] of [['near', near, 0.75], ['far', far, 1.5]]) {
        const arrival = trace.findIndex(x => x !== 0);
        assert.ok(Math.abs(arrival - distance * 48000 / 343.2) < 1);
        assert.ok(trace[arrival + 56] > 0);
        session.retrigger();
        const mono = new Float32Array(trace.length);
        const single = session.renderAudioBlock(name, dt, 4, mono);
        assert.equal(single.refusal, null);
        assert.equal(single.frames, trace.length);
        assert.deepEqual(trace, mono);
      }
      // A finite gain can still overflow Float32. Keep loud, finite samples
      // and stop both channels where the first unrepresentable sample occurs.
      const scale = 1e-42;
      const stop = near.findIndex(x => !Number.isFinite(Math.fround(x / scale)));
      assert.ok(stop > near.findIndex(x => x !== 0));
      for (const paired of [true, false]) {
        session.retrigger();
        const a = new Float32Array(320).fill(NaN);
        const b = new Float32Array(320).fill(NaN);
        const result = paired
          ? session.renderDualProbeBlock('far', 'near', dt, b, a, scale, 4)
          : session.renderAudioBlock('near', dt, 4, a, scale);
        assert.equal(result.refusal?.code, 'non-finite-audio');
        assert.equal(result.frames, stop);
        assert.ok(a.every(Number.isFinite) && Math.abs(a[stop - 1]) > 1);
        assert.ok(a.subarray(stop).every(x => x === 0));
        if (paired) assert.ok(b.every(x => x === 0));
        assert.equal(session.steps(), BigInt(4 * (paired ? stop + 1 : a.length)));
      }
    } finally {
      session.dispose();
    }
  },
);

function loadCell(name) {
  const bytes = rel => new Uint8Array(fs.readFileSync(path.join(repoRoot, rel)));
  return AssemblyRuntimeSession.load(api.WasmRuntime, bytes(`examples/assemblies/${name}.fsim`),
    [bytes('crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk'),
      bytes('examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk')]);
}

// G1. A volume change dV on an insulated gas adds stiffness γ p (dV/dq)² / V.
// For the fundamental of the circular film, (dV/dq)² = 4 A / (j² ρ h).
test(
  'the same PET film stiffens against a sealed nitrogen volume under a uniform pressure step',
  { skip: !hasWasmPkg && `fs_runtime_wasm.js not built at ${wasmJsPath}; set FS_RUNTIME_WASM_PKG` },
  () => {
    const session = loadCell('diaphragm_gas_spring');
    try {
      assert.equal(session.probe('chamber_pressure').unit, 'Pa');
      assert.notEqual(session.probe('chamber_pressure').kind, 'microphone');
      assert.equal(session.microphoneClock('chamber_pressure'), undefined);
      const j = 2.404825557695773, radius = 0.1, depth = 0.1, areaMass = 1390 * 0.0001;
      const bulk = 1.4 * 90000, volume = Math.PI * radius ** 2 * depth;
      const hz = Math.sqrt((800 * (j / radius) ** 2 + 4 * bulk / (depth * j ** 2)) / areaMass) / (2 * Math.PI);
      const crossings = [];
      let last = 0, drop = 0;
      for (let i = 0; i < 1536; i++) {
        for (let k = 0; k < 4; k++) session.step(1 / 192000);
        const { chamber_pressure: p, chamber_volume: v, near } = session.readNamedProbes();
        drop = Math.max(drop, 90000 - p);
        assert.ok(Math.abs(p - 90000 + bulk * (v / volume - 1)) < 0.01);
        if (i >= 480 && last <= 0 && near > 0) crossings.push(i);
        last = near;
      }
      assert.ok(drop > 1 && drop < 2 && crossings.length >= 4);
      const measured = 48000 * (crossings.length - 1) / (crossings.at(-1) - crossings[0]);
      assert.ok(Math.abs(measured / hz - 1) < 0.03, `${measured} Hz vs ${hz} Hz`);
    } finally {
      session.dispose();
    }
  },
);

// G1/G3. Volume depends on q_a − q_b, so the gas stiffness has eigenvalues
// zero and twice the single-face value. Both probes point out of the cell.
test('a sealed cell transmits a load in either direction without compressing under common motion',
  { skip: !hasWasmPkg && 'Build fs-runtime-wasm for the lab or Node' }, () => {
    const s = loadCell('pneumatic_coupling');
    const force = 0.03, area = Math.PI * 0.1 ** 2, depth = 0.1;
    const volume = area * depth, pressure = 90000, bulk = 1.4 * pressure;
    function run(a, b) {
      s.retrigger();
      s.setInput('drive_a', a);
      s.setInput('drive_b', b);
      const left = [], right = [], rises = [];
      let drop = 0;
      for (let i = 0; i < 1536; i++) {
        for (let k = 0; k < 4; k++) s.step(1 / 192000);
        const { side_a: x, side_b: y, cell_pressure: p, cell_volume: v } = s.readNamedProbes();
        // An outward load expands the sealed parcel. Check the signed
        // small-signal adiabatic law even when the two motions cancel.
        assert.ok(Math.abs(p - pressure + bulk * (v / volume - 1)) < 0.01);
        if (a === b) {
          assert.ok(Math.abs(v / volume - 1) < 1e-12);
          assert.ok(Math.abs(p - pressure) < 1e-8);
        }
        drop = Math.max(drop, pressure - p);
        if (i >= 480 && left.at(-1) <= 0 && x > 0) rises.push(i);
        left.push(x);
        right.push(y);
      }
      return { left, right, drop, rises };
    }
    try {
      const j = 2.404825557695773, surfaceMass = 1390 * 0.0001;
      const spring = 800 * (j / 0.1) ** 2, gas = 8 * bulk / (depth * j ** 2);
      for (const sign of [1, -1]) {
        const { left, right, drop, rises } = run(force, sign * force);
        assert.ok(left.every((x, i) => Math.abs(x + sign * right[i]) < 1e-10));
        const k = sign === 1 ? 0 : gas;
        const hz = Math.sqrt((spring + k) / surfaceMass) / (2 * Math.PI);
        assert.ok(rises.length >= 4);
        const measured = 48000 * (rises.length - 1) / (rises.at(-1) - rises[0]);
        assert.ok(Math.abs(measured / hz - 1) < 0.03, `${measured} Hz vs ${hz} Hz`);
        // The first peak of the lightly damped step is close to twice the static load share.
        const peak = 2 * force / area * k / (spring + k);
        assert.ok(Math.abs(drop - peak) < (k ? 0.03 * peak : 1e-8), `${drop} Pa vs ${peak} Pa`);
      }
      const forward = run(force, 0).right;
      assert.ok(forward.some(x => Math.abs(x) > 0.001));
      assert.deepEqual(run(0, -force).left, forward);
    } finally {
      s.dispose();
    }
  });

test(
  'drum_strike.fsim runs through apps/instrument-lab AssemblyRuntimeSession matching native Rust bits',
  { skip: !hasWasmPkg && `fs_runtime_wasm.js not built at ${wasmJsPath}; set FS_RUNTIME_WASM_PKG` },
  () => {
    const { WasmRuntime } = api;
    const { fsim, packs } = loadDrumAssets();
    let session;
    let audioSession;
    try {
      session = AssemblyRuntimeSession.load(WasmRuntime, fsim, packs);
      audioSession = AssemblyRuntimeSession.load(WasmRuntime, fsim, packs);
      // Dynamic descriptor & input discovery (zero hard-coded offsets).
      assert.equal(session.descriptor.schema, SNAPSHOT_DESCRIPTOR_SCHEMA);
      assert.equal(session.descriptor.total_len, session.snapshotLen);
      assert.equal(typeof session.descriptor.assembly, 'string');
      assert.deepEqual(
        session.inputs.map((i) => i.name),
        ['amb1', 'amb2'],
      );
      const mb = session.probe(DRUM_STRIKE_ASSETS.batterProbe);
      const mr = session.probe(DRUM_STRIKE_ASSETS.resonantProbe);
      assert.equal(mb.kind, 'microphone');
      assert.equal(mb.unit, 'Pa');
      assert.equal(mr.kind, 'microphone');
      assert.equal(mr.unit, 'Pa');
      assert.notEqual(mb.offset, mr.offset);

      // Unknown probe / input fail closed with typed errors.
      assert.throws(
        () => session.probe('nonexistent_probe'),
        (err) => err instanceof AssemblyRuntimeError && err.code === 'unknown-probe',
      );
      assert.throws(
        () => session.setInput('nonexistent_input', 1.0),
        (err) => err instanceof AssemblyRuntimeError,
      );
      assert.throws(
        () => session.setInput('amb1', Number.NaN),
        (err) => err instanceof AssemblyRuntimeError && err.code === 'invalid-input-value',
      );
      assert.throws(
        () => session.renderAudioBlock('mb', DRUM_STRIKE_ASSETS.dtS, 0, new Float32Array(4)),
        (err) => err instanceof AssemblyRuntimeError && err.code === 'invalid-substeps',
      );

      // Step 240 frames @ 48 kHz and verify exact native parity pins + acoustic polarity.
      const dt = DRUM_STRIKE_ASSETS.dtS;
      const mbTrace = [];
      const mrTrace = [];
      for (let k = 0; k < 240; k += 1) {
        assert.equal(session.step(dt), BigInt(k + 1));
        const named = session.readNamedProbes();
        mbTrace.push(named.mb);
        mrTrace.push(named.mr);
      }
      assert.ok(mbTrace.slice(0, 48).every((v) => v === 0));
      assert.ok(mrTrace.slice(0, 48).every((v) => v === 0));
      const firstArrival = (xs) => {
        const pk = xs.reduce((a, v) => Math.max(a, Math.abs(v)), 0);
        return xs.find((v) => Math.abs(v) > 1e-3 * pk);
      };
      assert.ok(firstArrival(mbTrace) < 0 && firstArrival(mrTrace) > 0);
      assert.ok(Math.abs(mbTrace[238] - -18.529363842422068) <= 1e-10);
      assert.ok(Math.abs(mrTrace[238] - -12.80474246230435) <= 1e-10);

      const ledger = session.ledger();
      assert.equal(ledger.schema, WINDOW_LEDGER_SCHEMA);
      assert.equal(typeof ledger.overall_color?.color, 'string');
      assert.equal(typeof ledger.totals.stored_change_j, 'number');
      assert.equal(typeof ledger.totals.boundary_energy_in_j, 'number');
      assert.equal(typeof ledger.totals.dissipated_j, 'number');
      assert.equal(typeof ledger.totals.sink_heat_j, 'number');
      assert.ok(Math.abs(ledger.totals.energy_residual_j) < 1e-10);

      // Same-ISA bit-for-bit f64 determinism across checkpoint retrigger.
      session.retrigger();
      for (let k = 0; k < 239; k += 1) session.step(dt);
      const repeat238 = session.readNamedProbes();
      assert.equal(f64Bits(repeat238.mb), f64Bits(mbTrace[238]));
      assert.equal(f64Bits(repeat238.mr), f64Bits(mrTrace[238]));

      // Zero-allocation mono AudioWorklet render_f32 matches native f32 pin bit-for-bit.
      for (let k = 0; k < 100; k += 1) audioSession.step(dt);
      const block = new Float32Array(16);
      const res = audioSession.renderAudioBlock('mb', dt, 1, block);
      assert.equal(res.frames, 16);
      assert.equal(res.refusal, null);
      assert.equal(f32Bits(block, 15), 0x41de6933);

      // Checkpoint/restore retrigger reproduces the exact same strike bit-for-bit without reload.
      audioSession.retrigger();
      assert.equal(audioSession.steps(), 0n);
      assert.equal(audioSession.timeS(), 0);
      for (let k = 0; k < 100; k += 1) audioSession.step(dt);
      const block2 = new Float32Array(16);
      const res2 = audioSession.renderAudioBlock('mb', dt, 1, block2);
      assert.equal(res2.frames, 16);
      assert.deepEqual([...block2], [...block]);

      // Dual-probe block renderer drives both mics with fullScale normalization and zero refusal.
      session.retrigger();
      const bBuf = new Float32Array(240);
      const rBuf = new Float32Array(240);
      const dual = session.renderDualProbeBlock('mb', 'mr', dt, bBuf, rBuf, DRUM_STRIKE_ASSETS.fullScalePa);
      assert.equal(dual.frames, 240);
      assert.equal(dual.refusal, null);
      assert.ok(dual.peakFirst > 15, `expected batter mic peak > 15 Pa, got ${dual.peakFirst}`);
      assert.ok(dual.peakSecond > 10, `expected resonant mic peak > 10 Pa, got ${dual.peakSecond}`);
      assert.equal(bBuf[238], Math.fround(mbTrace[238] / DRUM_STRIKE_ASSETS.fullScalePa));
      assert.equal(rBuf[238], Math.fround(mrTrace[238] / DRUM_STRIKE_ASSETS.fullScalePa));

      // Live interactive input update (setInput) changes physical pressure evolution.
      session.retrigger();
      const baseAmb1 = session.input('amb1').default_value;
      session.setInput('amb1', baseAmb1 + 200);
      const bPerturbed = new Float32Array(240);
      const rPerturbed = new Float32Array(240);
      const pertRes = session.renderDualProbeBlock('mb', 'mr', dt, bPerturbed, rPerturbed, DRUM_STRIKE_ASSETS.fullScalePa);
      assert.equal(pertRes.frames, 240);
      assert.equal(pertRes.refusal, null);
      assert.notEqual(
        bPerturbed[238],
        bBuf[238],
        'perturbing declared input amb1 must change emitted batter microphone pressure',
      );

      // Refusal halts with exact silence and once-delivered refusal, then recovers cleanly via retrigger().
      const bad = new Float32Array([1, 2, 3, 4]);
      const badRes = session.renderAudioBlock('mb', -dt, 1, bad);
      assert.equal(badRes.frames, 0);
      assert.deepEqual([...bad], [0, 0, 0, 0]);
      assert.equal(badRes.refusal?.code, 'invalid-dt');
      assert.equal(session.isHalted(), true);
      assert.equal(session.takeRefusal(), null);

      session.retrigger();
      assert.equal(session.isHalted(), false);
      assert.equal(session.steps(), 0n);

      // Dual-probe renderer also halts with exact silence on invalid dt and recovers cleanly.
      const badFirst = new Float32Array([1, 2, 3, 4]);
      const badSecond = new Float32Array([5, 6, 7, 8]);
      const badDual = session.renderDualProbeBlock('mb', 'mr', -dt, badFirst, badSecond);
      assert.equal(badDual.frames, 0);
      assert.deepEqual([...badFirst], [0, 0, 0, 0]);
      assert.deepEqual([...badSecond], [0, 0, 0, 0]);
      assert.equal(badDual.refusal?.code, 'invalid-dt');
      assert.equal(session.isHalted(), true);
      session.retrigger();
      assert.equal(session.isHalted(), false);
    } finally {
      session?.dispose();
      audioSession?.dispose();
    }
  },
);
