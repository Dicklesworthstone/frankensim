// Zero-mock Node E2E tests proving `examples/assemblies/pocket_watch_escapement.fsim`
// runs through the generic `fs-runtime-wasm` (`WasmRuntime`) binding with dynamic
// `SnapshotDescriptor` offsets (zero hard-coded 176-f64 layout, zero `engine-watch`),
// reproduces emergent steady-state amplitude & Airy negative rate shift, conserves
// energy, and responds in the predicted physical direction to card temperature changes
// (beads frankensim-rc-1109-root-3gc12.11.9 & .13.2).

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import {
  AssemblyRuntimeError,
  POCKET_WATCH_ASSETS,
  PocketWatchAssemblySession,
  SNAPSHOT_DESCRIPTOR_SCHEMA,
  WINDOW_LEDGER_SCHEMA,
  closedFormEscapementBalance,
  extractTurnPeaks,
  measureTailAmplitudeRad,
  measureTailFrequencyHz,
} from '../src/assemblyRuntime.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../../..');
const pkgDir = process.env.FS_RUNTIME_WASM_PKG
  ? path.resolve(process.env.FS_RUNTIME_WASM_PKG)
  : path.resolve(repoRoot, 'crates/fs-runtime-wasm/pkg');
const wasmJsPath = path.join(pkgDir, 'fs_runtime_wasm.js');
const hasWasmPkg = fs.existsSync(wasmJsPath);
const require = createRequire(import.meta.url);

function loadWatchAssets() {
  const fsimText = fs.readFileSync(path.join(repoRoot, POCKET_WATCH_ASSETS.assembly), 'utf8');
  const packs = POCKET_WATCH_ASSETS.packs.map(
    (rel) => new Uint8Array(fs.readFileSync(path.join(repoRoot, rel))),
  );
  return { fsimText, packs };
}

const f64Bits = (v) => {
  const buf = new ArrayBuffer(8);
  new Float64Array(buf)[0] = v;
  return new BigUint64Array(buf)[0];
};

test('closed-form escapement balance and peak/frequency helpers match declared geometry', () => {
  const nom = closedFormEscapementBalance({
    muPallet: 0.24,
    rhoOilKgM3: 843.5,
    nuOilM2S: 2.5e-5 + (4.7e-6 - 2.5e-5) / 6.0,
  });
  assert.ok(Math.abs(nom.freeFrequencyHz - 3.3784) < 1e-3);
  assert.ok(Math.abs(nom.steadyAmplitudeRad - 1.5739) < 1e-3);
});

test(
  'pocket_watch_escapement.fsim runs in compiled fs-runtime-wasm with emergent amplitude, Airy shift, closed ledger, and card sensitivity',
  { skip: !hasWasmPkg && `fs_runtime_wasm.js not built at ${wasmJsPath}; set FS_RUNTIME_WASM_PKG` },
  () => {
    const { WasmRuntime } = require(wasmJsPath);
    const { fsimText, packs } = loadWatchAssets();
    const enc = new TextEncoder();

    const hotPalletSrc = fsimText.replace(':query-at (T 323.15K', ':query-at (T 473.15K');
    const coldOilSrc = fsimText.replace('(temperature 323.15K', '(temperature 293.15K');
    assert.notEqual(hotPalletSrc, fsimText);
    assert.notEqual(coldOilSrc, fsimText);

    let nomSession;
    let hotSession;
    let coldSession;
    try {
      nomSession = PocketWatchAssemblySession.load(WasmRuntime, enc.encode(fsimText), packs);
      hotSession = PocketWatchAssemblySession.load(WasmRuntime, enc.encode(hotPalletSrc), packs);
      coldSession = PocketWatchAssemblySession.load(WasmRuntime, enc.encode(coldOilSrc), packs);
      // Dynamic SnapshotDescriptor discovery (zero hard-coded snapshot layout).
      assert.equal(nomSession.descriptor.schema, SNAPSHOT_DESCRIPTOR_SCHEMA);
      assert.equal(nomSession.descriptor.total_len, nomSession.snapshotLen);
      const turnDesc = nomSession.probe(POCKET_WATCH_ASSETS.turnProbe);
      assert.equal(turnDesc.quantity, 'angle');
      assert.throws(
        () => nomSession.probe('nonexistent_probe'),
        (err) => err instanceof AssemblyRuntimeError && err.code === 'unknown-probe',
      );

      // 1. Nominal 10 s run at 323.15 K (Bougoffa mu=0.24, Shell S2 pivot oil).
      const steps = Math.round(POCKET_WATCH_ASSETS.horizonS / POCKET_WATCH_ASSETS.dtS);
      const turnNom = nomSession.recordScalarTrace('turn', POCKET_WATCH_ASSETS.dtS, steps);
      assert.equal(turnNom.length, steps + 1);
      const peaksNom = extractTurnPeaks(turnNom);
      assert.ok(peaksNom.length >= 12, `expected >= 12 turning points, got ${peaksNom.length}`);
      const earlyAmp = peaksNom.slice(0, 4).reduce((a, b) => a + b, 0) / 4;
      const ampNom = measureTailAmplitudeRad(peaksNom, 8);
      const freqNom = measureTailFrequencyHz(turnNom, POCKET_WATCH_ASSETS.dtS, 8);
      const predNom = closedFormEscapementBalance({
        muPallet: 0.24,
        rhoOilKgM3: 843.5,
        nuOilM2S: 2.5e-5 + (4.7e-6 - 2.5e-5) / 6.0,
      });

      assert.ok(ampNom > earlyAmp + 0.4, `expected escapement pumping from ${earlyAmp} -> ${ampNom}`);
      assert.ok(
        Math.abs(ampNom - predNom.steadyAmplitudeRad) / predNom.steadyAmplitudeRad < 0.015,
        `nominal emergent amplitude ${ampNom} vs closed form ${predNom.steadyAmplitudeRad}`,
      );
      assert.ok(
        freqNom < predNom.freeFrequencyHz && (predNom.freeFrequencyHz - freqNom) / predNom.freeFrequencyHz < 0.01,
        `Airy negative rate shift expected: ${freqNom} Hz vs f0=${predNom.freeFrequencyHz} Hz`,
      );

      const ledgerNom = nomSession.ledger();
      assert.equal(ledgerNom.schema, WINDOW_LEDGER_SCHEMA);
      assert.ok(Math.abs(ledgerNom.totals.energy_residual_j) <= 1e-12);

      // 2. Same-ISA bit-for-bit determinism across checkpoint rewind.
      nomSession.rewind();
      assert.equal(nomSession.steps(), 0n);
      assert.equal(nomSession.timeS(), 0);
      const turnRepeat = nomSession.recordScalarTrace('turn', POCKET_WATCH_ASSETS.dtS, 500);
      for (const idx of [0, 100, 250, 500]) {
        assert.equal(f64Bits(turnRepeat[idx]), f64Bits(turnNom[idx]), `rewind bit mismatch at step ${idx}`);
      }

      // 3. Card sensitivity: hotter Bougoffa pallet friction (473.15 K, mu=0.39) lowers amplitude.
      const turnHot = hotSession.recordScalarTrace('turn', POCKET_WATCH_ASSETS.dtS, steps);
      const ampHot = measureTailAmplitudeRad(extractTurnPeaks(turnHot), 8);
      const predHot = closedFormEscapementBalance({
        muPallet: 0.39,
        rhoOilKgM3: 843.5,
        nuOilM2S: 2.5e-5 + (4.7e-6 - 2.5e-5) / 6.0,
      });
      assert.ok(
        Math.abs(ampHot - predHot.steadyAmplitudeRad) / predHot.steadyAmplitudeRad < 0.02 && ampHot < ampNom - 0.3,
        `hot pallet amplitude ${ampHot} vs closed form ${predHot.steadyAmplitudeRad} (nominal ${ampNom})`,
      );
      assert.ok(Math.abs(hotSession.ledger().totals.energy_residual_j) <= 1e-12);

      // 4. Card sensitivity: cooler Shell S2 pivot oil (293.15 K, higher viscosity) cuts amplitude further.
      const turnCold = coldSession.recordScalarTrace('turn', POCKET_WATCH_ASSETS.dtS, steps);
      const ampCold = measureTailAmplitudeRad(extractTurnPeaks(turnCold), 8);
      assert.ok(
        ampCold < ampNom * 0.6 && ampCold > 0.3,
        `cold oil amplitude ${ampCold} must drop sharply below nominal ${ampNom}`,
      );
      assert.ok(Math.abs(coldSession.ledger().totals.energy_residual_j) <= 1e-12);

      // 5. Refusal halts cleanly and rewind() restores unhalted t = 0 state.
      assert.throws(
        () => nomSession.step(-POCKET_WATCH_ASSETS.dtS),
        (err) => err instanceof AssemblyRuntimeError && err.code === 'invalid-dt',
      );
      assert.equal(nomSession.isHalted(), true);
      nomSession.rewind();
      assert.equal(nomSession.isHalted(), false);
      assert.equal(nomSession.steps(), 0n);
    } finally {
      nomSession?.dispose();
      hotSession?.dispose();
      coldSession?.dispose();
    }
  },
);
