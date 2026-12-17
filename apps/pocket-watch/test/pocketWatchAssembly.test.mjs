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
import {
  ASSEMBLY_WATCH_FREE_FREQUENCY_HZ,
  ASSEMBLY_WATCH_REGIMES,
  AssemblyWatchAdapter,
  applyAssemblyWatchRegime,
} from '../src/assemblyWatchAdapter.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../../..');
const nodePkg = path.resolve(
  process.env.FS_RUNTIME_WASM_PKG || path.join(repoRoot, 'crates/fs-runtime-wasm/pkg'),
  'fs_runtime_wasm.js',
);
const webPkg = new URL('../public/assembly/fs_runtime_wasm.js', import.meta.url);
const useNode = Boolean(process.env.FS_RUNTIME_WASM_PKG) || fs.existsSync(nodePkg);
const skip = !useNode && !fs.existsSync(webPkg) &&
  'build the assembly runtime with npm run wasm:assembly or set FS_RUNTIME_WASM_PKG';

async function loadRuntime() {
  if (useNode) return createRequire(import.meta.url)(nodePkg);
  const pkg = await import(webPkg.href);
  const bytes = fs.readFileSync(new URL('fs_runtime_wasm_bg.wasm', webPkg));
  await pkg.default({ module_or_path: bytes });
  return pkg;
}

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
  { skip },
  async () => {
    const { WasmRuntime } = await loadRuntime();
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

test(
  'AssemblyWatchAdapter drives WatchSnapshot, live ledger, reset, and card-backed regime switching through compiled fs-runtime-wasm',
  { skip },
  async () => {
    const { WasmRuntime } = await loadRuntime();
    const { fsimText, packs } = loadWatchAssets();

    // Fail-closed regime rewriter rejects unknown regime names and missing tokens.
    assert.throws(() => applyAssemblyWatchRegime(fsimText, 'unknown_regime'), RangeError);
    assert.throws(() => applyAssemblyWatchRegime('(assembly "empty")', 'hot_pallet_473k'), RangeError);
    assert.equal(ASSEMBLY_WATCH_REGIMES.length, 3);

    const adapter = new AssemblyWatchAdapter(WasmRuntime, fsimText, packs);
    try {
      assert.equal(adapter.isAssemblyEngine(), true);
      assert.equal(adapter.assemblyName(), 'pocket_watch_escapement');
      assert.match(adapter.status_label(), /CORE \.FSIM.*323 K NOMINAL/);

      // t = 0 snapshot starts aligned (zero initial clock drift, 12 display nodes).
      const snap0 = adapter.watchSnapshot();
      assert.equal(snap0.nodes.length, 12);
      assert.equal(snap0.balanceOmegaRadS, 16.7);
      assert.equal(snap0.watchDisplayedTimeS - snap0.labTimeS, 0);
      assert.equal(adapter.ledger_steps(), 0n);

      // Stepping 1 ms off theta = 0 anchors the cycle epoch without counting a spurious beat.
      adapter.step(0.001);
      assert.equal(adapter.ledger_steps(), 1n);
      assert.equal(adapter.watchSnapshot().totalBeats, 0);
      // G1: the step's angle change uses the midpoint speed. The displayed
      // endpoint speed must differ from that mean for a decelerating balance.
      const first = adapter.watchSnapshot();
      const mean = (first.balanceAngleRad - snap0.balanceAngleRad) / 0.001;
      assert.ok(first.balanceOmegaRadS < mean);
      assert.ok(Math.abs(first.balanceOmegaRadS + snap0.balanceOmegaRadS - 2 * mean) < 1e-12);

      // Step the remaining 9.999 s at 50 ms chunks (exact 1 ms kernel steps inside fs-runtime-wasm).
      adapter.step(0.049);
      for (let i = 1; i < 200; i += 1) {
        adapter.step(0.05);
      }
      const snapNom = adapter.watchSnapshot();
      assert.equal(adapter.ledger_steps(), 10_000n);
      assert.ok(Math.abs(adapter.ledger_energy_residual_j()) <= 1e-12);
      assert.ok(adapter.ledger_dissipated_j() > 0);
      assert.ok(adapter.mechanical_heat_w() > 0);
      assert.ok(snapNom.totalBeats >= 60, `expected >= 60 beats, got ${snapNom.totalBeats}`);
      assert.ok(
        snapNom.watchDisplayedTimeS - snapNom.labTimeS < 0,
        `Airy negative rate shift must yield negative clock drift, got ${snapNom.watchDisplayedTimeS - snapNom.labTimeS} s`,
      );
      assert.ok(
        Math.abs(snapNom.balanceAmplitudeDeg - 90.2) < 2.0,
        `expected nominal emergent amplitude ~90.2 deg, got ${snapNom.balanceAmplitudeDeg}`,
      );
      const freqNom = adapter.observedFrequencyHz();
      assert.ok(
        freqNom !== null && freqNom < ASSEMBLY_WATCH_FREE_FREQUENCY_HZ && snapNom.measuredRateSPerDay < 0,
        `expected Airy negative rate shift, got freq=${freqNom}, rate=${snapNom.measuredRateSPerDay} s/d`,
      );

      // Honest silent audio (no synthetic tick fabrication without a microphone probe).
      const audio = adapter.render_audio_block(256);
      assert.equal(audio.length, 256);
      assert.ok(audio.every((s) => s === 0));

      // Bit-for-bit checkpoint reset restores t = 0 and reproduces the exact same angle.
      const digestBeforeReset = adapter.state_digest_hex();
      adapter.reset();
      assert.equal(adapter.ledger_steps(), 0n);
      assert.equal(adapter.watchSnapshot().balanceOmegaRadS, snap0.balanceOmegaRadS);
      assert.equal(adapter.watchSnapshot().totalBeats, 0);
      for (let i = 0; i < 200; i += 1) {
        adapter.step(0.05);
      }
      assert.equal(
        f64Bits(adapter.watchSnapshot().balanceAngleRad),
        f64Bits(snapNom.balanceAngleRad),
        'reset() must reproduce balanceAngleRad bit-for-bit',
      );
      assert.equal(adapter.state_digest_hex(), digestBeforeReset);

      // Switch to 473 K Hot Pallet regime (Bougoffa mu=0.39) -> emergent amplitude drops.
      adapter.setRegime('hot_pallet_473k');
      assert.equal(adapter.ledger_steps(), 0n);
      assert.equal(adapter.watchSnapshot().balanceOmegaRadS, snap0.balanceOmegaRadS);
      assert.match(adapter.status_label(), /473 K PALLET/);
      for (let i = 0; i < 200; i += 1) {
        adapter.step(0.05);
      }
      const ampHotDeg = adapter.watchSnapshot().balanceAmplitudeDeg;
      assert.ok(
        ampHotDeg < snapNom.balanceAmplitudeDeg - 15.0 && ampHotDeg > 55.0,
        `hot pallet amplitude ${ampHotDeg} deg should drop sharply below nominal ${snapNom.balanceAmplitudeDeg} deg`,
      );
      assert.ok(Math.abs(adapter.ledger_energy_residual_j()) <= 1e-12);

      // Switch to 293 K Cold Shell S2 Oil regime -> emergent amplitude drops further.
      adapter.setRegime('cold_oil_293k');
      assert.equal(adapter.watchSnapshot().balanceOmegaRadS, snap0.balanceOmegaRadS);
      assert.match(adapter.status_label(), /293 K COLD OIL/);
      for (let i = 0; i < 200; i += 1) {
        adapter.step(0.05);
      }
      const ampColdDeg = adapter.watchSnapshot().balanceAmplitudeDeg;
      assert.ok(
        ampColdDeg < ampHotDeg - 15.0 && ampColdDeg > 20.0,
        `cold oil amplitude ${ampColdDeg} deg should drop sharply below hot pallet ${ampHotDeg} deg`,
      );
      assert.ok(Math.abs(adapter.ledger_energy_residual_j()) <= 1e-12);

      // Failed setRegime on a bad assembly missing the `turn` probe must throw cleanly
      // and leave the existing live session intact (no leaked or broken handle).
      const savedBase = adapter._baseFsimText;
      adapter._baseFsimText = savedBase.replaceAll('"turn"', '"renamed_turn"');
      try {
        assert.throws(
          () => adapter.setRegime('nominal_323k'),
          (err) => err instanceof AssemblyRuntimeError && err.code === 'unknown-probe',
        );
        adapter._baseFsimText = savedBase.replace('"angular-velocity" :dims (0 0 -1', '"angle" :dims (0 0 0');
        assert.throws(
          () => adapter.setRegime('nominal_323k'),
          (err) => err instanceof AssemblyRuntimeError && err.code === 'invalid-balance-probe',
        );
      } finally {
        adapter._baseFsimText = savedBase;
      }
      assert.equal(adapter.regime().id, 'cold_oil_293k');
      assert.equal(adapter.ledger_steps(), 10_000n);
      adapter.step(0.001);
      assert.equal(adapter.ledger_steps(), 10_001n);
    } finally {
      adapter.dispose();
    }
  },
);
