// Execute the actual worker selection/rebuild path with recording WASM and
// browser boundaries. These tests check delivery of physical inputs, not sound.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { runInNewContext } from 'node:vm';
import { createHash, webcrypto } from 'node:crypto';
import { gasSourcePacket } from '../public/live/gas-sources.js';
import { pressureGain, settleSnare } from '../public/live/kit/levels.js';

const url = new URL('../public/live/kit/worker.js', import.meta.url);
const source = (await readFile(url, 'utf8'))
  .replace(/^import .*;\n/gm, '')
  .replaceAll('import.meta.url', JSON.stringify(url.href));

async function run(gasRecord, { copies = true, slowFirst = false, refuseFine = false, gain, monitorTable,
  missingWithGas = false, refuseGas = false, scales = [3, 5], materials, msPerRead = 1,
  missingWithMaterials = false, refuseMaterials = false,
  missingWithBendingLoss = false, refuseBendingLoss = false, gasSources,
  missingWithEnvironment = false, refuseEnvironment = false,
  missingWithGasSources = false, refuseGasSources = false, missingWithStatedUnknown = false, refuseAt = [] } = {}) {
  const calls = [], messages = [], kept = [];
  let id = 0, active = 0, clock = 0, attached = 0, correctionCalls = 0;
  function piece(name, scale, record, materials) {
    // a physical refusal on one grid, through every constructor (the closed hi-hat's pedal load at 8x)
    if (refuseAt.includes(scale)) throw new Error('hi-hat initial load did not become quiescent within 8.5 s');
    const instance = {
      id: ++id, name, scale, record, materials,
      copy() {
        if (!copies) throw new Error('old engine cannot copy');
        const copy = { ...this }; kept.push(copy); return copy;
      },
      strike() {}, radius() { return 0.2; }, free() {}, asleep() { return true; },
      render(n) { active = this.id; return new Float32Array(n); },
      info() { return JSON.stringify({ piece: name, gasRecord: record, materials }); },
      surfaceXY() { return new Float32Array([0, 0]); }, surfaceH() { return 0.01; },
    };
    return instance;
  }
  class KitPiece {
    constructor(name, scale) { calls.push(['default', name, scale]); return piece(name, scale); }
    static withGas(name, scale, record) {
      calls.push(['gas', name, scale, record]);
      if (refuseGas) throw new Error('outside admitted gas domain');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record);
    }
    static withMaterials(name, scale, record, ...inputs) {
      calls.push(['materials', name, scale, record, ...inputs]);
      if (refuseMaterials) throw new Error('material card has no admitted isotropic elasticity');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3 });
    }
    static withMaterialBendingLoss(name, scale, record, ...inputs) {
      calls.push(['bending', name, scale, record, ...inputs]);
      if (refuseBendingLoss) throw new Error('bending-viscosity source must cover internal Nyquist');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3, bendingLoss: { model: 'kelvin-voigt-plane-stress' } });
    }
    static withMaterialsStatedUnknownFilmLoss(name, scale, record, ...inputs) {
      calls.push(['stated-unknown', name, scale, record, ...inputs]);
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3, filmLossStatedUnknown: 'receipt' });
    }
    static withMaterialsStatedUnknownFilmLossAndGasSources(name, scale, record, ...inputs) {
      calls.push(['source-stated-unknown', name, scale, record, ...inputs]);
      if (refuseGasSources) throw new Error('canonical gas source domain refused');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3, filmLossStatedUnknown: 'receipt' });
    }
    static withGasSources(name, scale, record, ...inputs) {
      calls.push(['source-gas', name, scale, record, ...inputs]);
      if (refuseGasSources) throw new Error('canonical gas source domain refused');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record);
    }
    static withMaterialsAndGasSources(name, scale, record, ...inputs) {
      calls.push(['source-materials', name, scale, record, ...inputs]);
      if (refuseGasSources) throw new Error('canonical gas source domain refused');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3 });
    }
    static withMaterialBendingLossAndGasSources(name, scale, record, ...inputs) {
      calls.push(['source-bending', name, scale, record, ...inputs]);
      if (refuseGasSources) throw new Error('canonical gas source domain refused');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3, bendingLoss: { model: 'kelvin-voigt-plane-stress' } });
    }
    static withMaterialEnvironment(name, scale, record, ...inputs) {
      calls.push(['environment', name, scale, record, ...inputs]);
      if (refuseEnvironment) throw new Error('secondary material environment: source claims disagree on coordinate semantics');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3, environments: inputs.slice(8, 11), lossModel: inputs[11] });
    }
    static withMaterialEnvironmentAndGasSources(name, scale, record, ...inputs) {
      calls.push(['source-environment', name, scale, record, ...inputs]);
      if (refuseEnvironment) throw new Error('secondary material environment: source claims disagree on coordinate semantics');
      if (refuseGasSources) throw new Error('canonical gas source domain refused');
      if (refuseFine && scale < 5) throw new Error('fine grid needs another mechanical clock');
      return piece(name, scale, record, { importedPacks: 3, environments: inputs.slice(8, 11), lossModel: inputs[11] });
    }
  }
  if (missingWithGas) KitPiece.withGas = undefined;
  if (missingWithMaterials) KitPiece.withMaterials = undefined;
  if (missingWithBendingLoss) KitPiece.withMaterialBendingLoss = undefined;
  if (missingWithStatedUnknown) {
    KitPiece.withMaterialsStatedUnknownFilmLoss = undefined;
    KitPiece.withMaterialsStatedUnknownFilmLossAndGasSources = undefined;
  }
  if (missingWithEnvironment) {
    KitPiece.withMaterialEnvironment = undefined;
    KitPiece.withMaterialEnvironmentAndGasSources = undefined;
  }
  if (missingWithGasSources) {
    KitPiece.withGasSources = undefined;
    KitPiece.withMaterialsAndGasSources = undefined;
    KitPiece.withMaterialBendingLossAndGasSources = undefined;
  }
  const self = { postMessage(message) { messages.push(message); } };
  const requests = [];
  runInNewContext(source, { self, KitPiece, init: async () => {}, gasSourcePacket, settleSnare, pressureGain, crypto: webcrypto,
    createLane: () => { attached++; return { frame: 0 }; }, levelFix: () => { correctionCalls++; return 2; },
    Float32Array, Uint8Array, Uint32Array, URL, TextEncoder,
    performance: { now() { clock += slowFirst && active === 1 ? 10 : msPerRead; return clock; } },
    fetch: async (url) => {
      requests.push(url.pathname.split('/').at(-1));
      return { ok: true, clone() { return this; }, arrayBuffer: async () => new ArrayBuffer(0),
        json: async () => monitorTable };
    },
  });
  await self.onmessage({ data: { type: 'init', piece: 'snare', gasRecord, gasSources, materials, gain, port: {}, scales } });
  return { calls, messages, kept, attached, correctionCalls, requests };
}

test('only a listening mix requests the matching preloaded calibration', async () => {
  const monitorTable = { wasmSha256: createHash('sha256').digest('hex'), snarePreloadSettled: true,
    reference: 5, pieces: { snare: { 5: { level: 1, peak: 3 } } } };
  const raw = await run(undefined, { monitorTable });
  assert.deepEqual(raw.requests, ['engine_bg.wasm']);
  assert.equal(raw.messages.at(-1).pressureGain, 1 / 200);
  const mixed = await run(undefined, { monitorTable, gain: 0.0129 });
  assert.deepEqual(mixed.requests, ['engine_bg.wasm', 'engine_levels.json']);
  assert.equal(mixed.correctionCalls, 1);
  for (const partial of [{ pieces: {} }, { refused: { snare: { 3: 'contact failure' } } }]) {
    const unchanged = await run(undefined, { monitorTable: { ...monitorTable, ...partial }, gain: 0.0129 });
    assert.equal(unchanged.correctionCalls, 0);
    assert.equal(unchanged.messages.at(-1).scale, mixed.messages.at(-1).scale);
    assert.equal(unchanged.messages.at(-1).pressureGain, 0.0129);
    assert.equal(unchanged.messages.at(-1).levels, 'none');
  }
  assert.equal(mixed.messages.at(-1).pressureGain, 0.0129 * 2);
  const stale = await run(undefined, { monitorTable: { ...monitorTable, wasmSha256: 'stale' }, gain: 0.0129 });
  assert.equal(stale.correctionCalls, 0);
  assert.equal(stale.messages.at(-1).pressureGain, 0.0129);
});

// one build plays; without copies another is timed and thrown away; [2, 3, 5] is refused at 2 and at 3
const builds = ({ copies = true, refuseFine = false }) => 1 + Number(!copies) + 2 * Number(refuseFine);

test('the speed of the computer never chooses the grid', async () => {
  const seen = [];
  for (const msPerRead of [0.01, 1, 100]) {
    const result = await run(undefined, { msPerRead, scales: [3, 5, 8] });
    const ready = result.messages.at(-1);
    assert.equal(ready.type, 'ready');
    assert.equal(ready.scale, 3);
    assert.deepEqual(result.calls, [['default', 'snare', 3]]);
    seen.push(ready.realtime);
  }
  assert.ok(seen[0] > 10 * seen[1] && seen[1] > 10 * seen[2], `the speed is measured and reported: ${seen}`);
});

const materialInput = Object.freeze({
  surfacePack: new Uint8Array([1, 2, 3]), secondaryPack: new Uint8Array([4, 5]),
  strikerPack: new Uint8Array([6, 7, 8]), temperatureAxis: 'T', temperatureK: 293.15,
  strikerVolumeM3: 9e-6, strikerTipRadiusM: 0.005, impactLossSM: 0.05,
});

const sourceRecord = 'thermochemical 300 100000 mole 2 custom-alpha 0.7 custom-beta 0.3';
const sourceInput = () => ({ phase: 'frozen', waterSpecies: null, components: [
  { speciesPack: new Uint8Array([99, 1, 2, 99]).subarray(1, 3), nasa9Pack: new Uint8Array([3]), transportPack: new Uint8Array([4, 5]) },
  { speciesPack: new Uint8Array([6]), nasa9Pack: new Uint8Array([7, 8]), transportPack: new Uint8Array([9]) },
] });

test('each solid environment reaches every loss, gas, grid, retry and copy-fallback route', async () => {
  const heldEnvironment = { primary: 'pressure=200000', secondary: 'water=0.12', striker: 'alloy_fraction=0.25' };
  const bendingLoss = { model: 'kelvin-voigt-plane-stress', frequencyAxis: 'frequency',
    frequencyHz: 1000, primaryAngleRad: 0.3, secondaryAngleRad: -0.7 };
  for (const [loss, parameters] of [
    [{}, ['preset', '', 0, 0, 0]],
    [{ filmLoss: 'stated-unknown' }, ['stated-unknown', '', 0, 0, 0]],
    [{ filmLoss: { model: 'generalized-maxwell', frequencyAxis: 'f' } }, ['generalized-maxwell', 'f', 0, 0, 0]],
    [{ bendingLoss }, ['kelvin-voigt-plane-stress', 'frequency', 1000, 0.3, -0.7]],
  ]) {
    for (const gasSources of [undefined, sourceInput()]) {
      const record = gasSources ? sourceRecord : '293.15 65000 0.5';
      for (const options of [{}, { copies: false, slowFirst: true }, { refuseFine: true, scales: [2, 3, 5] }]) {
        const result = await run(record, { ...options, gasSources, materials: { ...materialInput, ...loss, heldEnvironment } });
        assert.equal(result.messages.at(-1).type, 'ready');
        assert.equal(result.calls.length, builds(options));
        for (const call of result.calls) {
          assert.equal(call[0], gasSources ? 'source-environment' : 'environment');
          assert.deepEqual(call.slice(3, 20), [record, materialInput.surfacePack, materialInput.secondaryPack,
            materialInput.strikerPack, 'T', 293.15, 9e-6, 0.005, 0.05,
            heldEnvironment.primary, heldEnvironment.secondary, heldEnvironment.striker, ...parameters]);
          if (gasSources) {
            assert.deepEqual([...call.at(-4)], [1, 2, 3, 4, 5, 6, 7, 8, 9]);
            assert.deepEqual([...call.at(-3)], [2, 1, 2, 1, 2, 1]);
            assert.equal(call.at(-1), 'frozen');
          }
        }
        assert.deepEqual([...result.messages.at(-1).info.materials.environments], Object.values(heldEnvironment));
        assert.equal(result.messages.at(-1).info.materials.lossModel, parameters[0]);
        assert.equal(result.correctionCalls, 0);
      }
    }
  }
});

test('held solid conditions cannot be silently dropped by stale WASM, invalid input or a native refusal', async () => {
  const heldEnvironment = { primary: 'pressure=200000', secondary: '', striker: '' };
  for (const gasSources of [undefined, sourceInput()]) {
    for (const options of [{ missingWithEnvironment: true }, { refuseEnvironment: true }]) {
      const result = await run(gasSources ? sourceRecord : undefined,
        { ...options, gasSources, materials: { ...materialInput, heldEnvironment, filmLoss: 'stated-unknown' } });
      assert.equal(result.attached, 0);
      assert.equal(result.messages.at(-1).type, 'error');
      assert.match(result.messages.at(-1).message, /material-environment support|secondary material environment/);
      assert.ok(result.calls.every(call => call[0].endsWith('environment')));
    }
  }
  for (const invalid of [null, {}, { ...heldEnvironment, secondary: undefined },
    { ...heldEnvironment, primary: 'p'.repeat(4097) }, { ...heldEnvironment, primary: 'é'.repeat(2049) }]) {
    const result = await run(undefined, { materials: { ...materialInput, heldEnvironment: invalid } });
    assert.equal(result.messages.at(-1).type, 'error');
    assert.equal(result.calls.length, 0);
  }
  const both = await run(undefined, { materials: { ...materialInput, heldEnvironment,
    filmLoss: 'stated-unknown', bendingLoss: { model: 'kelvin-voigt-plane-stress' } } });
  assert.equal(both.messages.at(-1).type, 'error');
  assert.equal(both.calls.length, 0);
});

test('canonical gas bytes compose with both solid routes through every grid, retry and copy fallback', async () => {
  const bendingLoss = { model: 'kelvin-voigt-plane-stress', frequencyAxis: 'frequency',
    frequencyHz: 1000, primaryAngleRad: 0.3, secondaryAngleRad: -0.7 };
  for (const materials of [undefined, materialInput, { ...materialInput, bendingLoss }]) {
    const expected = materials ? (materials.bendingLoss ? 'source-bending' : 'source-materials') : 'source-gas';
    for (const options of [{}, { copies: false, slowFirst: true }, { refuseFine: true, scales: [2, 3, 5] }]) {
      const result = await run(sourceRecord, { ...options, materials, gasSources: sourceInput() });
      assert.equal(result.messages.at(-1).type, 'ready');
      assert.equal(result.messages.at(-1).gasRecord, sourceRecord);
      assert.equal(result.calls.length, builds(options));
      for (const call of result.calls) {
        assert.equal(call[0], expected);
        assert.equal(call[3], sourceRecord);
        assert.deepEqual([...call.at(-4)], [1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert.deepEqual([...call.at(-3)], [2, 1, 2, 1, 2, 1]);
        assert.equal(call.at(-2), '');
        assert.equal(call.at(-1), 'frozen');
      }
      assert.equal(result.correctionCalls, 0, 'source atmosphere retains physical pressure gain');
      assert.equal(result.messages.at(-1).pressureGain, 1 / 200);
      assert.equal(result.messages.at(-1).levels, 'none');
      if (materials) assert.equal(result.messages.at(-1).info.materials.importedPacks, 3);
      if (materials?.bendingLoss) assert.equal(result.messages.at(-1).info.materials.bendingLoss.model, bendingLoss.model);
    }
  }
});

test('source gas refusal or an older WASM cannot fall back to ordinary gas or discard solid selection', async () => {
  for (const materials of [undefined, materialInput, { ...materialInput,
    bendingLoss: { model: 'kelvin-voigt-plane-stress', frequencyAxis: 'f', frequencyHz: 1000,
      primaryAngleRad: 0, secondaryAngleRad: 0 } }]) {
    for (const options of [{ missingWithGasSources: true }, { refuseGasSources: true }]) {
      const result = await run(sourceRecord, { ...options, materials, gasSources: sourceInput() });
      assert.equal(result.messages.at(-1).type, 'error');
      assert.equal(result.attached, 0);
      assert.ok(result.calls.every(call => call[0].startsWith('source-')));
    }
  }
});

test('source associations and phase declarations are explicit and bounded before building grids', async () => {
  const valid = sourceInput();
  for (const gasSources of [null, {}, { ...valid, components: [] }, { ...valid, components: Array(129).fill(valid.components[0]) },
    { ...valid, waterSpecies: undefined }, { ...valid, waterSpecies: '' }, { ...valid, phase: 'equilibrium' },
    { ...valid, phase: 'liquid-water' }, { ...valid, components: [{ ...valid.components[0], nasa9Pack: new Uint8Array() }] },
    { ...valid, components: [{ ...valid.components[0], speciesPack: [1, 2] }] }]) {
    const result = await run(sourceRecord, { gasSources });
    assert.equal(result.messages.at(-1).type, 'error');
    assert.equal(result.calls.length, 0);
  }
  for (const record of [undefined, '300 100000 0', 'mixture 300 100000 mole 1 N2 1']) {
    const result = await run(record, { gasSources: valid });
    assert.equal(result.messages.at(-1).type, 'error');
    assert.equal(result.calls.length, 0);
  }
  const wet = await run(sourceRecord, { gasSources: { ...valid, phase: 'liquid-water', waterSpecies: 'custom-water' } });
  assert.equal(wet.messages.at(-1).type, 'ready');
  assert.ok(wet.calls.every(call => call.at(-2) === 'custom-water' && call.at(-1) === 'liquid-water'));
});

test('source viscosity selection and orientations reach every actual constructor path', async () => {
  const bendingLoss = { model: 'kelvin-voigt-plane-stress', frequencyAxis: 'frequency',
    frequencyHz: 1000, primaryAngleRad: 0.3, secondaryAngleRad: -0.7 };
  const materials = { ...materialInput, bendingLoss };
  for (const options of [{}, { copies: false, slowFirst: true }, { refuseFine: true, scales: [2, 3, 5] },
    { missingWithMaterials: true }]) {
    const result = await run(undefined, { ...options, materials });
    assert.equal(result.calls.length, builds(options));
    for (const call of result.calls) {
      assert.equal(call[0], 'bending');
      assert.deepEqual(call.slice(3), ['293.15 101325 0', materialInput.surfacePack,
        materialInput.secondaryPack, materialInput.strikerPack, 'T', 293.15,
        9e-6, 0.005, 0.05, 'frequency', 1000, 0.3, -0.7]);
    }
    assert.equal(result.messages.at(-1).info.materials.bendingLoss.model, bendingLoss.model);
    assert.equal(result.correctionCalls, 0);
  }
});

test('selected source loss cannot silently use old WASM, authored loss, or an unsupported source', async () => {
  const bendingLoss = { model: 'kelvin-voigt-plane-stress', frequencyAxis: 'frequency',
    frequencyHz: 1000, primaryAngleRad: 0, secondaryAngleRad: 0 };
  for (const options of [{ missingWithBendingLoss: true }, { refuseBendingLoss: true }]) {
    const result = await run(undefined, { ...options, materials: { ...materialInput, bendingLoss } });
    assert.equal(result.attached, 0);
    assert.equal(result.messages.at(-1).type, 'error');
    assert.match(result.messages.at(-1).message, /source bending-loss support|internal Nyquist/);
    assert.ok(result.calls.every(call => call[0] === 'bending'));
  }
  for (const loss of [null, {}, { ...bendingLoss, model: 'infer-from-density' },
    { ...bendingLoss, frequencyHz: NaN }, { ...bendingLoss, secondaryAngleRad: Infinity }]) {
    const result = await run(undefined, { materials: { ...materialInput, bendingLoss: loss } });
    assert.equal(result.attached, 0);
    assert.equal(result.calls.length, 0);
    assert.equal(result.messages.at(-1).type, 'error');
  }
});

test('a stated-unknown head film loss reaches only its own constructors, with or without source gas', async () => {
  const materials = { ...materialInput, filmLoss: 'stated-unknown' };
  for (const [record, gas, expected] of [[undefined, undefined, 'stated-unknown'],
    [sourceRecord, true, 'source-stated-unknown']]) {
    for (const options of [{}, { copies: false, slowFirst: true }, { refuseFine: true, scales: [2, 3, 5] },
      { missingWithMaterials: true }]) {
      const result = await run(record, { ...options, materials, gasSources: gas && sourceInput() });
      assert.equal(result.messages.at(-1).type, 'ready');
      assert.equal(result.calls.length, builds(options));
      for (const call of result.calls) {
        assert.equal(call[0], expected);
        assert.deepEqual(call.slice(4, 12), [materialInput.surfacePack, materialInput.secondaryPack,
          materialInput.strikerPack, 'T', 293.15, 9e-6, 0.005, 0.05]);
      }
      assert.equal(result.messages.at(-1).info.materials.filmLossStatedUnknown, 'receipt');
    }
  }
});

test('a film-loss declaration never reaches a preset-decay constructor or an older WASM', async () => {
  const declared = { ...materialInput, filmLoss: 'stated-unknown' };
  for (const gasSources of [undefined, sourceInput()]) {
    const result = await run(gasSources ? sourceRecord : undefined,
      { missingWithStatedUnknown: true, materials: declared, gasSources });
    assert.equal(result.attached, 0);
    assert.equal(result.messages.at(-1).type, 'error');
    assert.match(result.messages.at(-1).message, /stated-unknown film-loss route/);
    assert.equal(result.calls.length, 0);
  }
  const bendingLoss = { model: 'kelvin-voigt-plane-stress', frequencyAxis: 'frequency',
    frequencyHz: 1000, primaryAngleRad: 0, secondaryAngleRad: 0 };
  for (const materials of [{ ...materialInput, filmLoss: 'zero' }, { ...materialInput, filmLoss: null },
    { ...declared, bendingLoss }]) {
    const result = await run(undefined, { materials });
    assert.equal(result.attached, 0);
    assert.equal(result.calls.length, 0);
    assert.equal(result.messages.at(-1).type, 'error');
  }
});

test('material-card bytes and impactor geometry survive every grid, retry and clone fallback', async () => {
  const gas = 'mixture 300 90000 mole 2 N2 0.8 CO2 0.2';
  for (const options of [{}, { copies: false, slowFirst: true }, { refuseFine: true, scales: [2, 3, 5] }]) {
    const result = await run(gas, { ...options, materials: materialInput });
    assert.equal(result.calls.length, builds(options));
    for (const call of result.calls) {
      assert.equal(call[0], 'materials');
      assert.deepEqual(call.slice(3), [gas, materialInput.surfacePack, materialInput.secondaryPack,
        materialInput.strikerPack, 'T', 293.15, 9e-6, 0.005, 0.05]);
    }
    assert.equal(result.messages.at(-1).info.materials.importedPacks, 3);
    assert.equal(result.messages.at(-1).levelFix, 1);
    assert.equal(result.messages.at(-1).levels, 'none');
    assert.equal(result.correctionCalls, 0, 'default-material level calibration must not normalize a material swap');
  }
});

test('material import defaults only the declared reusable secondary and standard atmosphere', async () => {
  const { secondaryPack, ...materials } = materialInput;
  const result = await run(undefined, { materials });
  for (const call of result.calls) {
    assert.equal(call[3], '293.15 101325 0');
    assert.deepEqual(call[5], new Uint8Array());
  }
  assert.equal(result.attached, 1);
});

test('unsupported or refused material data never falls back to preset bronze or Mylar', async () => {
  for (const options of [{ missingWithMaterials: true }, { refuseMaterials: true }]) {
    const result = await run('293.15 101325 0', { ...options, materials: materialInput });
    assert.equal(result.attached, 0);
    assert.equal(result.messages.at(-1).type, 'error');
    assert.match(result.messages.at(-1).message, /material-card support|no admitted isotropic elasticity/);
    assert.ok(result.calls.every(call => call[0] === 'materials'));
  }
  for (const materials of [null, {}, { ...materialInput, surfacePack: [] },
    { ...materialInput, strikerPack: new Uint8Array() }, { ...materialInput, temperatureK: NaN }]) {
    const result = await run(undefined, { materials });
    assert.equal(result.attached, 0);
    assert.equal(result.calls.length, 0);
    assert.equal(result.messages.at(-1).type, 'error');
  }
});

test('the piece and the copy that is timed retain the exact mixture', async () => {
  const record = 'mixture 300 80000 mole 3 N2 0.7 O2 0.2 CO2 0.1';
  const result = await run(record);
  assert.deepEqual(result.calls, [['gas', 'snare', 3, record]]);
  assert.equal(result.kept.length, 1);
  assert.equal(result.kept[0].record, record);
  const ready = result.messages.find(m => m.type === 'ready');
  assert.equal(ready.gasRecord, record);
  assert.equal(ready.info.gasRecord, record);
  assert.equal(ready.scale, 3);
  assert.equal(result.attached, 1);
});

test('an old WASM without copies builds the played piece with the same gas constructor', async () => {
  const record = '293.15 65000 0.5';
  const result = await run(record, { copies: false, slowFirst: true });
  assert.deepEqual(result.calls, [['gas', 'snare', 3, record], ['gas', 'snare', 3, record]]);
  assert.equal(result.messages.at(-1).gasRecord, record);
});

test('a coarser grid named by the page retains the mass-fraction composition the finer ones refused', async () => {
  const record = 'mixture 295 100000 mass 2 N2 0.8 CO2 0.2';
  const result = await run(record, { scales: [2, 3, 5], copies: false, refuseFine: true });
  assert.deepEqual(result.calls, [['gas', 'snare', 2, record], ['gas', 'snare', 3, record],
    ['gas', 'snare', 5, record], ['gas', 'snare', 5, record]]);
  assert.equal(result.messages.at(-1).gasRecord, record);
});

test('a piece that refuses every grid named by the page does not play, and says why', async () => {
  const result = await run('293.15 101325 0', { scales: [2, 3], refuseFine: true });
  assert.deepEqual(result.calls.map(call => call[2]), [2, 3]);
  assert.equal(result.attached, 0);
  assert.equal(result.messages.at(-1).type, 'error');
  assert.match(result.messages.at(-1).message, /another mechanical clock/);
});

test('missing atmosphere support or rejected material data never silently creates default air', async () => {
  for (const options of [{ missingWithGas: true }, { refuseGas: true }]) {
    const result = await run('mixture 300 80000 mole 1 CO2 1', options);
    assert.equal(result.attached, 0);
    assert.equal(result.messages.at(-1).type, 'error');
    assert.match(result.messages.at(-1).message, /rebuilding with atmosphere support|outside admitted gas domain/);
    assert.ok(result.calls.every(call => call[0] === 'gas'));
  }
  for (const record of ['', null, 7]) {
    const result = await run(record);
    assert.equal(result.attached, 0);
    assert.match(result.messages.at(-1).message, /nonempty atmosphere record/);
    assert.equal(result.calls.length, 0);
  }
});

test('a restarted worker adopts its new atmosphere while omitted records keep the standard path', async () => {
  const air = await run('293.15 101325 0');
  const mixture = await run('mixture 303.15 95000 mole 1 Ar 1');
  assert.equal(air.messages.at(-1).info.gasRecord, '293.15 101325 0');
  assert.equal(mixture.messages.at(-1).info.gasRecord, 'mixture 303.15 95000 mole 1 Ar 1');
  const legacy = await run(undefined);
  assert.ok(legacy.calls.every(call => call[0] === 'default'));
  assert.equal(legacy.messages.at(-1).type, 'ready');
});

test('a grid whose build refuses is skipped, and ready carries the engine text for the page to show', async () => {
  const refusal = 'hi-hat initial load did not become quiescent within 8.5 s';
  for (const gasRecord of [undefined, '293.15 101325 0']) {
    for (const copies of [true, false]) {
      const result = await run(gasRecord, { scales: [2.5, 3, 5, 8], refuseAt: [2.5, 3], copies });
      const ready = result.messages.at(-1);
      assert.equal(ready.type, 'ready');
      assert.equal(ready.scale, 5);
      // the worker runs in its own realm: copy its values into this one, as the tests above do
      assert.deepEqual([...ready.refused].map(({ scale, message }) => ({ scale, message })),
        [{ scale: 2.5, message: refusal }, { scale: 3, message: refusal }]);
      assert.ok(result.calls.every(call => call[2] !== 8), 'no grid past the first that builds is tried');
    }
  }
  const clean = await run(undefined, { scales: [3, 5] });
  assert.equal(clean.messages.at(-1).scale, 3);
  assert.deepEqual([...clean.messages.at(-1).refused], []);
});
