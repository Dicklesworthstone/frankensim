// Exercise the production constructor selector. The recording Engine does NOT
// parse Rust scales, run WASM, or simulate piano physics.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createPianoEngine, effortForHammer } from '../public/live/piano/engine-factory.js';
import { HAMMER_MAX_M_S, midiVelocityToMS } from '../public/live/piano/client.js';

function recording() {
  const calls = [];
  class Engine {
    constructor(...args) { calls.push(['legacy', ...args]); }
    static supportsStringStretching() { return true; }
    static supportsDamperSpecification() { return true; }
    static plainSteelWavesSpec() { return 'frankensim-piano-string-stretching-v1\nlinear,21\nwaves,57,166505,0.2,10000,8,0.01,0.01\n'; }
    static withBoard(...args) { calls.push(['board', ...args]); return { kind: 'board' }; }
    static withOversampling(...args) { calls.push(['rate', ...args]); return { kind: 'rate' }; }
    static withBoardOversampling(...args) { calls.push(['board-rate', ...args]); return { kind: 'board-rate' }; }
    static withPreparation(...args) { calls.push(['prepared', ...args]); return { kind: 'prepared' }; }
    static withAtmosphere(...args) { calls.push(['atmosphere', ...args]); return { kind: 'atmosphere' }; }
    static withStringMaterials(...args) { calls.push(['materials', ...args]); return { kind: 'materials' }; }
    static withGasSources(...args) { calls.push(['source-gas', ...args]); return { kind: 'source-gas' }; }
    static withStringMaterialsAndGasSources(...args) { calls.push(['source-materials', ...args]); return { kind: 'source-materials' }; }
  }
  return { Engine, calls };
}
const scale = '# supplied SI scale text is passed to Rust, never interpreted here\n';
const geometry = 'frankensim-piano-materials-v2\ntension,target-pitch\nstrength,ultimate_tensile_strength\n'
  + 'key,layer,outer_radius_m,wire_diameter_m,pitch_m,material_index\n69,core,0.0004,,,0\n69,core,0.0006,,,1\n';
const materialInput = () => ({ packs: [new Uint8Array([1, 2, 3]), new Uint8Array([4, 5]).buffer],
  geometry, temperatureAxis: 'T', temperatureK: 293.15, viscosityProperty: 'solid_viscosity',
  frequencyAxis: 'frequency', frequencyHz: 1000 });

const sourceGas = 'thermochemical 300 100000 mole 1 custom-gas 1';
const gasSources = () => ({ phase: 'frozen', waterSpecies: null, components: [
  { speciesPack: new Uint8Array([99, 1, 2, 99]).subarray(1, 3),
    nasa9Pack: new Uint8Array([3]), transportPack: new Uint8Array([4, 5]) },
] });

test('per-key dampers reach every preparation without shifting source packets or nonlinear strings', () => {
  const { Engine, calls } = recording();
  const damperSpecification = 'frankensim-piano-dampers-v1\npad,69,0.20,0.24,0.7\nfree,100\n';
  const stretch = 'frankensim-piano-string-stretching-v1\nstretch,69,160000,0.05\nlinear,100\n';
  const board = new Uint8Array([8, 9]);
  const preparations = [
    [{}, 'prepared'],
    [{ scaleCsv: scale, stretchTuning: { concertAHz: 442 } }, 'prepared'],
    [{ gas: '293.15 101325 0.65' }, 'atmosphere'],
    [{ gas: sourceGas, gasSources: gasSources() }, 'source-gas'],
    [{ stringMaterials: materialInput() }, 'materials'],
    [{ stringMaterials: materialInput(), gas: sourceGas, gasSources: gasSources() }, 'source-materials'],
  ];
  for (const substeps of [1, 2, 4]) {
    for (const bytes of [null, board]) {
      for (const stringStretching of [undefined, stretch]) {
        for (const [physical, kind] of preparations) {
          const options = Object.freeze({ ...physical, substeps, boardCoordinates: 16,
            courseModeBudget: 180, maxDynamicModes: 2100, fullScalePa: 7,
            stringStretching, damperSpecification });
          assert.equal(createPianoEngine(Engine, 48000, options, bytes).kind, kind);
          const call = calls.at(-1);
          assert.deepEqual(call.slice(1, 8), [48000, bytes ?? new Uint8Array(), bytes ? 0 : 16,
            180, 2100, 7, substeps]);
          assert.deepEqual(call.slice(-2), [stringStretching, damperSpecification]);
          const previous = { ...options };
          delete previous.damperSpecification;
          if (stringStretching !== undefined || Object.keys(physical).length) {
            createPianoEngine(Engine, 48000, previous, bytes);
            assert.deepEqual(call.slice(0, stringStretching === undefined ? -2 : -1), calls.at(-1));
          }
        }
      }
    }
  }
});

test('per-key dampers preserve native refusals and enforce their own binding and UTF-8 limits', () => {
  const damperSpecification = 'frankensim-piano-dampers-v1\nfree,69\n';
  for (const support of [undefined, () => false, () => 1]) {
    const { Engine, calls } = recording();
    Engine.supportsDamperSpecification = support;
    assert.throws(() => createPianoEngine(Engine, 48000, { damperSpecification }), /rebuilding.*WASM/);
    assert.equal(calls.length, 0);
    createPianoEngine(Engine, 48000);
    assert.equal(calls.at(-1)[0], 'legacy');
    createPianoEngine(Engine, 48000, {
      stringStretching: 'frankensim-piano-string-stretching-v1\nlinear,69\n',
    });
    assert.equal(calls.at(-1)[0], 'prepared');
  }
  const { Engine, calls } = recording();
  for (const value of [null, '', '  \n', 1, {}, 'é'.repeat(512 * 1024 + 1)]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { damperSpecification: value }), /damperSpecification/);
  }
  assert.equal(calls.length, 0);
  const limit = '#'.repeat(1024 * 1024);
  createPianoEngine(Engine, 48000, { damperSpecification: limit });
  assert.equal(calls.at(-1).at(-1), limit);
  const refusal = new Error('key 69: pad must lie strictly inside its speaking string');
  Engine.withPreparation = () => { throw refusal; };
  assert.throws(() => createPianoEngine(Engine, 48000, { damperSpecification }), error => error === refusal);
  assert.equal(calls.length, 1);
});

test('nonlinear string specification reaches every physical preparation at each board and clock', () => {
  const { Engine, calls } = recording();
  // Rust alone interprets the reference format and admits all selected keys.
  const stringStretching = 'frankensim-piano-string-stretching-v1\nstretch,69,160000,0.05\n';
  const board = new Uint8Array([8, 9]);
  const preparations = [
    [{}, 'prepared'],
    [{ scaleCsv: scale, stretchTuning: { concertAHz: 442 } }, 'prepared'],
    [{ gas: '293.15 101325 0.65' }, 'atmosphere'],
    [{ gas: sourceGas, gasSources: gasSources() }, 'source-gas'],
    [{ stringMaterials: materialInput() }, 'materials'],
    [{ stringMaterials: materialInput(), gas: sourceGas, gasSources: gasSources() }, 'source-materials'],
  ];
  for (const substeps of [1, 2, 4]) {
    for (const bytes of [null, board]) {
      for (const [physical, kind] of preparations) {
        const options = Object.freeze({ ...physical, substeps, boardCoordinates: 16,
          courseModeBudget: 180, maxDynamicModes: 2100, fullScalePa: 7, stringStretching });
        assert.equal(createPianoEngine(Engine, 48000, options, bytes).kind, kind);
        const call = calls.at(-1);
        assert.deepEqual(call.slice(1, 8), [48000, bytes ?? new Uint8Array(), bytes ? 0 : 16,
          180, 2100, 7, substeps]);
        assert.equal(call.at(-1), stringStretching);
        // Removing only the explicit nonlinear request preserves the complete
        // earlier call, including material and source packets in their ABI order.
        const previous = { ...options };
        delete previous.stringStretching;
        if (Object.keys(physical).length) {
          createPianoEngine(Engine, 48000, previous, bytes);
          assert.deepEqual(call.slice(0, -1), calls.at(-1));
        }
      }
    }
  }
});

test('nonlinear strings refuse invalid input, old bindings and owner failures without fallback', () => {
  const stringStretching = 'frankensim-piano-string-stretching-v1\nlinear,69\n';
  for (const support of [undefined, () => false, () => 1]) {
    const { Engine, calls } = recording();
    Engine.supportsStringStretching = support;
    assert.throws(() => createPianoEngine(Engine, 48000, { stringStretching }), /rebuilding.*WASM/);
    assert.equal(calls.length, 0);
    // No new capability is required when nonlinear physics was not selected.
    createPianoEngine(Engine, 48000);
    assert.equal(calls.at(-1)[0], 'legacy');
  }
  const { Engine, calls } = recording();
  for (const value of [null, '', '  \n', 1, {}, 'é'.repeat(32 * 1024 + 1)]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { stringStretching: value }), /stringStretching/);
  }
  assert.equal(calls.length, 0);
  const refusal = new Error('waves key requires geometry-derived axial bridge rows');
  Engine.withPreparation = () => { throw refusal; };
  assert.throws(() => createPianoEngine(Engine, 48000, { stringStretching }), error => error === refusal);
  assert.equal(calls.length, 0);
});

test('plainSteelWaves resolves the built-in Rust waves spec and refuses stale bindings or conflicts', () => {
  const { Engine, calls } = recording();
  const expected = Engine.plainSteelWavesSpec();
  assert.equal(createPianoEngine(Engine, 48000, { plainSteelWaves: true }).kind, 'prepared');
  assert.equal(calls.at(-1).at(-1), expected);
  createPianoEngine(Engine, 48000, { plainSteelWaves: false });
  assert.equal(calls.at(-1)[0], 'legacy');
  for (const bad of [1, 'yes', null, {}]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { plainSteelWaves: bad }), /plainSteelWaves/);
  }
  assert.throws(() => createPianoEngine(Engine, 48000, {
    plainSteelWaves: true,
    stringStretching: 'frankensim-piano-string-stretching-v1\nlinear,57\n',
  }), /cannot both be supplied/);
  Engine.plainSteelWavesSpec = undefined;
  assert.throws(() => createPianoEngine(Engine, 48000, { plainSteelWaves: true }), /rebuilding.*WASM/);
});

test('source gas and solid data reach the same physical constructor at every board and clock', () => {
  const { Engine, calls } = recording();
  const source = gasSources();
  const board = new Uint8Array([6, 7]);
  for (const substeps of [1, 2, 4]) {
    for (const bytes of [null, board]) {
      for (const stringMaterials of [undefined, materialInput()]) {
        const options = { gas: sourceGas, gasSources: source, stringMaterials,
          boardCoordinates: 16, substeps, scaleCsv: scale, stretchTuning: { concertAHz: 442 } };
        const expected = stringMaterials ? 'source-materials' : 'source-gas';
        assert.equal(createPianoEngine(Engine, 48000, options, bytes).kind, expected);
        const call = calls.at(-1);
        if (bytes) assert.equal(call[2], bytes);
        else assert.deepEqual(call[2], new Uint8Array());
        assert.equal(call[3], bytes ? 0 : 16);
        assert.equal(call[7], substeps);
        assert.equal(call[8], scale);
        assert.equal(call[9][0], 442);
        assert.equal(call[10], sourceGas);
        assert.deepEqual(call.slice(-4), [new Uint8Array([1, 2, 3, 4, 5]), new Uint32Array([2, 1, 2]), '', 'frozen']);
        if (stringMaterials) assert.deepEqual(call.slice(11, 19), [
          new Uint8Array([1, 2, 3, 4, 5]), new Uint32Array([3, 2]), geometry,
          'T', 293.15, 'solid_viscosity', 'frequency', 1000]);
      }
    }
  }
  calls.at(-1).at(-4)[0] = 255;
  assert.deepEqual(source.components[0].speciesPack, new Uint8Array([1, 2]));
});

test('source requests never discard their gas, solid bindings or owner refusal for older WASM', () => {
  for (const stringMaterials of [undefined, materialInput()]) {
    const { Engine, calls } = recording();
    const method = stringMaterials ? 'withStringMaterialsAndGasSources' : 'withGasSources';
    const options = { gas: sourceGas, gasSources: gasSources(), stringMaterials };
    Engine[method] = undefined;
    assert.throws(() => createPianoEngine(Engine, 48000, options), /rebuilding.*WASM/);
    const refusal = new Error('gas source is outside its temperature domain');
    Engine[method] = () => { throw refusal; };
    assert.throws(() => createPianoEngine(Engine, 48000, options), error => error === refusal);
    assert.equal(calls.length, 0);
  }
  const { Engine, calls } = recording();
  for (const gas of [undefined, '293.15 101325 0', 'mixture 300 100000 mole 1 N2 1']) {
    assert.throws(() => createPianoEngine(Engine, 48000, { gas, gasSources: gasSources() }), /thermochemical/);
  }
  for (const source of [null, {}, { ...gasSources(), waterSpecies: undefined },
    { ...gasSources(), phase: 'liquid-water' }, { ...gasSources(), components: [] }]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { gas: sourceGas, gasSources: source }));
  }
  assert.equal(calls.length, 0);
  createPianoEngine(Engine, 48000, { gas: sourceGas,
    gasSources: { ...gasSources(), phase: 'liquid-water', waterSpecies: 'explicit-water' } });
  assert.deepEqual(calls.at(-1).slice(-2), ['explicit-water', 'liquid-water']);
});

test('canonical material framing preserves byte views and identities through every board and clock', () => {
  const { Engine, calls } = recording();
  const original = new Uint8Array([90, 1, 2, 3, 91]);
  const packs = Object.freeze([original.subarray(1, 4), new Uint8Array([4, 5]).buffer]);
  const stringMaterials = Object.freeze({ ...materialInput(), packs });
  const board = new Uint8Array([7, 8, 9]);
  const gas = 'mixture 300 90000 mole 2 N2 0.75 O2 0.25';
  for (const substeps of [1, 2, 4]) {
    for (const bytes of [null, board]) {
      for (const boardCoordinates of [0, 16, 64]) {
        const options = Object.freeze({ stringMaterials, scaleCsv: scale,
          stretchTuning: Object.freeze({ concertAHz: 442, maxPartialHz: 18000 }), gas, substeps,
          boardCoordinates, courseModeBudget: 180, maxDynamicModes: 2100, fullScalePa: 7 });
        assert.equal(createPianoEngine(Engine, 48000, options, bytes).kind, 'materials');
        assert.deepEqual(calls.at(-1), ['materials', 48000, bytes ?? new Uint8Array(),
          bytes || boardCoordinates > 16 ? 0 : boardCoordinates, 180, 2100, 7, substeps, scale,
          new Float64Array([442,1,0,0,0,1,0,0,0,18000]), gas,
          new Uint8Array([1,2,3,4,5]), new Uint32Array([3,2]), geometry,
          'T', 293.15, 'solid_viscosity', 'frequency', 1000]);
        if (bytes) assert.equal(calls.at(-1)[2], board);
      }
    }
  }
  calls.at(-1)[11][0] = 255;
  assert.deepEqual(original, new Uint8Array([90,1,2,3,91]));
  assert.deepEqual(new Uint8Array(packs[1]), new Uint8Array([4,5]));
});

test('material-only construction keeps the embedded scale and an explicit standard atmosphere', () => {
  const { Engine, calls } = recording();
  Engine.withPreparation = Engine.withAtmosphere = undefined;
  createPianoEngine(Engine, 48000, { stringMaterials: materialInput() });
  assert.equal(calls[0][8], '');
  assert.deepEqual(calls[0][9], new Float64Array());
  assert.equal(calls[0][10], '293.15 101325 0');
});

test('only the Rust owner interprets geometry syntax, source bytes and section coverage', () => {
  const { Engine, calls } = recording();
  for (const text of [`# original source receipt\n\n ${geometry.replaceAll('\n', '\r\n')}\n`,
    'nonempty text whose geometry validity belongs to Rust']) {
    createPianoEngine(Engine, 48000, { stringMaterials: { ...materialInput(), geometry: text } });
    assert.equal(calls.at(-1)[13], text);
  }
});

test('requested materials never fall back on old WASM or swallow a canonical-owner refusal', () => {
  const { Engine, calls } = recording();
  const options = { stringMaterials: materialInput(), scaleCsv: scale, gas: '293.15 50000 0' };
  Engine.withStringMaterials = undefined;
  assert.throws(() => createPianoEngine(Engine, 48000, options), /rebuilding.*WASM.*withStringMaterials/);
  const refusal = new Error('selected material geometry does not cover every scale key');
  Engine.withStringMaterials = () => { throw refusal; };
  assert.throws(() => createPianoEngine(Engine, 48000, options), (error) => error === refusal);
  assert.equal(calls.length, 0);
  // An old engine still supports every previously exposed route when materials were not requested.
  createPianoEngine(Engine, 48000);
  createPianoEngine(Engine, 48000, { scaleCsv: scale });
  createPianoEngine(Engine, 48000, { gas: options.gas });
  assert.deepEqual(calls.map((call) => call[0]), ['legacy', 'prepared', 'atmosphere']);
});

test('malformed or incomplete material controls refuse before any engine allocation', () => {
  const { Engine, calls } = recording();
  const valid = materialInput();
  const invalid = [null, [], '', {}, { ...valid, temperature: 300 }];
  for (const key of Object.keys(valid)) {
    invalid.push(Object.fromEntries(Object.entries(valid).filter(([name]) => name !== key)));
  }
  for (const packs of [null, [], new Uint8Array([1]), [new Uint8Array()], [new ArrayBuffer(0)],
    [new Uint16Array([1])], [new DataView(new ArrayBuffer(1))], [[1,2]], new Array(2),
    Array.from({ length: 129 }, () => new Uint8Array([1]))]) invalid.push({ ...valid, packs });
  for (const geometry of [null, '', ' ', 42]) invalid.push({ ...valid, geometry });
  for (const key of ['temperatureAxis', 'frequencyAxis', 'viscosityProperty']) {
    for (const value of ['', ' ', ' T', 'T ', null, 123, 'é'.repeat(65)]) invalid.push({ ...valid, [key]: value });
  }
  invalid.push({ ...valid, frequencyAxis: valid.temperatureAxis });
  for (const key of ['temperatureK', 'frequencyHz']) {
    for (const value of [0, -1, Infinity, NaN, '300', null]) invalid.push({ ...valid, [key]: value });
  }
  for (const stringMaterials of invalid) {
    assert.throws(() => createPianoEngine(Engine, 48000, { stringMaterials }));
  }
  for (const gas of ['', null, 'é'.repeat(4097)]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { stringMaterials: valid, gas }));
  }
  assert.equal(calls.length, 0);
});

test('material count and UTF-8/pack byte budgets admit exact limits and refuse overflow', () => {
  const { Engine, calls } = recording();
  const valid = materialInput();
  const prefix = geometry + '#';
  const remaining = 256 * 1024 - new TextEncoder().encode(prefix).length;
  const exactGeometry = prefix + 'é'.repeat(Math.floor(remaining / 2)) + (remaining % 2 ? 'x' : '');
  const largePack = new Uint8Array(16 * 1024 * 1024);
  largePack[0] = 8; largePack[largePack.length - 1] = 9;
  createPianoEngine(Engine, 48000, { stringMaterials: { ...valid, geometry: exactGeometry,
    packs: [largePack], temperatureAxis: 'é'.repeat(64) } });
  assert.equal(calls[0][11].length, largePack.length);
  assert.equal(calls[0][11][0], 8); assert.equal(calls[0][11].at(-1), 9);
  assert.deepEqual(calls[0][12], new Uint32Array([largePack.length]));
  assert.equal(calls[0][13], exactGeometry);
  assert.throws(() => createPianoEngine(Engine, 48000, { stringMaterials: { ...valid,
    packs: [largePack, new Uint8Array([1])] } }), /16 MiB/);
  assert.throws(() => createPianoEngine(Engine, 48000, { stringMaterials: { ...valid,
    geometry: exactGeometry + 'x' } }), /256 KiB/);
  createPianoEngine(Engine, 48000, { stringMaterials: { ...valid,
    packs: Array.from({ length: 128 }, () => new Uint8Array([1])) } });
  assert.equal(calls[1][12].length, 128);
  assert.equal(calls.length, 2);
});

test('one atmosphere reaches both board paths, physical preparation and every audio clock', () => {
  const { Engine, calls } = recording();
  const gas = 'mixture 293.15 100000 mole 3 N2 0.7 O2 0.2 CO2 0.1';
  const board = new Uint8Array([4, 5, 6]);
  for (const substeps of [1, 2, 4]) {
    for (const bytes of [null, board]) {
      const options = Object.freeze({ gas, substeps, boardCoordinates: 16, scaleCsv: scale,
        stretchTuning: { concertAHz: 442 } });
      assert.equal(createPianoEngine(Engine, 48000, options, bytes).kind, 'atmosphere');
      assert.deepEqual(calls.at(-1), ['atmosphere', 48000, bytes ?? new Uint8Array(),
        bytes ? 0 : 16, 0, 0, 0, substeps, scale,
        new Float64Array([442, 1,0,0,0, 1,0,0,0, 0]), gas]);
    }
  }
  createPianoEngine(Engine, 48000, { gas });
  assert.equal(calls.at(-1).at(-3), '');
  assert.deepEqual(calls.at(-1).at(-2), new Float64Array());
  assert.equal(calls.at(-1).at(-1), gas);
});

test('requested atmosphere never falls back to room air on old WASM or a physical refusal', () => {
  const { Engine, calls } = recording();
  const gas = '293.15 50000 0';
  Engine.withAtmosphere = undefined;
  assert.throws(() => createPianoEngine(Engine, 48000, { gas }), /rebuilding.*WASM/);
  const refusal = new Error('material gas outside its domain');
  Engine.withAtmosphere = () => { throw refusal; };
  assert.throws(() => createPianoEngine(Engine, 48000, { gas }), (error) => error === refusal);
  assert.equal(calls.length, 0);
});

test('malformed atmosphere input is refused before allocating an engine', () => {
  const { Engine, calls } = recording();
  for (const gas of [null, '', ' ', 123, {}, 'é'.repeat(4097)]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { gas }));
  }
  assert.equal(calls.length, 0);
});

test('import alone forwards exact text and an empty tuning packet', () => {
  const { Engine, calls } = recording();
  const options = Object.freeze({ scaleCsv: scale, boardCoordinates: 16 });
  assert.equal(createPianoEngine(Engine, 48000, options).kind, 'prepared');
  assert.deepEqual(calls[0], ['prepared', 48000, new Uint8Array(), 16, 0, 0, 0, 1, scale, new Float64Array()]);
  assert.equal(options.scaleCsv, scale);
});

test('complete preparation reaches both board paths at all admitted clocks', () => {
  const { Engine, calls } = recording();
  const board = new Uint8Array([4, 5, 6]);
  const bass = Object.freeze([0, 1, 1, 0]), treble = Object.freeze([1, 0.2, 0, 0]);
  const stretchTuning = Object.freeze({ concertAHz: 442, bassOctaveWeights: bass,
    trebleOctaveWeights: treble, maxPartialHz: 20000 });
  for (const substeps of [1, 2, 4]) {
    for (const bytes of [null, board]) {
      const options = Object.freeze({ scaleCsv: scale, stretchTuning, substeps,
        boardCoordinates: 64, courseModeBudget: 180, maxDynamicModes: 2100, fullScalePa: 7 });
      createPianoEngine(Engine, 48000, options, bytes);
      assert.deepEqual(calls.at(-1), ['prepared', 48000, bytes ?? new Uint8Array(),
        0, 180, 2100, 7, substeps, scale,
        new Float64Array([442, 0,1,1,0, 1,0.2,0,0, 20000])]);
      if (bytes) assert.equal(calls.at(-1)[2], board);
    }
  }
  createPianoEngine(Engine, 48000, { stretchTuning: { concertAHz: 440 } });
  assert.deepEqual(calls.at(-1).at(-1), new Float64Array([440, 1,0,0,0, 1,0,0,0, 0]));
  assert.equal(calls.at(-1).at(-2), ''); // embedded scale, not a fabricated CSV
  assert.deepEqual(bass, [0,1,1,0]); assert.deepEqual(treble, [1,0.2,0,0]);
});

test('absent preparation preserves old constructors and old-WASM behavior', () => {
  const { Engine, calls } = recording();
  const board = new Uint8Array([9]);
  Engine.withPreparation = undefined;
  createPianoEngine(Engine, 48000);
  createPianoEngine(Engine, 48000, { substeps: 1, boardCoordinates: 16 }, board);
  createPianoEngine(Engine, 48000, { substeps: 4 });
  createPianoEngine(Engine, 48000, { substeps: 2 }, board);
  assert.deepEqual(calls, [['legacy',48000,0,0,0,0], ['board',48000,board,0,0,0],
    ['rate',48000,0,0,0,0,4], ['board-rate',48000,board,0,0,0,2]]);
  for (const bytes of [null, board]) {
    for (const options of [{ scaleCsv: scale }, { stretchTuning: { concertAHz: 440 } }]) {
      assert.throws(() => createPianoEngine(Engine, 48000, options, bytes), /rebuilding.*WASM/);
    }
  }
  assert.equal(calls.length, 4); // never substitutes the original ET scale
});

test('malformed physical controls and clocks refuse before engine allocation', () => {
  const { Engine, calls } = recording();
  for (const stretchTuning of [null, [], '', {}, { concertAHz: 429 }, { concertAHz: 451 },
    { concertAHz: NaN }, { concertAHz: '440' }, { concertAHz: 440, concertPitch: 442 },
    { concertAHz: 440, bassOctaveWeights: [0,0,0,0] },
    { concertAHz: 440, bassOctaveWeights: [-1,1,0,0] },
    { concertAHz: 440, trebleOctaveWeights: [1,0,0] },
    { concertAHz: 440, trebleOctaveWeights: [Infinity,0,0,0] },
    { concertAHz: 440, trebleOctaveWeights: new Array(4) },
    { concertAHz: 440, trebleOctaveWeights: [Number.MAX_VALUE,Number.MIN_VALUE,0,0] },
    { concertAHz: 440, maxPartialHz: 0 }, { concertAHz: 440, maxPartialHz: NaN }]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { stretchTuning }));
  }
  for (const scaleCsv of [null, '', '  ', 42, new Uint8Array([1])]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { scaleCsv }));
  }
  for (const substeps of [0,3,8]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { scaleCsv: scale, substeps }));
  }
  assert.throws(() => createPianoEngine(Engine, 96000, { scaleCsv: scale, substeps: 4 }));
  assert.equal(calls.length, 0);
});

test('a physical-owner refusal is preserved rather than retried with defaults', () => {
  const { Engine, calls } = recording();
  const refusal = new Error('key 81 requires supplied octave neighbour 69');
  Engine.withPreparation = () => { throw refusal; };
  assert.throws(() => createPianoEngine(Engine, 48000,
    { scaleCsv: scale, stretchTuning: { concertAHz: 442 } }), (error) => error === refusal);
  assert.equal(calls.length, 0);
});

test('text allowance is UTF-8 bytes and typed weights are transported numerically', () => {
  const { Engine, calls } = recording();
  const exact = '#'+ 'é'.repeat(131071) + '\n'; // exactly 256 KiB UTF-8
  assert.equal(new TextEncoder().encode(exact).length, 256 * 1024);
  createPianoEngine(Engine, 48000, { scaleCsv: exact,
    stretchTuning: { concertAHz: 440, bassOctaveWeights: new Float64Array([1,2,3,4]) } });
  assert.equal(calls[0].at(-2), exact);
  assert.deepEqual(calls[0].at(-1), new Float64Array([440,1,2,3,4,1,0,0,0,0]));
  assert.throws(() => createPianoEngine(Engine, 48000, { scaleCsv: exact + 'x' }), /256 KiB/);
  assert.equal(calls.length, 1);
});

test('a supplied soundboard keeps its exact bytes across native preparation and clock choices', () => {
  const { Engine, calls } = recording();
  const whole = new Uint8Array([1, 2, 3, 4]);
  for (const boardBytes of [whole.buffer, whole.subarray(1, 3)]) {
    const expected = Array.from(new Uint8Array(boardBytes));
    for (const [preparation, method] of [[{}, 'board'], [{ substeps: 2 }, 'board-rate'],
      [{ scaleCsv: scale }, 'prepared'], [{ gas: '293.15 101325 0' }, 'atmosphere']]) {
      createPianoEngine(Engine, 48000, { boardBytes, ...preparation });
      const [kind, , bytes] = calls.at(-1);
      assert.equal(kind, method);
      assert.deepEqual(Array.from(bytes), expected);
    }
  }
  const before = calls.length;
  for (const options of [{ boardBytes: null }, { boardBytes: new Uint8Array() },
    { boardBytes: whole, boardCoordinates: 'auto' }, { boardBytes: whole, boardCoordinates: 16 },
    { boardBytes: new Uint8Array(64 * 1024 * 1024 + 1) }]) {
    assert.throws(() => createPianoEngine(Engine, 48000, options), /boardBytes/);
  }
  assert.equal(calls.length, before);
  Engine.withBoard = () => { throw new Error('not a live-piano board file'); };
  assert.throws(() => createPianoEngine(Engine, 48000, { boardBytes: whole }), /not a live-piano board/);
});

test('a spaced pair takes the voiced felt and per-key dampers, and an older binary refuses them aloud', () => {
  const receiversM = [1.82, 0.17, 0.53, 1.82, 0.75, 0.53];
  const damperSpecification = 'frankensim-piano-dampers-v1\npad,69,0.20,0.24,0.7\nfree,100\n';
  const board = new Uint8Array([8, 9]);
  const { Engine, calls } = recording();
  Engine.spaced = (...args) => { calls.push(['spaced', ...args]); return { kind: 'spaced' }; };
  assert.equal(createPianoEngine(Engine, 48000, { receiversM, publishedFelt: true, scaleCsv: scale }, board).kind, 'spaced');
  assert.deepEqual(calls.at(-1).slice(9), [true, scale, false, undefined]);
  for (const options of [{ voicedFelt: true }, { damperSpecification }]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { receiversM, ...options }, board), /newer piano WASM/);
  }
  assert.equal(calls.length, 1);
  Engine.supportsVoicedFelt = () => true;
  createPianoEngine(Engine, 48000, { receiversM, voicedFelt: true, damperSpecification, scaleCsv: scale }, board);
  assert.deepEqual(calls.at(-1).slice(9), [false, scale, true, damperSpecification]);
  for (const options of [{ voicedFelt: 1 }, { damperSpecification: 7 }]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { receiversM, ...options }, board), TypeError);
  }
  assert.throws(() => createPianoEngine(Engine, 48000, { voicedFelt: true }), /paired receiver/);
});

test('a MIDI velocity asks for the hammer speed the recital gives it', () => {
  // Goebl and Bresin's v = 2^((n-52)/25), then 1.035 (v - .12) at the strings: at_string() in
  // tools/steinway_player.py.
  assert.equal(midiVelocityToMS(0), 0);
  assert.ok(Math.abs(midiVelocityToMS(52) - 1.035 * 0.88) < 1e-12);
  assert.ok(Math.abs(midiVelocityToMS(77) - 1.035 * 1.88) < 1e-12);
  assert.equal(midiVelocityToMS(127), HAMMER_MAX_M_S);
  let softer = 0;
  for (let n = 1; n < 127; n++) {
    const speed = midiVelocityToMS(n);
    assert.ok(speed > softer && speed < HAMMER_MAX_M_S, `velocity ${n}`);
    softer = speed;
  }
});

test('an engine without strikeKey is asked for the effort that gives the wanted blow', () => {
  // Hammer speeds the published engine without strikeKey gave, middle finger on C4.
  for (const [effort, hammer] of [[0.05, 0.744], [0.5, 1.43], [1.3, 2.485], [2.6, 3.919], [4.5, 5.709]])
    assert.ok(Math.abs(effortForHammer(hammer) - effort) < 0.04 * effort + 0.02, `${hammer} m/s`);
  // Nearer the balance rail the same finger turns the key faster: less effort.
  assert.ok(effortForHammer(1.31, 77) < effortForHammer(1.31, 22));
  assert.equal(effortForHammer(0.1), 0.001);
  assert.equal(effortForHammer(8), 4.5);
});
