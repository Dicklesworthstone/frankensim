// The production constructor selector driving the REAL piano WASM with the committed string constructions
// and the compiled seed packs the fs-impact-strings tests use (bead pexfp.369, gap 5). public/live/piano/engine.js
// and engine_bg.wasm are build products of engine-piano/build-wasm.sh (not source), so these tests run only
// where that build exists and report a skip, not a pass, elsewhere. piano-preparation.test.mjs covers the
// selector everywhere with a recording engine.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createPianoEngine } from '../public/live/piano/engine-factory.js';
import { liveLimit } from '../public/live/piano/boards.js';
import { pianoBinding, pianoEnergy, playScore, restartScore } from '../../instrument-explorer/tools/phrases/piano.mjs';

const at = (path) => new URL(path, import.meta.url);
const wasm = new URL('engine_bg.wasm', pianoBinding);
const js = new URL('engine.js', pianoBinding);
const skip = process.env.FRANKENSIM_PIANO_BINDING_DIR || (existsSync(wasm) && existsSync(js)) ? false
  : 'the piano WASM is not built here (engine-piano/build-wasm.sh installs it)';
const pack = (name) => new Uint8Array(readFileSync(at(`../../../crates/fs-impact-strings/tests/fixtures/packs/${name}.fsmatpk`)));
const construction = (name) => readFileSync(at(`../engine-piano/data/constructions/${name}.csv`), 'utf8');
// The operating point the native tests use: room temperature, the steel pack's in-band excess property.
const point = { temperatureAxis: 'T', temperatureK: 293.15, viscosityProperty: 'bending_loss_tangent',
  frequencyAxis: 'frequency', frequencyHz: 1000 };
const steel = () => [pack('steel-music-wire-string-heptonstall-ligo-p1400229'), pack('copper-pure-nbs-c447-string-wrap'),
  pack('steel-music-wire-min-strength-qq-w-470b')];

async function engine() {
  const module = await import(js.href);
  module.initSync({ module: readFileSync(wasm) });
  return module.PianoEngine;
}
/** The message of a refusal the WASM throws. */
function refusal(run) {
  try { run(); } catch (error) { return String(error?.message ?? error); }
  assert.fail('expected the Rust owner to refuse');
}

test('G3: a reset carries pedal travel and keeps simultaneous events in score order', () => {
  const rows = [[0, 'sustain', 0, 1], [7, 'note_on', 57, 2], [8, 'sustain', 0, 0.5],
    [9, 'note_off', 57, 0], [10, 'note_on', 64, 2], [10, 'sustain', 0, 0], [14, 'note_off', 64, 0]];
  assert.deepEqual(restartScore(rows, 10), [[0, 'sustain', 0, 0.5], [0, 'note_on', 64, 2],
    [0, 'sustain', 0, 0], [4, 'note_off', 64, 0]]);
  assert.throws(() => restartScore(rows, 9), /strike/);
  assert.throws(() => restartScore(rows.filter(([at]) => at !== 9), 10), /held key/);
  assert.throws(() => restartScore([[0, 'sostenuto', 0, 1], ...rows], 10), /sostenuto/);
});

test('real WASM: sizing a chord leaves the first attack and the sympathetic bank untouched', { skip }, async () => {
  const piano = createPianoEngine(await engine(), 48000, { maxDynamicModes: 2400 });
  const control = piano.copy();
  try {
    const limit = liveLimit(piano, 48000);
    assert.ok(limit.modes >= 400 && limit.modes <= 2400 && Number.isFinite(limit.idle));
    assert.equal(limit.probe.notes, 2);
    assert.ok(limit.probe.load > 0 && Number.isFinite(limit.probe.load));
    assert.deepEqual(piano.stats(), control.stats());
    for (const p of [piano, control]) {
      const { courseModeBudget, partialBandHz } = JSON.parse(p.info());
      assert.ok(p.setQuality(courseModeBudget, partialBandHz, limit.modes));
      assert.ok(p.sustain(1));
      assert.ok(p.noteOn(64, 2.8));
    }
    const attack = piano.render(4096);
    assert.ok(attack.some(x => Math.abs(x) > 1e-6));
    assert.deepEqual(attack, control.render(4096));
    assert.deepEqual(piano.stats(), control.stats());
    for (const p of [piano, control]) assert.ok(p.noteOn(48, 3.5));
    assert.deepEqual(piano.render(1024), control.render(1024));
    assert.equal(piano.stats()[1], 2, 'the measured minimum must keep both keys sounding');
    assert.equal(piano.stats()[6], 0, 'the first held note must not be retired');
    assert.deepEqual(piano.stats(), control.stats());
  } finally {
    control.free();
    piano.free();
  }
});

test('G3/G5: selecting sympathetic modes keeps the 600 Hz pressure and held keys', { skip }, async () => {
  const Engine = await engine();
  for (const hz of [NaN, Infinity, -1, 601]) {
    assert.match(refusal(() => Engine.embedded(48000, 0, 0, 0, 32, 1, hz)), /silent bank/);
  }
  let previous = -1;
  const sound = hz => {
    const p = createPianoEngine(Engine, 48000, { fullScalePa: 32, silentBankHz: hz });
    try {
      const info = JSON.parse(p.info());
      assert.equal(info.silentBankHz, hz ?? 600);
      if (hz !== undefined) {
        assert.ok(info.silentBankModes > previous);
        previous = info.silentBankModes;
      }
      p.sustain(1);
      assert.ok(p.render(999).every(x => x === 0));
      assert.ok(p.silentKeyDown(72));
      assert.ok(p.noteOn(48, 3.1));
      const pressure = p.render(4096);
      assert.ok(pressure.some(x => Math.abs(x) > 1e-6));
      assert.ok(p.keyDips()[72-21] > .008);
      assert.ok(!p.lastError());
      return pressure;
    } finally { p.free(); }
  };
  const original = sound(undefined);
  for (const hz of [0, 80, 160, 300]) assert.notDeepEqual(sound(hz), original);
  assert.deepEqual(sound(600), original);
});

test('G3/G5: a copied ringing piano plays the same E4 across block boundaries', { skip }, async () => {
  const Engine = await engine();
  const score = readFileSync(at('../../../data/instruments/phrases/piano-slur.csv'), 'utf8')
    .trim().split('\n').slice(1).map(row => {
      const [sample, action, key, value] = row.split(',');
      return [Number(sample), action, Number(key), Number(value)];
    });
  const entry = score.find(([, ev, key]) => ev === 'note_on' && key === 64)[0];
  const make = () => createPianoEngine(Engine, 48000, { fullScalePa: 10 });
  const piano = make(), rest = make(), continuous = make(), cold = make();
  let copy;
  try {
    const cut = entry - 137;
    const prefix = playScore(piano, score, cut);
    assert.ok(prefix.slice(-4800).some(x => x !== 0));
    copy = piano.copy();
    const before = pianoEnergy(piano);
    assert.ok(before.storedJ > 0 && before.courses.some(c => c.midi === 57 && !c.held && c.relativeEnergyJ > 0));
    assert.deepEqual(pianoEnergy(copy), before);
    const end = 3 * 48000;
    const whole = playScore(continuous, score, end);
    const tail = playScore(piano, score, end);
    const resumed = playScore(copy, score, end, 137);
    assert.ok(Buffer.from(whole.buffer).equals(Buffer.concat([Buffer.from(prefix.buffer), Buffer.from(resumed.buffer)])));
    assert.ok(Buffer.from(tail.buffer).equals(Buffer.from(resumed.buffer)));
    assert.deepEqual(pianoEnergy(copy), pianoEnergy(continuous));
    const rested = playScore(rest, score.filter(([, , key]) => key !== 57), end);
    assert.ok(rested.subarray(0, entry).every(x => x === 0));
    assert.ok(rested.subarray(entry).some(x => x !== 0));
    // A cold start with the same pedal and E4 must reproduce the rested attack.
    assert.equal(pianoEnergy(cold).storedJ, 0);
    const reset = playScore(cold, restartScore(score, entry), end - entry);
    assert.deepEqual(reset.slice(0, 4800), rested.slice(entry, entry + 4800));
    assert.equal(cold.stats()[10], 1);
    assert.equal(pianoEnergy(cold).inputJ, pianoEnergy(rest).inputJ);
    assert.ok(whole.subarray(entry, entry + 4800).some((x, i) => x !== rested[entry + i]));
    assert.equal(piano.stats()[10], 2);
    assert.equal(rest.stats()[10], 1);
  } finally {
    copy?.free();
    cold.free();
    continuous.free();
    rest.free();
    piano.free();
  }
});

test('G3: sostenuto preserves a released A3 and una corda changes its attack at equal hammer energy',
  { skip }, async () => {
    const Engine = await engine();
    function strike(pedal) {
      const piano = createPianoEngine(Engine, 48000, { fullScalePa: 10 });
      try {
        const score = [[0, 'note_on', 57, 2], [7200, 'note_off', 57, 0]];
        if (pedal === 'sostenuto') score.splice(1, 0, [3600, pedal, 0, 1]);
        if (pedal === 'una_corda') score.unshift([0, pedal, 0, 1]);
        const pcm = playScore(piano, score, 21600);
        const energy = pianoEnergy(piano);
        const a3 = energy.courses.find(c => c.midi === 57);
        assert.equal(a3.held, false);
        return { pcm, energy, a3 };
      } finally {
        piano.free();
      }
    }
    const up = strike(), caught = strike('sostenuto'), shifted = strike('una_corda');
    assert.equal(up.energy.inputJ, caught.energy.inputJ);
    assert.equal(up.energy.inputJ, shifted.energy.inputJ);
    assert.deepEqual(up.pcm.subarray(0, 7200), caught.pcm.subarray(0, 7200));
    assert.ok(caught.a3.relativeEnergyJ > up.a3.relativeEnergyJ);
    assert.ok(caught.energy.damperLossJ < up.energy.damperLossJ);
    assert.ok(shifted.pcm.subarray(0, 7200).some((x, i) => x !== up.pcm[i]));
  });

test('real WASM: steel strings from packs play; gold at concert pitch refuses all 88 keys with each highest pitch',
  { skip }, async () => {
    const PianoEngine = await engine();
    const piano = createPianoEngine(PianoEngine, 48000,
      { stringMaterials: { ...point, packs: steel(), geometry: construction('steel-copper-wound-rt0425') } });
    for (const key of [21, 60, 96]) assert.equal(piano.noteOn(key, 2.0), true, `key ${key}`);
    const pcm = piano.render(4800);
    assert.equal(pcm.length, 4800);
    assert.ok(pcm.every(Number.isFinite) && pcm.some((x) => x !== 0));
    assert.equal(piano.isPoisoned(), false);

    const gold = pack('gold-pure-nbs-c447');
    const message = refusal(() => createPianoEngine(PianoEngine, 48000,
      { stringMaterials: { ...point, packs: [gold, gold], geometry: construction('gold-concert-pitch-rt0425') } }));
    const json = message.slice(message.indexOf('{"refusal"'));
    assert.match(json, /^\{"refusal":"overstressed-strings","limitProperty":"ultimate_tensile_strength_cold_rolled_wire"/);
    assert.match(json, /"limitCaveats":\["strength extrapolated; 'ultimate_tensile_strength_cold_rolled_wire' from gold-pure-nbs-c447 holds only for 1\.2700 mm wire/);
    assert.match(json, /"geometryCaveat":"core and wrap diameters of keys 21-40 are back-solved/);
    assert.match(json, /"keys":88,/);
    const keys = [...json.matchAll(/\{"key":(\d+),[^}]*"fMaxHz":([0-9.e+-]+)/g)];
    assert.deepEqual(keys.map((m) => Number(m[1])), Array.from({ length: 88 }, (_, i) => 21 + i));
    assert.ok(keys.every((m) => Number(m[2]) > 0), 'every key names its highest attainable pitch');
  });

test('real WASM: the retired v1 format, a diameter-free limit setting yield-fraction tension and an undeclared one refuse',
  { skip }, async () => {
    const PianoEngine = await engine();
    const v1 = 'frankensim-piano-materials-v1\nkey,outer_radius_m,material_index\n69,0.0004,0\n';
    assert.match(refusal(() => createPianoEngine(PianoEngine, 48000,
      { stringMaterials: { ...point, packs: steel(), geometry: v1 } })), /frankensim-piano-materials-v1 declares no tension policy/);
    const silver = [pack('silver-pure-nbs-c447'), pack('silver-pure-nbs-c447'), pack('silver-drawn-hard-uts-nbs-c101')];
    const concert = construction('silver-concert-pitch-rt0425');
    const half = concert.replace('\ntension,target-pitch\n', '\ntension,yield-fraction,0.5\n');
    assert.notEqual(half, concert);
    assert.match(refusal(() => createPianoEngine(PianoEngine, 48000,
      { stringMaterials: { ...point, packs: silver, geometry: half } })),
      /yield-fraction.*silver-drawn-hard-uts-nbs-c101.*nothing back-solves a yield/s);
    const unflagged = concert.replace(',diameter-free,', ',');
    assert.notEqual(unflagged, concert);
    assert.match(refusal(() => createPianoEngine(PianoEngine, 48000,
      { stringMaterials: { ...point, packs: silver, geometry: unflagged } })), /state no wire diameter.*diameter-free/s);
  });

test('real WASM: source-resolved nitrogen drives the material strings and receiver together',
  { skip }, async () => {
    const PianoEngine = await engine();
    const gasPack = (name) => new Uint8Array(readFileSync(at(`../../../examples/system/n2/${name}`)));
    const gasSources = { phase: 'frozen', waterSpecies: null, components: [{
      speciesPack: gasPack('species.pack'), nasa9Pack: gasPack('nasa9.pack'),
      transportPack: gasPack('transport.fsmcdpk'),
    }] };
    const stringMaterials = { ...point, packs: steel(), geometry: construction('steel-copper-wound-rt0425') };
    const options = { gas: 'thermochemical 300 90000 mole 1 N2 1', gasSources, stringMaterials,
      boardCoordinates: 4 };
    const piano = createPianoEngine(PianoEngine, 48000, options);
    try {
      const info = JSON.parse(piano.info());
      assert.equal(info.acousticGas.temperatureK, 300);
      assert.equal(info.acousticGas.pressurePa, 90000);
      assert.ok(info.acousticGas.densityKgM3 > 1.0 && info.acousticGas.densityKgM3 < 1.02);
      assert.equal(info.stringGasLoading, 'sampled-cylinder-retained-modes');
      assert.ok(info.stringMaterials);
      assert.equal(info.gasSourcePacks.length, 1);
      for (const name of ['species', 'nasa9', 'transport']) assert.match(info.gasSourcePacks[0][name], /^[0-9a-f]{64}$/);
      assert.equal(piano.noteOn(60, 2), true);
      const pcm = piano.render(2400);
      assert.ok(pcm.every(Number.isFinite) && pcm.some(x => x !== 0));
      assert.equal(piano.isPoisoned(), false);
    } finally {
      piano.free();
    }
  });

test('real WASM: plainSteelWaves runs on embedded r32 and all four FSLPBRD2 external boards closing the ledger',
  { skip }, async () => {
    const PianoEngine = await engine();
    assert.equal(PianoEngine.supportsStringStretching(), true);
    const spec = PianoEngine.plainSteelWavesSpec();
    const rows = spec.trim().split('\n');
    assert.equal(rows[0], 'frankensim-piano-string-stretching-v1');
    assert.equal(rows.length, 89); // header + 88 keys
    assert.equal(rows.filter((r) => r.startsWith('waves,')).length, 68);
    assert.equal(rows.filter((r) => r.startsWith('linear,')).length, 20);

    // Embedded FSLPBRD2 r32: waves alter A3 4.5 m/s attack measurably and close the ledger.
    const linear = createPianoEngine(PianoEngine, 48000, { fullScalePa: 10 });
    const waves = createPianoEngine(PianoEngine, 48000, { fullScalePa: 10, plainSteelWaves: true });
    try {
      const info = JSON.parse(waves.info());
      assert.equal(info.stringStretchingSelected, true);
      assert.equal(info.stretchWavesKeys, 68);
      assert.equal(info.stretchLinearKeys, 20);
      assert.equal(info.stretchDormancyRatio, 1e-6);
      assert.equal(info.atmosphericPropagation, null);
      assert.equal(linear.noteOn(57, 4.5), true);
      assert.equal(waves.noteOn(57, 4.5), true);
      const pcmLin = linear.render(4800);
      const pcmWav = waves.render(4800);
      assert.ok(pcmWav.every(Number.isFinite));
      let maxDiff = 0;
      let peak = 0;
      for (let i = 0; i < pcmWav.length; i++) {
        peak = Math.max(peak, Math.abs(pcmWav[i]));
        maxDiff = Math.max(maxDiff, Math.abs(pcmWav[i] - pcmLin[i]));
      }
      assert.ok(peak > 1e-3 && maxDiff > 1e-3 * peak, `waves must alter A3 output: maxDiff=${maxDiff}, peak=${peak}`);
      const energy = pianoEnergy(waves);
      assert.ok(energy.inputJ > 0);
      assert.ok(Math.abs(energy.residualJ) < 1e-11 * energy.inputJ, `ledger residual ${energy.residualJ}`);
      assert.equal(waves.isPoisoned(), false);
    } finally {
      linear.free();
      waves.free();
    }

    // All four external browser boards (r48, r64, r96, r128) carry FSLPBRD2 axial rows
    // and accept plainSteelWaves directly without refusal.
    for (const size of [48, 64, 96, 128]) {
      const boardBytes = new Uint8Array(readFileSync(at(`../public/live/piano/boards/model-d-board-2400-r${size}.bin`)));
      assert.equal(Buffer.from(boardBytes.subarray(0, 8)).toString('ascii'), 'FSLPBRD2');
      const piano = createPianoEngine(PianoEngine, 48000, { boardBytes, plainSteelWaves: true });
      try {
        const info = JSON.parse(piano.info());
        assert.equal(info.boardCoordinates, size);
        assert.equal(info.stretchWavesKeys, 68);
        assert.equal(piano.noteOn(57, 4.5), true);
        const pcm = piano.render(512);
        assert.ok(pcm.every(Number.isFinite) && pcm.some((x) => x !== 0));
        assert.equal(piano.isPoisoned(), false);
      } finally {
        piano.free();
      }
    }
  });
