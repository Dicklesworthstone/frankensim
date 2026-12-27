// Real factory/worker selection tests. The recording Engine is NOT piano physics.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createPianoEngine } from '../public/live/piano/engine-factory.js';
import { liveLimit, PROBE_KEYS } from '../public/live/piano/boards.js';

test('explicit sympathetic spans cannot replace a scale, a custom board or a missing binding', () => {
  for (const hz of [NaN, Infinity, -1, 601, '600']) {
    assert.throws(() => createPianoEngine({}, 48000, { silentBankHz: hz }), /silentBankHz/);
  }
  for (const options of [{ scaleCsv: 'x' }, { gas: 'x' }, { stringMaterials: {} },
    { boardBytes: new Uint8Array([1]) }, ...['auto', NaN, 1.5, -1, 17, 48].map(boardCoordinates => ({ boardCoordinates }))]) {
    assert.throws(() => createPianoEngine({}, 48000, { ...options, silentBankHz: 80 }), /unmodified/);
  }
  assert.throws(() => createPianoEngine({}, 48000, { silentBankHz: 0 }), /rebuilding/);
});

// Host-boundary recording only: no string dynamics or acoustic timing oracle. Every accepted note moves
// 200 string modes.
function keyboard(keys, { report = true, most = 16777216 } = {}) {
  const log = { struck: [], absent: [], open: 0, base: 0 };
  const engine = (copy) => {
    let sounding = 0;
    if (copy) log.open += 1;
    return {
      keyGeometry: report ? () => Float64Array.from(keys.flatMap((k) => [k, 1, 0.1, 1, 440])) : undefined,
      info: () => JSON.stringify({ maxDynamicModes: most }),
      copy: () => engine(true),
      noteOn(key, speed) {
        if (!copy) log.base += 1;
        if (!keys.includes(key)) { log.absent.push(key); return false; }
        sounding += 1;
        log.struck.push([key, speed]);
        return true;
      },
      render() { if (!copy) log.base += 1; },
      lastError: () => null,
      stats: () => [0, sounding, 200 * sounding],
      free() { assert.ok(copy, 'the engine that plays is never discarded'); log.open -= 1; },
    };
  };
  return { base: engine(false), log };
}
const FULL = Array.from({ length: 88 }, (_, i) => 21 + i);
// a computer that spends `idle` of real time on the silent piano and `perNote` on each note
const costs = (idle, perNote) => (engine, rate) => { assert.equal(rate, 48000); return idle + (perNote * engine.stats()[2]) / 200; };

test('the note limit is what the measured cost leaves room for', () => {
  for (const [idle, perNote, notes, short] of [[0.2, 0.049, 12, false], [0.5, 0.049, 6, false], [0.1, 0.0099, 70, false], [0.75, 0.05, 2, true], [0.9, 0.05, 2, true]]) {
    const { base, log } = keyboard(FULL);
    const limit = liveLimit(base, 48000, { measure: costs(idle, perNote) });
    assert.equal(limit.notes, notes, `${idle} + ${perNote} per note`);
    assert.equal(limit.short, short);
    assert.ok(limit.modes >= 200 * notes && limit.modes < 200 * (notes + 1));
    assert.ok(Math.abs(limit.idle - idle) < 1e-12 && Math.abs(limit.perNote - perNote) < 1e-12);
    assert.deepEqual([log.open, log.base], [0, 0], 'the copies are freed and the engine that plays is untouched');
    assert.deepEqual(log.struck, [...PROBE_KEYS, ...PROBE_KEYS.slice(0, 2)].map((k) => [k, 3.5]));
  }
  // an engine that allows fewer modes than the computer holds keeps its own limit
  assert.equal(liveLimit(keyboard(FULL, { most: 900 }).base, 48000, { measure: costs(0.1, 0.01) }).modes, 900);
});

test('never-struck rest cannot stand in for the board and sympathetic strings after a strike', () => {
  const { base } = keyboard(FULL);
  const limit = liveLimit(base, 48000, { measure: e => {
    const voices = e.stats()[1];
    return voices ? 0.71 + 0.04 * voices : 0.02;
  } });
  assert.equal(limit.notes, 2);
  assert.equal(limit.short, false);
  assert.ok(Math.abs(limit.idle - 0.71) < 1e-12);
  for (const keys of [[60], PROBE_KEYS, FULL.slice(0, 14)]) {
    assert.equal(liveLimit(keyboard(keys).base, 48000, { measure: costs(0.1, 0.01) }).notes, keys.length);
  }
});

test('a noisy small chord cannot extrapolate free voices beyond the measured chord', () => {
  for (const small of [0.70, 0.74]) {
    const limit = liveLimit(keyboard(FULL).base, 48000, {
      measure: e => e.stats()[1] === 2 ? small : 0.70,
    });
    assert.deepEqual(limit.probe, { notes: 2, load: small });
    assert.equal(limit.modes, 200 * PROBE_KEYS.length);
    assert.equal(limit.notes, PROBE_KEYS.length);
    assert.equal(limit.short, false);
  }
});

test('the actual probe distinguishes low headroom from missing real time', () => {
  for (const load of [0.85, 1.2]) {
    const limit = liveLimit(keyboard(FULL).base, 48000, { measure: () => load });
    assert.equal(limit.short, true);
    assert.equal(limit.modes, 400);
    assert.deepEqual(limit.probe, { notes: 2, load });
  }
  const single = liveLimit(keyboard([63]).base, 48000, { measure: () => 0.55 });
  assert.deepEqual(single.probe, { notes: 1, load: 0.55 });
  assert.equal(single.short, false);
  assert.equal(single.notes, 1);
});

test('the reserve can exceed the measured chord without meeting the requested headroom', () => {
  const limit = liveLimit(keyboard(FULL).base, 48000, { least: 2800, share: 0.68, measure: costs(0.15, 0.04) });
  assert.equal(limit.notes, 14);
  assert.equal(limit.short, true);
  assert.equal(liveLimit(keyboard(FULL).base, 48000, { measure: () => 0.8 }).short, false);
});

test('the measured chord uses the same receiver pair as the player, including on a short scale', () => {
  const { base, log } = keyboard([60, 62]);
  base.info = () => JSON.stringify({ maxDynamicModes: 2000, maxSoundingKeys: 1, outputChannels: 2 });
  const copy = base.copy;
  let frames = 0;
  base.copy = () => ({ ...copy(), render() { assert.fail('measured one microphone'); }, renderPair(n) { frames += n; } });
  assert.equal(liveLimit(base, 48000).notes, 1);
  assert.equal(frames, 512 + 5 * 4 * 128);
  assert.equal(log.open, 0);
});

function probed(keys, report) {
  const { base, log } = keyboard(keys, { report });
  liveLimit(base, 48000, { measure: costs(0.2, 0.05) });
  assert.deepEqual(log.absent, [], 'every strike must name a key of this instrument');
  assert.equal(log.open, 0);
  const strikes = log.struck.map(([k]) => k);
  const count = Math.min(keys.length, PROBE_KEYS.length);
  assert.deepEqual(strikes.slice(count), count > 2 ? strikes.slice(0, 2) : []);
  return strikes.slice(0, count);
}
test('the note limit is measured on the keys the instrument has', () => {
  assert.deepEqual(probed(FULL, false), PROBE_KEYS, 'an engine that does not report its keys has the built-in scale');
  for (const keys of [[60], [86, 90, 97], [21, 28, 33, 35, 42, 46, 53, 58, 60, 68, 75, 84, 99, 108]]) {
    const struck = probed(keys);
    assert.equal(struck.length, Math.min(12, keys.length));
    assert.equal(new Set(struck).size, struck.length);
  }
  const none = keyboard([]);
  assert.throws(() => liveLimit(none.base, 48000, { measure: costs(0.1, 0.01) }), /key geometry/);
  assert.equal(none.log.open, 0);
});

test('a failed measurement frees its copy and is passed on', () => {
  const { base, log } = keyboard(FULL), refusal = new Error('render refused');
  assert.throws(() => liveLimit(base, 48000, { measure: () => { throw refusal; } }), (e) => e === refusal);
  assert.equal(log.open, 0);
});

function recordingEngine() {
  const calls = [];
  class Engine {
    constructor(...args) { calls.push(['new', ...args]); }
    static withBoard(...args) { calls.push(['board', ...args]); return { kind: 'board' }; }
    static withOversampling(...args) { calls.push(['oversampling', ...args]); return { kind: 'oversampling' }; }
    static withBoardOversampling(...args) { calls.push(['board-oversampling', ...args]); return { kind: 'board-oversampling' }; }
  }
  return { Engine, calls };
}

test('omitted or explicit 1x preserves both original constructor signatures', () => {
  const { Engine, calls } = recordingEngine();
  const bytes = new Uint8Array([1, 2, 3]);
  createPianoEngine(Engine, 48000);
  createPianoEngine(Engine, 48000, { substeps: 1, boardCoordinates: 16, courseModeBudget: 80, maxDynamicModes: 900, fullScalePa: 2 });
  createPianoEngine(Engine, 48000, { substeps: 1 }, bytes);
  assert.deepEqual(calls, [['new', 48000, 0, 0, 0, 0], ['new', 48000, 16, 80, 900, 2], ['board', 48000, bytes, 0, 0, 0]]);
});

test('startup rejects unsigned mode-budget coercion before constructing any engine', () => {
  for (const field of ['courseModeBudget', 'maxDynamicModes']) {
    for (const value of [-1, 1.5, NaN, Infinity, 2 ** 32, 2 ** 32 + 1]) {
      for (const substeps of [1, 2, 4]) {
        const { Engine, calls } = recordingEngine();
        assert.throws(() => createPianoEngine(Engine, 48000, { [field]: value, substeps }), /nonnegative 32-bit integer/);
        assert.deepEqual(calls, [], 'refusal must precede WASM allocation or budget conversion');
      }
    }
  }
  const { Engine, calls } = recordingEngine();
  createPianoEngine(Engine, 48000, { courseModeBudget: 0, maxDynamicModes: 0 });
  assert.deepEqual(calls, [['new', 48000, 0, 0, 0, 0]], 'explicit zero retains startup defaults');
});

test('both explicit higher clocks select their actual physical constructor', () => {
  const { Engine, calls } = recordingEngine();
  const bytes = new Uint8Array([4, 5]);
  for (const substeps of [2, 4]) {
    const options = Object.freeze({ substeps, boardCoordinates: 64, courseModeBudget: 200, maxDynamicModes: 2400, fullScalePa: 10 });
    assert.equal(createPianoEngine(Engine, 48000, options).kind, 'oversampling');
    assert.equal(createPianoEngine(Engine, 48000, options, bytes).kind, 'board-oversampling');
    assert.deepEqual(calls.at(-2), ['oversampling', 48000, 0, 200, 2400, 10, substeps]);
    assert.deepEqual(calls.at(-1), ['board-oversampling', 48000, bytes, 200, 2400, 10, substeps]);
    assert.equal(calls.at(-1)[2], bytes);
  }
});

test('invalid or excessive mechanical clocks refuse before engine creation', () => {
  const { Engine, calls } = recordingEngine();
  for (const substeps of [null, 0, -1, 1.5, 3, 8, NaN, Infinity, 'bad']) {
    assert.throws(() => createPianoEngine(Engine, 48000, { substeps }), RangeError);
  }
  for (const [rate, substeps] of [[0, 1], [7999, 1], [48000.5, 1], [48001, 4], [96001, 2], [192001, 1]]) {
    assert.throws(() => createPianoEngine(Engine, rate, { substeps }), RangeError);
  }
  assert.equal(calls.length, 0);
  createPianoEngine(Engine, 96000, { substeps: 2 });
  createPianoEngine(Engine, 44100, { substeps: 4 });
  assert.equal(calls.length, 2);
});

test('old deployed WASM is compatible at 1x but cannot silently drop oversampling', () => {
  const { Engine, calls } = recordingEngine();
  Engine.withOversampling = undefined;
  Engine.withBoardOversampling = undefined;
  createPianoEngine(Engine, 48000);
  for (const bytes of [null, new Uint8Array([1])]) {
    assert.throws(() => createPianoEngine(Engine, 48000, { substeps: 4 }, bytes), /rebuilding.*WASM/);
  }
  assert.equal(calls.length, 1);
});

test('both actual worker factories and the speed test forward the selected clock', async () => {
  // Execute the small factory closures FROM the real workers; do not import
  // their WASM or create a background Worker in this Node selection test.
  const worker = await readFile(new URL('../public/live/piano/worker.js', import.meta.url), 'utf8');
  const lane = await readFile(new URL('../public/live/piano/lane-worker.js', import.meta.url), 'utf8');
  const { Engine, calls } = recordingEngine();
  const makeBody = worker.match(/function makeEngine\(options, bytes = boardBytes\) \{([\s\S]*?)\n\}/)?.[1];
  assert.ok(makeBody, 'standalone factory remains inspectable');
  const make = new Function('createPianoEngine', 'PianoEngine', 'sampleRate', 'options', 'bytes', makeBody);
  make(createPianoEngine, Engine, 48000, { substeps: 4 }, null);
  assert.deepEqual(calls.at(-1), ['oversampling', 48000, 0, 0, 0, 0, 4]);
  const laneBody = lane.match(/const make = \(bytes\) => (createPianoEngine\([\s\S]*?\));\n/)?.[1];
  assert.ok(laneBody, 'scheduled-lane factory remains inspectable');
  const makeLane = new Function('createPianoEngine', 'PianoEngine', 'o', 'coords', 'bytes', `return ${laneBody};`);
  const board = new Uint8Array([9]);
  for (const substeps of [2, 4]) {
    for (const bytes of [null, board]) {
      makeLane(createPianoEngine, Engine, { substeps }, 16, bytes);
      assert.deepEqual(calls.at(-1), [bytes ? 'board-oversampling' : 'oversampling', 48000, bytes ?? 16, 0, 0, 0, substeps]);
    }
  }
  assert.match(worker, /makeEngine\(\{ \.\.\.engineOptions, maxDynamicModes: 1e9 \}\)/);
});
