// What happens under live keys when more notes ring than the computer holds: the quietest note that is
// dying away ends, without a click, and no other note loses any of its detail. This is the built engine
// on the keyboard's own soundboard; no sound is played.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createPianoEngine } from '../public/live/piano/engine-factory.js';
import { KEYBOARD_BOARD, boardUrl } from '../public/live/piano/boards.js';

const wasm = new URL('../public/live/piano/engine_bg.wasm', import.meta.url);
const built = existsSync(wasm) && existsSync(boardUrl(KEYBOARD_BOARD));
const LOUD = [36, 48, 55, 64, 67], QUIET = 60, NEW = 72;

async function piano() {
  const { default: init, PianoEngine } = await import('../public/live/piano/engine.js');
  await init({ module_or_path: readFileSync(wasm) });
  return createPianoEngine(PianoEngine, 48000, { boardCoordinates: 0, maxDynamicModes: 1e9 }, new Uint8Array(readFileSync(boardUrl(KEYBOARD_BOARD))));
}
// midi -> strings and partials of every sounding key (snapshot layout: parseSnapshot in client.js)
const { parseSnapshot } = await import('../public/live/piano/client.js');
const detail = (engine) => new Map(parseSnapshot(engine.snapshot()).keys.map((k) => [k.midi, `${k.strings} strings, ${k.partials} partials`]));

test('past the limit the quietest note ends without a click and every other note keeps its detail', { skip: !built }, async () => {
  const base = await piano();
  const play = ({ quiet = true, limit = false }) => {
    const e = base.copy(), out = [], seen = new Map();
    const render = (blocks) => {
      for (let i = 0; i < blocks; i++) {
        out.push(...e.render(128));
        for (const [midi, d] of detail(e)) seen.set(midi, (seen.get(midi) ?? new Set()).add(d));
      }
    };
    e.sustain(1);
    for (const k of LOUD) e.noteOn(k, 2.5);
    if (quiet) e.noteOn(QUIET, 1);
    render(75); // 0.2 s
    const before = e.stats();
    if (limit) assert.ok(e.setQuality(200, 21600, before[2] + 20), 'room for a tenth of a note more');
    const at = out.length;
    e.noteOn(NEW, 1.5);
    render(60);
    const result = { out, at, seen, ended: e.stats()[6] - before[6], refused: e.stats()[11], sounding: new Set(detail(e).keys()), error: e.lastError() };
    e.free();
    return result;
  };
  const free = play({}), limited = play({ limit: true }), without = play({ quiet: false });
  base.free();

  assert.deepEqual([free.ended, limited.ended, limited.refused, limited.error ?? null], [0, 1, 0, null]);
  assert.deepEqual([...limited.sounding].sort((a, b) => a - b), [...LOUD, NEW].sort((a, b) => a - b), 'the quietest note ended, the new one sounds');
  for (const [midi, seen] of limited.seen) {
    assert.equal(seen.size, 1, `key ${midi} changed its detail while it sounded: ${[...seen]}`);
    assert.deepEqual(seen, free.seen.get(midi), `key ${midi} has the detail it has without a limit`);
  }
  // The note by itself is what its strike adds to the chord. Ending it may not step further from one
  // sample to the next than the note was moving anyway.
  const largest = (f, a, b) => { let m = 0; for (let i = a; i < b; i++) m = Math.max(m, Math.abs(f(i) - f(i - 1))); return m; };
  const { at, out } = free;
  const own = largest((i) => out[i] - without.out[i], at - 2400, at);
  const step = largest((i) => limited.out[i] - out[i], at, out.length);
  assert.ok(own > 0 && step > 0 && step < own, `the end steps ${step}, the note itself ${own}`);
  console.log(`end of the quietest note: largest step ${(step / own).toFixed(2)} of the note's own`);
});
