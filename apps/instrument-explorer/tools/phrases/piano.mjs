// Play an already admitted grand_piano score through Instrument Lab's reduced Rust engine.
// Advance exactly to each event. An idle interval still belongs to the performance.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { createPianoEngine } from '../../../instrument-lab/public/live/piano/engine-factory.js';
import { parseSnapshot } from '../../../instrument-lab/public/live/piano/client.js';

// A pinned build can be auditioned and tested without replacing the lab's installed pair.
const directory = process.env.FRANKENSIM_PIANO_BINDING_DIR;
export const pianoBinding = directory ? pathToFileURL(directory + '/')
  : new URL('../../../instrument-lab/public/live/piano/', import.meta.url);

// Start an independent engine at the destination strike. Only the damper
// pedal can span this cut. A held key or a latched sostenuto needs history.
export function restartScore(events, at) {
  if (!Number.isSafeInteger(at) || at <= 0 ||
      !events.some(([sample, action]) => sample === at && action === 'note_on')) {
    throw new RangeError('Expected a strike at the restart frame');
  }
  const held = new Set();
  let pedal = 0;
  for (const [sample, action, key, value] of events) {
    if (sample >= at) break;
    if (action === 'sustain') pedal = value;
    else if (action === 'note_on') held.add(key);
    else if (action === 'note_off') held.delete(key);
    else throw new Error(`Cannot restart across ${action}`);
  }
  if (held.size) throw new Error('Cannot restart across a held key');
  return [[0, 'sustain', 0, pedal],
    ...events.filter(([sample]) => sample >= at).map(([sample, ...row]) => [sample - at, ...row])];
}

export function playScore(engine, events, end, block = 1024) {
  const start = engine.stats()[0];
  if (!Number.isSafeInteger(end) || end <= start || end > 48000 * 120 ||
      !Number.isSafeInteger(block) || block < 1) throw new RangeError('Invalid piano render span');
  const out = new Float32Array(end - start);
  let frame = start;
  function advance(to) {
    while (frame < to) {
      const count = Math.min(to - frame, block);
      const pressure = engine.render(count);
      if (pressure.length !== count || engine.isPoisoned() || engine.lastError()) {
        throw new Error(engine.lastError() || `Piano failed at frame ${frame}`);
      }
      out.set(pressure, frame - start);
      frame += count;
    }
  }
  for (const [at, action, key, value] of events) {
    if (at < start) continue; // A copied engine already received these events.
    if (at >= end) break;
    advance(at);
    let ok;
    switch (action) {
      case 'note_on': ok = engine.noteOn(key, value); break;
      case 'note_off': engine.noteOff(key); break;
      case 'silent_key_down': ok = engine.silentKeyDown(key); break;
      case 'sustain': ok = engine.sustain(value); break;
      case 'sostenuto': ok = engine.sostenuto(Boolean(value)); break;
      case 'una_corda': ok = engine.unaCorda(Boolean(value)); break;
      default: throw new Error(`Reduced piano cannot play ${action}`);
    }
    if (ok === false) throw new Error(`Refused ${action} on key ${key} at frame ${at}`);
  }
  advance(end);
  const stats = engine.stats();
  if (stats[0] !== end || stats[5] || stats[6] || stats[8] || stats[11] || stats[12] || !out.every(Number.isFinite)) {
    throw new Error(`Incomplete, clipped or invalid piano render: ${stats}`);
  }
  return out;
}

// Use the mechanical ledger before any playback gain, including the signed
// bank exchange. A silent key can acquire energy without a hammer strike.
export function pianoEnergy(engine) {
  const { ledger, keys } = parseSnapshot(engine.snapshot());
  if (!Object.values(ledger).every(Number.isFinite) ||
      Math.abs(ledger.residualJ) > 1e-8 * ledger.inputJ) {
    throw new Error(`Unbalanced piano energy (J): ${JSON.stringify(ledger)}`);
  }
  return { ...ledger, courses: keys.map(({ midi, held, relativeEnergyJ }) => ({ midi, held, relativeEnergyJ })) };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { events, frames, inspectAt, boardPath, restartAt } = JSON.parse(readFileSync(0, 'utf8'));
  const { PianoEngine, initSync } = await import(new URL('engine.js', pianoBinding).href);
  const wasm = readFileSync(new URL('engine_bg.wasm', pianoBinding));
  initSync({ module: wasm });
  const boardBytes = boardPath == null ? undefined : readFileSync(boardPath);
  const piano = createPianoEngine(PianoEngine, 48000, { fullScalePa: 10, boardBytes });
  try {
    // playScore uses half-open spans, so simultaneous key events all follow this observation.
    const restart = restartAt != null;
    const prefix = restart || inspectAt == null ? null : playScore(piano, events, inspectAt);
    const before = restart || prefix ? pianoEnergy(piano) : null;
    const pcm = restart ? playScore(piano, restartScore(events, restartAt), frames - restartAt)
      : playScore(piano, events, frames);
    const run = { before, end: pianoEnergy(piano), peakPa: piano.stats()[4] };
    const info = JSON.parse(piano.info());
    const { boardCoordinates, boardExactLowModes, mechanicalRateHz, silentBankHz } = info;
    console.error(JSON.stringify({ boardCoordinates, boardExactLowModes, mechanicalRateHz, silentBankHz,
      boardSha256: boardBytes && createHash('sha256').update(boardBytes).digest('hex'),
      wasmSha256: createHash('sha256').update(wasm).digest('hex'), run }));
    // Raw mono float pressure / 10 Pa. The caller applies the shared listening gain.
    if (prefix) process.stdout.write(new Uint8Array(prefix.buffer));
    process.stdout.write(new Uint8Array(pcm.buffer));
  } finally {
    piano.free();
  }
}
