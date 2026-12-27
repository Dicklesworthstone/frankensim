// Soundboard resolution for the live piano (shared by worker.js and lane-worker.js).
//
// The number of soundboard coordinates is the audible lever of the live piano. Measured against
// the studio render of the same Strandbar score (grand_piano on the same 16-division board and
// 128-coordinate reduction, the same RT-0425 contacts, hammer law and string losses), octave balance
// error (63 Hz-8 kHz) / 2-8 kHz balance relative to the studio part, with the silent strings' 600 Hz
// bank: 32 -> 1.52 dB / +0.9 dB, 48 -> 0.79 / +1.5, 64 -> 1.17 / +3.0, 96 -> 0.50 / +0.1,
// 128 -> 0.20 / -0.1. Holding the silent strings as rigid chords it was 2.51 / -0.8, 1.92 / +1.7,
// 2.06 / +2.5, 1.80 / +0.0, 1.74 / -1.0: on every board 125-250 Hz sat 2.5-2.8 dB high.
// The 32-coordinate board is embedded in the wasm; larger bridge-informed POD reductions of the same
// (0, 2400] Hz FE slice (examples/gen_board.rs, spec pod,N,N/2,16,8000, damping=total, FSLPBRD2 with
// 88-key geometry-derived axial bridge rows) are fetched from ./boards/ when the page asks for them.
// The page asks for the same board on every computer; how fast this one is never chooses it (owner's
// plan, "one declared rung"). Measured in V8 on a sustained comping pattern (2026-12-20, 600 Hz silent
// bank, FSLPBRD2 total-loss POD boards): linear 26.2 / 28.8 / 34.5 / 39.2 / 53.8 us/step on
// 32 / 48 / 64 / 96 / 128 coordinates; opt-in plain-steel longitudinal waves (MIDI 41-108, 10 kHz
// axial band, dT/T = 1e-6 dormancy gate) add 42.1-45.8 us/step (69.0 / 72.2 / 76.6 / 85.0 / 99.3
// us/step = 2.63x / 2.51x / 2.22x / 2.17x / 1.85x linear), exceeding the 27.6 us/step step from 32
// to 128 board coordinates.
export const boardUrl = (n) => new URL(`./boards/model-d-board-2400-r${n}.bin`, import.meta.url);

/** The board of a score when the page names none: computed ahead, so it may be slower than real time. */
export const SCORE_BOARD = 96;
/** The board under live keys when the page names none: closer to the studio render than 64, for less work. */
export const KEYBOARD_BOARD = 48;

// The keys of the load measurement below: twelve struck together, the Strandbar part's densest moment.
export const PROBE_KEYS = [38, 45, 50, 54, 56, 57, 59, 61, 63, 64, 66, 73];

// The share of real time that 128-frame blocks of `engine` cost: the median of five groups of four
// blocks, after 512 frames that are not timed (the strikes, the first touch of every buffer).
function blockLoad(engine, rate, paired) {
  const render = paired ? (n) => engine.renderPair(n) : (n) => engine.render(n);
  render(512);
  const groups = [];
  for (let g = 0; g < 5; g++) {
    const t0 = performance.now();
    for (let i = 0; i < 4; i++) render(128);
    groups.push(performance.now() - t0);
  }
  const error = engine.lastError();
  if (error) throw new Error(error);
  groups.sort((a, b) => a - b);
  return groups[2] / ((512 * 1000) / rate);
}

// How many string modes this computer can keep moving under live keys, so how many notes it holds at
// full detail. A block costs idle + perMode * modes (the board and the silent strings do not shrink when
// fewer notes sound). A never-struck instrument may skip that work. Measure the slope between two
// sounding chords on copies, leaving `base` untouched. Past the limit the engine ends the quietest
// note that is dying away. `least` modes are always allowed, about two notes by default.
export function liveLimit(base, rate, { share = 0.8, least = 400, measure = blockLoad } = {}) {
  const { maxDynamicModes: most, maxSoundingKeys, outputChannels } = JSON.parse(base.info());
  const timed = (keys) => {
    const engine = base.copy();
    try {
      let struck = 0;
      for (const k of keys) if (engine.noteOn(k, 3.5)) struck += 1;
      const load = measure(engine, rate, outputChannels === 2);
      const [, sounding, modes] = engine.stats();
      if (!struck || !sounding || !(modes > 0)) throw new Error('the load measurement could not strike a key');
      return { sounding, load, modes };
    } finally {
      engine.free();
    }
  };
  const { keys, available } = probeKeys(base);
  const loaded = timed(keys);
  const light = keys.length > 2 ? timed(keys.slice(0, 2)) : loaded;
  const perNote = loaded.modes / loaded.sounding;
  const span = loaded.modes - light.modes;
  // Bound a noisy slope by the cost of the full chord. Neither the fixed
  // work nor the incremental work of a mode can be negative.
  const perMode = span > 0 ? Math.max(0, Math.min(loaded.load / loaded.modes, (loaded.load - light.load) / span)) : 0;
  const idle = Math.max(0, light.load - perMode * light.modes, loaded.load - perMode * loaded.modes);
  // Timer noise can put the smaller chord above the larger one. A flat
  // slope is not evidence that every additional mode is free.
  const fits = idle > share ? 0 : perMode > 0 ? (share - idle) / perMode : loaded.modes;
  const floor = Math.min(least, most);
  const modes = Math.min(most, Math.max(floor, Math.floor(fits)));
  const ceiling = Math.min(available, maxSoundingKeys ?? available);
  const notes = Math.min(ceiling, Math.max(1, Math.floor(modes / perNote)));
  const probe = { notes: light.sounding, load: light.load };
  // A short scale can run out of keys before reaching the mode floor.
  // Otherwise a requested reserve may exceed even the large test chord.
  const required = loaded.sounding === ceiling ? Math.min(floor, loaded.modes) : floor;
  return { modes, notes, idle, perNote: perMode * perNote, short: fits < required, probe };
}

// Imported scales need not contain those pitches: spread the strikes across their own keys instead of
// timing refused strikes and silence.
function probeKeys(engine) {
  if (typeof engine.keyGeometry !== 'function') return { keys: PROBE_KEYS, available: 88 }; // legacy built-in scale
  const geometry = engine.keyGeometry(); // MIDI, length, strike fraction, unison, f1
  if (!geometry.length || geometry.length % 5) throw new Error('the load measurement requires nonempty key geometry');
  const keys = Array.from({ length: geometry.length / 5 }, (_, i) => geometry[5 * i]).sort((a, b) => a - b);
  if (keys.some((k) => !Number.isInteger(k) || k < 21 || k > 108)) throw new Error('the load measurement received invalid key geometry');
  if (PROBE_KEYS.every((k) => keys.includes(k))) return { keys: PROBE_KEYS, available: keys.length };
  const count = Math.min(PROBE_KEYS.length, keys.length);
  return {
    keys: Array.from({ length: count }, (_, i) => keys[Math.round((i * (keys.length - 1)) / Math.max(1, count - 1))]),
    available: keys.length,
  };
}

// One fetch per board per Worker: a board asked for again shares the request.
const fetched = new Map();
export function fetchBoard(n) {
  let pending = fetched.get(n);
  if (!pending) {
    pending = fetch(boardUrl(n)).then(async (response) => {
      if (!response.ok) throw new Error(`board r${n}: HTTP ${response.status}`);
      return new Uint8Array(await response.arrayBuffer());
    });
    pending.catch(() => fetched.delete(n)); // a failed fetch is not kept: asking again retries
    fetched.set(n, pending);
  }
  return pending;
}
