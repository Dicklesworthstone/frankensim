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
// 88-key geometry-derived axial bridge rows) are fetched from ./boards/ only when this device can
// compute them fast enough. Measured in V8 on the sustained comping probe (2026-12-20, 600 Hz silent
// bank, FSLPBRD2 total-loss POD boards): linear 26.2 / 28.8 / 34.5 / 39.2 / 53.8 us/step on
// 32 / 48 / 64 / 96 / 128 coordinates; opt-in plain-steel longitudinal waves (MIDI 41-108, 10 kHz
// axial band, dT/T = 1e-6 dormancy gate) add 42.1-45.8 us/step (69.0 / 72.2 / 76.6 / 85.0 / 99.3
// us/step = 2.63x / 2.51x / 2.22x / 2.17x / 1.85x linear), exceeding the 27.6 us/step step from 32
// to 128 board coordinates.
export const BOARD_SIZES = [128, 96, 64, 48];
export const boardUrl = (n) => new URL(`./boards/model-d-board-2400-r${n}.bin`, import.meta.url);

// Cost of the same score relative to the embedded 32-coordinate board (V8, measured on the
// Strandbar part with the Woodbury bridge solve; the sustained probe at the full cap gives 1.09-1.12,
// 1.27-1.32, 1.67-1.82, 2.33-2.47; with the two-mode string loops of optimisation pass 28 1.17, 1.35,
// 1.76, 2.52 in thread CPU, while Chrome timed 96 within 1-5 % of its prediction). The silent strings'
// 600 Hz bank costs about the same factor on every board, since its gather and kick per course are
// board-length (on the sustained probe at the full cap 1.31x on 32, 1.36x on 64, 1.35x on 128); with it
// the probe gives 1.10-1.13, 1.27-1.38, 1.91-1.92, 2.40-2.47 (two runs of 5 and 10 interleaved rounds,
// against 1.17, 1.32, 1.75, 2.43 without it in the first). Only used to pick which larger
// board is worth fetching and at which cap to time it; the choice itself is always a measurement on this
// device.
export const RELATIVE_COST = { 32: 1, 48: 1.12, 64: 1.32, 96: 1.9, 128: 2.4 };

// Speed probe on a throwaway engine: twelve keys struck together (the Strandbar part's densest
// moment: 12 sounding keys, ~2400 dynamic string modes), 512 frames to settle, then 48 blocks of
// 128 frames timed. Returns audio seconds per wall second.
export const PROBE_KEYS = [38, 45, 50, 54, 56, 57, 59, 61, 63, 64, 66, 73];
export function probeRealtime(engine, rate = 48000) {
  for (const k of probeNotes(engine).cluster) engine.noteOn(k, 3.5);
  engine.render(512);
  const t0 = performance.now();
  for (let i = 0; i < 48; i++) engine.render(128);
  return (48 * 128 * 1000) / rate / (performance.now() - t0);
}

// A twelve-key benchmark can miss its target on a machine that plays
// ordinary chords at full quality. Check four notes on a disposable
// copy before reducing the unplayed string basis. Use the actual
// output clock. Only the startup policy for the embedded keyboard
// calls this, before the first event. Always leave the base untouched.
function probeChord(engine, rate) {
  for (const k of [48, 60, 64, 67]) {
    if (!engine.noteOn(k, 3)) throw new Error('live chord probe refused a key');
  }
  engine.render(768);
  const start = performance.now();
  for (let i = 0; i < 32; i++) engine.render(128);
  const elapsed = performance.now() - start;
  const error = engine.lastError();
  if (error) throw new Error(error);
  return (4096 * 1000 / rate) / elapsed;
}

export function resonanceBand(base, make, rate, measure = probeChord) {
  function time(trial) {
    try { return measure(trial, rate); }
    finally { trial.free(); }
  }
  // Aim for the worker governor's 80% load. One intermediate
  // measurement bounds startup cost. Keep the bass strings moving
  // even on the slowest device. This cannot guarantee real time.
  const full = time(base.copy());
  if (full >= 1.25) return 600;
  const band = full >= 0.8 ? 300 : 160;
  return time(make(band)) >= 1.25 ? band : (band === 300 ? 160 : 80);
}

// The lanes' probe: what the piano costs while music plays. The chord above is held and never damped,
// so it ran 1.4-1.8x faster than real scores at the same dynamic modes (Giant Steps, Character Select
// replayed in V8); the dampers of released keys still ringing and the strikes that keep the cap
// binding are a large part of the cost. Here that cluster is struck and released at once (it rings
// on its dampers), and a comping pattern keeps striking: each beat (10240 frames, ~280 bpm) a bass
// key and a four-key chord, two upper keys half a beat later, both released at 3/4 beat. After 4096
// frames the next 12288 are timed. On 32 and 64 coordinates it came within 3-8 % of Giant Steps'
// sustained speed. Pass a fresh engine (the strikes would otherwise land on ringing keys).
const COMP_BASS = [36, 41, 43, 38, 45, 40];
const COMP_CHORDS = [[55, 59, 62, 66], [57, 60, 64, 67], [54, 58, 61, 65], [56, 60, 63, 69], [59, 62, 66, 71]];
const COMP_UPPER = [[74, 78], [76, 79], [73, 77]];

// Imported scales need not contain the built-in probe's pitches. Spread the
// workload across their actual courses instead of timing refused strikes and
// silence. This is a startup cost probe, not an acoustic-fidelity measurement.
function probeNotes(engine) {
  const standard = { cluster: PROBE_KEYS, bass: COMP_BASS, chords: COMP_CHORDS, upper: COMP_UPPER };
  if (typeof engine.keyGeometry !== 'function') return standard; // legacy built-in-scale WASM
  const geometry = engine.keyGeometry(); // MIDI, length, strike fraction, unison, f1
  if (!geometry.length || geometry.length % 5) throw new Error('piano probe requires nonempty key geometry');
  const keys = Array.from({ length: geometry.length / 5 }, (_, i) => geometry[5 * i]).sort((a, b) => a - b);
  if (keys.some(k => !Number.isInteger(k) || k < 21 || k > 108)) throw new Error('piano probe received invalid key geometry');
  const targets = [...new Set([...PROBE_KEYS, ...COMP_BASS, ...COMP_CHORDS.flat(), ...COMP_UPPER.flat()])].sort((a, b) => a - b);
  const present = new Set(keys);
  if (targets.every(k => present.has(k))) return standard;
  const mapped = new Map(targets.map((k, i) => [k, keys[Math.round(i * (keys.length - 1) / (targets.length - 1))]]));
  const group = notes => [...new Set(notes.map(k => mapped.get(k)))];
  const count = Math.min(PROBE_KEYS.length, keys.length);
  return {
    cluster: Array.from({ length: count }, (_, i) => keys[Math.round(i * (keys.length - 1) / Math.max(1, count - 1))]),
    bass: COMP_BASS.map(k => mapped.get(k)), chords: COMP_CHORDS.map(group), upper: COMP_UPPER.map(group),
  };
}

export function probeSustained(engine, { beat = 10240, settle = 4096, timed = 12288 } = {}) {
  const notes = probeNotes(engine);
  const half = Math.round(beat / 256) * 128, release = Math.round((beat * 0.75) / 128) * 128;
  let k = 0, chord = null, bass = null, upper = null, t0 = 0;
  for (let f = 0; f < settle + timed; f += 128) {
    if (f === 0) for (const x of notes.cluster) engine.noteOn(x, 3);
    if (f === 2048) for (const x of notes.cluster) engine.noteOff(x);
    const p = f % beat;
    if (p === 0) {
      if (bass !== null) engine.noteOff(bass);
      bass = notes.bass[k % notes.bass.length];
      engine.noteOn(bass, 3);
      chord = notes.chords[k % notes.chords.length];
      for (const x of chord) engine.noteOn(x, 2.6);
      k += 1;
    } else if (p === half) {
      upper = notes.upper[k % notes.upper.length];
      for (const x of upper) engine.noteOn(x, 2.4);
    } else if (p === release) {
      for (const x of chord) engine.noteOff(x);
      if (upper) for (const x of upper) engine.noteOff(x);
      upper = null;
    }
    if (f === settle) t0 = performance.now();
    engine.render(128);
  }
  return (timed * 1000) / 48000 / (performance.now() - t0);
}

// Share of the probe's cost that does not shrink with the mode cap (board, radiation, silent-string bank,
// per-block work): cost(cap) / cost(full) = a + (1 - a) cap / full. Measured on the probe in V8: 0.36-0.39
// on 32 coordinates, 0.43-0.50 on 64, 0.48-0.49 on 48, 0.54-0.64 on 96, 0.70-0.73 on 128 (caps 700-1800,
// medians of 4-6 interleaved rounds; after pass 28's string loops 0.44 on 32, 0.46 on 64, 0.63 on 96,
// ~0.79 on 128 in thread CPU); 0.29-0.42 on the 16 exact low modes (caps 400-1600, the lanes' last
// resort). The bank does not shrink with the cap: with it, at caps 1200 and 800, 0.46-0.52 on 32,
// 0.54-0.64 on 48, 0.45-0.62 on 64, 0.60-0.73 on 96, 0.71-0.78 on 128, and about 0.35-0.40 on the
// 16 exact low modes (from caps 400-1600). Only a first guess: the cap is re-measured, or the governor
// corrects it.
export const FIXED_COST = { 16: 0.38, 32: 0.48, 48: 0.58, 64: 0.54, 96: 0.68, 128: 0.75 };
// the mode cap at which a probe measured at `realtime` (cap `from`, cost share `a` fixed) reaches `target`
export function capFor(realtime, target, full, a, from = full) {
  const share = (realtime / target) * (a + ((1 - a) * from) / full); // cost(cap)/cost(full) wanted
  return Math.floor((full * (share - a)) / (1 - a));
}

// The lowest starting mode cap at which each fetched board still sounds better than the next smaller
// board at any cap. Dense player rolls (Giant Steps, Character Select, Bird blues; 20 s each) rendered
// against 128 coordinates at the full cap 2400, mean |dB| change of 1/3-octave band levels:
//   128: 0.16-0.20 at cap 1600, 0.26-0.37 at 1200
//    96: 0.71-0.72 at 2400, 0.76-0.88 at 1200, 0.77-0.92 at 1000, 0.85-1.16 at 800
//    64: 1.20-1.38 at 2400, 1.23-1.39 at 1200, 1.23-1.37 at 1000, 1.28-1.54 at 800
//    48: 1.71-1.75 at 2400, 1.73-1.78 at 1000, 1.75-1.88 at 800;   32: 2.15-2.47 at 2400, 2.12-2.42 at 1000
// At its floor each board beats the next smaller one in every song by 0.34 dB or more (96 at cap 800
// by only 0.15 on Giant Steps). At these caps the governor can still buy back about 1.2x by lowering
// the cap to its own floor, although the board-sized work does not shrink with the cap.
export const MIN_CAP = { 128: 1200, 96: 1000, 64: 1000, 48: 1000 };

// The lanes' choice of board AND mode cap, for `target` headroom on the sustained probe. The board is
// the audible lever and the cap barely is above the floors of MIN_CAP. So the boards are ranked by
// fidelity (`sizes`, largest first), each planned at the cap the embedded board's probe predicts for
// it (RELATIVE_COST, FIXED_COST). A board whose predicted cap is below its floor is not fetched; the
// best one that keeps its floor is fetched and timed once, at that cap, and taken if it reaches
// `target` (at a lowered cap, within 10 %). If it is short, its cap is corrected once along its cost
// line (at most a 25 % step, not below its floor) and taken if the estimate is within 10 % of `target`;
// if a 25 % step is not enough but its own timing still puts the cap at or above its floor, it is timed
// once more there (as the fit below). The plans follow the measured / predicted speed: after a
// shortfall the next smaller board is planned, after a faster run than predicted a better board that
// now keeps its floor is tried too and taken if it passes. At most two boards are fetched (about 0.3 s to build and time 64, 1.2 s 96).
// Without one, the embedded board, with the cap lowered as far as it needs (not below `floor`; floor >=
// the full cap keeps the full cap): a lowered cap is measured once more on a fresh engine; if that is
// still more than 10 % short, it is corrected once from the two points. make(bytes|null, coords, cap?)
// -> engine with that mode cap (per-key budget in proportion; no cap = the engine's own). `full`
// defaults to the first engine's maxDynamicModes. Returns {coordinates, bytes, cap, realtime, engine?}:
// realtime = the probe's speed at that cap (measured, or the estimate after a correction).
// Each engine is built once: a copy is taken before its timing (engine.copy(), when the wasm has it; it
// renders bit for bit what a new engine would), the original is timed and freed, and the pick's copy is
// returned as `engine`, built at cap `engineCap` (>= `cap`; the caller sets `cap` on it as on a new
// engine). Building 96 takes ~0.9 s, a copy a few ms. The caller frees `engine` if it does not play it.
export async function chooseQuality({ make, measure = probeSustained, target, full = 0, sizes = BOARD_SIZES, minCap = MIN_CAP, floor = 400, log = () => {} }) {
  let kept = null; // the copy of the engine timed last, from before its timing
  const timed = (bytes, coords, cap) => {
    const engine = make(bytes, coords, cap);
    try {
      if (!full) full = JSON.parse(engine.info()).maxDynamicModes;
      kept?.free();
      kept = null;
      try {
        kept = Object.assign(engine.copy(), { engineCap: cap || full });
      } catch {
        // an engine_bg.wasm older than its engine.js (no versioned build, see vite.config.ts) has no copy():
        // the caller builds the engine again
      }
      return measure(engine);
    } catch (error) {
      kept?.free();
      kept = null;
      throw error;
    } finally {
      engine.free();
    }
  };
  // the last timed engine's copy goes with a pick; a superseded pick's copy is freed (and the embedded
  // board's, once a fetched board is picked)
  const take = (p) => {
    if (pick?.engine && pick.engine !== kept) pick.engine.free();
    if (p.coordinates) {
      kept32?.free();
      kept32 = null;
    }
    const engine = kept;
    kept = null;
    return engine ? { ...p, engine, engineCap: engine.engineCap } : p;
  };
  let pick = null, kept32 = null;
  const fit = (bytes, coords, realtime) => {
    if (realtime >= target || floor >= full) return { cap: full, realtime };
    const a = FIXED_COST[coords || 32] ?? 0.5;
    const cap = Math.max(floor, capFor(realtime, target, full, a));
    const measured = timed(bytes, coords, cap);
    log(`board ${coords || 32}, cap ${cap}: ${measured.toFixed(2)}x`);
    if (measured >= 0.9 * target || cap <= floor) return { cap, realtime: measured };
    // still short: the fixed share from the two points (cost affine in the cap), clamped against
    // timing noise, and at most a 25 % step, as the governor's
    const ratio = realtime / measured; // cost(cap) / cost(full)
    const fixed = Math.min(0.65, Math.max(0.25, (ratio - cap / full) / (1 - cap / full)));
    const lower = Math.max(floor, Math.ceil(0.75 * cap), Math.min(cap - 1, capFor(measured, target, full, fixed, cap)));
    const at = (c) => fixed + ((1 - fixed) * c) / full;
    return { cap: lower, realtime: (measured * at(cap)) / at(lower) };
  };
  if (sizes.includes(96)) prefetchLikely();
  const realtime32 = timed(null, 0, full || undefined);
  kept32 = kept; // the embedded board at the full cap, for the fit below
  kept = null;
  log(`board 32: ${realtime32.toFixed(2)}x`);
  // A board's plan: the cap the probes so far predict for `target` (drift = measured / predicted speed
  // of the last board timed: load that changed since the first probe, or a first probe that ran before
  // the wasm was fully optimized), and its floor.
  let drift = 1;
  const plan = (n) => {
    const a = FIXED_COST[n] ?? 0.5;
    const share = (c) => a + ((1 - a) * c) / full; // cost(cap) / cost(full)
    const atFull = (drift * realtime32) / (RELATIVE_COST[n] || n / 32);
    const cap = atFull >= target ? full : Math.min(full, capFor(atFull, target, full, a));
    return { a, share, atFull, cap, lowest: Math.min(full, Math.max(floor, minCap[n] ?? full / 2)) };
  };
  let pickAt = sizes.length, tries = 0;
  const tried = new Set();
  while (tries < 2) {
    // the best-sounding board not yet timed that is predicted to keep its floor (and beats the pick)
    const i = sizes.findIndex((n, k) => k < pickAt && !tried.has(n) && plan(n).cap >= plan(n).lowest);
    if (i < 0) break;
    const n = sizes[i];
    const { a, share, atFull, cap, lowest } = plan(n);
    tried.add(n);
    tries += 1;
    try {
      const bytes = await fetchBoard(n);
      const realtime = timed(bytes, n, cap);
      log(`board ${n}, cap ${cap}: ${realtime.toFixed(2)}x (predicted ${(atFull / share(cap)).toFixed(2)})`);
      drift *= (realtime * share(cap)) / atFull;
      if (realtime >= target || (cap < full && realtime >= 0.9 * target)) {
        // taken; a faster run than predicted may bring a better board within reach (the loop's next pass)
        pick = take({ coordinates: n, bytes, cap, realtime });
        pickAt = i;
        continue;
      }
      const wanted = capFor(realtime, target, full, a, cap); // where this board's own timing puts the cap
      const lower = Math.max(lowest, Math.ceil(0.75 * cap), Math.min(cap - 1, wanted));
      const estimate = (realtime * share(cap)) / share(lower);
      if (lower < cap && estimate >= 0.9 * target) {
        log(`board ${n}, cap ${lower}: ${estimate.toFixed(2)}x (estimated)`);
        pick = take({ coordinates: n, bytes, cap: lower, realtime: estimate });
        pickAt = i;
      } else if (wanted >= lowest && wanted < cap) {
        // further short than a 25 % step covers (a slow moment or a pessimistic first probe): time it
        // once more where its own timing puts the cap, as the embedded board's fit does
        const again = timed(bytes, n, wanted);
        log(`board ${n}, cap ${wanted}: ${again.toFixed(2)}x`);
        drift *= (again * share(wanted)) / (realtime * share(cap));
        if (again >= 0.9 * target) {
          pick = take({ coordinates: n, bytes, cap: wanted, realtime: again });
          pickAt = i;
        }
      }
    } catch (error) {
      log(`board ${n}: ${error && error.message ? error.message : error}`);
    }
    kept?.free();
    kept = null;
  }
  if (pick) return pick;
  // the embedded board: at the full cap its first timing's copy plays; a lowered cap is timed on an engine
  // of its own (fit), whose copy plays
  if (realtime32 >= target || floor >= full) kept = kept32;
  else kept32?.free();
  kept32 = null;
  return take({ coordinates: 0, bytes: null, ...fit(null, 0, realtime32) });
}

// One fetch per board per Worker: a board asked for again (a prefetch, then the chooser) shares the request.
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

// The board the score lanes usually end up with on a desktop (96 on M-class Macs), fetched while the embedded
// board's probe runs (the network works while the probe keeps this Worker busy), so the fetch is off the
// start-up path. Only where the browser says it is not a phone (Chromium's userAgentData; most Android phones
// report 8 cores, and they rarely afford 96) and no data saving is asked for: elsewhere nothing is fetched early.
function prefetchLikely() {
  const nav = typeof navigator !== 'undefined' ? navigator : null;
  if (!nav || (nav.hardwareConcurrency || 0) < 8 || nav.userAgentData?.mobile !== false || nav.connection?.saveData) return;
  fetchBoard(96).catch(() => {});
}

// The keyboard's choice (worker.js; the engine's own governor then guards the mode budget).
// make(bytes|null, coords) -> engine; measure(engine) -> real-time factor of a probe.
// Returns {engine, coordinates, realtime, bytes}: the largest board whose probe runs at least `target`
// times faster than real time. Start-up cost: the embedded board plus at most two fetched ones, each
// built once: a copy taken before its timing is the returned `engine`, in the state a new engine has
// (null when the wasm has no copy(): the caller builds the board again). The caller frees `engine`.
export async function chooseBoard({ make, measure = probeRealtime, target, sizes = BOARD_SIZES, log = () => {} }) {
  const copyOf = (engine) => {
    try {
      return engine.copy();
    } catch {
      return null; // an engine_bg.wasm from before copies (see chooseQuality)
    }
  };
  // no prefetch: the keyboard's 12-key probe is heavier than the lanes', and its pick on M-class Macs is 64,
  // so fetching 96 early would only compete with the board it needs
  const base = make(null, 0);
  const base0 = copyOf(base);
  let realtime32;
  try { realtime32 = measure(base); }
  catch (error) { base0?.free(); throw error; }
  finally { base.free(); }
  log(`board 32: ${realtime32.toFixed(2)}x`);
  let tries = 0;
  for (const n of sizes) {
    if (tries >= 2) break;
    if (realtime32 / (RELATIVE_COST[n] || n / 32) < target) continue;
    tries += 1;
    let engine = null, fresh = null;
    try {
      const bytes = await fetchBoard(n);
      engine = make(bytes, n);
      fresh = copyOf(engine);
      const realtime = measure(engine);
      log(`board ${n}: ${realtime.toFixed(2)}x`);
      if (realtime >= target) {
        base0?.free();
        return { engine: fresh, coordinates: n, realtime, bytes };
      }
    } catch (error) {
      log(`board ${n}: ${error && error.message ? error.message : error}`);
    } finally {
      engine?.free();
    }
    fresh?.free();
  }
  return { engine: base0, coordinates: 0, realtime: realtime32, bytes: null };
}
