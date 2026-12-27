// Live drum-kit piece worker (ES module Worker): owns one fs-vkplate piece (engine.js) and
// feeds one lane of fs-live-mix. Samples are microphone pressure [Pa]
// times a fixed receiver sensitivity [FS/Pa]. Omitting gain requests common
// pressure. A supplied mixer fader requests the established listening mix.
//
// Main thread -> worker
//   {type:'init', piece, port, description?, cards?, reduction?, gasRecord?, gasSources?, materials?, hihatPedal?, gain?, aheadFrames?, chunk?, handOver?, scales?, benchMs?, fieldHz?, fieldFrames?, bursts?}
//       gasRecord    shared material record: `T_K P_Pa RH`, or
//                    `mixture T_K P_Pa mole|mass COUNT SPECIES FRACTION ...`
//                    Held for every construction and copy.
//       gasSources   explicit species/NASA-9/transport card-pack triples for a
//                    thermochemical record, plus water identity and phase policy
//       materials    canonical primary/secondary/striker card-pack bytes and
//                    declared temperature + spherical-impactor geometry/loss
//                    + optional per-solid held source coordinates (AXIS=VALUE).
//                    (KitMaterialOptions in mix.ts); no browser material laws.
//                    Drum heads need bendingLoss, a generalized-Maxwell filmLoss curve,
//                    or filmLoss 'stated-unknown' (entered as 0, with a receipt).
//       description the text of a struck vessel's description file; `piece` then only names the lane, and
//                   {type:'pedal'} presses the vessel's pad
//       cards       Build from the kit's own cards. Optional strandLoadPerM [N/m], striker [kg, K, alpha,
//                   mu, patch radius in m], headTensions [batter, resonant in N/m] and solid [Pa, Poisson
//                   ratio, kg/m³, loss tangent]. Without cards the engine's built-in piece is played.
//                   `settings` replaces them all: lines of a setting's name, a tab and its value, the words of a
//                   performance's own score (fs_vkplate::kit_cards::Setup::read)
//       reduction   {slowestClockHz?, airReach?}: a coarse grid may step at 12, 16 or 24 kHz and follow the
//                   standing air waves less far up: for `cards` in waves across the head, for `description`
//                   in Hz. Only with one of those two; the page states what it costs in accuracy.
//                   With `settings` also shortWaves [scale of the finer grid, highest Hz] beside a coarse plate, and
//                   without: names of settings this grid leaves out, contactAccuracy: how closely joint contacts meet
//                   their laws (ten digits unless given), and heldClockHz: a cymbal steps at this rate although a few
//                   shapes of its stiff bell ask for a faster one; those are slowed by inertia of their own
//       hihatPedal  {initialForceN}: settle the shared hihat before playback, with all sources retained
//       waitForInput keep a prepared live piece at its initial state until a strike or pedal command
//       compiled    shared WebAssembly.Module for common-pressure lanes. Each worker instantiates it separately.
//       displacement include surface travel [m] at the same sample as each velocity field [m/s].
//                    When waiting for input, frame zero is the prepared surface before any strike.
//                    On card builds with a second head or plate, ready.lower carries its own grid
//                    and facing. field.lower carries velocity and travel along that body's normal.
//                    On a wired snare, field.wires carries each resolved string row at the same instant.
//       chunk        most frames per audio message (default 128; lane.js)
//       handOver     frames: play a score that is computed ahead, at any speed, and is never skipped;
//                    audio and fields leave this Worker that long before their time (lane.js)
//       fieldHz      fields per second of wall time (0: no fields)
//       fieldFrames  instead: one field every this many AUDIO frames (even spacing however far
//                    ahead the lane renders; for a score heard long after it is computed). More than
//                    10 s ahead only every fourth is kept: a field takes far more memory than its audio
//       bursts       false: no slow-motion burst after each stroke (default true when fields are on)
//       scales       grid coarsening factors, finest first (default [5]): the first the engine can build is
//                    played, on every computer. A refusal is the engine's own physics (a grid that needs
//                    oversampling at 48 kHz, a pedal load that never settles), so it is the same everywhere.
//                    The speed of this computer never chooses the grid.
//       benchMs      the speed is measured over this much of one stroke (default 112 ms). A piece that costs
//                    more once it rings than at its attack needs longer: the snare's wires touch the head
//                    from ~85 ms after a stroke, and its steps then cost ~1.6x as much
//   {type:'strike', x, y, speed, frame?, takeId?, others?:[{x,y,speed,offset}]}   metres, m/s, offset in samples after contact
//   strikers?       named additional contact bodies, registered once per model. Ready lists the installed names.
//   striker?        name for this strike, including later contacts of the same gesture. Omit for the card's own probe.
//   {type:'compare', piece, scale, finer, reduction, x, y, v, others?, striker?, hihatPedal?, mode?, alternate?, ...}
//       alternate   second assembly only. The isolated worker shares the strike, hand and pedal across both.
//   {type:'phrase', tracks, frames, compiled}  isolated solve of recent kit commands, from rest
//       takeId       a positive id to capture a live stroke until a different stroke, rest or 0.5 s.
//                    Multiple contacts of one stroke share the id and the first contact's onset.
//   {type:'pedal', forceN, transitionSeconds, frame?} — same hi-hat rod, at an audio frame
//   {type:'sequence', startFrame, loopFrames, events:[{offset, ...action}]}
//   {type:'score', events:[{frame, ...action}], fromFrame?}   replace the score from this frame, or in full
//       action       {x, y, speed} or {pedalForceN, transitionSeconds}
//   {type:'stopScore'}                      drop the rest of the score (ringing continues)
//   {type:'resync', epoch, frame, play?}    start afresh, from rest, at the frame where the mix was cut, with a
//                                           score {events} or a sequence {startFrame, loopFrames, events}
//   {type:'ahead', frames}                  compute up to that many frames ahead of the clock
//   {type:'stop'}                           end the sequence (ringing continues)
//   {type:'gain', gain}                     a new receiver sensitivity [FS/Pa]
// Worker -> main thread
//   {type:'ready', info, gasRecord?, hihatPedal?, xy:Float32Array, h, radius, scale, realtime, levelFix, levels, refused}
//       pressureGain is the final FS/Pa. Common pressure always has levelFix=1.
//       realtime  the measured speed at this grid (absent for a score, which needs none)
//       refused   [{scale, message}]: each grid of the list whose build refused, with the engine's own
//                 text (the closed hi-hat's pedal load that never settles, for example); [] when none did
//   {type:'burst', frame, takeId?, stepMs, count, v:Float32Array, forceN:Float32Array, kineticJ:Float64Array}
//       Surface velocities and instrument kinetic energy at the end of each interval, peak striker force within it.
//   {type:'field', frame, epoch, v:Float32Array, displacement?, kinetic, force}   ~fieldHz while the piece moves; force:
//                                                          the largest stick force since the last field
//   {type:'progress', frame, epoch, busyMs} computed up to frame `frame`, about every 0.1 s; `busyMs`: the wall
//                                           time that took since the last resync
//   {type:'stats', realtime, renderedFrames, skippedFrames, lateEvents, asleep}
//   {type:'take', id, samples:Float32Array, steadyForceN?}   consecutive 48 kHz samples; force omitted if it changed
//   {type:'error', message}
import init, { KitPiece } from './engine.js';
import { createLane } from '../lane.js';
import { pressureGain, levelFix, settleSnare } from './levels.js';
import { gasSourcePacket } from '../gas-sources.js';

let piece = null;
let atRest = null;   // a copy of the new piece: every start of a score begins from it
let lane = null;
let gain;
let fix = 1;
let fieldEvery = 1000 / 30;
let fieldFrames = 0; // > 0: fields paced by audio frames instead of wall time
let fieldDue = 0;
let bursts = true;
let lastField = 0;
let lastStats = 0;
let forceMax = 0;
// right after a stroke: the surface every BURST_STEP samples for BURST_N snapshots (a slow-motion replay)
const BURST_STEP = 12;
const BURST_N = 32;
let burst = null;

const post = (m, t) => self.postMessage(m, t ?? []);

// Handles belong to a particular construction. A coarser or finer grid
// registers its own, as does a rebuild on an engine without copy().
function installStrikers(p, definitions) {
  const handles = new Map();
  if (!definitions || (!p.addStriker && !p.strikeBy)) return handles;
  if (typeof p.addStriker !== 'function' || typeof p.strikeBy !== 'function') {
    throw new Error('This kit engine has incomplete support for extra strikers.');
  }
  for (const [name, values] of Object.entries(definitions)) {
    handles.set(name, p.addStriker(Float64Array.from(values)));
  }
  return handles;
}

function strike(p, handles, name, x, y, speed) {
  if (name === undefined) return p.strike(x, y, speed);
  if (!handles.has(name)) throw new Error(`No striker named ${name} on this piece.`);
  p.strikeBy(handles.get(name), x, y, speed);
}

// How fast `p` runs: one stroke, then 128-frame blocks until `benchMs` after it, at most 0.4 s of wall time.
// The first quarter is not timed: the first touch of every buffer, and V8 still optimizing. `p` is freed.
// The page reports the speed and says what it means for live strokes; no detail depends on it.
function bench(p, benchMs) {
  try {
    p.strike(0.3 * p.radius(), 0, 3);
    const blocks = Math.max(40, Math.round((benchMs * 48) / 128));
    const start = performance.now();
    let n = 0, from = 0, t0 = start, t = start;
    while (n < blocks && (t - start <= 400 || n - from < 4)) {
      if (4 * n >= blocks && !from) { from = n; t0 = performance.now(); }
      p.render(128, 1);
      n++;
      t = performance.now();
    }
    return ((n - from) * 128) / 48 / (t - t0);
  } finally {
    p.free();
  }
}

// Only use monitor measurements for this actual binary. A missing table,
// stale binary or unavailable digest leaves the explicit channel fader alone.
async function monitorLevels(wasm) {
  try {
    if (!globalThis.crypto?.subtle) return null;
    const [bytes, r] = await Promise.all([
      wasm.clone().arrayBuffer(), fetch(new URL('./engine_levels.json', import.meta.url)),
    ]);
    if (!r.ok) return null;
    const table = await r.json();
    const h = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('') === table.wasmSha256 ? table : null;
  } catch {
    return null;
  }
}

// A copy of `p` in its present state, or null when this engine cannot copy. A build serves public/live under
// live/<content hash>/ (vite.config.ts), so the glue and the wasm come from one build; this guard stays for a
// pairing that can still differ (a dev server mid-rebuild, a host that rewrites caching): a wasm from before
// copies has no kitpiece_copy, so copy() throws, and an engine.js from before copies has no copy() at all. The
// chosen grid is then built again to play, as it was before copies: the same samples, one more settle.
function copyOf(p) {
  try {
    return p.copy();
  } catch {
    return null;
  }
}

// The material owner admits the record; the browser never substitutes another
// gas after a refused constructor or when a deployed WASM predates withGas.
function buildPiece(name, scale, gasRecord, materials, gasSources) {
  if (gasRecord !== undefined && (typeof gasRecord !== 'string' || !gasRecord.trim())) {
    throw new Error('A nonempty atmosphere record is required.');
  }
  if (materials !== undefined) {
    if (!materials || typeof materials !== 'object') throw new Error('Material card-pack inputs are required.');
    const { surfacePack, secondaryPack = new Uint8Array(), strikerPack, temperatureAxis,
      temperatureK, strikerVolumeM3, strikerTipRadiusM, impactLossSM } = materials;
    if (!(surfacePack instanceof Uint8Array) || !surfacePack.length
        || !(secondaryPack instanceof Uint8Array)
        || !(strikerPack instanceof Uint8Array) || !strikerPack.length
        || surfacePack.length + secondaryPack.length + strikerPack.length > 16 * 1024 * 1024) {
      throw new Error('Canonical surface and striker card packs are required, at most 16 MiB in total.');
    }
    if (typeof temperatureAxis !== 'string' || !temperatureAxis.trim()
        || ![temperatureK, strikerVolumeM3, strikerTipRadiusM, impactLossSM].every(Number.isFinite)) {
      throw new Error('Material temperature axis, temperature, striker volume/radius and impact loss must be declared.');
    }
    const inputs = [name, scale, gasRecord ?? '293.15 101325 0', surfacePack, secondaryPack,
      strikerPack, temperatureAxis, temperatureK, strikerVolumeM3, strikerTipRadiusM, impactLossSM];
    const environment = materials.heldEnvironment;
    if (environment !== undefined && (!environment || typeof environment !== 'object'
        || !['primary', 'secondary', 'striker'].every(role => typeof environment[role] === 'string'
          && new TextEncoder().encode(environment[role]).length <= 4096))) {
      throw new Error('Declare primary, secondary and striker held environments as AXIS=VALUE records (at most 4096 bytes each); use an empty record for no extra conditions.');
    }
    const withEnvironment = (model, axis = '', frequency = 0, primaryAngle = 0, secondaryAngle = 0) => {
      const constructor = gasSources ? 'withMaterialEnvironmentAndGasSources' : 'withMaterialEnvironment';
      if (typeof KitPiece[constructor] !== 'function') {
        throw new Error('This kit engine needs rebuilding with material-environment support; the selected solid conditions were not applied.');
      }
      return KitPiece[constructor](...inputs, environment.primary, environment.secondary, environment.striker,
        model, axis, frequency, primaryAngle, secondaryAngle, ...(gasSources ?? []));
    };
    if (materials.filmLoss !== undefined) {
      if (materials.bendingLoss !== undefined) {
        throw new Error('Select either a film-loss curve, stated-unknown film loss, or sourced bending loss; the selections are exclusive.');
      }
      const loss = materials.filmLoss;
      if (loss === 'stated-unknown') {
        if (environment !== undefined) return withEnvironment('stated-unknown');
        const constructor = gasSources ? 'withMaterialsStatedUnknownFilmLossAndGasSources' : 'withMaterialsStatedUnknownFilmLoss';
        if (typeof KitPiece[constructor] !== 'function') {
          throw new Error('This kit engine needs rebuilding with the stated-unknown film-loss route; the declaration was not applied.');
        }
        return KitPiece[constructor](...inputs, ...(gasSources ?? []));
      }
      if (!loss || loss.model !== 'generalized-maxwell'
          || typeof loss.frequencyAxis !== 'string' || !loss.frequencyAxis.trim()) {
        throw new Error('Declare generalized-Maxwell film loss with the head cards’ cyclic-frequency axis, or stated-unknown film loss.');
      }
      if (environment !== undefined) return withEnvironment(loss.model, loss.frequencyAxis);
      const constructor = gasSources ? 'withMaterialFilmLossCurveAndGasSources' : 'withMaterialFilmLossCurve';
      if (typeof KitPiece[constructor] !== 'function') {
        throw new Error('This kit engine needs rebuilding with source film-loss curve support; the selected head loss was not applied.');
      }
      return KitPiece[constructor](...inputs, loss.frequencyAxis, ...(gasSources ?? []));
    }
    if (materials.bendingLoss !== undefined) {
      const loss = materials.bendingLoss;
      if (!loss || loss.model !== 'kelvin-voigt-plane-stress'
          || typeof loss.frequencyAxis !== 'string' || !loss.frequencyAxis.trim()
          || ![loss.frequencyHz, loss.primaryAngleRad, loss.secondaryAngleRad].every(Number.isFinite)) {
        throw new Error('Declare the source bending-loss model, frequency coordinate and both material orientations.');
      }
      if (environment !== undefined) return withEnvironment(loss.model, loss.frequencyAxis,
        loss.frequencyHz, loss.primaryAngleRad, loss.secondaryAngleRad);
      const constructor = gasSources ? 'withMaterialBendingLossAndGasSources' : 'withMaterialBendingLoss';
      if (typeof KitPiece[constructor] !== 'function') {
        throw new Error('This kit engine needs rebuilding with source bending-loss support; the selected viscosity was not applied.');
      }
      return KitPiece[constructor](...inputs, loss.frequencyAxis, loss.frequencyHz,
        loss.primaryAngleRad, loss.secondaryAngleRad, ...(gasSources ?? []));
    }
    if (environment !== undefined) return withEnvironment('preset');
    const constructor = gasSources ? 'withMaterialsAndGasSources' : 'withMaterials';
    if (typeof KitPiece[constructor] !== 'function') {
      throw new Error('This kit engine needs rebuilding with material-card support; the selected materials were not applied.');
    }
    return KitPiece[constructor](...inputs, ...(gasSources ?? []));
  }
  if (gasSources) {
    if (typeof KitPiece.withGasSources !== 'function') {
      throw new Error('This kit engine needs rebuilding with gas-source support; the source atmosphere was not applied.');
    }
    return KitPiece.withGasSources(name, scale, gasRecord, ...gasSources);
  }
  if (gasRecord === undefined) return new KitPiece(name, scale);
  if (typeof KitPiece.withGas !== 'function') {
    throw new Error('This kit engine needs rebuilding with atmosphere support; the selected gas was not applied.');
  }
  return KitPiece.withGas(name, scale, gasRecord);
}

// Prepare pedal load on the source-bound instrument before the benchmark copy.
// The native owner settles the same rod/contact state for every construction route.
function makePiece(name, scale, gasRecord, materials, gasSources, hihatPedal, description, cards, reduction = {}) {
  if (description !== undefined) {
    if (materials !== undefined || gasSources || hihatPedal !== undefined || cards !== undefined) {
      throw new Error('A described vessel states its own materials and pad.');
    }
    if (typeof KitPiece.fromDescription !== 'function') {
      throw new Error('This kit engine needs rebuilding with described vessels.');
    }
    return KitPiece.fromDescription(description, scale, gasRecord, reduction.slowestClockHz, reduction.airReach);
  }
  if (hihatPedal !== undefined && (name !== 'hihat' || !hihatPedal
      || !Number.isFinite(hihatPedal.initialForceN) || hihatPedal.initialForceN < 0)) {
    throw new Error('Initial pedal force requires the shared hihat and a finite nonnegative force in newtons.');
  }
  if (cards !== undefined && (materials !== undefined || gasSources || gasRecord !== undefined)) {
    throw new Error('A piece built from its cards states its own materials and air.');
  }
  if (cards !== undefined && typeof KitPiece.fromCards !== 'function') {
    throw new Error('This kit engine needs rebuilding with the kit\'s own cards.');
  }
  // Older wasm-bindgen constructors silently ignore extra arguments.
  if (cards?.headTensions && !canTune()) throw new Error('This kit engine cannot tune the heads.');
  if (cards?.solid && !canCast()) throw new Error('This kit engine cannot change the solid.');
  if (cards?.settings !== undefined && !readsSettings()) throw new Error('This kit engine cannot read a player\'s settings.');
  const built = cards?.settings !== undefined ? KitPiece.fromSettings(name, scale, settingRows(cards.settings, reduction))
    : cards !== undefined ? KitPiece.fromCards(name, scale, cards.strandLoadPerM, cards.striker && Float64Array.from(cards.striker),
      reduction.slowestClockHz, reduction.airReach, ...(cards.headTensions || cards.solid
        ? [cards.headTensions && Float64Array.from(cards.headTensions), cards.solid && Float64Array.from(cards.solid)] : []))
    : buildPiece(name, scale, gasRecord, materials, gasSources);
  try {
    if (name === 'hihat' && typeof built.setPedalForce !== 'function') {
      throw new Error('This kit engine needs rebuilding with shared hi-hat pedal support.');
    }
    if (hihatPedal !== undefined) {
      if (typeof built.prepareHiHatPedal !== 'function') {
        throw new Error('This kit engine needs rebuilding with initial hi-hat pedal preparation.');
      }
      try {
        built.prepareHiHatPedal(hihatPedal.initialForceN);
      } catch (e) {
        if (!/quiescent/.test(e?.message ?? e)) throw e;
        // The drag that hastens the settling can keep a pair of rims from its rest. Pressed without it, the pair
        // comes to rest by its own losses, which takes 2 to 3 s of its time instead of half a second.
        built.setPedalForce(hihatPedal.initialForceN, 0.12);
        for (let i = 0; i < 60 && (i < 5 || !built.asleep()); i++) built.render(4800, 1);
      }
    }
    return built;
  } catch (e) {
    built.free();
    throw e;
  }
}

function readsSettings() {
  return typeof KitPiece.fromSettings === 'function';
}

/** The player's rows less those this grid leaves out, and the grid's own. */
function settingRows(settings, { without = [], slowestClockHz, airReach, shortWaves, contactAccuracy, heldClockHz }) {
  const rows = settings.split('\n').filter((row) => row && !without.includes(row.split('\t', 1)[0]));
  if (slowestClockHz !== undefined) rows.push(`clock\t${slowestClockHz}`);
  if (airReach !== undefined) rows.push(`air-reach\t${airReach}`);
  if (shortWaves) rows.push(`short-waves\t${shortWaves.join(',')}`);
  if (contactAccuracy !== undefined) rows.push(`contact-accuracy\t${contactAccuracy}`);
  if (heldClockHz !== undefined) rows.push(`clock-held\t${heldClockHz}`);
  return rows.join('\n');
}

function canTune() {
  return readsSettings() || typeof KitPiece.fromCards === 'function' && KitPiece.fromCards.length >= 7;
}

function canCast() {
  return readsSettings() || typeof KitPiece.fromCards === 'function' && KitPiece.fromCards.length >= 8;
}

// The first of `scales` that builds, at rest; the grids before it refused, and their text goes into `refused`
// for the page to show.
function build(name, scales, gasRecord, materials, gasSources, hihatPedal, refused, description, cards, reduction) {
  for (const scale of scales) {
    try {
      const built = makePiece(name, scale, gasRecord, materials, gasSources, hihatPedal, description, cards, reduction);
      // from its cards the wires' load has already come on when the piece is built
      return { scale, piece: name === 'snare' && cards === undefined ? settleSnare(built) : built };
    } catch (e) {
      refused.push({ scale, message: e && e.message ? String(e.message) : String(e) });
    }
  }
  throw new Error(refused.length ? refused[refused.length - 1].message : 'No grid was asked for.');
}

// Keep contacts and pressure changes on one clock. Negative times seat the
// resting hand on the film before frame zero. Do not mix that lead-in.
function solveEvents(p, definitions, events, samples, sensitivity, grid) {
  const handles = installStrikers(p, definitions);
  let peak = 0, next = 0, at = -48000;
  for (const [i, e] of events.entries()) {
    const end = events[i + 1]?.frame ?? samples.length;
    if (!(Number.isInteger(e.frame) && e.frame >= at && Number.isInteger(end) && end >= e.frame && end <= samples.length)) {
      throw Error('Out-of-order drum command.');
    }
    at = e.frame;
    if ('pedalForceN' in e) p.setPedalForce(e.pedalForceN, e.transitionSeconds);
    else strike(p, handles, e.striker, e.x, e.y, e.speed);
    while (at < end) {
      if (grid !== undefined && at >= next) {
        post({ type: 'solving', grid, at });
        next += 4800;
      }
      const n = Math.min(128, end - at, at < 0 ? -at : Infinity);
      const block = p.render(n, sensitivity);
      if (at >= 0) {
        for (let j = 0; j < n; j++) samples[at + j] += block[j];
        if (grid !== undefined) peak = Math.max(peak, p.force());
      }
      at += n;
      if (grid === undefined && p.asleep()) break;
    }
  }
  return peak;
}

// Run one isolated gesture on a private worker, without a live clock, skipped
// samples or a monitor correction. Settle the same pedal load independently
// on each grid, before either plate is struck. No earlier ringing is copied.
async function compareGrids(m) {
  await init({ module_or_path: m.compiled ?? await fetch(new URL('./engine_bg.wasm', import.meta.url)) });
  const results = [], sensitivity = pressureGain();
  // Let the finer surface choose a stable step first, then use it on
  // the original grid. Keep presentation order independent of solve order.
  const spatial = m.mode === 'grid';
  const alternate = m.alternate ?? { ...m, scale: m.finer, reduction: {} };
  for (const grid of spatial ? [1, 0] : [0, 1]) {
    post({ type: 'building', grid });
    const spec = grid ? alternate : m;
    const reduction = spatial && !grid ? { ...spec.reduction, slowestClockHz: results[1].rate } : spec.reduction;
    const p = makePiece(spec.piece, spec.scale, spec.gasRecord, undefined, undefined, m.hihatPedal, spec.description, spec.cards, reduction);
    try {
      const { rate } = JSON.parse(p.info());
      const points = p.surfaceXY().length / 2, other = results[1 - grid];
      if (other && m.mode && m.mode !== 'full') {
        if (m.mode === 'clock' && rate === other.rate) throw Error(`Both solves need ${rate / 1000} kHz. The step did not change.`);
        if (m.mode !== 'clock' && rate !== other.rate) throw Error('The solver needed different time steps. This would change two settings.');
        if (spatial && points === other.points) throw Error('Both grids have the same number of points.');
        if (!spatial && points !== other.points) throw Error('The grid changed too.');
      }
      const samples = new Float32Array(24000);
      const events = [...(m.hand ?? []), { frame: 0, x: m.x, y: m.y, speed: m.v, striker: m.striker }];
      for (const pad of m.others ?? []) events.push({ frame: pad.offset, x: pad.x, y: pad.y, speed: pad.speed, striker: m.striker });
      // Older open pages send a single follow-up as pair (comparison) or second (live).
      if (m.pair) events.push({ frame: m.pair.at, x: m.pair.x, y: m.pair.y, speed: m.pair.v, striker: m.striker });
      const peak = solveEvents(p, m.strikers, events, samples, sensitivity, grid);
      if (!Number.isFinite(peak) || !samples.every(Number.isFinite)) throw new Error('The strike did not yield a finite result.');
      results[grid] = { samples, peak, points, rate };
    } finally {
      p.free();
    }
  }
  post({ type: 'trial', results }, results.map(r => r.samples.buffer));
}

// One temporary worker, one kit voice in memory at a time. Preserve each
// piece's state across hits and add pressures at their requested frames,
// even on devices where a real-time render misses the speaker deadline.
async function kitPhrase(m) {
  if (!Number.isInteger(m.frames) || m.frames < 1 || m.frames > 120000) throw Error('Invalid kit replay window.');
  await init({ module_or_path: m.compiled ?? await fetch(new URL('./engine_bg.wasm', import.meta.url)) });
  const samples = new Float32Array(m.frames), sensitivity = pressureGain();
  for (const track of m.tracks) {
    const { piece: name, scale, cards, reduction, hihatPedal, events, description, gasRecord, strikers } = track;
    post({ type: 'solving', piece: name });
    const p = makePiece(name, scale, gasRecord, undefined, undefined, hihatPedal, description, cards, reduction);
    try {
      solveEvents(p, strikers, events, samples, sensitivity);
    } finally {
      p.free();
    }
  }
  if (!samples.every(Number.isFinite)) throw Error('The kit solve did not give finite pressures.');
  post({ type: 'phrase', samples }, [samples.buffer]);
}

self.onmessage = async (event) => {
  const m = event.data || {};
  try {
    if (m.type === 'phrase') {
      await kitPhrase(m);
    } else if (m.type === 'compare') {
      await compareGrids(m);
    } else if (m.type === 'init') {
      // Monitoring faders need the original bytes to check their calibration.
      const wasm = m.gain === undefined && m.compiled ? m.compiled : await fetch(new URL('./engine_bg.wasm', import.meta.url));
      gain = pressureGain(m.gain);
      const mixed = m.gain !== undefined && m.piece !== 'hihat'
        && m.materials === undefined && m.gasSources === undefined;
      const levels = mixed ? monitorLevels(wasm) : null;
      await init({ module_or_path: wasm });
      const table = await levels;
      if (Number.isFinite(m.fieldHz)) fieldEvery = m.fieldHz > 0 ? 1000 / m.fieldHz : Infinity;
      if (Number(m.fieldFrames) > 0) { fieldFrames = Math.max(128, Math.round(Number(m.fieldFrames))); fieldEvery = Infinity; }
      if (m.bursts === false) bursts = false;
      const gasRecord = m.gasRecord;
      const materials = m.materials;
      const hihatPedal = m.hihatPedal;
      const gasSources = gasSourcePacket(gasRecord, m.gasSources);
      const refused = [];
      const from = (scales, notes) => build(m.piece, scales, gasRecord, materials, gasSources, hihatPedal, notes, m.description, m.cards, m.reduction);
      const pick = from(m.scales || [5], refused);
      piece = pick.piece;
      let handles = installStrikers(piece, m.strikers);
      const spare = copyOf(piece);
      const handOver = m.handOver || 0;
      // a score begins from rest at every start; live strokes only need the speed, for the page to report
      if (handOver) atRest = spare;
      else if (spare) pick.realtime = bench(spare, Number(m.benchMs) > 0 ? Number(m.benchMs) : 112);
      else {
        pick.realtime = bench(piece, Number(m.benchMs) > 0 ? Number(m.benchMs) : 112);
        piece = from([pick.scale], []).piece;
        handles = installStrikers(piece, m.strikers);
      }
      const reference = table?.pieces?.[m.piece]?.[table.reference]?.level;
      const calibrated = Number.isFinite(reference) && reference > 0
        && table.refused?.[m.piece]?.[pick.scale] === undefined
        && (m.piece !== 'snare' || table.snarePreloadSettled === true);
      fix = calibrated ? levelFix(table, m.piece, pick.scale, gain) : 1;
      gain *= fix;
      // Keep the first half-second in solver time, before the live lane can skip
      // a late delivery. A new strike replaces the unfinished take on this piece.
      let take = null;
      let appliedN = hihatPedal?.initialForceN ?? 0, steadyAt = 0;
      // The original closed pair still moves slightly after its constructor's
      // preload. Start that preset's clock on the first strike, just as in
      // kit_levels, so waiting at the keyboard cannot change its initial state.
      let waitingForStrike = !handOver && (m.waitForInput === true
        || (m.piece === 'hihat-closed' && typeof KitPiece.withGas !== 'function'));
      const info = JSON.parse(piece.info());
      // Older engines expose only the played face. A wire, striker or
      // pull rod can also be a body, so select by the kit card's label.
      const other = m.displacement === true && m.cards !== undefined && typeof piece.bodyXY === 'function'
        && typeof piece.bodyVelocity === 'function' && typeof piece.bodyDisplacement === 'function'
        ? info.bodies.findIndex(b => / resonant$|^hi-hat bottom /.test(b.name)) : -1;
      const wires = other < 0 ? [] : info.bodies.flatMap(({ name }, i) => {
        const row = /^wire (-?\d+)$/.exec(name);
        return row ? [[Number(row[1]), i]] : [];
      });
      function sendField(frame) {
        const v = piece.velocity();
        const message = { type: 'field', frame, epoch: lane ? lane.epoch : 0, v, kinetic: piece.kinetic(), force: forceMax };
        const buffers = [v.buffer];
        if (m.displacement === true && typeof piece.displacement === 'function') {
          message.displacement = piece.displacement();
          buffers.push(message.displacement.buffer);
          if (other >= 0) {
            const lower = { v: piece.bodyVelocity(other), displacement: piece.bodyDisplacement(other) };
            message.lower = lower;
            buffers.push(lower.v.buffer, lower.displacement.buffer);
            if (wires.length) {
              message.wires = {};
              for (const [row, i] of wires) {
                const v = piece.bodyVelocity(i), displacement = piece.bodyDisplacement(i);
                message.wires[row] = { v, displacement };
                buffers.push(v.buffer, displacement.buffer);
              }
            }
          }
        }
        const send = () => post(message, buffers);
        if (lane) lane.later(frame, send); else send();
        forceMax = 0;
      }
      const engine = {
        idle: () => waitingForStrike || piece.asleep(),
        apply: (e, actualFrame) => {
          waitingForStrike = false;
          if ('pedalForceN' in e) {
            piece.setPedalForce(e.pedalForceN, e.transitionSeconds);
            // Measure the load on the solver clock. A queued release can
            // already be on the page when an earlier capture reaches it.
            appliedN = e.pedalForceN;
            steadyAt = actualFrame + Math.ceil(e.transitionSeconds * 48000);
            if (take) take.steadyForceN = undefined;
            if (!burst?.takeId) burst = null;
          } else {
            strike(piece, handles, e.striker, e.x, e.y, e.speed);
            // Enqueue before this turn renders a block. A second message can
            // arrive a whole block late. Keep the spacing even on a late first hit.
            for (const pad of e.others ?? (e.second ? [e.second] : [])) {
              lane.event({ x: pad.x, y: pad.y, speed: pad.speed ?? e.speed,
                frame: actualFrame + pad.offset, takeId: e.takeId, striker: e.striker });
            }
            const continuing = take && take.id === e.takeId;
            if (handOver || !(e.takeId > 0)) take = null;
            else if (take?.id !== e.takeId) {
              take = { id: e.takeId, at: 0, samples: take?.samples ?? new Float32Array(24000),
                steadyForceN: actualFrame >= steadyAt ? appliedN : undefined };
            }
            // Every fingertip in this take belongs on the original time axis.
            if (!continuing && bursts && (fieldEvery !== Infinity || fieldFrames > 0)) {
              burst = { frames: [], since: 0, frame: actualFrame, takeId: take?.id,
                forceN: new Float32Array(BURST_N), kineticJ: new Float64Array(BURST_N) };
            }
          }
          if (fieldFrames > 0) fieldDue = 0; // show the mechanical command's first moment
        },
        render: (n) => {
          if (waitingForStrike) return new Float32Array(n);
          let out;
          if (burst) {
            // step in short pieces so the first milliseconds can be watched in slow motion
            out = new Float32Array(n);
            let at = 0;
            while (at < n) {
              const k = Math.min(BURST_STEP - burst.since, n - at);
              out.set(piece.render(k, gain), at);
              // force() covers only the last render call. Both a snapshot and
              // the ordinary field may span several calls at a lane boundary.
              const force = piece.force(), index = burst.frames.length;
              forceMax = Math.max(forceMax, force);
              burst.forceN[index] = Math.max(burst.forceN[index], force);
              at += k;
              burst.since += k;
              if (burst.since === BURST_STEP) {
                burst.since = 0;
                burst.kineticJ[index] = piece.kinetic();
                burst.frames.push(piece.velocity());
                if (burst.frames.length >= BURST_N) {
                  const all = new Float32Array(burst.frames.length * burst.frames[0].length);
                  burst.frames.forEach((f, i) => all.set(f, i * f.length));
                  const { frame, takeId, forceN, kineticJ } = burst;
                  post({ type: 'burst', frame, takeId, stepMs: (BURST_STEP * 1000) / 48000,
                    count: burst.frames.length, v: all, forceN, kineticJ }, [all.buffer, forceN.buffer, kineticJ.buffer]);
                  burst = null;
                  if (at < n) out.set(piece.render(n - at, gain), at);
                  break;
                }
              }
            }
          } else out = piece.render(n, gain);
          if (take) {
            const count = Math.min(out.length, take.samples.length - take.at);
            take.samples.set(out.subarray(0, count), take.at);
            take.at += count;
            if (take.at === take.samples.length || piece.asleep()) {
              const samples = take.at === take.samples.length ? take.samples : take.samples.slice(0, take.at);
              post({ type: 'take', id: take.id, samples, steadyForceN: take.steadyForceN }, [samples.buffer]);
              take = null;
            }
          }
          forceMax = Math.max(forceMax, piece.force());
          const now = performance.now();
          let fieldNow = false;
          if (fieldFrames > 0) {
            fieldDue -= n;
            if (fieldDue <= 0) {
              const every = lane && lane.frame - lane.now() > 480000 ? 4 * fieldFrames : fieldFrames;
              fieldDue += every;
              if (fieldDue <= 0) fieldDue = every;
              fieldNow = !piece.asleep();
            }
          } else if (!piece.asleep() && now - lastField >= fieldEvery) {
            lastField = now;
            fieldNow = true;
          }
          if (fieldNow || (m.displacement === true && !handOver && piece.asleep())) {
            sendField(lane ? lane.frame + n : 0);
          }
          // The lane stops stepping once asleep. Clear the last visible field
          // even if the next periodic status would be several blocks away.
          if (lane && (now - lastStats >= 500 || (!handOver && piece.asleep()))) {
            lastStats = now;
            const s = lane.stats;
            post({ type: 'stats', realtime: s.wallMs > 0 ? s.audioMs / s.wallMs : 0, renderedFrames: s.renderedFrames, skippedFrames: s.skippedFrames, lateEvents: s.lateEvents, asleep: piece.asleep() });
          }
          return out;
        },
      };
      lane = createLane(m.port, engine, { aheadFrames: m.aheadFrames || 1024, chunk: m.chunk, handOver,
        onProgress: (frame, epoch, busyMs) => post({ type: 'progress', frame, epoch, busyMs }) });
      const xy = piece.surfaceXY();
      const ready = { type: 'ready', info, gasRecord, hihatPedal, xy, h: piece.surfaceH(), radius: piece.radius(), scale: pick.scale, realtime: pick.realtime, pressureGain: gain, levelFix: fix, levels: calibrated ? 'ok' : 'none', refused };
      if (handles.size) ready.strikers = [...handles.keys()];
      if (m.cards && canTune()) ready.canTune = true;
      if (m.cards && canCast()) ready.canCast = true;
      const grids = [xy.buffer];
      if (other >= 0) {
        const { h, facing } = info.bodies[other];
        ready.lower = { xy: piece.bodyXY(other), h, radius: ready.radius, facing };
        if (wires.length) ready.wireRows = wires.length;
        grids.push(ready.lower.xy.buffer);
      }
      post(ready, grids);
      if (waitingForStrike && m.displacement === true) sendField(0);
    } else if (!piece || !lane) {
      return;
    } else if (m.type === 'strike') {
      lane.event({ frame: Number.isFinite(m.frame) ? m.frame : undefined, x: m.x, y: m.y, speed: m.speed,
        takeId: m.takeId, others: m.others, second: m.second, striker: m.striker });
    } else if (m.type === 'pedal') {
      lane.event({ frame: Number.isFinite(m.frame) ? m.frame : undefined, pedalForceN: m.forceN, transitionSeconds: m.transitionSeconds });
    } else if (m.type === 'sequence') {
      lane.sequence(m.startFrame, m.loopFrames, m.events);
    } else if (m.type === 'score') {
      lane.score(Array.isArray(m.events) ? m.events : [], m.fromFrame);
    } else if (m.type === 'stopScore') {
      lane.stopScore();
    } else if (m.type === 'resync') {
      const copy = atRest && copyOf(atRest);
      if (copy) {
        piece.free();
        piece = copy;
        burst = null;
        fieldDue = 0;
        forceMax = 0;
      }
      lane.resync(m.epoch, m.frame, m.play);
    } else if (m.type === 'ahead') {
      lane.ahead(m.frames);
    } else if (m.type === 'stop') {
      lane.stopSequence();
    } else if (m.type === 'gain') {
      gain = pressureGain(m.gain) * fix;
    }
  } catch (e) {
    post({ type: 'error', message: e && e.message ? String(e.message) : String(e) });
  }
};
