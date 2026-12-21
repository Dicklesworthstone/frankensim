// Offline diagnostic of pressure and grid sensitivity for the listening mix.
// Common-pressure playback bypasses the table entirely.
// usage: node tools/kit_levels.mjs KIT_DIR [--monitor]
//
// The standard stroke is the live kit's: src/live/kitStage.ts hitCentre() at the piece's default
// stick speed (the player's STICK). Loudness is the largest RMS over a 400 ms window (20 ms hop) of
// the first second at unit gain [Pa]; peak is the largest |sample| [Pa]. The table records the wasm's
// SHA-256 so comparisons can identify the solver binary.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { settleSnare } from '../public/live/kit/levels.js';

const [, , dir, option] = process.argv;
if (!dir || process.argv.length > 4 || (option !== undefined && option !== '--monitor')) {
  console.error('usage: node tools/kit_levels.mjs KIT_DIR [--monitor]');
  process.exit(2);
}
const wasm = readFileSync(`${dir}/engine_bg.wasm`);
const mod = await import(pathToFileURL(`${dir}/engine.js`).href);
mod.initSync({ module: wasm });

// every grid a page asks for (worker default 2.5-8, the hats' 4.5, Strandbar from 2, the player's restarts up to 10)
const SCALES = [2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10];
const REFERENCE = 5;
// Union of kitStage, player (including whole-grid restarts up to 10) and
// Strandbar. The moving pair uses one fixed fader throughout its trajectory
// and never reads the table. Keep the full diagnostic available separately.
const MONITOR = {
  kick: [2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10],
  snare: [5, 6, 7, 8, 9, 10],
  'snare-off': [4, 5, 6, 7, 8, 9, 10],
  'tom-12': [5, 6, 7, 8, 9, 10],
  'tom-14': [4, 5, 6, 7, 8, 9, 10],
  'hihat-closed': [2.5, 3, 3.5, 4, 4.5, 5, 6, 8],
  crash: [2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10],
  ride: [2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10],
};
const SPEED = { kick: 3.0, snare: 4.5, 'snare-off': 4.5, 'tom-12': 3.5, 'tom-14': 3.5, hihat: 2.5, 'hihat-closed': 2.5, 'hihat-open': 2.5, crash: 6.0, ride: 2.5 };
const spot = (name, R) => (name === 'kick' ? [0, 0.02] : name.startsWith('hihat') || name === 'crash' ? [0.85 * R, 0] : name === 'ride' ? [0.6 * R, 0] : [0.35 * R, 0.1 * R]);
const FRAMES = 48000, WINDOW = 19200, HOP = 960;

const pieces = {};
const refused = {};
const available = JSON.parse(mod.pieces());
for (const name of option ? Object.keys(MONITOR) : available) {
  if (!available.includes(name)) throw new Error(`Missing live surface: ${name}`);
  if (!(name in SPEED)) continue;
  const rows = {};
  for (const scale of option ? MONITOR[name] : SCALES) {
    console.error(`${name}@${scale}: measuring`);
    let level = 0, peak = 0, complete = true;
    const decline = (error) => {
      const message = String(error?.message ?? error);
      (refused[name] ??= {})[scale] = message;
      console.error(`${name}@${scale}: ${message}`);
      complete = false;
    };
    // One gain must cover the entire shared trajectory. Measure open and
    // closed stick strokes, plus a foot closure from either initial state;
    // never normalize open and closed samples separately during playback.
    const states = name === 'hihat'
      ? [{ force: 0 }, { force: 80 }, { force: 0, foot: true }, { force: 80, foot: true }]
      : [{}];
    const templates = new Map();
    try {
      if (name === 'hihat') {
        try {
          // Settling a loaded template is expensive. Copies preserve the exact
          // immutable constructor state for both its stick and foot trajectory.
          for (const force of [0, 80]) templates.set(force, mod.KitPiece.withHiHatPedal(scale, force));
        } catch (error) {
          decline(error);
        }
      }
      if (complete) for (const state of states) {
        let p;
        try {
          p = name === 'hihat' ? templates.get(state.force).copy() : new mod.KitPiece(name, scale);
          if (name === 'snare') p = settleSnare(p);
        } catch (error) {
          decline(error);
          break; // Do not publish a partial shared row.
        }
        try {
          if (state.foot) {
            p.setPedalForce(state.force > 0 ? 0 : 80, .005);
          } else {
            const [x, y] = spot(name, p.radius());
            p.strike(x, y, SPEED[name]);
          }
          const cs = new Float64Array(FRAMES + 1);
          for (let k = 0; k < FRAMES; k += 128) {
            if (state.foot && state.force > 0 && k === 1920) p.setPedalForce(80, .005);
            const out = p.render(128, 1);
            if (!out.every(Number.isFinite)) throw new Error(`${name}@${scale}: nonfinite pressure`);
            for (let i = 0; i < out.length; i++) { const v = out[i]; cs[k + i + 1] = cs[k + i] + v * v; peak = Math.max(peak, Math.abs(v)); }
          }
          for (let i = 0; i + WINDOW <= FRAMES; i += HOP) level = Math.max(level, Math.sqrt((cs[i + WINDOW] - cs[i]) / WINDOW));
        } catch (error) {
          // A mechanical refusal disqualifies the whole grid. Unrelated
          // faults, including nonfinite output, still fail the build.
          if (!error?.message?.startsWith('surface step refused: ')) throw error;
          decline(error);
          break;
        } finally { p.free(); }
      }
    } finally { for (const template of templates.values()) template.free(); }
    if (!complete) continue;
    rows[scale] = { level: Number(level.toPrecision(6)), peak: Number(peak.toPrecision(6)) };
  }
  if (option && !(rows[REFERENCE]?.level > 0 && rows[REFERENCE]?.peak > 0)) {
    throw new Error(`Missing monitor reference for ${name} at ${REFERENCE}x`);
  }
  pieces[name] = name === 'hihat' ? { ...rows, states: ['open', 'closed', 'foot'] } : rows;
  console.error(`${name}: ${Object.keys(rows).length} grids`);
}
console.log(JSON.stringify({
  about: 'Standard-stroke loudness (largest 400 ms RMS, Pa) and peak (Pa) per live kit piece and grid scale; see public/live/kit/levels.js',
  wasmSha256: createHash('sha256').update(wasm).digest('hex'),
  snarePreloadSettled: true,
  reference: REFERENCE,
  windowMs: (WINDOW * 1000) / 48000,
  pieces,
  refused,
}, null, 1));
