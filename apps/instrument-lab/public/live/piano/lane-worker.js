// Live piano on a lane of fs-live-mix (ES module Worker): the same engine as worker.js, but
// every block is stamped with its context frame and key events can be scheduled on exact
// frames, so the piano can play in time with live drum pieces computed in other Workers.
//
// Main thread -> worker
//   {type:'init', port, options?, aheadFrames?, chunk?, handOver?, gain?, snapshotHz?}
//       chunk    most frames per audio message (default 128; lane.js)
//       handOver frames: play a score that is computed ahead, at any speed, and is never skipped;
//                audio and snapshots leave this Worker that long before their time (lane.js)
//       gain     one fixed factor on every sample (level matching against another rendering; default 1)
//       options  {boardCoordinates?, courseModeBudget?, maxDynamicModes?, fullScalePa?}  (0 = engine default)
//                boardCoordinates: 32 = the embedded board, 48/64/96/128 = that board file from
//                ./boards/, 1..16 = that many exact low modes; without it SCORE_BOARD (boards.js).
//                The detail is what the page asked for, on every computer. It is not measured, not
//                chosen here and never changed while the piano plays: a slow computer takes longer
//                to compute the same samples (owner's plan, "one declared rung").
//                substeps: omitted/1 = original clock, 2/4 = explicit mechanical oversampling.
//       snapshotHz   display snapshots per second of AUDIO (default 0: none). With it, 'ready' also
//                    carries the board geometry and the key geometry.
//   {type:'note', midi, speed, frame?} | {type:'off', midi, frame?} | {type:'sustain', value, frame?}
//   {type:'sequence', startFrame, loopFrames, events:[{offset, on?, off?, speed?}]}
//   {type:'score', events:[{frame, on?, off?, silent?, speed?, sustain?, unaCorda?, sostenuto?}]}   a fixed score, played once
//   {type:'stopScore'}   drop the rest of the score and release every key and the pedal
//   {type:'resync', epoch, frame, play?}   start afresh, from rest, at the frame where the mix was cut, with
//                a score {events} or a sequence {startFrame, loopFrames, events} (silence without one)
//   {type:'ahead', frames}   compute up to that many frames ahead of the clock
//   {type:'stop'}   end the sequence and release every key
// Worker -> main thread
//   {type:'ready', info, boardCoordinates, board?:{xy, shapes, modeHz}, keyGeometry?}
//   {type:'progress', frame, epoch, busyMs}  computed up to frame `frame`, about every 0.1 s; `busyMs`:
//                                    the wall time that took since the last resync
//   {type:'stats', realtime, renderedFrames, skippedFrames, lateEvents, voices, peakPa,
//    dynamicModes, noteOns, refusedNoteOns, forcedRetirements, stretchOutOfDomain}
//   {type:'snapshot', frame, epoch, data}   engine.snapshot() for the state at context frame `frame`
//                                    (layout: parseSnapshot in client.js); `epoch` as on the audio
//   {type:'error', message}
import init, { PianoEngine } from './engine.js';
import { createLane } from '../lane.js';
import { createPianoEngine, suppliedBoard } from './engine-factory.js';
import { SCORE_BOARD, fetchBoard } from './boards.js';

let engine = null;
let atRest = null;   // a copy of the new engine: every start of a score begins from it
let restart = null;
let lane = null;
let lastStats = 0;
let gain = 1;
let snapEvery = 0;   // audio frames between snapshots (0: none)
let snapDue = 0;
const post = (m, t) => self.postMessage(m, t ?? []);

// the events of a score, once this engine is known to play them all
function playable(events) {
  if (!Array.isArray(events)) return [];
  if (events.some(e => e.unaCorda !== undefined) && typeof engine.unaCorda !== 'function') {
    throw new Error('This piano WASM cannot play the soft pedal. Reload with a matching engine build.');
  }
  if (events.some(e => e.sostenuto !== undefined || e.silent !== undefined)
      && (typeof engine.sostenuto !== 'function' || typeof engine.silentKeyDown !== 'function')) {
    throw new Error('This piano WASM cannot play sostenuto. Reload with a matching engine build.');
  }
  return events;
}

self.onmessage = async (event) => {
  const m = event.data || {};
  try {
    if (m.type === 'init') {
      await init({ module_or_path: new URL('./engine_bg.wasm', import.meta.url) });
      const o = m.options || {};
      gain = Number.isFinite(m.gain) ? m.gain : 1;
      snapEvery = Number(m.snapshotHz) > 0 ? Math.max(256, Math.round(48000 / Math.min(120, Number(m.snapshotHz)))) : 0;
      const asked = Number(o.boardCoordinates) || 0;
      const supplied = suppliedBoard(o);
      const coords = supplied || asked ? asked : SCORE_BOARD;
      const board = supplied ?? (coords > 32 ? await fetchBoard(coords) : null);
      const make = (bytes) => createPianoEngine(PianoEngine, 48000, { ...o, boardCoordinates: coords }, bytes);
      atRest = make(board);
      engine = atRest.copy();
      const info = JSON.parse(engine.info());
      const aheadFrames = m.aheadFrames || 2048;
      let active = false;
      let quietFrames = 0;
      restart = () => {
        engine.free();
        engine = atRest.copy();
        active = false;
        quietFrames = 0;
        snapDue = 0;
      };
      const adapter = {
        idle: () => !active, // at rest before the first strike or once the soundboard has died away
        apply: (e) => {
          if (e.on !== undefined) { active = true; quietFrames = 0; engine.noteOn(e.on, e.speed); }
          else if (e.off !== undefined) engine.noteOff(e.off);
          else if (e.silent !== undefined) { active = true; quietFrames = 0; engine.silentKeyDown(e.silent); }
          else if (e.sustain !== undefined) engine.sustain(e.sustain);
          else if (e.unaCorda !== undefined) engine.unaCorda(e.unaCorda);
          else if (e.sostenuto !== undefined) engine.sostenuto(e.sostenuto);
          else if (e.allOff) engine.allNotesOff();
        },
        render: (n) => {
          const out = engine.render(n);
          let peak = 0;
          for (let i = 0; i < out.length; i++) {
            const v = out[i] * gain;
            out[i] = v;
            const a = Math.abs(v);
            if (a > peak) peak = a;
          }
          if (peak < 1e-4) {
            quietFrames += out.length;
            if (quietFrames >= 14400 && engine.stats()[1] === 0) active = false;
          } else {
            quietFrames = 0;
          }
          if (snapEvery > 0 && lane) {
            snapDue -= n;
            if (snapDue <= 0) {
              snapDue += snapEvery;
              if (snapDue <= 0) snapDue = snapEvery;
              const data = engine.snapshot();
              const message = { type: 'snapshot', frame: lane.frame + n, epoch: lane.epoch, data };
              lane.later(message.frame, () => post(message, [data.buffer]));
            }
          }
          const now = performance.now();
          if (now - lastStats >= 500 && lane) {
            lastStats = now;
            const s = lane.stats;
            const st = engine.stats();
            post({ type: 'stats', realtime: s.wallMs > 0 ? s.audioMs / s.wallMs : 0, renderedFrames: s.renderedFrames, skippedFrames: s.skippedFrames, lateEvents: s.lateEvents, voices: st[1], peakPa: st[4], dynamicModes: st[2], noteOns: st[10], refusedNoteOns: st[11], forcedRetirements: st[6],
              stretchOutOfDomain: st[12] ?? 0 });
          }
          return out;
        },
      };
      lane = createLane(m.port, adapter, { aheadFrames, chunk: m.chunk, handOver: m.handOver || 0,
        onProgress: (frame, epoch, busyMs) => post({ type: 'progress', frame, epoch, busyMs }) });
      if (snapEvery > 0) {
        const xy = engine.boardSurfaceXY();
        const shapes = engine.boardSurfaceShapes();
        const modeHz = engine.boardModeHz();
        const keyGeometry = engine.keyGeometry();
        post({ type: 'ready', info, boardCoordinates: info.boardCoordinates, board: { xy, shapes, modeHz }, keyGeometry },
          [xy.buffer, shapes.buffer, modeHz.buffer, keyGeometry.buffer]);
      } else {
        post({ type: 'ready', info, boardCoordinates: info.boardCoordinates });
      }
    } else if (!engine || !lane) {
      return;
    } else if (m.type === 'note') {
      lane.event({ frame: Number.isFinite(m.frame) ? m.frame : undefined, on: m.midi, speed: m.speed });
    } else if (m.type === 'off') {
      lane.event({ frame: Number.isFinite(m.frame) ? m.frame : undefined, off: m.midi });
    } else if (m.type === 'sustain') {
      lane.event({ frame: Number.isFinite(m.frame) ? m.frame : undefined, sustain: m.value });
    } else if (m.type === 'sequence') {
      lane.sequence(m.startFrame, m.loopFrames, m.events);
    } else if (m.type === 'score') {
      lane.score(playable(m.events));
    } else if (m.type === 'stopScore') {
      lane.stopScore();
      lane.event({ allOff: true });
    } else if (m.type === 'resync') {
      const play = m.play && { ...m.play, events: playable(m.play.events) };
      restart();
      lane.resync(m.epoch, m.frame, play);
    } else if (m.type === 'ahead') {
      lane.ahead(m.frames);
    } else if (m.type === 'stop') {
      lane.stopSequence();
      lane.event({ allOff: true });
    }
  } catch (e) {
    post({ type: 'error', message: e && e.message ? String(e.message) : String(e) });
  }
};
