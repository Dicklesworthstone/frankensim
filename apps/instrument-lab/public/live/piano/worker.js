// Live piano engine worker (ES module Worker).
//
// Owns the WebAssembly engine (FrankenSim's reduced real-time piano), renders
// ahead in 128-frame chunks to keep a short FIFO in the shared `fs-live-sink`
// AudioWorklet, and reports state. It never post-processes audio: a sample is
// the pressure [Pa] at the declared Rayleigh receiver divided by the declared
// fixed full-scale pressure. No gain riding, no limiter, no fade.
//
// The same file runs inside an audio worklet (host.js, audio-thread.js): there it takes over the
// engine that a Worker has assembled, and the messages below come and go through the node's port.
//
// Main thread -> worker
//   {type:'init', sampleRate, port, options?, wasmUrl?, handOver?}
//       handOver  assemble the engine, post it as {type:'adopt', ...} and keep nothing
//       port     MessagePort adopted by the sink ({type:'connect', port} on the node's port)
//       options  {boardCoordinates?, courseModeBudget?, maxDynamicModes?, fullScalePa?,
//                 targetMs?, snapshotHz?}   (0/undefined = engine default; targetMs default 18)
//                boardCoordinates: 0/32 = the embedded board, 1..16 = that many exact low modes,
//                48/64/96/128 = that board file from ./boards/, 'auto' = KEYBOARD_BOARD (boards.js).
//                The detail is what the page asked for, on every computer, and no note is ever
//                thinned. What this computer decides is how many notes it holds: without an explicit
//                maxDynamicModes it is measured once, before the first key (boards.js liveLimit), and
//                reported as `limit`; past it the engine ends the quietest note that is dying away
//                (stats.forcedRetirements).
//                substeps: omitted/1 = original clock, 2/4 = explicit mechanical oversampling.
//   {type:'adopt', ...}         the engine another thread assembled (see handOver below)
//   {type:'cmd', name, args?, id?}
//       noteOn(midi, speedMS)   post-escapement hammer velocity in m/s, (0, 8]
//       pressKey(midi, digit, effort)   independent finger, controller effort (0, 4.5]
//       strikeKey(midi, digit, speedMS, kind)   the same press, with the hammer speed it gives, (0, 8]
//       noteOff(midi, releaseVelocity?)  optional MIDI 1..127, 0 means unspecified
//       silentKeyDown(midi)     hold a key down without a strike: its strings ring along
//       sustain(value)          pedal travel 0..1
//       sostenuto(on)           latch the dampers of the keys held now (and all, with sustain fully down)
//       unaCorda(on)            strikes from now on miss the last string of each course
//       allNotesOff()           every key and all three pedals up
//       setQuality({courseModeBudget?, partialBandHz?, maxDynamicModes?})
//       setTargetMs(ms) | setSnapshotHz(hz)
//       partials(midi)          -> {type:'reply', id, name, value: Float64Array}
//       bench({keys?, seconds?, speedMS?, sustain?})  offline speed test on a
//                               SEPARATE engine instance -> {type:'bench', id, results}
//       dispose()
// Worker -> main thread
//   {type:'ready', info, board:{xy, shapes, modeHz}, keyGeometry, initMs, limit?}
//       limit        {modes, notes, idle, perNote, short, probe, thread}: one budget at the requested
//                    detail. thread means the engine runs in an audio thread and not in a Worker.
//                    idle is estimated fixed work after a strike. short means less than the target
//                    headroom. probe gives the measured load and note count of the smaller chord.
//       keyGeometry  Float64Array, per key: midi, length_m, strike_fraction, unison, f1_hz
//   {type:'snapshot', data:Float32Array, renderedFrames, aheadMs}   (layout: see parseSnapshot in client.js)
//   {type:'stats', realtimeFactor, load, worstChunkMs, queuedMs, targetMs, underruns, underrunFrames,
//    voices, dynamicModes, dynamicStrings, peakPa, clippedSamples, forcedRetirements, retirements,
//    contactFailures, refusedNoteOns, stretchOutOfDomain, rebuilds, renderedFrames, playedFrames, quality}
//   {type:'reply', id, name, value} | {type:'bench', id, results}
//   {type:'error', code:'refused'|'engine'|'worker_error', message, id?, command?}
import init, { PianoEngine, initSync } from './engine.js';
import { KEYBOARD_BOARD, fetchBoard, liveLimit } from './boards.js';
import { createPianoEngine, effortForHammer, suppliedBoard } from './engine-factory.js';

const CHUNK = 128;
const inWorklet = typeof registerProcessor === 'function';

let engine = null;
let touch;
// Separate current contacts from the one attack on the inspection
// slider. Re-striking an occupied key replaces its previous contact.
const fingers = new Map();
function forget(key) {
  fingers.delete(key);
  if (touch?.midi === key) touch = undefined;
}
let sinkPort = null;
let sampleRate = 48000;
let info = null;
let targetFrames = Math.round(0.018 * 48000);
let snapshotIntervalMs = 1000 / 30;
let timer = 0;
let sentTotal = 0;
let rendered = 0;
let level = { queuedFrames: 0, receivedFrames: 0, playedFrames: 0, underruns: 0, underrunFrames: 0, at: 0 };
let lastSnapshotAt = 0;
let lastStatsAt = 0;
let windowWallMs = 0;
let windowAudioMs = 0;
let worstChunkMs = 0;
let engineOptions = null;
let boardBytes = null; // a fetched board file (null = the embedded board)

// Limits for the keys struck from now on. Only the page's own request changes them.
let quality = { courseModeBudget: 0, partialBandHz: 0, maxDynamicModes: 0 };
let loadAverage = 0;

const post = (message, transfer) => self.postMessage(message, transfer ?? []);
// Error codes: 'refused' (a command the engine declined), 'engine' (a refusal
// raised inside the mechanics, e.g. a strike withdrawn), 'worker_error'.
const fail = (error, extra = {}) => post({ type: 'error', code: 'worker_error', message: error && error.message ? String(error.message) : String(error), ...extra });

function estimateQueue(now) {
  const inFlight = sentTotal - level.receivedFrames;
  // The sink reports every two quanta. Predict only that far ahead: wall time
  // is not evidence of consumption while the browser stalls its audio thread.
  const consumed = level.at > 0
    ? Math.min(2 * CHUNK, Math.max(0, ((now - level.at) * sampleRate) / 1000)) : 0;
  return Math.max(0, level.queuedFrames + inFlight - consumed);
}

function renderBlock(frames) {
  if (info.outputChannels !== 2) return [engine.render(frames)];
  const block = engine.renderPair(frames);
  if (block.length !== 2 * frames) throw new Error('incomplete pressure pair');
  return [block.subarray(0, frames), block.subarray(frames)];
}

function renderChunk() {
  const t0 = performance.now();
  const channels = renderBlock(CHUNK);
  const elapsed = performance.now() - t0;
  const chunkMs = (CHUNK * 1000) / sampleRate;
  windowWallMs += elapsed;
  windowAudioMs += chunkMs;
  if (elapsed > worstChunkMs) worstChunkMs = elapsed;
  loadAverage += 0.02 * (elapsed / chunkMs - loadAverage);
  // The planes share one backing buffer. Transfer it exactly once.
  sinkPort.postMessage({ type: 'audio', channels }, [channels[0].buffer]);
  sentTotal += CHUNK;
  rendered += CHUNK;
}

function pump() {
  if (!engine || !sinkPort) return;
  let now = performance.now();
  let queue = estimateQueue(now);
  // Bounded work per turn, so commands are still served when the engine is
  // slower than real time (the sink then reports honest underruns).
  let budget = Math.ceil(targetFrames / CHUNK) + 2;
  while (queue < targetFrames && budget-- > 0) {
    renderChunk();
    // Rendering takes wall time while the audio thread keeps consuming.
    // Retain the bounded two-quantum prediction, including within this turn.
    queue = estimateQueue(performance.now());
  }
  now = performance.now();
  const error = engine.lastError();
  if (error) post({ type: 'error', code: 'engine', message: error });
  // Drawing is deferrable when rendering is close to the audio deadline.
  // Bound load-related deferral to 250 ms; do not change audio quality,
  // event delivery, queue targets, or underrun accounting.
  if (snapshotIntervalMs > 0 && now - lastSnapshotAt >= snapshotIntervalMs
      && (loadAverage < 0.8 || now - lastSnapshotAt >= 250)) {
    lastSnapshotAt = now;
    const data = engine.snapshot();
    const guides = info.damperGuide ? engine.damperHeights() : undefined;
    const dips = info.damperGuide ? engine.keyDips() : undefined;
    const transfer = guides ? [data.buffer, guides.buffer, dips.buffer] : [data.buffer];
    const contacts = [];
    if (info.touchProbe) {
      for (const [midi, press] of fingers) {
        const contact = engine.fingerContact(midi);
        // The mechanical owner retains the final resting state for
        // pickup. Once unloaded, a lifted finger no longer occupies a
        // place in this chord, even with the damper pedal held down.
        if (press.released && !(contact[4] > 0)) {
          fingers.delete(midi);
          continue;
        }
        if (contact.length) {
          contacts.push({ ...press, contact });
          transfer.push(contact.buffer);
        } else {
          fingers.delete(midi);
        }
        if (touch?.midi === midi) touch.contact = contact;
      }
    }
    if (touch?.attack) transfer.push(touch.attack.buffer);
    post({ type: 'snapshot', data, guides, dips, touch, contacts, renderedFrames: rendered, aheadMs: (estimateQueue(now) * 1000) / sampleRate },
      transfer);
    // These buffers have moved to the reader. Only the next press
    // carries a new pre-escapement trajectory, even on the same key.
    if (touch) {
      delete touch.attack;
      delete touch.contact;
    }
  }
  if (now - lastStatsAt >= 250) {
    lastStatsAt = now;
    const s = engine.stats();
    post({
      type: 'stats',
      realtimeFactor: windowWallMs > 0 ? windowAudioMs / windowWallMs : null,
      load: loadAverage,
      worstChunkMs,
      queuedMs: (estimateQueue(now) * 1000) / sampleRate,
      targetMs: (targetFrames * 1000) / sampleRate,
      underruns: level.underruns,
      underrunFrames: level.underrunFrames,
      voices: s[1],
      dynamicModes: s[2],
      dynamicStrings: s[3],
      peakPa: s[4],
      clippedSamples: s[5],
      forcedRetirements: s[6],
      retirements: s[7],
      contactFailures: s[8],
      rebuilds: s[9],
      noteOns: s[10],
      refusedNoteOns: s[11],
      stretchOutOfDomain: s[12] ?? 0,
      renderedFrames: rendered,
      playedFrames: level.playedFrames,
      quality: { ...quality },
    });
    windowWallMs = 0;
    windowAudioMs = 0;
    worstChunkMs = 0;
  }
}

function onSinkMessage(event) {
  const message = event.data;
  if (message && message.type === 'level') {
    level = { ...message, at: performance.now() };
    pump();
  }
}

function makeEngine(options, bytes = boardBytes) {
  return createPianoEngine(PianoEngine, sampleRate, options, bytes);
}

// Offline speed test on a separate instance: real-time factor versus the
// number of simultaneously sounding keys. Nothing is sent to the sink.
function bench(args) {
  const keys = Array.isArray(args.keys) && args.keys.length ? args.keys
    : [36, 43, 48, 52, 55, 60, 64, 67, 72, 76, 79, 84, 31, 40, 57, 62, 24, 29, 33, 38, 45, 50, 53, 69, 74, 81, 88, 91];
  const counts = Array.isArray(args.counts) && args.counts.length ? args.counts : [1, 2, 4, 6, 8, 10, 12, 16];
  const seconds = Number(args.seconds) > 0 ? Number(args.seconds) : 1.5;
  const speed = Number(args.speedMS) > 0 ? Number(args.speedMS) : 2.5;
  const results = [];
  for (const count of counts) {
    const probe = makeEngine({ ...engineOptions, maxDynamicModes: 1e9 });
    probe.sustain(args.sustain === undefined ? 1 : Number(args.sustain));
    for (const key of keys.slice(0, count)) probe.noteOn(key, speed);
    const chunks = Math.round((seconds * sampleRate) / CHUNK);
    let worst = 0;
    let peak = 0;
    const t0 = performance.now();
    for (let c = 0; c < chunks; c++) {
      const tc = performance.now();
      const out = info.outputChannels === 2 ? probe.renderPair(CHUNK) : probe.render(CHUNK);
      worst = Math.max(worst, performance.now() - tc);
      for (let i = 0; i < out.length; i++) { const a = Math.abs(out[i]); if (a > peak) peak = a; }
    }
    const wallMs = performance.now() - t0;
    const s = probe.stats();
    results.push({
      keys: count,
      dynamicStrings: s[3],
      dynamicModes: s[2],
      soundingKeys: s[1],
      realtimeFactor: (chunks * CHUNK * 1000) / sampleRate / wallMs,
      worstChunkMs: worst,
      chunkMs: (CHUNK * 1000) / sampleRate,
      peakFullScale: peak,
      peakPa: s[4],
      error: probe.lastError() ?? null,
    });
    probe.free();
  }
  return results;
}

function command(message) {
  const { name, id } = message;
  const args = Array.isArray(message.args) ? message.args : message.args === undefined ? [] : [message.args];
  if (!engine) { fail('engine is not initialised', { id, command: name }); return; }
  switch (name) {
    case 'noteOn': {
      const key = Number(args[0]);
      if (!Number.isInteger(key) || key < 21 || key > 108 || !engine.noteOn(key, Number(args[1]))) fail(`noteOn(${args[0]}, ${args[1]}) refused: key must be 21..108 and hammer velocity in (0, 8] m/s`, { id, command: name, code: 'refused' });
      else forget(key);
      break;
    }
    case 'strikeKey':
    case 'pressKey': {
      if (!info.fingerAction) {
        fail('this engine accepts direct strikes only', { id, command: name, code: 'refused' });
        break;
      }
      const [midi, digit, wanted] = args.map(Number);
      const blow = name === 'strikeKey', most = blow ? 8 : 4.5;
      if (!Number.isInteger(midi) || midi < 21 || midi > 108 ||
          !Number.isInteger(digit) || digit < 1 || digit > 5 || !(wanted > 0 && wanted <= most)) {
        fail(`${name} requires key 21..108, finger 1..5 and ${blow ? 'a hammer speed (0, 8] m/s' : 'effort (0, 4.5]'}`,
          { id, command: name, code: 'refused' });
        break;
      }
      const solved = blow && typeof engine.strikeKey === 'function';
      const raised = [1, 3, 6, 8, 10].includes(midi % 12) ? 1 : 0;
      const effort = blow ? effortForHammer(wanted, info.touchStationsMm?.[raised]?.[digit - 1]) : wanted;
      const kind = args[3] ?? 0;
      if (![0, 1, 2].includes(kind) || (kind !== 0 && !info.articulation)) {
        fail('unsupported fingertip approach', { id, command: name, code: 'refused' });
        break;
      }
      const result = solved ? engine.strikeKey(midi, digit, wanted, kind) : info.articulation
        ? engine.articulate(midi, digit, effort, kind)
        : engine.pressKey(midi, digit, effort);
      if (!result.length) {
        fail('finger or action could not complete this press', { id, command: name, code: 'refused' });
        break;
      }
      const [hammerMS, elapsedS, motorMS, normalN, flexorN, extensorN, compressionM, depthM] = result;
      touch = { midi, digit, effort, hammerMS, elapsedS, motorMS, normalN, flexorN, extensorN, compressionM, depthM };
      if (info.touchProbe) {
        fingers.delete(midi);
        fingers.set(midi, { ...touch });
      }
      if (snapshotIntervalMs > 0 && typeof engine.fingerAttack === 'function') {
        touch.attack = engine.fingerAttack(midi);
      }
      if (info.articulation) {
        touch.articulation = ['natural', 'legato', 'detached'][kind];
        touch.approachMS = result[8];
      }
      break;
    }
    case 'noteOff': {
      const key = Number(args[0]);
      const velocity = Number(args[1] ?? 0);
      if (!Number.isInteger(key) || key < 21 || key > 108 || !Number.isFinite(velocity) || velocity < 0 || velocity > 127) {
        fail('noteOff requires key 21..108 and release velocity 0..127', { id, command: name, code: 'refused' });
        break;
      }
      if (!info.damperGuide) {
        engine.noteOff(key);
        break;
      }
      // The reference finger/lever solve takes 35.5 ms to return from
      // bottom to pickup (median of 4,848 strokes). The uncalibrated
      // controller spans half to twice this speed. Note-on zero and
      // controllers without release sensing use the central speed.
      const speed = info.damperGuide.strokeM / .0355 * 2 ** (((velocity || 64) - 64) / 63);
      if (!engine.releaseKey(key, speed)) fail('key return refused', { id, command: name, code: 'refused' });
      else if (fingers.has(key)) fingers.get(key).released = true;
      break;
    }
    case 'silentKeyDown': {
      const key = Number(args[0]);
      if (!engine.silentKeyDown(key)) fail(`silentKeyDown(${args[0]}) refused: key must be 21..108`, { id, command: name, code: 'refused' });
      else forget(key);
      break;
    }
    case 'sustain': {
      const depth = Number(args[0]);
      // The first sixth of physical pedal travel takes up lost motion.
      if (!(depth >= 0 && depth <= 1) || !engine.sustain(info.damperGuide ? Math.max(0, (6 * depth - 1) / 5) : depth))
        fail('sustain must lie in [0,1]', { id, command: name, code: 'refused' });
      break;
    }
    case 'sostenuto': if (!engine.sostenuto(Boolean(args[0]))) fail('sostenuto refused', { id, command: name, code: 'refused' }); break;
    case 'unaCorda': if (!engine.unaCorda(Boolean(args[0]))) fail('una corda refused', { id, command: name, code: 'refused' }); break;
    case 'allNotesOff': engine.allNotesOff(); fingers.clear(); touch = undefined; break;
    case 'setQuality': {
      const q = args[0] ?? {};
      if (typeof q !== 'object' || Array.isArray(q)) {
        fail('quality must be an object', { id, command: name, code: 'refused' });
        return;
      }
      const next = {
        courseModeBudget: q.courseModeBudget === undefined ? quality.courseModeBudget : Number(q.courseModeBudget),
        partialBandHz: q.partialBandHz === undefined ? quality.partialBandHz : Number(q.partialBandHz),
        maxDynamicModes: q.maxDynamicModes === undefined ? quality.maxDynamicModes : Number(q.maxDynamicModes),
      };
      // Validate integer budgets before wasm-bindgen can truncate or wrap them
      // to u32. A refusal must preserve the limits in force.
      const validBudget = (value) => Number.isInteger(value) && value > 0 && value <= 0xffffffff;
      if (!validBudget(next.courseModeBudget) || !validBudget(next.maxDynamicModes)
          || !Number.isFinite(next.partialBandHz) || next.partialBandHz <= 0
          || !engine.setQuality(next.courseModeBudget, next.partialBandHz, next.maxDynamicModes)) {
        fail('invalid quality limits', { id, command: name, code: 'refused' });
        return;
      }
      quality = next;
      break;
    }
    case 'setTargetMs': {
      const ms = Number(args[0]);
      if (ms >= 5 && ms <= 500) targetFrames = Math.round((ms * sampleRate) / 1000); else fail('targetMs must lie in 5..500', { id, command: name, code: 'refused' });
      break;
    }
    case 'setSnapshotHz': {
      const hz = Number(args[0]);
      snapshotIntervalMs = hz > 0 ? 1000 / Math.min(hz, 120) : 0;
      break;
    }
    case 'partials': {
      const value = engine.partialsHz(Number(args[0]));
      post({ type: 'reply', id, name, value }, [value.buffer]);
      return;
    }
    case 'bench': {
      if (inWorklet) { fail('the speed test needs an engine in a Worker', { id, command: name, code: 'refused' }); return; }
      try { post({ type: 'bench', id, results: bench(args[0] || {}) }); } catch (error) { fail(error, { id, command: name }); }
      return;
    }
    case 'dispose': {
      if (timer) clearInterval(timer);
      timer = 0;
      engine.free();
      engine = null;
      if (sinkPort) sinkPort.onmessage = null;
      post({ type: 'reply', id, name, value: true });
      if (!inWorklet) self.close();
      return;
    }
    default:
      fail(`unknown command ${name}`, { id, command: name });
      return;
  }
  // Serve the strike right away when the queue has room.
  pump();
}

// Everything an engine owns lies in its module's linear memory, and between two calls the stack
// pointer stands where it started. So a finished engine moves to another thread as the bytes of
// that memory and its address in them, and goes on there sample for sample.
function handOver(port, module, memory, startedAt) {
  const bytes = memory.buffer.slice(0), { maxDynamicModes, reserveVoices } = engineOptions;
  post({ type: 'adopt', module, bytes, address: engine.__wbg_ptr, port, startedAt, sampleRate, targetFrames,
    snapshotIntervalMs, info, quality, options: { maxDynamicModes, reserveVoices } }, [bytes, port]);
}

function adopt(message) {
  const { memory } = initSync({ module: message.module });
  const missing = message.bytes.byteLength - memory.buffer.byteLength;
  if (missing > 0) memory.grow(missing / 65536);
  new Uint8Array(memory.buffer).set(new Uint8Array(message.bytes));
  engine = Object.assign(Object.create(PianoEngine.prototype), { __wbg_ptr: message.address });
  ({ sampleRate, targetFrames, snapshotIntervalMs, info, quality, options: engineOptions } = message);
  begin(message.port, message.startedAt);
}

// A worklet has only the clock of whole milliseconds: 43 ms of sound a group, the mean of the middle
// three of five. Longer groups would keep the thread busy for a second, and macOS then takes its rank away.
function coarseLoad(probe) {
  const render = info.outputChannels === 2 ? (n) => probe.renderPair(n) : (n) => probe.render(n);
  render(512);
  const groups = Array.from({ length: 5 }, () => {
    const t0 = performance.now();
    for (let i = 0; i < 16; i++) render(CHUNK);
    return performance.now() - t0;
  });
  const error = probe.lastError();
  if (error) throw new Error(error);
  groups.sort((a, b) => a - b);
  return (groups[1] + groups[2] + groups[3]) / 3 / ((16 * CHUNK * 1000) / sampleRate);
}

async function start(message) {
  const startedAt = Date.now();
  sampleRate = Number(message.sampleRate) || 48000;
  engineOptions = message.options || {};
  if (engineOptions.receiversM && engineOptions.allowEmbeddedFallback === true &&
      typeof PianoEngine.spaced !== 'function') {
    const { receiversM, publishedFelt, voicedFelt, damperSpecification, scaleCsv, ...original } = engineOptions;
    engineOptions = original;
  }
  if (engineOptions.targetMs >= 5) targetFrames = Math.round((engineOptions.targetMs * sampleRate) / 1000);
  else targetFrames = Math.round(0.018 * sampleRate);
  if (engineOptions.snapshotHz !== undefined) snapshotIntervalMs = engineOptions.snapshotHz > 0 ? 1000 / engineOptions.snapshotHz : 0;
  const module = message.handOver
    ? await WebAssembly.compileStreaming(fetch(message.wasmUrl ?? new URL('engine_bg.wasm', import.meta.url))) : undefined;
  const source = module ?? message.wasmUrl, { memory } = await init(source ? { module_or_path: source } : undefined);
  boardBytes = suppliedBoard(engineOptions);
  if (engineOptions.fieldBytes !== undefined) {
    // A sign flip of a mode leaves its frequency unchanged but would
    // reverse its pressure. Bind the full signed surface, including
    // for timing probes and resets.
    const field = engineOptions.fieldBytes;
    if (!boardBytes || !(field instanceof ArrayBuffer) || field.byteLength < 48)
      throw new TypeError('a live field requires its explicit board');
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', boardBytes));
    const expected = new Uint8Array(field, 16, 32);
    if (!digest.every((v, i) => v === expected[i]))
      throw new Error('live field and soundboard disagree');
  }
  if (engineOptions.boardCoordinates === 'auto') {
    if (engineOptions.silentBankHz !== undefined) throw new RangeError('explicit silentBankHz needs the embedded board');
    engineOptions = { ...engineOptions, boardCoordinates: KEYBOARD_BOARD };
  }
  if (!boardBytes && Number(engineOptions.boardCoordinates) > 32) {
    boardBytes = await fetchBoard(Number(engineOptions.boardCoordinates));
  }
  engine = makeEngine(engineOptions);
  info = JSON.parse(engine.info());
  // A still-open studio can load a separately cached engine. Offer only
  // the gestures that this particular binary can solve.
  info.fingerAction = typeof engine.pressKey === 'function';
  info.articulation = info.fingerAction && typeof engine.articulate === 'function';
  info.touchProbe = info.fingerAction && typeof engine.fingerAttack === 'function'
    && typeof engine.fingerContact === 'function';
  quality = { courseModeBudget: info.courseModeBudget, partialBandHz: info.partialBandHz, maxDynamicModes: info.maxDynamicModes };
  if (module) handOver(message.port, module, memory, startedAt);
  else begin(message.port, startedAt);
}

// The engine is ready in the thread that will render: measure what this thread holds, report, play.
function begin(port, startedAt) {
  let limit;
  if (!engineOptions.maxDynamicModes && typeof engine.copy === 'function') {
    // Reserve the requested simultaneous strikes at the declared detail
    // of each key. The budget for decaying voices may vary, but a faster
    // CPU must not give the same strike a different partial spectrum.
    const reserve = engineOptions.reserveVoices;
    if (reserve !== undefined && (!Number.isInteger(reserve) || reserve < 1 || reserve > info.maxSoundingKeys
        || reserve * quality.courseModeBudget > quality.maxDynamicModes))
      throw new RangeError('reserveVoices must fit both the sounding key and mode budgets');
    // An audio thread is served in time and may fill more of it. A Worker needs the rest for its waits.
    const share = inWorklet ? 0.85 : 0.68;
    const measure = () => liveLimit(engine, sampleRate, {
      ...(reserve === undefined ? {} : { least: reserve * quality.courseModeBudget, share }),
      ...(inWorklet ? { measure: coarseLoad } : {}),
    });
    limit = measure();
    // Other programs can only make the engine look slower. An audio thread that
    // came out within a fifth of the floor is measured once more before the page
    // gives up the fuller board. A slower device does not wait for that.
    if (inWorklet && limit.short && reserve !== undefined && limit.idle + reserve * limit.perNote < 1.2 * share) {
      const again = measure();
      if (!again.short || again.modes > limit.modes) limit = again;
    }
    limit.thread = inWorklet;
    if (!engine.setQuality(quality.courseModeBudget, quality.partialBandHz, limit.modes)) throw new Error('the note limit was refused');
    quality.maxDynamicModes = limit.modes;
    Object.assign(info, quality);
  }
  const xy = engine.boardSurfaceXY();
  const shapes = engine.boardSurfaceShapes();
  const modeHz = engine.boardModeHz();
  const keyGeometry = engine.keyGeometry();
  sinkPort = port || null;
  if (sinkPort) {
    sinkPort.onmessage = onSinkMessage;
    if (sinkPort.start) sinkPort.start();
  }
  post({ type: 'ready', info, board: { xy, shapes, modeHz }, keyGeometry, initMs: Date.now() - startedAt, limit },
    [xy.buffer, shapes.buffer, modeHz.buffer, keyGeometry.buffer]);
  // Prime the FIFO with one buffer of the whole target (silence computed by
  // the engine itself), so playback never starts on an empty queue.
  if (sinkPort) {
    const prime = Math.min(8192, Math.ceil(targetFrames / CHUNK) * CHUNK);
    const channels = renderBlock(prime);
    sinkPort.postMessage({ type: 'audio', channels }, [channels[0].buffer]);
    sentTotal += prime;
    rendered += prime;
  }
  // The sink's level reports drive the pump; this slow timer only covers a
  // suspended or not-yet-started audio clock. No busy spin.
  // In a worklet every quantum of the silent context does the same.
  if (!inWorklet) timer = setInterval(pump, 8);
  pump();
}

self.onmessage = (event) => {
  const message = event.data;
  if (!message || typeof message !== 'object') return;
  try {
    if (message.type === 'init') {
      start(message).catch((error) => fail(error, { command: 'init' }));
    } else if (message.type === 'adopt') {
      adopt(message);
    } else if (message.type === 'cmd') {
      command(message);
    }
  } catch (error) {
    fail(error, { id: message.id, command: message.name });
  }
};

export { pump };
