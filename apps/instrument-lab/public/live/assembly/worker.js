// Generic .fsim assembly worker for AssemblyDrumClient.
// All physics, microphones, input admission and checkpoints belong to
// fs-runtime-wasm. This worker only loads assets, paces the shared audio sink,
// selects pressure channels and publishes the runtime's own probes and ledger.
//
// init: { sampleRate, port, assemblyUrl?, packUrls?, precision?, rungIndex?,
//         seedOverride?, batterProbe?, resonantProbe?, fullScalePa?, monitor?,
//         substeps?, targetMs?, adaptiveTarget?, snapshotHz?, autoStrike? }
// cmd:  { id?, name: 'strike'|'reset'|'setInput'|'setMonitor'|'dispose', args? }
// Replies follow src/live/assemblyDrumClient.ts. Reset rewinds and waits silently;
// strike replays the initial assembly with the currently selected input values.

import { AssemblyRuntimeSession, DRUM_STRIKE_ASSETS } from './assemblyRuntime.mjs';

const RATE = DRUM_STRIKE_ASSETS.sampleRateHz;
const CHUNK = 128;
const MAX_EXTRAPOLATED_FRAMES = 512;
const MONITORS = ['batter', 'resonant', 'split', 'sum'];

let phase = 'new';
let session = null;
let sinkPort = null;
let timer = null;
let playing = false;
let monitor = 'batter';
let batterProbe = DRUM_STRIKE_ASSETS.batterProbe;
let resonantProbe = DRUM_STRIKE_ASSETS.resonantProbe;
let substeps = 1;
let fullScalePa = DRUM_STRIKE_ASSETS.fullScalePa;
let targetFrames = Math.round(0.012 * RATE);
let adaptiveTarget = true;
let snapshotIntervalMs = 1000 / 30;
let epoch = 0;
let sentTotal = 0;
let rendered = 0;
let level = { queuedFrames: 0, receivedFrames: 0, playedFrames: 0, underruns: 0, underrunFrames: 0, at: null };
let targetRaises = 0;
let underrunsAtLastStats = 0;
let lastSnapshotAt = -Infinity;
let lastStatsAt = -Infinity;
let windowWallMs = 0;
let windowAudioMs = 0;
let worstChunkMs = 0;
let peakPa = [0, 0];
let halted = null;
const selectedInputs = new Map();

const post = (message) => self.postMessage(message);
const refusal = (code, message) => Object.assign(new Error(message), { code });

function fail(error, extra = {}) {
  if (phase === 'disposed') return;
  post({
    type: 'error',
    code: String(error?.code ?? 'worker_error'),
    message: String(error?.message ?? error),
    ...(error?.stage ? { stage: String(error.stage) } : {}),
    ...extra,
  });
}

function checkMonitor(value) {
  if (!MONITORS.includes(value)) {
    throw refusal('bad_parameter', 'monitor must be batter, resonant, split or sum');
  }
  return value;
}

function assetUrl(value, fallback, label) {
  const url = value ?? fallback;
  if (typeof url !== 'string' || url.length === 0) {
    throw refusal('bad_parameter', label + ' must be a non-empty URL');
  }
  return url;
}

async function fetchBytes(url) {
  let response;
  try {
    response = await fetch(url);
  } catch (error) {
    throw refusal('asset_load', 'could not fetch ' + url + ': ' + String(error?.message ?? error));
  }
  if (!response.ok) {
    throw refusal('asset_load', 'could not fetch ' + url + ' (HTTP ' + response.status + ')');
  }
  try {
    return new Uint8Array(await response.arrayBuffer());
  } catch (error) {
    throw refusal('asset_load', 'could not read ' + url + ': ' + String(error?.message ?? error));
  }
}

async function loadRuntime() {
  try {
    const module = await import('./fs_runtime_wasm.js');
    await module.default();
    return module.WasmRuntime;
  } catch (error) {
    throw refusal('wasm_load', 'could not load fs-runtime-wasm: ' + String(error?.message ?? error));
  }
}

function estimateQueue(now) {
  const inFlight = Math.max(0, sentTotal - level.receivedFrames);
  // A suspended AudioContext stops reporting. Extrapolate only a bounded
  // distance, then stop computing until its playback clock starts again.
  const sinceReport = level.at === null ? 0 : Math.max(0, ((now - level.at) * RATE) / 1000);
  return Math.max(0, level.queuedFrames + inFlight - Math.min(sinceReport, MAX_EXTRAPOLATED_FRAMES));
}

function restartStream() {
  epoch += 1;
  sinkPort.postMessage({ type: 'flush', epoch, primeFrames: Math.max(0, targetFrames - CHUNK) });
  level = { queuedFrames: 0, receivedFrames: sentTotal, playedFrames: 0, underruns: 0, underrunFrames: 0, at: null };
  rendered = 0;
  peakPa = [0, 0];
  halted = null;
  underrunsAtLastStats = 0;
  windowWallMs = 0;
  windowAudioMs = 0;
  worstChunkMs = 0;
  lastSnapshotAt = -Infinity;
  lastStatsAt = -Infinity;
}

function halt(error) {
  playing = false;
  if (halted) return;
  halted = {
    code: String(error?.code ?? 'runtime_error'),
    stage: String(error?.stage ?? 'render'),
    message: String(error?.message ?? error),
  };
  fail(halted);
}

function renderChunk() {
  const first = new Float32Array(CHUNK);
  const second = new Float32Array(CHUNK);
  const start = performance.now();
  const result = session.renderDualProbeBlock(
    batterProbe, resonantProbe, 1 / (RATE * substeps), first, second, fullScalePa, substeps,
  );
  const elapsed = performance.now() - start;
  windowWallMs += elapsed;
  windowAudioMs += (result.frames * 1000) / RATE;
  worstChunkMs = Math.max(worstChunkMs, elapsed);
  peakPa[0] = Math.max(peakPa[0], result.peakFirst);
  peakPa[1] = Math.max(peakPa[1], result.peakSecond);

  let channels;
  if (monitor === 'split') channels = [first, second];
  else if (monitor === 'resonant') channels = [second];
  else if (monitor === 'sum') {
    // Declared electrical sum with unit gains; no limiter or resampling.
    for (let i = 0; i < CHUNK; i += 1) first[i] += second[i];
    channels = [first];
  } else channels = [first];

  // Finite native f64 pressure can still overflow a Float32 output or its
  // electrical sum. Refuse the block before handing non-finite samples to audio.
  if (channels.some((channel) => channel.some((value) => !Number.isFinite(value)))) {
    for (const channel of channels) channel.fill(0);
    halt(refusal('non-finite-audio', 'pressure normalization or channel sum exceeded finite Float32 audio'));
  } else if (result.refusal) {
    halt(result.refusal);
  }
  sinkPort.postMessage({ type: 'audio', channels }, channels.map((channel) => channel.buffer));
  sentTotal += CHUNK;
  rendered += result.frames;
}

function publishSnapshot(now) {
  const named = session.readNamedProbes();
  const probes = Object.fromEntries(Object.entries(named).map(
    ([name, value]) => [name, typeof value === 'number' ? value : Array.from(value)],
  ));
  post({
    type: 'snapshot', timeS: session.timeS(), steps: Number(session.steps()),
    probes, ledger: session.ledger(), peakPa: [...peakPa], renderedFrames: rendered,
    aheadMs: (estimateQueue(now) * 1000) / RATE,
  });
  peakPa = [0, 0];
}

function publishStats(now) {
  if (playing && adaptiveTarget && level.underruns > underrunsAtLastStats && targetFrames < 0.04 * RATE) {
    targetFrames = Math.min(Math.round(0.04 * RATE), targetFrames + Math.round(0.004 * RATE));
    targetRaises += 1;
  }
  underrunsAtLastStats = level.underruns;
  post({
    type: 'stats', realtimeFactor: windowWallMs > 0 ? windowAudioMs / windowWallMs : null,
    worstChunkMs, queuedMs: (estimateQueue(now) * 1000) / RATE,
    targetMs: (targetFrames * 1000) / RATE, targetRaises,
    underruns: level.underruns, underrunFrames: level.underrunFrames,
    renderedFrames: rendered, playedFrames: level.playedFrames, monitor, halted,
  });
  windowWallMs = 0;
  windowAudioMs = 0;
  worstChunkMs = 0;
}

function pump() {
  if (phase !== 'ready') return;
  let now = performance.now();
  let queue = estimateQueue(now);
  // Bound work even when the native solve is slower than realtime. The sink
  // reports the resulting underruns; commands can run between these turns.
  let budget = Math.min(8, Math.ceil(targetFrames / CHUNK) + 2);
  try {
    while (playing && queue < targetFrames && budget-- > 0) {
      renderChunk();
      queue += CHUNK;
    }
    now = performance.now();
    if (now - lastSnapshotAt >= snapshotIntervalMs) {
      lastSnapshotAt = now;
      publishSnapshot(now);
    }
    if (now - lastStatsAt >= 250) {
      lastStatsAt = now;
      publishStats(now);
    }
  } catch (error) {
    halt(error);
  }
}

function onSinkMessage(event) {
  const message = event.data;
  if (phase !== 'ready' || message?.type !== 'level' || message.epoch < epoch) return;
  epoch = message.epoch;
  level = { ...message, at: performance.now() };
  pump();
}

async function start(message) {
  if (phase !== 'new') throw refusal('already_initialized', 'the assembly worker has already been initialized');
  phase = 'loading';
  sinkPort = message.port;
  if (!sinkPort || typeof sinkPort.postMessage !== 'function') {
    throw refusal('bad_parameter', 'init requires an audio sink MessagePort');
  }
  if (message.sampleRate !== RATE) {
    throw refusal('sample_rate', 'the assembly audio clock requires ' + RATE + ' Hz (got ' + message.sampleRate + '); no resampling is applied');
  }
  monitor = checkMonitor(message.monitor ?? 'batter');
  substeps = AssemblyRuntimeSession.microphoneSubsteps(message.substeps ?? 1);
  batterProbe = message.batterProbe ?? DRUM_STRIKE_ASSETS.batterProbe;
  resonantProbe = message.resonantProbe ?? DRUM_STRIKE_ASSETS.resonantProbe;
  fullScalePa = message.fullScalePa ?? DRUM_STRIKE_ASSETS.fullScalePa;
  if (!Number.isFinite(fullScalePa) || fullScalePa <= 0 || !Number.isFinite(1 / fullScalePa)) {
    throw refusal('bad_parameter', 'fullScalePa must be finite and positive with a finite reciprocal');
  }
  if (message.targetMs !== undefined) {
    if (!Number.isFinite(message.targetMs) || message.targetMs < 3 || message.targetMs > 500) {
      throw refusal('bad_parameter', 'targetMs must lie in 3..500');
    }
    targetFrames = Math.round((message.targetMs * RATE) / 1000);
  }
  if (message.snapshotHz !== undefined) {
    if (!Number.isFinite(message.snapshotHz) || message.snapshotHz <= 0 || message.snapshotHz > 240) {
      throw refusal('bad_parameter', 'snapshotHz must lie in (0, 240]');
    }
    snapshotIntervalMs = 1000 / message.snapshotHz;
  }
  adaptiveTarget = message.adaptiveTarget !== false;
  const assemblyUrl = assetUrl(message.assemblyUrl, './drum_strike.fsim', 'assemblyUrl');
  const packUrls = message.packUrls ?? DRUM_STRIKE_ASSETS.packs.map((path) => './' + path.split('/').pop());
  if (!Array.isArray(packUrls) || packUrls.length > 128) {
    throw refusal('bad_parameter', 'packUrls must be an array of at most 128 material pack URLs');
  }
  for (const url of packUrls) assetUrl(url, undefined, 'pack URL');
  const [Runtime, assemblyBytes, packs] = await Promise.all([
    loadRuntime(), fetchBytes(assemblyUrl), Promise.all(packUrls.map(fetchBytes)),
  ]);
  if (phase === 'disposed') return;

  const buildStart = performance.now();
  const candidate = AssemblyRuntimeSession.load(Runtime, assemblyBytes, packs, {
    precision: message.precision, rungIndex: message.rungIndex, seedOverride: message.seedOverride,
  });
  try {
    let stride = message.substeps;
    for (const name of [batterProbe, resonantProbe]) {
      const probe = candidate.probe(name);
      if (probe.kind !== 'microphone' || (probe.len ?? 1) !== 1 || probe.unit !== 'Pa') {
        throw refusal('invalid-audio-probe', 'audio probe "' + name + '" must be a scalar microphone in Pa');
      }
      const clock = candidate.microphoneClock(name);
      if (!clock) continue;
      stride ??= clock.substeps;
      if (clock.sampleRateHz !== RATE || stride !== clock.substeps) {
        throw refusal('microphone-clock-mismatch', 'probe "' + name + '" requires ' +
          clock.sampleRateHz + ' Hz and ' + clock.substeps + ' mechanical steps per frame');
      }
    }
    substeps = stride ?? substeps;
    // This client's strike/reset contract requires reusable native checkpoints.
    candidate.retrigger();
    session = candidate;
    const ready = {
      type: 'ready', assemblyUrl, precision: session.precision(),
      chosenRungs: session.chosenRungs(), inputs: session.inputs, descriptor: session.descriptor,
      sampleRateHz: RATE, substeps, fullScalePa, batterProbe, resonantProbe, monitor,
      buildMs: performance.now() - buildStart,
    };
    phase = 'ready';
    playing = message.autoStrike !== false;
    sinkPort.onmessage = onSinkMessage;
    restartStream();
    post(ready);
    timer = setInterval(pump, 4);
    pump();
  } catch (error) {
    candidate.dispose();
    session = null;
    throw error;
  }
}

function dispose(message) {
  if (phase !== 'disposed') {
    phase = 'disposed';
    playing = false;
    if (timer !== null) clearInterval(timer);
    timer = null;
    if (sinkPort) {
      sinkPort.onmessage = null;
      sinkPort.postMessage({ type: 'flush' });
      sinkPort.close?.();
    }
    session?.dispose();
    session = null;
    selectedInputs.clear();
    post({ type: 'done', id: message.id, name: 'dispose' });
    self.close();
  }
}

function command(message) {
  const { id, name } = message;
  if (name === 'dispose') return dispose(message);
  if (phase !== 'ready') throw refusal('not_ready', 'the assembly runtime is not initialized');
  const args = message.args ?? {};
  switch (name) {
    case 'strike':
      session.retrigger();
      for (const [input, value] of selectedInputs) session.setInput(input, value);
      restartStream();
      playing = true;
      post({ type: 'strike', id, outcome: 'retriggered' });
      pump();
      return;
    case 'reset':
      session.retrigger();
      selectedInputs.clear();
      playing = false;
      restartStream();
      break;
    case 'setInput':
      session.setInput(args.name, args.value);
      selectedInputs.set(args.name, args.value);
      break;
    case 'setMonitor':
      monitor = checkMonitor(args.mode);
      break;
    default:
      throw refusal('unknown_command', 'unknown command "' + name + '"');
  }
  post({ type: 'done', id, name });
  pump();
}

self.onmessage = (event) => {
  const message = event.data;
  if (!message || typeof message !== 'object' || phase === 'disposed') return;
  if (message.type === 'init') {
    if (phase !== 'new') {
      fail(refusal('already_initialized', 'the assembly worker has already been initialized'), { command: 'init' });
      return;
    }
    return start(message).catch((error) => {
      if (phase === 'loading') phase = 'failed';
      fail(error, { command: 'init' });
    });
  }
  if (message.type === 'cmd') {
    try {
      command(message);
    } catch (error) {
      fail(error, { id: message.id, command: message.name });
    }
  }
};
