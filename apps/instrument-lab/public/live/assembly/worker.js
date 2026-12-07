// Generic assembly runtime Worker (ES module Worker, bead 3gc12.11.9).
//
// Runs any admitted FrankenSim `.fsim` assembly through the generic
// `fs-runtime-wasm` (`WasmRuntime`) binding with ZERO instrument-specific
// engine crate and ZERO hard-coded snapshot offsets: every input and probe
// offset is discovered dynamically from `inputs()` and `probes()`.
//
// Streams Float32 audio directly to the shared `fs-live-sink` AudioWorklet
// using the exact same MessagePort protocol as `/live/drum/worker.js`.
//
// Main thread -> worker:
//   { type: 'init', sampleRate, port, assemblyUrl?, packUrls?, precision?,
//     rungIndex?, seedOverride?, batterProbe?, resonantProbe?, fullScalePa?,
//     monitor?, targetMs?, adaptiveTarget?, snapshotHz?, autoStrike? }
//   { type: 'cmd', id?, name, args? }
//     names: strike | reset | setInput | setMonitor | setTargetMs | setSnapshotHz | info | dispose
//
// Worker -> main thread:
//   { type: 'ready', assemblyUrl, precision, chosenRungs, inputs, descriptor,
//     sampleRateHz, fullScalePa, batterProbe, resonantProbe, monitor, buildMs }
//   { type: 'snapshot', timeS, steps, probes, ledger, peakPa, renderedFrames, aheadMs }
//   { type: 'stats', realtimeFactor, worstChunkMs, queuedMs, targetMs, targetRaises,
//     underruns, underrunFrames, renderedFrames, playedFrames, monitor, halted }
//   { type: 'strike', id?, outcome: 'retriggered' }
//   { type: 'done', id, name }
//   { type: 'error', id?, command?, code, message }

const OUTPUT_RATE = 48_000;
const CHUNK = 128;
const MAX_EXTRAPOLATED_FRAMES = 512;

const DEFAULT_ASSEMBLY_URL = './drum_strike.fsim';
const DEFAULT_PACK_URLS = [
  './head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk',
  './stick-hickory-shagbark-fpl-gtr282.fsmatpk',
  './nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk',
];

let wasmModule = null;
let rt = null;
let initialCheckpoint = null;
let descriptor = null;
let inputs = [];
let probeByName = new Map();
let stagedInputs = new Map();
let snapBuf = null;
let sinkPort = null;
let sampleRate = OUTPUT_RATE;
let dtS = 1 / OUTPUT_RATE;
let fullScalePa = 50;
let batterProbeName = 'mb';
let resonantProbeName = 'mr';
let assemblyUrl = DEFAULT_ASSEMBLY_URL;
let monitor = 'batter';
let armed = false;

let targetFrames = Math.round(0.012 * OUTPUT_RATE);
let adaptiveTarget = true;
let targetRaises = 0;
let underrunsAtLastStats = 0;
let snapshotIntervalMs = 1000 / 30;
let timer = 0;
let sentTotal = 0;
let rendered = 0;
let level = { queuedFrames: 0, receivedFrames: 0, playedFrames: 0, underruns: 0, underrunFrames: 0, at: 0 };
let epoch = 0;
let lastSnapshotAt = 0;
let lastStatsAt = 0;
let windowWallMs = 0;
let windowAudioMs = 0;
let worstChunkMs = 0;
let peakSinceSnapshot = [0, 0];
let halted = null;

const post = (message, transfer) => self.postMessage(message, transfer ?? []);

function parseRefusal(raw) {
  const text = raw instanceof Error ? raw.message : String(raw ?? '');
  try {
    const parsed = JSON.parse(text);
    if (parsed && typeof parsed === 'object' && typeof parsed.code === 'string') {
      return {
        code: parsed.code,
        stage: typeof parsed.stage === 'string' ? parsed.stage : 'runtime',
        message: typeof parsed.message === 'string' ? parsed.message : text,
      };
    }
  } catch {
    // plain text error
  }
  return { code: 'worker_error', stage: 'runtime', message: text };
}

function fail(error, extra = {}) {
  const r = error && typeof error.code === 'string'
    ? { code: error.code, message: error.message ?? String(error) }
    : parseRefusal(error);
  post({ type: 'error', code: r.code, message: r.message, ...extra });
}

function framePacks(packs) {
  const lengths = new Uint32Array(packs.length);
  let total = 0;
  for (let i = 0; i < packs.length; i += 1) {
    lengths[i] = packs[i].byteLength;
    total += packs[i].byteLength;
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (let i = 0; i < packs.length; i += 1) {
    bytes.set(packs[i], offset);
    offset += packs[i].byteLength;
  }
  return { bytes, lengths };
}

async function fetchBytes(url) {
  const resolved = new URL(url, import.meta.url);
  const resp = await fetch(resolved);
  if (!resp.ok) {
    throw Object.assign(new Error(`failed to fetch ${url}: HTTP ${resp.status}`), { code: 'asset_fetch' });
  }
  return new Uint8Array(await resp.arrayBuffer());
}

async function loadWasm() {
  if (wasmModule) return wasmModule;
  const mod = await import('./fs_runtime_wasm.js');
  if (typeof mod.default === 'function') {
    await mod.default();
  }
  wasmModule = mod;
  return mod;
}

function estimateQueue(now) {
  const inFlight = sentTotal - level.receivedFrames;
  const sinceReport = level.at > 0 ? ((now - level.at) * sampleRate) / 1000 : 0;
  const consumed = Math.min(sinceReport, MAX_EXTRAPOLATED_FRAMES);
  return Math.max(0, level.queuedFrames + inFlight - consumed);
}

function restartStream() {
  epoch += 1;
  sinkPort.postMessage({ type: 'flush', epoch, primeFrames: Math.max(0, targetFrames - CHUNK) });
  level = { queuedFrames: 0, receivedFrames: sentTotal, playedFrames: 0, underruns: 0, underrunFrames: 0, at: 0 };
  rendered = 0;
  underrunsAtLastStats = 0;
  halted = null;
  peakSinceSnapshot = [0, 0];
  windowWallMs = 0;
  windowAudioMs = 0;
  worstChunkMs = 0;
}

function readNamedProbes() {
  rt.read_probes(snapBuf);
  const named = {};
  for (const p of descriptor.probes) {
    const len = p.len ?? 1;
    named[p.name] = len === 1 ? snapBuf[p.offset] : Array.from(snapBuf.subarray(p.offset, p.offset + len));
  }
  return named;
}

function emitSnapshot(now = performance.now()) {
  if (!rt) return;
  lastSnapshotAt = now;
  const probes = readNamedProbes();
  const ledger = JSON.parse(rt.ledger());
  const peakPa = [peakSinceSnapshot[0], peakSinceSnapshot[1]];
  peakSinceSnapshot = [0, 0];
  post({
    type: 'snapshot',
    timeS: rt.time_s(),
    steps: Number(rt.steps()),
    probes,
    ledger,
    peakPa,
    renderedFrames: rendered,
    aheadMs: (estimateQueue(now) * 1000) / sampleRate,
  });
}

function renderChunk() {
  const batter = new Float32Array(CHUNK);
  const resonant = new Float32Array(CHUNK);
  let steppedFrames = 0;
  let elapsed = 0;

  if (armed && !halted) {
    const pb = probeByName.get(batterProbeName);
    const pr = probeByName.get(resonantProbeName);
    const inv = 1 / fullScalePa;
    const t0 = performance.now();

    if (monitor === 'batter' && pb) {
      const produced = rt.render_f32(pb.index, dtS, 1, batter);
      steppedFrames = produced;
      for (let i = 0; i < produced; i += 1) {
        const pa = Math.abs(batter[i]);
        if (pa > peakSinceSnapshot[0]) peakSinceSnapshot[0] = pa;
        batter[i] *= inv;
      }
      const refRaw = rt.take_refusal();
      if (refRaw) {
        halted = parseRefusal(refRaw);
        post({ type: 'error', code: halted.code, message: `${halted.message} (runtime halted; send strike or reset)` });
      } else if (rt.is_halted()) {
        halted = { code: 'halted', stage: 'render', message: 'runtime halted' };
      }
    } else if (monitor === 'resonant' && pr) {
      const produced = rt.render_f32(pr.index, dtS, 1, resonant);
      steppedFrames = produced;
      for (let i = 0; i < produced; i += 1) {
        const pa = Math.abs(resonant[i]);
        if (pa > peakSinceSnapshot[1]) peakSinceSnapshot[1] = pa;
        resonant[i] *= inv;
      }
      const refRaw = rt.take_refusal();
      if (refRaw) {
        halted = parseRefusal(refRaw);
        post({ type: 'error', code: halted.code, message: `${halted.message} (runtime halted; send strike or reset)` });
      } else if (rt.is_halted()) {
        halted = { code: 'halted', stage: 'render', message: 'runtime halted' };
      }
    } else if (pb && pr) {
      for (let i = 0; i < CHUNK; i += 1) {
        try {
          rt.step(dtS);
          rt.read_probes(snapBuf);
        } catch (err) {
          const refRaw = rt.take_refusal();
          halted = refRaw ? parseRefusal(refRaw) : parseRefusal(err);
          post({ type: 'error', code: halted.code, message: `${halted.message} (runtime halted; send strike or reset)` });
          break;
        }
        const vb = snapBuf[pb.offset];
        const vr = snapBuf[pr.offset];
        if (!Number.isFinite(vb) || !Number.isFinite(vr)) {
          halted = {
            code: 'non-finite-probe',
            stage: 'render',
            message: `non-finite microphone probe sample (batter=${String(vb)}, resonant=${String(vr)})`,
          };
          post({ type: 'error', code: halted.code, message: `${halted.message} (runtime halted; send strike or reset)` });
          break;
        }
        steppedFrames += 1;
        if (Math.abs(vb) > peakSinceSnapshot[0]) peakSinceSnapshot[0] = Math.abs(vb);
        if (Math.abs(vr) > peakSinceSnapshot[1]) peakSinceSnapshot[1] = Math.abs(vr);
        batter[i] = Math.fround(vb * inv);
        resonant[i] = Math.fround(vr * inv);
      }
    }
    elapsed = performance.now() - t0;
  }

  if (steppedFrames > 0) {
    windowWallMs += elapsed;
    windowAudioMs += (steppedFrames * 1000) / sampleRate;
    if (elapsed > worstChunkMs) worstChunkMs = elapsed;
  }

  let channels;
  if (monitor === 'split') {
    channels = [batter, resonant];
  } else if (monitor === 'resonant') {
    channels = [resonant];
  } else if (monitor === 'sum') {
    for (let i = 0; i < CHUNK; i += 1) batter[i] += resonant[i];
    channels = [batter];
  } else {
    channels = [batter];
  }
  sinkPort.postMessage({ type: 'audio', channels }, channels.map((c) => c.buffer));
  sentTotal += CHUNK;
  rendered += CHUNK;
}

function pump() {
  if (!rt || !sinkPort) return;
  let now = performance.now();
  let queue = estimateQueue(now);
  let budget = Math.ceil(targetFrames / CHUNK) + 2;
  while (queue < targetFrames && budget-- > 0) {
    renderChunk();
    queue += CHUNK;
  }
  now = performance.now();
  if (now - lastSnapshotAt >= snapshotIntervalMs) {
    emitSnapshot(now);
  }
  if (now - lastStatsAt >= 250) {
    lastStatsAt = now;
    if (adaptiveTarget && level.underruns > underrunsAtLastStats && targetFrames < 0.04 * OUTPUT_RATE) {
      targetFrames = Math.min(Math.round(0.04 * OUTPUT_RATE), targetFrames + Math.round(0.004 * OUTPUT_RATE));
      targetRaises += 1;
    }
    underrunsAtLastStats = level.underruns;
    post({
      type: 'stats',
      realtimeFactor: windowWallMs > 0 ? windowAudioMs / windowWallMs : null,
      worstChunkMs,
      queuedMs: (estimateQueue(now) * 1000) / sampleRate,
      targetMs: (targetFrames * 1000) / sampleRate,
      targetRaises,
      underruns: level.underruns,
      underrunFrames: level.underrunFrames,
      renderedFrames: rendered,
      playedFrames: level.playedFrames,
      monitor,
      halted,
    });
    windowWallMs = 0;
    windowAudioMs = 0;
    worstChunkMs = 0;
  }
}

function onSinkMessage(event) {
  const message = event.data;
  if (message && message.type === 'level') {
    if (message.epoch < epoch) return;
    epoch = message.epoch;
    level = { ...message, at: performance.now() };
    pump();
  }
}

function publishReady(extra = {}) {
  post({
    type: 'ready',
    assemblyUrl,
    precision: rt.precision(),
    chosenRungs: JSON.parse(rt.chosenRungs()),
    inputs,
    descriptor,
    sampleRateHz: sampleRate,
    fullScalePa,
    batterProbe: batterProbeName,
    resonantProbe: resonantProbeName,
    monitor,
    ...extra,
  });
}

function resetRuntimeState() {
  if (timer) {
    clearInterval(timer);
    timer = 0;
  }
  if (initialCheckpoint && typeof initialCheckpoint.free === 'function') {
    initialCheckpoint.free();
  }
  if (rt && typeof rt.free === 'function') {
    rt.free();
  }
  initialCheckpoint = null;
  rt = null;
  descriptor = null;
  inputs = [];
  probeByName = new Map();
  stagedInputs = new Map();
  snapBuf = null;
  armed = false;
  halted = null;
}

const VALID_MONITORS = new Set(['batter', 'resonant', 'split', 'sum']);

async function start(message) {
  resetRuntimeState();
  sampleRate = message.sampleRate;
  sinkPort = message.port;
  if (sampleRate !== OUTPUT_RATE) {
    throw Object.assign(
      new Error(`the generic assembly runtime renders ${OUTPUT_RATE} Hz; got ${sampleRate} Hz`),
      { code: 'sample_rate' },
    );
  }
  dtS = 1 / sampleRate;
  const nextAssemblyUrl =
    typeof message.assemblyUrl === 'string' && message.assemblyUrl ? message.assemblyUrl : DEFAULT_ASSEMBLY_URL;
  const packUrls = Array.isArray(message.packUrls) ? message.packUrls : DEFAULT_PACK_URLS;
  const nextBatterProbe = typeof message.batterProbe === 'string' && message.batterProbe ? message.batterProbe : 'mb';
  const nextResonantProbe =
    typeof message.resonantProbe === 'string' && message.resonantProbe ? message.resonantProbe : 'mr';
  if (message.fullScalePa !== undefined && (!Number.isFinite(message.fullScalePa) || message.fullScalePa <= 0)) {
    throw Object.assign(new Error('fullScalePa must be finite and positive'), { code: 'bad_parameter' });
  }
  const nextFullScalePa = message.fullScalePa ?? 50;
  const nextMonitor = message.monitor ?? 'batter';
  if (typeof nextMonitor !== 'string' || !VALID_MONITORS.has(nextMonitor)) {
    throw Object.assign(new Error('monitor must be batter, resonant, split or sum'), { code: 'bad_parameter' });
  }
  if (message.targetMs !== undefined && !(Number.isFinite(message.targetMs) && message.targetMs >= 3 && message.targetMs <= 500)) {
    throw Object.assign(new Error('targetMs must lie in 3..500'), { code: 'bad_parameter' });
  }
  if (message.snapshotHz !== undefined && !(Number.isFinite(message.snapshotHz) && message.snapshotHz > 0 && message.snapshotHz <= 240)) {
    throw Object.assign(new Error('snapshotHz must lie in (0, 240]'), { code: 'bad_parameter' });
  }

  const t0 = performance.now();
  const [mod, fsimBytes, ...packBytesList] = await Promise.all([
    loadWasm(),
    fetchBytes(nextAssemblyUrl),
    ...packUrls.map(fetchBytes),
  ]);
  const { bytes, lengths } = framePacks(packBytesList);
  const seed = message.seedOverride === undefined ? undefined : BigInt(message.seedOverride);
  let loadedRt = null;
  let loadedCheckpoint = null;
  try {
    if (message.precision !== undefined || message.rungIndex !== undefined) {
      loadedRt = mod.WasmRuntime.loadWithConfig(
        fsimBytes,
        bytes,
        lengths,
        seed,
        message.precision ?? 'f64',
        message.rungIndex,
      );
    } else {
      loadedRt = mod.WasmRuntime.load(fsimBytes, bytes, lengths, seed);
    }
    const buildMs = performance.now() - t0;

    const loadedDescriptor = JSON.parse(loadedRt.probes());
    const loadedInputs = JSON.parse(loadedRt.inputs());
    const loadedProbeByName = new Map(loadedDescriptor.probes.map((p) => [p.name, p]));
    if (!loadedProbeByName.has(nextBatterProbe)) {
      throw Object.assign(new Error(`assembly does not declare batter probe "${nextBatterProbe}"`), {
        code: 'missing_probe',
      });
    }
    if (nextMonitor !== 'batter' && !loadedProbeByName.has(nextResonantProbe)) {
      throw Object.assign(
        new Error(`monitor "${nextMonitor}" requires resonant probe "${nextResonantProbe}", which this assembly does not declare`),
        { code: 'missing_probe' },
      );
    }
    const loadedSnapBuf = new Float64Array(loadedRt.snapshot_len());
    loadedCheckpoint = loadedRt.checkpoint();

    // Commit module state atomically once every validation and checkpoint succeeds.
    assemblyUrl = nextAssemblyUrl;
    batterProbeName = nextBatterProbe;
    resonantProbeName = nextResonantProbe;
    fullScalePa = nextFullScalePa;
    monitor = nextMonitor;
    if (message.targetMs !== undefined) targetFrames = Math.round((message.targetMs * OUTPUT_RATE) / 1000);
    if (message.adaptiveTarget === false) adaptiveTarget = false;
    if (message.snapshotHz !== undefined) snapshotIntervalMs = 1000 / message.snapshotHz;
    rt = loadedRt;
    initialCheckpoint = loadedCheckpoint;
    descriptor = loadedDescriptor;
    inputs = loadedInputs;
    probeByName = loadedProbeByName;
    snapBuf = loadedSnapBuf;
    armed = message.autoStrike === true;

    sinkPort.onmessage = onSinkMessage;
    restartStream();
    publishReady({ buildMs });
    timer = setInterval(pump, 4);
    pump();
  } catch (error) {
    if (loadedCheckpoint && typeof loadedCheckpoint.free === 'function') loadedCheckpoint.free();
    if (loadedRt && typeof loadedRt.free === 'function') loadedRt.free();
    throw error;
  }
}

function command(message) {
  const { id, name } = message;
  const args = message.args ?? {};
  switch (name) {
    case 'strike': {
      rt.restore(initialCheckpoint);
      for (const [inputName, inputVal] of stagedInputs.entries()) {
        rt.set_input_by_name(inputName, inputVal);
      }
      halted = null;
      armed = true;
      restartStream();
      post({ type: 'strike', id, outcome: 'retriggered' });
      pump();
      break;
    }
    case 'reset': {
      rt.restore(initialCheckpoint);
      stagedInputs.clear();
      halted = null;
      armed = false;
      restartStream();
      emitSnapshot();
      post({ type: 'done', id, name });
      break;
    }
    case 'setInput': {
      if (typeof args.name !== 'string' || args.name.length === 0) {
        throw Object.assign(new Error('input name must be a non-empty string'), { code: 'bad_parameter' });
      }
      const value = Number(args.value);
      if (!Number.isFinite(value)) {
        throw Object.assign(new Error(`input "${args.name}" value must be finite`), { code: 'bad_parameter' });
      }
      rt.set_input_by_name(args.name, value);
      stagedInputs.set(args.name, value);
      post({ type: 'done', id, name });
      break;
    }
    case 'setMonitor': {
      if (typeof args.mode !== 'string' || !VALID_MONITORS.has(args.mode)) {
        throw Object.assign(new Error('monitor must be batter, resonant, split or sum'), { code: 'bad_parameter' });
      }
      if (args.mode !== 'batter' && !probeByName.has(resonantProbeName)) {
        throw Object.assign(
          new Error(`monitor "${args.mode}" requires resonant probe "${resonantProbeName}", which this assembly does not declare`),
          { code: 'missing_probe' },
        );
      }
      monitor = args.mode;
      post({ type: 'done', id, name });
      break;
    }
    case 'setTargetMs': {
      if (!(typeof args.ms === 'number' && Number.isFinite(args.ms) && args.ms >= 3 && args.ms <= 500)) {
        throw Object.assign(new Error('targetMs must lie in 3..500'), { code: 'bad_parameter' });
      }
      targetFrames = Math.round((args.ms * OUTPUT_RATE) / 1000);
      post({ type: 'done', id, name });
      break;
    }
    case 'setSnapshotHz': {
      if (!(typeof args.hz === 'number' && Number.isFinite(args.hz) && args.hz > 0 && args.hz <= 240)) {
        throw Object.assign(new Error('snapshotHz must lie in (0, 240]'), { code: 'bad_parameter' });
      }
      snapshotIntervalMs = 1000 / args.hz;
      post({ type: 'done', id, name });
      break;
    }
    case 'info': {
      publishReady({ id, buildMs: 0 });
      break;
    }
    case 'dispose': {
      if (sinkPort) sinkPort.postMessage({ type: 'flush' });
      resetRuntimeState();
      post({ type: 'done', id, name });
      self.close();
      break;
    }
    default:
      throw Object.assign(new Error(`unknown command "${name}"`), { code: 'unknown_command' });
  }
}

self.onmessage = (event) => {
  const message = event.data;
  if (!message || typeof message !== 'object') return;
  if (message.type === 'init') {
    start(message).catch((error) => fail(error, { command: 'init' }));
  } else if (message.type === 'cmd') {
    if (!rt) {
      fail(Object.assign(new Error('generic assembly runtime is not initialised'), { code: 'not_ready' }), {
        id: message.id,
        command: message.name,
      });
      return;
    }
    try {
      command(message);
    } catch (error) {
      fail(error, { id: message.id, command: message.name });
    }
  }
};
