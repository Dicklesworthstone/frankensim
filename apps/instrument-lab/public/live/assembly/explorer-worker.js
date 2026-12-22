// No-audio transport for the generic assembly explorer. Native fs-runtime
// owns admission, stepping, input latching, probes, ledger and checkpoint reset.
// The page requests one bounded batch at a time; this worker has no run timer.

import { AssemblyRuntimeSession, parseRuntimeRefusal } from './assemblyRuntime.mjs';

let session = null;
let loading = false;
let disposed = false;
let generation = 0;
let runtimeModule = null;

function refusal(code, stage, message) {
  return Object.assign(new Error(message), { code, stage });
}

function errorInfo(error, stage) {
  if (typeof error?.code === 'string') {
    return { code: error.code, stage: error.stage ?? stage, message: String(error.message ?? error) };
  }
  const parsed = parseRuntimeRefusal(error);
  return { ...parsed, stage: parsed.stage === 'runtime' ? stage : parsed.stage };
}

function state(runtime, trace) {
  return {
    ...(trace?.length ? { trace } : {}),
    timeS: runtime.timeS(),
    steps: runtime.steps().toString(),
    halted: runtime.isHalted(),
    // Never transfer the adapter's reusable native snapshot buffer.
    probes: runtime.readRawProbes().slice(),
    ledger: runtime.ledger(),
  };
}

function reply(id, result) {
  const snapshot = result?.state ?? result;
  const transfer = snapshot?.probes instanceof Float64Array ? [snapshot.probes.buffer] : [];
  self.postMessage({ id, ok: true, result }, transfer);
}

function reject(id, error, stage, includeState = true, trace) {
  if (disposed) return;
  let accepted;
  if (includeState && session) {
    try { accepted = state(session, trace); } catch { /* Keep the original refusal. */ }
  }
  self.postMessage(
    { id, ok: false, error: errorInfo(error, stage), ...(accepted ? { state: accepted } : {}) },
    accepted ? [accepted.probes.buffer] : [],
  );
}

function engine() {
  // wasm-bindgen glue owns one module-global memory. Initialize it once so a
  // replacement assembly cannot invalidate pointers held by the previous one.
  if (!runtimeModule) {
    runtimeModule = (async () => {
      try {
        const module = await import('./fs_runtime_wasm.js');
        await module.default();
        return module.WasmRuntime;
      } catch (error) {
        runtimeModule = null;
        throw refusal('wasm_load', 'load', 'could not load fs-runtime-wasm: ' + String(error?.message ?? error));
      }
    })();
  }
  return runtimeModule;
}

function validateInit(message) {
  if (!(message.assembly instanceof Uint8Array)) {
    throw refusal('invalid-assembly', 'load', 'assembly must be a Uint8Array of .fsim source');
  }
  if (!Array.isArray(message.packs) || message.packs.length > 128 ||
      message.packs.some((pack) => !(pack instanceof Uint8Array))) {
    throw refusal('invalid-packs', 'load', 'packs must contain at most 128 Uint8Array material/interface packs');
  }
  const options = message.options === undefined ? {} : message.options;
  if (!options || typeof options !== 'object' || Array.isArray(options)) {
    throw refusal('invalid-options', 'load', 'options must be an object');
  }
  if (options.precision !== undefined && !['f64', 'f32', 'mixed'].includes(options.precision)) {
    throw refusal('invalid-precision', 'load', 'precision must be f64, f32 or mixed');
  }
  if (options.rungIndex !== undefined &&
      (!Number.isInteger(options.rungIndex) || options.rungIndex < 0 || options.rungIndex > 0xffffffff)) {
    throw refusal('invalid-rung', 'load', 'rungIndex must be an unsigned 32-bit integer');
  }
  if (options.seedOverride !== undefined) {
    const seed = options.seedOverride;
    const validNumber = typeof seed === 'number' && Number.isSafeInteger(seed) && seed >= 0;
    const validBigInt = typeof seed === 'bigint' && seed >= 0n && seed <= 0xffffffffffffffffn;
    if (!validNumber && !validBigInt) {
      throw refusal('invalid-seed', 'load', 'seedOverride must be a nonnegative safe integer or unsigned 64-bit bigint');
    }
  }
  return options;
}

async function initialize(message) {
  const current = ++generation;
  loading = true;
  let candidate = null;
  try {
    const options = validateInit(message);
    const Runtime = await engine();
    if (disposed) return;
    if (current !== generation) {
      reject(message.id, refusal('superseded', 'load', 'a newer assembly load replaced this request'), 'load', false);
      return;
    }
    candidate = AssemblyRuntimeSession.load(Runtime, message.assembly, message.packs, options);
    const result = {
      inputs: candidate.inputs,
      descriptor: candidate.descriptor,
      clocks: candidate.descriptor.probes.map(p => candidate.microphoneClock(p.name)),
      precision: candidate.precision(),
      chosenRungs: candidate.chosenRungs(),
      state: state(candidate),
    };
    const previous = session;
    session = candidate;
    candidate = null;
    loading = false;
    previous?.dispose();
    reply(message.id, result);
  } catch (error) {
    candidate?.dispose();
    if (disposed) return;
    if (current !== generation) {
      reject(message.id, refusal('superseded', 'load', 'a newer assembly load replaced this request'), 'load', false);
      return;
    }
    loading = false;
    reject(message.id, error, 'load');
  }
}

async function handle(message) {
  if (disposed) return;
  if (!message || typeof message !== 'object') {
    reject(undefined, refusal('invalid-message', 'request', 'request must be an object'), 'request', false);
    return;
  }
  if (message.type === 'init') return initialize(message);
  if (message.type === 'dispose') {
    disposed = true;
    generation += 1;
    session?.dispose();
    session = null;
    reply(message.id, { disposed: true });
    self.close();
    return;
  }
  const stage = message.type === 'setInput' ? 'input' : message.type === 'reset' ? 'restore' : 'step';
  const trace = [];
  try {
    if (!session || loading) throw refusal('not-ready', stage, 'wait for assembly initialization');
    switch (message.type) {
      case 'step': {
        if (typeof message.dtS !== 'number' || !Number.isFinite(message.dtS) || message.dtS <= 0) {
          throw refusal('invalid-dt', 'step', 'dtS must be finite and positive');
        }
        const count = message.count ?? 1;
        if (!Number.isInteger(count) || count < 1 || count > 128) {
          throw refusal('invalid-step-count', 'step', 'count must be an integer in 1..128');
        }
        const offsets = message.traceOffsets ?? [];
        if (!Array.isArray(offsets) || offsets.length > 8 ||
            offsets.some(i => !Number.isInteger(i) || i < 0 || i >= session.descriptor.total_len)) {
          throw refusal('invalid-trace', 'step', 'select up to eight declared probe components');
        }
        for (let i = 0; i < count; i += 1) {
          session.step(message.dtS);
          if (offsets.length) {
            // Preserve the actual time and values even if a later step refuses.
            const raw = session.readRawProbes();
            trace.push([session.timeS(), ...offsets.map(i => raw[i])]);
          }
        }
        break;
      }
      case 'setInput':
        session.setInput(message.name, message.value);
        break;
      case 'reset':
        session.retrigger();
        break;
      default:
        throw refusal('unknown-command', 'request', 'unknown request type "' + String(message.type) + '"');
    }
    reply(message.id, state(session, trace));
  } catch (error) {
    // A failed batch can still contain accepted native steps. Return that exact
    // endpoint and original refusal instead of rolling it back or inventing time.
    reject(message.id, error, stage, true, trace);
  }
}

self.onmessage = (event) => handle(event.data);
