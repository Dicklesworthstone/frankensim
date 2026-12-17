// Generic `fs-runtime-wasm` assembly session for the card-backed pocket-watch
// escapement (`examples/assemblies/pocket_watch_escapement.fsim`, beads
// frankensim-rc-1109-root-3gc12.11.9 & .13.2).
//
// Zero bespoke watch physics crate and zero hard-coded 176-f64 snapshot offsets:
// every probe slot is discovered dynamically from the assembly's
// `SnapshotDescriptor` (`probes()`).

export const SNAPSHOT_DESCRIPTOR_SCHEMA = 'frankensim.runtime.snapshot_descriptor.v1';
export const WINDOW_LEDGER_SCHEMA = 'frankensim.window_ledger.v1';

/** Tracked repository assets for the card-backed pocket-watch escapement assembly. */
export const POCKET_WATCH_ASSETS = Object.freeze({
  assembly: 'examples/assemblies/pocket_watch_escapement.fsim',
  packs: Object.freeze([
    'examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk',
    'examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk',
    'examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk',
  ]),
  dtS: 0.001,
  horizonS: 10.0,
  turnProbe: 'turn',
  spinProbe: 'spin',
});

/**
 * Concatenate binary material/interface packs into the length-framed buffers
 * expected by `WasmRuntime.load` and `WasmRuntime.loadWithConfig`.
 *
 * @param {readonly Uint8Array[]} packs
 * @returns {{ bytes: Uint8Array, lengths: Uint32Array }}
 */
export function framePacks(packs) {
  if (!Array.isArray(packs)) {
    throw new TypeError('framePacks expects an array of Uint8Array packs');
  }
  const lengths = new Uint32Array(packs.length);
  let total = 0;
  for (let i = 0; i < packs.length; i += 1) {
    const pack = packs[i];
    if (!(pack instanceof Uint8Array)) {
      throw new TypeError(`pack ${i} must be a Uint8Array`);
    }
    lengths[i] = pack.byteLength;
    total += pack.byteLength;
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (let i = 0; i < packs.length; i += 1) {
    bytes.set(packs[i], offset);
    offset += packs[i].byteLength;
  }
  return { bytes, lengths };
}

/**
 * Parse a canonical `RuntimeRefusal` JSON string returned or thrown by `WasmRuntime`.
 *
 * @param {unknown} raw
 * @returns {{ code: string, stage: string, message: string }}
 */
export function parseRuntimeRefusal(raw) {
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
    // Plain text error.
  }
  return { code: 'runtime_error', stage: 'runtime', message: text };
}

export class AssemblyRuntimeError extends Error {
  /**
   * @param {{ code: string, stage: string, message: string }} refusal
   */
  constructor(refusal) {
    super(refusal.message);
    this.name = 'AssemblyRuntimeError';
    this.code = refusal.code;
    this.stage = refusal.stage;
  }
}

/**
 * Extract absolute turning-point peak angles [rad] from a balance-angle series.
 * @param {readonly number[] | Float64Array} turn
 * @returns {number[]}
 */
export function extractTurnPeaks(turn) {
  const peaks = [];
  for (let i = 1; i + 1 < turn.length; i += 1) {
    const prev = turn[i - 1];
    const curr = turn[i];
    const next = turn[i + 1];
    if ((curr > prev && curr >= next) || (curr < prev && curr <= next)) {
      peaks.push(Math.abs(curr));
    }
  }
  return peaks;
}

/**
 * Compute mean emergent tail amplitude [rad] over the last `windowCount` half-cycles.
 * @param {readonly number[]} peaks
 * @param {number} [windowCount=8]
 * @returns {number}
 */
export function measureTailAmplitudeRad(peaks, windowCount = 8) {
  if (!Number.isInteger(windowCount) || windowCount < 1) {
    throw new RangeError(`windowCount must be a positive integer, got ${windowCount}`);
  }
  if (peaks.length < windowCount) {
    throw new RangeError(`need at least ${windowCount} peaks, got ${peaks.length}`);
  }
  let sum = 0;
  for (let i = peaks.length - windowCount; i < peaks.length; i += 1) {
    sum += peaks[i];
  }
  return sum / windowCount;
}

/**
 * Compute emergent tail oscillation frequency [Hz] from upward zero-crossings.
 * @param {readonly number[] | Float64Array} turn
 * @param {number} dtS
 * @param {number} [cycles=8]
 * @returns {number}
 */
export function measureTailFrequencyHz(turn, dtS, cycles = 8) {
  if (!Number.isFinite(dtS) || dtS <= 0) {
    throw new RangeError(`dtS must be finite and positive, got ${dtS}`);
  }
  if (!Number.isInteger(cycles) || cycles < 1) {
    throw new RangeError(`cycles must be a positive integer, got ${cycles}`);
  }
  const zcs = [];
  for (let i = 0; i + 1 < turn.length; i += 1) {
    if (turn[i] <= 0 && turn[i + 1] > 0) {
      zcs.push(i + 1);
    }
  }
  if (zcs.length <= cycles) {
    throw new RangeError(`need more than ${cycles} upward zero-crossings, got ${zcs.length}`);
  }
  const spanSteps = zcs[zcs.length - 1] - zcs[zcs.length - 1 - cycles];
  return cycles / (spanSteps * dtS);
}

/**
 * Closed-form steady-state balance amplitude [rad] and free natural frequency [Hz]
 * for the declared `pocket_watch_escapement.fsim` geometry and card parameters.
 *
 * @param {{ muPallet: number, rhoOilKgM3: number, nuOilM2S: number }} params
 * @returns {{ freeFrequencyHz: number, steadyAmplitudeRad: number }}
 */
export function closedFormEscapementBalance({ muPallet, rhoOilKgM3, nuOilM2S }) {
  if (!Number.isFinite(muPallet) || muPallet < 0) {
    throw new RangeError(`muPallet must be finite and non-negative, got ${muPallet}`);
  }
  if (!Number.isFinite(rhoOilKgM3) || rhoOilKgM3 <= 0) {
    throw new RangeError(`rhoOilKgM3 must be finite and positive, got ${rhoOilKgM3}`);
  }
  if (!Number.isFinite(nuOilM2S) || nuOilM2S <= 0) {
    throw new RangeError(`nuOilM2S must be finite and positive, got ${nuOilM2S}`);
  }
  const inertia = (7800.0 * (0.01 * 0.01 * 0.001) * (0.01 ** 2 + 0.01 ** 2)) / 12.0;
  const kHair = (212.0e9 * 0.0003 * 0.00005 ** 3) / (12.0 * 2.0 * Math.PI * 0.0015 * 12.0);
  const omega0 = Math.sqrt(kHair / inertia);
  const freeFrequencyHz = omega0 / (2.0 * Math.PI);
  const jDisk = 6.0e-6 ** 2 / (2.0 * Math.PI);
  const cTheta = (rhoOilKgM3 * nuOilM2S * jDisk) / 5.0e-6;
  const tanLift = Math.tan(0.45);
  const eta = (1.0 - muPallet * tanLift) / (1.0 + muPallet / tanLift);
  const wNet = 0.5 * 2.5e-5 * (eta * 0.30 - (muPallet + Math.tan(0.15)) * 0.10);
  const steadyAmplitudeRad = wNet > 0 ? Math.sqrt((2.0 * wNet) / (Math.PI * cTheta * omega0)) : 0;
  return { freeFrequencyHz, steadyAmplitudeRad };
}

/**
 * High-level session driving `pocket_watch_escapement.fsim` through `WasmRuntime`
 * with dynamic `SnapshotDescriptor` lookup and reusable `Float64Array` snapshot buffer.
 */
export class PocketWatchAssemblySession {
  /**
   * @param {any} runtime
   */
  constructor(runtime) {
    if (!runtime || typeof runtime.probes !== 'function' || typeof runtime.read_probes !== 'function') {
      throw new TypeError('PocketWatchAssemblySession requires a WasmRuntime instance');
    }
    this._rt = runtime;
    this._disposed = false;

    const descriptor = JSON.parse(runtime.probes());
    if (descriptor.schema !== SNAPSHOT_DESCRIPTOR_SCHEMA) {
      throw new AssemblyRuntimeError({
        code: 'unsupported-descriptor-schema',
        stage: 'load',
        message: `expected ${SNAPSHOT_DESCRIPTOR_SCHEMA}, got ${String(descriptor.schema)}`,
      });
    }
    this.descriptor = descriptor;
    this.inputs = JSON.parse(runtime.inputs());
    this.snapshotLen = runtime.snapshot_len();
    if (typeof descriptor.total_len === 'number' && descriptor.total_len !== this.snapshotLen) {
      throw new AssemblyRuntimeError({
        code: 'descriptor-length-mismatch',
        stage: 'load',
        message: `descriptor total_len (${descriptor.total_len}) != runtime snapshot_len (${this.snapshotLen})`,
      });
    }
    this._snapBuf = new Float64Array(this.snapshotLen);
    this._probesByName = new Map();
    for (const probe of descriptor.probes ?? []) {
      const len = probe.len ?? 1;
      if (
        !Number.isInteger(probe.offset) ||
        probe.offset < 0 ||
        !Number.isInteger(len) ||
        len < 1 ||
        probe.offset + len > this.snapshotLen
      ) {
        throw new AssemblyRuntimeError({
          code: 'invalid-probe-layout',
          stage: 'load',
          message: `probe "${String(probe.name)}" exceeds snapshot_len ${this.snapshotLen}`,
        });
      }
      this._probesByName.set(probe.name, probe);
    }
    this._initialCheckpoint = typeof runtime.checkpoint === 'function' ? runtime.checkpoint() : null;
  }

  /**
   * @param {any} WasmRuntimeClass
   * @param {Uint8Array} fsimBytes
   * @param {readonly Uint8Array[]} packs
   * @param {{ seedOverride?: bigint | number, precision?: 'f64' | 'f32' | 'mixed', rungIndex?: number }} [options]
   * @returns {PocketWatchAssemblySession}
   */
  static load(WasmRuntimeClass, fsimBytes, packs, options = {}) {
    if (!(fsimBytes instanceof Uint8Array)) {
      throw new TypeError('fsimBytes must be a Uint8Array');
    }
    const { bytes, lengths } = framePacks(packs);
    const seed = options.seedOverride === undefined ? undefined : BigInt(options.seedOverride);
    let rt;
    try {
      if (options.precision !== undefined || options.rungIndex !== undefined) {
        rt = WasmRuntimeClass.loadWithConfig(
          fsimBytes,
          bytes,
          lengths,
          seed,
          options.precision ?? 'f64',
          options.rungIndex,
        );
      } else {
        rt = WasmRuntimeClass.load(fsimBytes, bytes, lengths, seed);
      }
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
    try {
      return new PocketWatchAssemblySession(rt);
    } catch (err) {
      if (rt && typeof rt.free === 'function') rt.free();
      throw err;
    }
  }

  _assertAlive() {
    if (this._disposed) {
      throw new AssemblyRuntimeError({
        code: 'disposed',
        stage: 'runtime',
        message: 'PocketWatchAssemblySession has been disposed',
      });
    }
  }

  /** @param {string} name */
  probe(name) {
    const found = this._probesByName.get(name);
    if (!found) {
      throw new AssemblyRuntimeError({
        code: 'unknown-probe',
        stage: 'probe',
        message: `probe "${name}" is not declared in this assembly (available: ${[...this._probesByName.keys()].join(', ')})`,
      });
    }
    return found;
  }

  /** @returns {number} */
  timeS() {
    this._assertAlive();
    return this._rt.time_s();
  }

  /** @returns {bigint} */
  steps() {
    this._assertAlive();
    return this._rt.steps();
  }

  /** @returns {boolean} */
  isHalted() {
    this._assertAlive();
    return this._rt.is_halted();
  }

  /** @returns {{ code: string, stage: string, message: string } | null} */
  takeRefusal() {
    this._assertAlive();
    const raw = this._rt.take_refusal();
    return raw === undefined || raw === null ? null : parseRuntimeRefusal(raw);
  }

  /** @param {number} dtS */
  step(dtS) {
    this._assertAlive();
    try {
      return this._rt.step(dtS);
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
  }

  /** @returns {Float64Array} */
  readRawProbes() {
    this._assertAlive();
    try {
      this._rt.read_probes(this._snapBuf);
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
    return this._snapBuf;
  }

  /**
   * Step `stepCount` times at `dtS` and collect the scalar probe trace `[t=0, t=dt, ..., t=N*dt]`.
   *
   * @param {string} probeName
   * @param {number} dtS
   * @param {number} stepCount
   * @returns {Float64Array}
   */
  recordScalarTrace(probeName, dtS, stepCount) {
    this._assertAlive();
    if (!Number.isInteger(stepCount) || stepCount < 0) {
      throw new RangeError(`stepCount must be a non-negative integer, got ${stepCount}`);
    }
    const p = this.probe(probeName);
    if ((p.len ?? 1) !== 1) {
      throw new AssemblyRuntimeError({
        code: 'non-scalar-probe',
        stage: 'probe',
        message: `probe "${probeName}" is not scalar (len=${p.len})`,
      });
    }
    const trace = new Float64Array(stepCount + 1);
    this.readRawProbes();
    trace[0] = this._snapBuf[p.offset];
    for (let k = 1; k <= stepCount; k += 1) {
      this.step(dtS);
      this.readRawProbes();
      trace[k] = this._snapBuf[p.offset];
    }
    return trace;
  }

  /** @returns {any} */
  ledger() {
    this._assertAlive();
    return JSON.parse(this._rt.ledger());
  }

  /** Rewind to the saved `t = 0` initial state. */
  rewind() {
    this._assertAlive();
    if (!this._initialCheckpoint) {
      throw new AssemblyRuntimeError({
        code: 'checkpoint-unavailable',
        stage: 'restore',
        message: 'runtime does not expose checkpoint/restore',
      });
    }
    try {
      this._rt.restore(this._initialCheckpoint);
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (this._initialCheckpoint && typeof this._initialCheckpoint.free === 'function') {
      this._initialCheckpoint.free();
    }
    this._initialCheckpoint = null;
    if (typeof this._rt.free === 'function') {
      this._rt.free();
    }
    this._rt = null;
  }
}
