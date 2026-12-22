// Generic browser / Node adapter over FrankenSim's `fs-runtime-wasm` binding
// (bead frankensim-rc-1109-root-3gc12.11.9).
//
// Zero hard-coded snapshot offsets and zero instrument-specific engine crate:
// every input port and probe offset is read dynamically from the loaded
// assembly's `inputs()` and `probes()` (`SnapshotDescriptor`) JSON.

export const SNAPSHOT_DESCRIPTOR_SCHEMA = 'frankensim.runtime.snapshot_descriptor.v1';
export const WINDOW_LEDGER_SCHEMA = 'frankensim.window_ledger.v1';

/**
 * Parse a URL query string to choose between `fs-diaphragm-live` and
 * the generic `fs-runtime-wasm` assembly binding (`?engine=assembly`).
 *
 * @param {string | undefined} [search]
 * @returns {'legacy' | 'assembly'}
 */
export function resolveDrumEngineMode(search) {
  const raw = search ?? (typeof globalThis.location?.search === 'string' ? globalThis.location.search : '');
  const params = new URLSearchParams(raw);
  const picked = (params.get('engine') ?? params.get('drumEngine') ?? '').toLowerCase();
  return picked === 'assembly' ? 'assembly' : 'legacy';
}

/** Tracked repository assets for the generic two-head drum assembly. */
export const DRUM_STRIKE_ASSETS = Object.freeze({
  assembly: 'examples/assemblies/drum_strike.fsim',
  packs: Object.freeze([
    'crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk',
    'crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk',
    'examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk',
  ]),
  sampleRateHz: 48_000,
  dtS: 1 / 48_000,
  fullScalePa: 50,
  batterProbe: 'mb',
  resonantProbe: 'mr',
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
    // Not JSON; fall through with raw message.
  }
  return { code: 'runtime_error', stage: 'runtime', message: text };
}

/**
 * Typed error raised when `WasmRuntime` refuses an operation.
 */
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

function audioGain(fullScale) {
  if (!Number.isFinite(fullScale) || fullScale <= 0 || !Number.isFinite(1 / fullScale)) {
    throw new AssemblyRuntimeError({
      code: 'invalid-full-scale',
      stage: 'render',
      message: `fullScale must be finite and positive with a finite reciprocal, got ${fullScale}`,
    });
  }
  return 1 / fullScale;
}

function audioOverflow(frame) {
  return {
    code: 'non-finite-audio',
    stage: 'render',
    message: `audio sample at frame ${frame} exceeds the finite Float32 range`,
  };
}

/**
 * High-level session over one `WasmRuntime` instance.
 *
 * Uses dynamic `SnapshotDescriptor` offsets (no hard-coded struct layout),
 * reuses one pre-allocated `Float64Array` snapshot buffer, and holds an
 * initial `t = 0` checkpoint so repeated strikes or resets never rebuild WASM.
 */
export class AssemblyRuntimeSession {
  /** Same integral decimation range as fs_system::acoustic. */
  static microphoneSubsteps(count) {
    if (!Number.isInteger(count) || count < 1 || count > 16) {
      throw new AssemblyRuntimeError({
        code: 'invalid-substeps', stage: 'render',
        message: 'microphone substeps must be an integer in 1..16',
      });
    }
    return count;
  }

  /**
   * @param {any} runtime An initialized `WasmRuntime` instance.
   */
  constructor(runtime) {
    if (!runtime || typeof runtime.probes !== 'function' || typeof runtime.read_probes !== 'function') {
      throw new TypeError('AssemblyRuntimeSession requires a WasmRuntime instance');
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
    if (
      typeof descriptor.total_len === 'number' &&
      descriptor.total_len !== this.snapshotLen
    ) {
      throw new AssemblyRuntimeError({
        code: 'descriptor-length-mismatch',
        stage: 'load',
        message: `descriptor total_len (${descriptor.total_len}) != runtime snapshot_len (${this.snapshotLen})`,
      });
    }
    this._snapBuf = new Float64Array(this.snapshotLen);

    /** @type {Map<string, any>} */
    this._probesByName = new Map();
    this._clocks = new Map();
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
          message: `probe "${String(probe.name)}" range [${probe.offset}..${probe.offset + len}] exceeds snapshot_len ${this.snapshotLen}`,
        });
      }
      this._probesByName.set(probe.name, probe);
      // Older bindings have no clock query. Never infer a microphone
      // from units alone (a gas pressure can occupy the adjacent slot).
      const raw = runtime.microphone_clock?.(probe.index);
      if (raw != null) {
        const { dtS, substeps } = JSON.parse(raw);
        AssemblyRuntimeSession.microphoneSubsteps(substeps);
        const sampleRateHz = Math.round(1 / (dtS * substeps));
        if (!(Number.isFinite(dtS) && dtS > 0 && Number.isSafeInteger(sampleRateHz)
            && sampleRateHz > 0 && Math.abs(dtS * substeps * sampleRateHz - 1) <= 1e-9)) {
          throw new AssemblyRuntimeError({
            code: 'invalid-microphone-clock', stage: 'load', message: 'invalid pressure sample clock',
          });
        }
        this._clocks.set(probe.name, Object.freeze({ dtS, substeps, sampleRateHz }));
      }
    }
    /** @type {Map<string, any>} */
    this._inputsByName = new Map();
    for (const input of this.inputs) {
      this._inputsByName.set(input.name, input);
    }

    this._initialCheckpoint = typeof runtime.checkpoint === 'function' ? runtime.checkpoint() : null;
  }

  /**
   * Load a `.fsim` assembly and packs through a `WasmRuntime` class constructor.
   *
   * @param {any} WasmRuntimeClass
   * @param {Uint8Array} fsimBytes
   * @param {readonly Uint8Array[]} packs
   * @param {{ seedOverride?: bigint | number | undefined, precision?: 'f64' | 'f32' | 'mixed', rungIndex?: number }} [options]
   * @returns {AssemblyRuntimeSession}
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
      return new AssemblyRuntimeSession(rt);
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
        message: 'AssemblyRuntimeSession has been disposed',
      });
    }
  }

  /** @returns {string} */
  precision() {
    this._assertAlive();
    return this._rt.precision();
  }

  /** @returns {Array<{ part: string, rung: string }>} */
  chosenRungs() {
    this._assertAlive();
    return JSON.parse(this._rt.chosenRungs());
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

  /**
   * Look up a probe descriptor by declared assembly name.
   * @param {string} name
   */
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

  /** Admitted clock, if the probe is a native microphone on a clock-aware binding. */
  microphoneClock(name) {
    this._assertAlive();
    return this._clocks.get(name);
  }

  /**
   * Look up an interactive input descriptor by declared assembly name.
   * @param {string} name
   */
  input(name) {
    const found = this._inputsByName.get(name);
    if (!found) {
      throw new AssemblyRuntimeError({
        code: 'unknown-input',
        stage: 'input',
        message: `input "${name}" is not declared in this assembly (available: ${[...this._inputsByName.keys()].join(', ')})`,
      });
    }
    return found;
  }

  /**
   * Update one interactive signal port by declared name.
   * @param {string} name
   * @param {number} value
   */
  setInput(name, value) {
    this._assertAlive();
    if (typeof name !== 'string' || name.length === 0) {
      throw new AssemblyRuntimeError({
        code: 'invalid-input-name',
        stage: 'input',
        message: 'input name must be a non-empty string',
      });
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new AssemblyRuntimeError({
        code: 'invalid-input-value',
        stage: 'input',
        message: `input "${name}" value must be finite, got ${String(value)}`,
      });
    }
    try {
      this._rt.set_input_by_name(name, value);
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
  }

  /**
   * Advance one deterministic kernel step by `dtS` seconds.
   * @param {number} dtS
   * @returns {bigint}
   */
  step(dtS) {
    this._assertAlive();
    try {
      return this._rt.step(dtS);
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
  }

  /**
   * Populate the reusable snapshot buffer and return the flat `Float64Array`.
   * @returns {Float64Array}
   */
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
   * Read all declared probes by name using the generated `SnapshotDescriptor` offsets.
   * Scalar probes return `number`; vector probes return a copied `Float64Array`.
   * @returns {Record<string, number | Float64Array>}
   */
  readNamedProbes() {
    const raw = this.readRawProbes();
    /** @type {Record<string, number | Float64Array>} */
    const out = {};
    for (const p of this.descriptor.probes ?? []) {
      const len = p.len ?? 1;
      if (len === 1) {
        out[p.name] = raw[p.offset];
      } else {
        out[p.name] = raw.slice(p.offset, p.offset + len);
      }
    }
    return out;
  }

  /**
   * Render one mono AudioWorklet block of `probeName` via zero-allocation `render_f32`.
   * On conversion failure, frames counts the finite prefix delivered. The solver
   * has already stepped the native block, so use steps() for the physics clock.
   *
   * @param {string} probeName
   * @param {number} dtS
   * @param {number} substeps
   * @param {Float32Array} out
   * @param {number} [fullScale] Optional linear scale divisor (1 = raw probe units).
   * @returns {{ frames: number, refusal: { code: string, stage: string, message: string } | null }}
   */
  renderAudioBlock(probeName, dtS, substeps, out, fullScale = 1) {
    this._assertAlive();
    if (!(out instanceof Float32Array)) {
      throw new TypeError('renderAudioBlock requires a Float32Array output buffer');
    }
    if (!Number.isInteger(substeps) || substeps < 1) {
      throw new AssemblyRuntimeError({
        code: 'invalid-substeps',
        stage: 'render',
        message: `substeps must be a positive integer, got ${String(substeps)}`,
      });
    }
    const inv = audioGain(fullScale);
    const p = this.probe(probeName);
    const frames = this._rt.render_f32(p.index, dtS, substeps, out);
    const refusal = this.takeRefusal();
    for (let i = 0; i < frames; i += 1) {
      const sample = Math.fround(out[i] * inv);
      if (!Number.isFinite(sample)) {
        out.fill(0, i);
        return { frames: i, refusal: audioOverflow(i) };
      }
      out[i] = sample;
    }
    return { frames, refusal };
  }

  /**
   * Render a paired dual-probe block (e.g. batter + resonant microphones `mb`/`mr`)
   * using dynamic descriptor offsets into pre-allocated `Float32Array` buffers.
   * On any refusal, fills the remainder with exact silence and returns the refusal once.
   *
   * @param {string} firstProbeName
   * @param {string} secondProbeName
   * @param {number} dtS Mechanical step duration in seconds.
   * @param {Float32Array} outFirst
   * @param {Float32Array} outSecond
   * @param {number} [fullScale]
   * @param {number} [substeps] Mechanical steps per microphone frame. The native
   *   receivers filter and decimate. Read both after the same complete frame.
   * @returns {{ frames: number, peakFirst: number, peakSecond: number, refusal: { code: string, stage: string, message: string } | null }}
   */
  renderDualProbeBlock(firstProbeName, secondProbeName, dtS, outFirst, outSecond, fullScale = 1, substeps = 1) {
    this._assertAlive();
    AssemblyRuntimeSession.microphoneSubsteps(substeps);
    if (!(outFirst instanceof Float32Array) || !(outSecond instanceof Float32Array)) {
      throw new TypeError('renderDualProbeBlock requires Float32Array output buffers');
    }
    if (outFirst.length !== outSecond.length) {
      throw new RangeError('outFirst and outSecond must have equal length');
    }
    if (outFirst.buffer === outSecond.buffer
        && Math.abs(outFirst.byteOffset - outSecond.byteOffset) < outFirst.byteLength) {
      throw new RangeError('outFirst and outSecond must not overlap');
    }
    const inv = audioGain(fullScale);
    const p1 = this.probe(firstProbeName);
    const p2 = this.probe(secondProbeName);
    if ((p1.len ?? 1) !== 1 || (p2.len ?? 1) !== 1) {
      throw new AssemblyRuntimeError({
        code: 'non-scalar-probe',
        stage: 'render',
        message: `renderDualProbeBlock requires scalar probes, got lengths ${p1.len ?? 1} and ${p2.len ?? 1}`,
      });
    }
    const n = outFirst.length;
    let peakFirst = 0;
    let peakSecond = 0;
    if (this._rt.is_halted()) {
      outFirst.fill(0);
      outSecond.fill(0);
      return { frames: 0, peakFirst: 0, peakSecond: 0, refusal: this.takeRefusal() };
    }
    // The paired renderer calls step() directly. Match the native mono
    // stride check, leaving invalid step durations to the solver.
    for (let channel = 0; channel < 2; channel++) {
      const probe = channel === 0 ? p1 : p2;
      const clock = this._clocks.get(probe.name);
      if (clock && clock.substeps !== substeps && Math.abs(dtS - clock.dtS) <= 1e-9 * clock.dtS) {
        outFirst.fill(0);
        outSecond.fill(0);
        return { frames: 0, peakFirst: 0, peakSecond: 0, refusal: {
          code: 'microphone-substeps-mismatch', stage: 'render',
          message: 'probe ' + probe.name + ' needs ' + clock.substeps + ' steps per frame',
        } };
      }
    }
    for (let i = 0; i < n; i += 1) {
      try {
        for (let k = 0; k < substeps; k += 1) this._rt.step(dtS);
        this._rt.read_probes(this._snapBuf);
      } catch (err) {
        outFirst.fill(0, i);
        outSecond.fill(0, i);
        const refusal = this.takeRefusal() ?? parseRuntimeRefusal(err);
        return { frames: i, peakFirst, peakSecond, refusal };
      }
      const v1 = this._snapBuf[p1.offset];
      const v2 = this._snapBuf[p2.offset];
      if (!Number.isFinite(v1) || !Number.isFinite(v2)) {
        outFirst.fill(0, i);
        outSecond.fill(0, i);
        return {
          frames: i,
          peakFirst,
          peakSecond,
          refusal: {
            code: 'non-finite-probe',
            stage: 'render',
            message: `non-finite probe sample at frame ${i} (${firstProbeName}=${String(v1)}, ${secondProbeName}=${String(v2)})`,
          },
        };
      }
      const first = Math.fround(v1 * inv);
      const second = Math.fround(v2 * inv);
      if (!Number.isFinite(first) || !Number.isFinite(second)) {
        outFirst.fill(0, i);
        outSecond.fill(0, i);
        return { frames: i, peakFirst, peakSecond, refusal: audioOverflow(i) };
      }
      const a1 = Math.abs(v1);
      const a2 = Math.abs(v2);
      if (a1 > peakFirst) peakFirst = a1;
      if (a2 > peakSecond) peakSecond = a2;
      outFirst[i] = first;
      outSecond[i] = second;
    }
    return { frames: n, peakFirst, peakSecond, refusal: null };
  }

  /** @returns {any} */
  ledger() {
    this._assertAlive();
    return JSON.parse(this._rt.ledger());
  }

  /** Capture a reusable in-memory checkpoint (caller must free it). */
  checkpoint() {
    this._assertAlive();
    try {
      return this._rt.checkpoint();
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
  }

  /** Restore a checkpoint from this runtime. */
  restore(cp) {
    this._assertAlive();
    try {
      this._rt.restore(cp);
    } catch (err) {
      throw new AssemblyRuntimeError(parseRuntimeRefusal(err));
    }
  }

  /**
   * Rewind to the saved `t = 0` initial state so a strike assembly (e.g.
   * `drum_strike.fsim`) can be re-triggered cleanly without reloading WASM.
   */
  retrigger() {
    this._assertAlive();
    if (!this._initialCheckpoint) {
      throw new AssemblyRuntimeError({
        code: 'checkpoint-unavailable',
        stage: 'restore',
        message: 'runtime does not expose checkpoint/restore',
      });
    }
    this.restore(this._initialCheckpoint);
  }

  /** Release WASM memory for the runtime and saved initial checkpoint. */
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
