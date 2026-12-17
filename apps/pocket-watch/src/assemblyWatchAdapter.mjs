// Interactive browser & Node adapter driving `apps/pocket-watch` from the
// generic `fs-runtime-wasm` kernel and `examples/assemblies/pocket_watch_escapement.fsim`
// (beads frankensim-rc-1109-root-3gc12.11.9 & .13.2).
//
// Zero `engine-watch` imports, zero hard-coded 176-f64 snapshot offsets, and
// zero physics state-update equations in JS: every step advances the compiled
// `fs-runtime-wasm` kernel (`PocketWatchAssemblySession`), reads the declared
// `turn` and `spin` probes through `SnapshotDescriptor`, and exposes real `WindowLedgerTotals`.
// Visual gear-train & hand angles are display-only projections of the emergent
// balance crossings/time and are disclosed as such in the UI and README.

import {
  AssemblyRuntimeError,
  POCKET_WATCH_ASSETS,
  PocketWatchAssemblySession,
  closedFormEscapementBalance,
  parseRuntimeRefusal,
} from './assemblyRuntime.mjs';

const RAD_TO_DEG = 180.0 / Math.PI;
const WATCH_NODE_COUNT = 12;
const INITIAL_WATCH_DISPLAY_S = 10 * 3600 + 10 * 60 + 30.0;
const MAX_STEPS_PER_CALL = 250;
const MAX_STORED_CROSSINGS = 64;
const MAX_STORED_PEAKS = 16;

// Declared geometry of `examples/assemblies/pocket_watch_escapement.fsim`
// (only used to compute the reference free frequency f0 for rate display).
const NOMINAL_REF_PROPS = Object.freeze({
  muPallet: 0.24,
  rhoOilKgM3: 843.5,
  nuOilM2S: 2.5e-5 + (4.7e-6 - 2.5e-5) / 6.0,
});
const FREE_OSC_REF = closedFormEscapementBalance(NOMINAL_REF_PROPS);

export const ASSEMBLY_WATCH_FREE_FREQUENCY_HZ = FREE_OSC_REF.freeFrequencyHz;
export const ASSEMBLY_WATCH_NOMINAL_BEAT_S = 0.5 / FREE_OSC_REF.freeFrequencyHz;

/** Verified card-backed thermal regimes selectable in the browser UI. */
export const ASSEMBLY_WATCH_REGIMES = Object.freeze([
  Object.freeze({
    id: 'nominal_323k',
    label: '323 K Nominal',
    detail: 'Bougoffa μ=0.24 · Shell S2 oil 323 K',
    oilTempK: 323.15,
    palletTempK: 323.15,
    ambientTempK: 323.15,
    statusShort: '323 K nominal',
  }),
  Object.freeze({
    id: 'hot_pallet_473k',
    label: '473 K Hot Pallet',
    detail: 'Bougoffa μ=0.39 · Shell S2 oil 323 K',
    oilTempK: 323.15,
    palletTempK: 473.15,
    ambientTempK: 323.15,
    statusShort: '473 K pallet',
  }),
  Object.freeze({
    id: 'cold_oil_293k',
    label: '293 K Cold Oil',
    detail: 'Bougoffa μ=0.24 · Shell S2 oil 293 K',
    oilTempK: 293.15,
    palletTempK: 323.15,
    ambientTempK: 293.15,
    statusShort: '293 K cold oil',
  }),
]);

/**
 * Rewrite only the declared card-query temperature tokens in
 * `pocket_watch_escapement.fsim` for a known regime. Fails closed if a token
 * is absent so the UI can never silently run the wrong temperature.
 *
 * @param {string} baseFsimText
 * @param {string} regimeId
 * @returns {{ fsimText: string, regime: (typeof ASSEMBLY_WATCH_REGIMES)[number] }}
 */
export function applyAssemblyWatchRegime(baseFsimText, regimeId) {
  const regime = ASSEMBLY_WATCH_REGIMES.find((entry) => entry.id === regimeId);
  if (!regime) {
    throw new RangeError(`unknown assembly watch regime "${String(regimeId)}"`);
  }
  let fsimText = baseFsimText;
  if (regime.id === 'hot_pallet_473k') {
    const next = fsimText.replace(':query-at (T 323.15K', ':query-at (T 473.15K');
    if (next === fsimText) {
      throw new RangeError('assembly source missing expected pallet :query-at (T 323.15K token');
    }
    fsimText = next;
  } else if (regime.id === 'cold_oil_293k') {
    const next = fsimText.replace('(temperature 323.15K', '(temperature 293.15K');
    if (next === fsimText) {
      throw new RangeError('assembly source missing expected pivot_oil (temperature 323.15K token');
    }
    fsimText = next;
  }
  return { fsimText, regime };
}

function fnv1aHex(values) {
  let h = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  const buf = new ArrayBuffer(8);
  const f64 = new Float64Array(buf);
  const u8 = new Uint8Array(buf);
  for (const val of values) {
    f64[0] = Number.isFinite(val) ? val : 0;
    for (let i = 0; i < 8; i += 1) {
      h ^= BigInt(u8[i]);
      h = (h * prime) & mask;
    }
  }
  return h.toString(16).padStart(16, '0');
}

/**
 * Pure adapter exposing the interactive watch HUD/scene contract from a live
 * `PocketWatchAssemblySession` with zero `engine-watch` code.
 */
export class AssemblyWatchAdapter {
  /**
   * @param {any} WasmRuntimeClass
   * @param {string} baseFsimText
   * @param {readonly Uint8Array[]} packs
   * @param {{ regimeId?: string }} [options]
   */
  constructor(WasmRuntimeClass, baseFsimText, packs, options = {}) {
    this._WasmRuntime = WasmRuntimeClass;
    this._baseFsimText = baseFsimText;
    this._packs = packs;
    this._encoder = new TextEncoder();
    this._session = null;
    this._turnOffset = 0;
    this._spinOffset = 0;
    this._regime = ASSEMBLY_WATCH_REGIMES[0];
    this._accumDtS = 0;
    this._lastRefusal = null;
    this._silentAudio = new Float32Array(0);

    // Observations from the same accepted balance state.
    this._prev2Angle = 0;
    this._prevAngle = 0;
    this._angle = 0;
    this._omega = 0;
    this._samplesSeen = 0;
    this._totalBeats = 0;
    this._lastPeakRad = 0;
    this._peaks = [];
    this._upCrossingsS = [];
    this._beatErrorMs = 0;
    this._lastTickIntervalS = 0;
    this._lastTockIntervalS = 0;
    this._lastCrossingS = null;
    this._lastCrossingDir = 0;
    this._cachedLedger = null;
    this._cachedLedgerStep = -1n;
    this._prevDissipatedJ = 0;
    this._prevLedgerTimeS = 0;
    this._mechHeatW = 0;

    this.setRegime(options.regimeId ?? 'nominal_323k');
  }

  /** @returns {boolean} */
  isAssemblyEngine() {
    return true;
  }

  /** @returns {(typeof ASSEMBLY_WATCH_REGIMES)[number]} */
  regime() {
    return this._regime;
  }

  /** @returns {string} */
  assemblyName() {
    return this._session?.descriptor?.assembly ?? 'pocket_watch_escapement';
  }

  /** @returns {number} */
  nominalBeatS() {
    return ASSEMBLY_WATCH_NOMINAL_BEAT_S;
  }

  /** @returns {number} */
  freeFrequencyHz() {
    return ASSEMBLY_WATCH_FREE_FREQUENCY_HZ;
  }

  /**
   * Switch to a verified card-backed thermal regime by compiling and loading a
   * fresh `PocketWatchAssemblySession` from the real `.fsim` + material packs.
   *
   * @param {string} regimeId
   */
  setRegime(regimeId) {
    const { fsimText, regime } = applyAssemblyWatchRegime(this._baseFsimText, regimeId);
    const nextSession = PocketWatchAssemblySession.load(
      this._WasmRuntime,
      this._encoder.encode(fsimText),
      this._packs,
    );
    let turnDesc, spinDesc;
    try {
      turnDesc = nextSession.probe(POCKET_WATCH_ASSETS.turnProbe);
      spinDesc = nextSession.probe(POCKET_WATCH_ASSETS.spinProbe);
      for (const [probe, quantity] of [[turnDesc, 'angle'], [spinDesc, 'angular-velocity']]) {
        if (probe.target !== 'balance' || probe.quantity !== quantity || probe.len !== 1) {
          throw new AssemblyRuntimeError({
            code: 'invalid-balance-probe', stage: 'probe',
            message: `Expected "${probe.name}" to read scalar balance ${quantity}`,
          });
        }
      }
    } catch (err) {
      nextSession.dispose();
      throw err;
    }
    if (this._session) {
      this._session.dispose();
    }
    this._session = nextSession;
    this._turnOffset = turnDesc.offset;
    this._spinOffset = spinDesc.offset;
    this._regime = regime;
    this._resetObservations();
  }

  _resetObservations() {
    this._accumDtS = 0;
    this._lastRefusal = null;
    const raw = this._session.readRawProbes();
    const angle0 = raw[this._turnOffset];
    this._prev2Angle = angle0;
    this._prevAngle = angle0;
    this._angle = angle0;
    this._omega = raw[this._spinOffset];
    this._samplesSeen = 1;
    this._totalBeats = 0;
    this._lastPeakRad = Math.abs(angle0);
    this._peaks = [];
    this._upCrossingsS = [];
    this._beatErrorMs = 0;
    this._lastTickIntervalS = 0;
    this._lastTockIntervalS = 0;
    this._lastCrossingS = null;
    this._lastCrossingDir = 0;
    this._cachedLedger = this._session.ledger();
    this._cachedLedgerStep = this._session.steps();
    this._prevDissipatedJ = this._cachedLedger?.totals?.dissipated_j ?? 0;
    this._prevLedgerTimeS = this._session.timeS();
    this._mechHeatW = 0;
  }

  _observeTurnSample(timeS, angle, omega) {
    const dt = POCKET_WATCH_ASSETS.dtS;
    const prev2 = this._prev2Angle;
    const prev = this._prevAngle;

    this._omega = omega;

    // Turning-point peak detection on the kernel's `turn` probe stream.
    if (this._samplesSeen >= 2) {
      const isMax = prev > prev2 && prev >= angle;
      const isMin = prev < prev2 && prev <= angle;
      if (isMax || isMin) {
        const peak = Math.abs(prev);
        this._lastPeakRad = peak;
        this._peaks.push(peak);
        if (this._peaks.length > MAX_STORED_PEAKS) {
          this._peaks.shift();
        }
      }
    }

    // Zero-crossing beat detection (linear interpolation across one 1 ms step).
    // When the assembly starts right on theta = 0 at t = 0 (`_samplesSeen === 1`),
    // that first departure anchors the cycle epoch without counting as an elapsed beat.
    if ((prev <= 0 && angle > 0) || (prev >= 0 && angle < 0)) {
      const denom = angle - prev;
      const frac = denom !== 0 ? -prev / denom : 0.5;
      const crossS = timeS - dt + frac * dt;
      const dir = angle > prev ? 1 : -1;
      const isInitialEpoch = this._samplesSeen === 1 && prev === 0;
      if (!isInitialEpoch) {
        this._totalBeats += 1;
      }
      if (dir > 0) {
        this._upCrossingsS.push(crossS);
        if (this._upCrossingsS.length > MAX_STORED_CROSSINGS) {
          this._upCrossingsS.shift();
        }
      }
      if (this._lastCrossingS !== null && this._lastCrossingDir !== dir) {
        const halfCycleS = crossS - this._lastCrossingS;
        if (dir > 0) {
          this._lastTickIntervalS = halfCycleS;
        } else {
          this._lastTockIntervalS = halfCycleS;
        }
        if (this._lastTickIntervalS > 0 && this._lastTockIntervalS > 0) {
          this._beatErrorMs = Math.abs(this._lastTickIntervalS - this._lastTockIntervalS) * 500.0;
        }
      }
      this._lastCrossingS = crossS;
      this._lastCrossingDir = dir;
    }

    this._prev2Angle = prev;
    this._prevAngle = angle;
    this._angle = angle;
    this._samplesSeen += 1;
  }

  /** Advance the compiled `fs-runtime-wasm` kernel across `dtRealS` in exact 1 ms steps. */
  step(dtRealS) {
    if (!this._session || this._session.isHalted()) return;
    if (!Number.isFinite(dtRealS) || dtRealS <= 0) return;
    const clamped = Math.min(dtRealS, MAX_STEPS_PER_CALL * POCKET_WATCH_ASSETS.dtS);
    this._accumDtS += clamped;
    const dt = POCKET_WATCH_ASSETS.dtS;
    let ran = 0;
    while (this._accumDtS + 1e-12 >= dt && ran < MAX_STEPS_PER_CALL) {
      try {
        this._session.step(dt);
        const raw = this._session.readRawProbes();
        this._observeTurnSample(this._session.timeS(), raw[this._turnOffset], raw[this._spinOffset]);
        this._accumDtS = Math.max(0, this._accumDtS - dt);
        ran += 1;
      } catch (err) {
        this._lastRefusal =
          err instanceof AssemblyRuntimeError ? err : parseRuntimeRefusal(err);
        this._accumDtS = 0;
        break;
      }
    }
    if (ran > 0) {
      this._refreshLedger();
    }
  }

  _refreshLedger() {
    if (!this._session) return;
    const steps = this._session.steps();
    if (steps === this._cachedLedgerStep && this._cachedLedger) return;
    const next = this._session.ledger();
    const nowT = this._session.timeS();
    const nextDiss = next?.totals?.dissipated_j ?? 0;
    const span = nowT - this._prevLedgerTimeS;
    if (span > 1e-9 && nextDiss >= this._prevDissipatedJ) {
      this._mechHeatW = (nextDiss - this._prevDissipatedJ) / span;
    }
    this._prevDissipatedJ = nextDiss;
    this._prevLedgerTimeS = nowT;
    this._cachedLedger = next;
    this._cachedLedgerStep = steps;
  }

  /** Bit-for-bit checkpoint rewind to `t = 0` via `WasmRuntime::restore`. */
  reset() {
    if (!this._session) return;
    this._session.rewind();
    this._resetObservations();
  }

  dispose() {
    if (this._session) {
      this._session.dispose();
      this._session = null;
    }
  }

  /**
   * Observed oscillation frequency [Hz] over recent upward zero-crossings,
   * or `null` before 2 full cycles have been observed.
   *
   * @returns {number | null}
   */
  observedFrequencyHz() {
    const n = this._upCrossingsS.length;
    if (n < 3) return null;
    const cycles = Math.min(8, n - 1);
    const span = this._upCrossingsS[n - 1] - this._upCrossingsS[n - 1 - cycles];
    return span > 0 ? cycles / span : null;
  }

  /**
   * Observed balance amplitude [rad] over recent turning points (up to 4).
   *
   * @returns {number}
   */
  observedAmplitudeRad() {
    const n = this._peaks.length;
    if (n === 0) return Math.max(this._lastPeakRad, Math.abs(this._angle));
    const count = Math.min(4, n);
    let sum = 0;
    for (let i = n - count; i < n; i += 1) {
      sum += this._peaks[i];
    }
    return sum / count;
  }

  _measuredRateSDay() {
    const freqHz = this.observedFrequencyHz();
    return freqHz !== null ? (freqHz / ASSEMBLY_WATCH_FREE_FREQUENCY_HZ - 1.0) * 86_400.0 : 0.0;
  }

  /**
   * Construct a typed `WatchSnapshot` for the 3D scene & HUD directly from
   * dynamic `SnapshotDescriptor` probes and `WindowLedgerTotals` (zero 176-f64 layout).
   */
  watchSnapshot() {
    const kernelTimeS = this._session ? this._session.timeS() : 0;
    const labTimeS = INITIAL_WATCH_DISPLAY_S + kernelTimeS;
    const rateSDay = this._measuredRateSDay();
    const ampRad = this.observedAmplitudeRad();
    const ampDeg = ampRad * RAD_TO_DEG;

    // Display-only visual gear-train angles driven by emergent beats/time
    // (explicitly disclosed as display kinematics in the UI & README).
    const displayedTimeS =
      INITIAL_WATCH_DISPLAY_S + this._totalBeats * ASSEMBLY_WATCH_NOMINAL_BEAT_S;
    const escapeWheelVisualRad = this._totalBeats * (Math.PI / 15.0);
    const palletForkAngleRad = Math.max(-0.22, Math.min(0.22, this._angle * 0.2));
    const tourbillonCageAngleRad = (displayedTimeS * 2.0 * Math.PI) / 60.0;
    const thirdWheelAngleRad = tourbillonCageAngleRad / 8.0;
    const centerWheelAngleRad = (displayedTimeS * 2.0 * Math.PI) / 3600.0;
    const barrelWheelAngleRad = centerWheelAngleRad / 7.5;
    const moonphaseAngleRad = (displayedTimeS * 2.0 * Math.PI) / (29.530588853 * 86_400.0);

    const halted = this._session?.isHalted() ?? false;
    const statusCode = halted ? 2 : this._regime.id === 'nominal_323k' ? 0 : 1;

    const nodes = new Array(WATCH_NODE_COUNT);
    for (let i = 0; i < WATCH_NODE_COUNT; i += 1) {
      const tempK =
        i === 9
          ? this._regime.palletTempK
          : i === 10 || i === 11
            ? this._regime.oilTempK
            : this._regime.ambientTempK;
      nodes[i] = {
        index: i,
        temperatureK: tempK,
        enthalpyJKg: 0,
        meltFraction: 0,
        plasticSlump: 0,
        moltenGoldG: 0,
        frozenGoldG: 0,
        ln2FilmG: 0,
        frostThicknessUm: 0,
        oilFilmUm: i === 9 || i === 10 ? 5.0 : 0,
        incandescenceRgb: [0, 0, 0],
      };
    }

    return {
      labTimeS,
      watchDisplayedTimeS: displayedTimeS,
      mainspringWind: 1.0,
      mainspringTorqueNm: 2.5e-5,
      barrelArborAngleRad: barrelWheelAngleRad,
      barrelWheelAngleRad,
      centerWheelAngleRad,
      thirdWheelAngleRad,
      tourbillonCageAngleRad,
      escapeWheelVisualRad,
      palletForkAngleRad,
      balanceAngleRad: this._angle,
      balanceOmegaRadS: this._omega,
      balanceAmplitudeDeg: ampDeg,
      totalBeats: this._totalBeats,
      measuredRateSPerDay: rateSDay,
      theoreticalRateSPerDay: rateSDay,
      measuredBeatErrorMs: this._beatErrorMs,
      moonphaseAngleRad,
      statusCode,
      balanceInertiaRatio: 1.0,
      hairspringStiffnessRatio: 1.0,
      pivotFrictionMultiplier: 1.0,
      minPivotClearanceUm: 5.0,
      bFieldEscapementMt: 0,
      remanentMagnetizationMt: 0,
      goldFoulingJamFactor: 0,
      ln2BoilingPowerW: 0,
      blowtorchHeatingPowerW: 0,
      bluedSteelRgb: [0.25, 0.48, 0.85],
      nodes,
    };
  }

  // ---- HUD & ledger methods matching `main.ts`'s engine surface ----

  status_label() {
    if (this._session?.isHalted()) {
      const msg = this._lastRefusal?.code ?? 'refused';
      return `HALTED — CORE .FSIM REFUSAL (${msg.toUpperCase()})`;
    }
    return `RUNNING — CORE .FSIM (${this._regime.statusShort.toUpperCase()})`;
  }

  state_digest_hex() {
    const steps = Number(this._session?.steps() ?? 0n);
    const t = this._session?.timeS() ?? 0;
    const res = this.ledger_energy_residual_j();
    const regimeIdx = ASSEMBLY_WATCH_REGIMES.indexOf(this._regime);
    return fnv1aHex([steps, t, this._angle, this._omega, res, regimeIdx]);
  }

  ledger_energy_residual_j() {
    this._refreshLedger();
    return this._cachedLedger?.totals?.energy_residual_j ?? 0;
  }

  ledger_entropy_generated_j_per_k() {
    this._refreshLedger();
    return this._cachedLedger?.totals?.entropy_generated_j_per_k ?? 0;
  }

  ledger_dissipated_j() {
    this._refreshLedger();
    return this._cachedLedger?.totals?.dissipated_j ?? 0;
  }

  ledger_steps() {
    return this._session ? this._session.steps() : 0n;
  }

  ledger_component_count() {
    return 4; // balance + hairspring, pivot_oil, escapement, mainspring source
  }

  mechanical_heat_w() {
    return this._mechHeatW;
  }

  /**
   * Honest silent audio block: `pocket_watch_escapement.fsim` declares no
   * microphone probe, so assembly mode never fabricates synthetic tick audio.
   */
  render_audio_block(frames) {
    const len = Math.max(0, frames | 0);
    if (this._silentAudio.length !== len) {
      this._silentAudio = new Float32Array(len);
    }
    return this._silentAudio;
  }

  mic_spl_db() {
    return 0;
  }

  mic_loudness_sone() {
    return 0;
  }

  mic_sharpness_acum() {
    return 0;
  }

  rate_sensitivity_s_day_per_k() {
    return 0;
  }

  rate_interval_lo_s_day() {
    return this._measuredRateSDay();
  }

  rate_interval_hi_s_day() {
    return this._measuredRateSDay();
  }

  cosc_e_value() {
    return 1.0;
  }

  balance_aero_drag_s_inv() {
    return 0;
  }

  click_lever_angle_rad() {
    return 0;
  }

  crown_wheel_angle_rad() {
    return 0;
  }

  // Legacy bench controls: explicit no-ops in core `.fsim` mode (never fabricate effects).
  set_blowtorch() {}
  set_liquid_nitrogen() {}
  set_oil_pour() {}
  set_magnet() {}
  set_air_jet() {}
  set_ambient_pressure_atm() {}
  set_gravity_vector() {}
  set_microphone() {}
  set_compensated_hairspring() {}
  wind_crown() {}
  trigger_mechanical_shock() {}
  clean_excess_oil() {}
  trigger_degauss() {}
}

/**
 * Browser loader for `?engine=assembly`: dynamically imports staged
 * `fs_runtime_wasm.js`, fetches `pocket_watch_escapement.fsim` + its three
 * compiled `.fsmcdpk`/`.fsintpk` packs, and returns a live `AssemblyWatchAdapter`.
 *
 * @param {string} baseUrl  Vite `import.meta.env.BASE_URL` (e.g. `/` or `/chronometer/`)
 * @param {{ regimeId?: string }} [options]
 * @returns {Promise<AssemblyWatchAdapter>}
 */
export async function loadBrowserAssemblyWatch(baseUrl = '/', options = {}) {
  const normalizedBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  // Load the generated public module as served. Vite rewrites relative
  // dynamic imports with ?import, which it refuses for public assets.
  const dir = new URL(`${normalizedBase}assembly/`, document.baseURI).href;
  const wasmJsUrl = `${dir}fs_runtime_wasm.js`;
  const wasmBinUrl = `${dir}fs_runtime_wasm_bg.wasm`;

  const mod = await import(/* @vite-ignore */ wasmJsUrl);
  if (typeof mod.default === 'function') {
    await mod.default(wasmBinUrl);
  }
  const WasmRuntimeClass = mod.WasmRuntime;
  if (!WasmRuntimeClass) {
    throw new Error(`fs_runtime_wasm.js at ${wasmJsUrl} did not export WasmRuntime`);
  }

  const fetchText = async (url) => {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    return resp.text();
  };
  const fetchBytes = async (url) => {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    return new Uint8Array(await resp.arrayBuffer());
  };

  const packNames = POCKET_WATCH_ASSETS.packs.map((rel) => rel.split('/').pop());
  const [fsimText, ...packs] = await Promise.all([
    fetchText(`${dir}pocket_watch_escapement.fsim`),
    ...packNames.map((name) => fetchBytes(`${dir}${name}`)),
  ]);

  return new AssemblyWatchAdapter(WasmRuntimeClass, fsimText, packs, options);
}
