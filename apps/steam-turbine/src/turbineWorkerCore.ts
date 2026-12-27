// Fixed-step Web Worker protocol & controller for the FrankenSim Steam Turbine WASM engine.
//
// Kept free of `self` globals and Node-unsafe TypeScript syntax (no enums or parameter properties)
// so both the browser Web Worker (`turbineWorker.ts`) and Node integration tests run the exact
// same code against the real compiled `fs_steam_turbine_bg.wasm`.

import { EXPERIMENTS } from "./experiments.ts";
import type { SteamTurbineSim } from "./wasm-pkg/fs_steam_turbine.js";

/** Fixed engine time step [s] matching the plant's sub-step bound and fine trend rate (50 Hz). */
export const FIXED_DT_S = 0.02;
/** A refused fixed step is halved at most this often (0.02 s down to 1.25 ms) before giving up. */
export const MAX_STEP_HALVINGS = 4;
/** Wall-time cap [ms] per live worker tick burst before dropping unserviceable rate backlog. */
export const WORKER_TICK_BUDGET_MS = 14;
/** Maximum steps per live worker tick burst so telemetry and controls stay responsive. */
export const MAX_LIVE_STEPS_PER_BURST = 12;
/** Wall-time cap [ms] per fast-forward worker slice before yielding so control/cancel messages run. */
export const FAST_FORWARD_BUDGET_MS = 24;
/** Maximum audio frames serviced in a single worker request (matches Rust `render_audio_block` cap). */
export const MAX_AUDIO_FRAMES = 8_192;
/** Maximum wall-time delta [s] accrued from a single timer wakeup (guards tab suspension). */
const MAX_WALL_DT_S = 0.08;
/** Minimum allowed simulation rate multiplier. */
const MIN_RATE = 0.05;
/** Maximum allowed simulation rate multiplier. */
const MAX_RATE = 20.0;

export type ControlName =
  | "load_setpoint"
  | "extraction_demand"
  | "live_steam_bar"
  | "live_steam_temp_c"
  | "speed_ref_rpm"
  | "excitation_pu"
  | "condenser_air_fraction"
  | "cw_flow_frac"
  | "cw_inlet_temp_c"
  | "rotor_unbalance_g_mm"
  | "oil_whip_destabilize"
  | "lube_oil_pressure_frac"
  | "grid_breaker"
  | "manual_trip"
  | "mic_gain";

export interface DesignParamsPayload {
  tipClearanceMm: number;
  hpReaction: number;
  lpLastBladeHM: number;
  bearingClearanceUm: number;
  bearingPreload: number;
  casingWallMm: number;
}

export interface MeshPayload {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  capStart: number;
}

export interface BootGeometryBundle {
  meshes: MeshPayload[];
  continuumGridDims: Float64Array;
  bladeRows: Float64Array;
}

/** A fixed step the engine refused whole and accepted in `pieces` shorter steps. */
export interface RetakenStep {
  /** Engine clock [s] at the end of the step: the `timeS` of its snapshot. */
  timeS: number;
  pieces: number;
}

export interface TelemetryFrame {
  type: "frame";
  epoch: number;
  /** Fixed steps since the previous frame that needed shorter steps; usually empty. */
  retakenSteps: RetakenStep[];
  /**
   * Packed fixed-step snapshots:
   * - When `stepCount > 0`, contains `stepCount * snapshotLen` floats (every accepted `FIXED_DT_S`
   *   step since the previous posted frame, in chronological order) so TrendRecorder and EventLog
   *   never miss transient spikes, alarms, or trips.
   * - When `stepCount === 0`, contains 1 snapshot (`snapshotLen` floats) of the current state.
   */
  snapshots: Float64Array;
  snapshotLen: number;
  stepCount: number;
  stageProfile: Float64Array;
  continuumField: Float32Array;
  orbitHistory: Float32Array;
  mollierPath: Float64Array;
  stateDigest: string | null;
  fastForwardRemainingS: number;
  /** Exponential moving average of worker wall time per fixed 20 ms engine step [ms]. */
  stepMs: number;
}

export type WorkerRequest =
  | { type: "boot" }
  | { type: "setRunning"; running: boolean }
  | { type: "setRate"; rate: number }
  | { type: "setDigestWanted"; wanted: boolean }
  | { type: "fastForward"; seconds: number }
  | { type: "cancelFastForward" }
  | { type: "control"; name: ControlName; value: number | boolean }
  | { type: "setMicPos"; x: number; y: number; z: number }
  | { type: "resetTrips" }
  | { type: "refreshCampbell" }
  | { type: "reset"; coldStart: boolean; epoch: number; label: string; initialLoadSetpoint?: number }
  | { type: "resetToDefaults"; epoch: number; label: string }
  | { type: "applyExperiment"; experimentId: string; epoch: number; label: string }
  | { type: "applyDesign"; params: DesignParamsPayload; epoch: number }
  | { type: "runOpt"; requestId: number; objectiveId: number; maxEvals: number }
  | { type: "probe"; requestId: number; zM: number; rM: number }
  | { type: "audioRequest"; requestId: number; frames: number; forPlayback: boolean; audioEpoch: number }
  | { type: "dispose" };

export type WorkerReply =
  | {
      type: "ready";
      epoch: number;
      stepS: number;
      geometryReceipt: Float64Array;
      femCertificate: Float64Array;
      limits: Float64Array;
      designParams: Float64Array;
      micSettings: Float64Array;
      mollierDome: Float64Array;
      campbell: Float64Array;
      geometry: BootGeometryBundle;
      frame: TelemetryFrame;
    }
  | TelemetryFrame
  | {
      type: "stateReset";
      epoch: number;
      label: string;
      frame: TelemetryFrame;
      campbell: Float64Array;
      designParams?: Float64Array;
      micSettings?: Float64Array;
      mollierDome?: Float64Array;
      bladeRows?: Float64Array;
    }
  | { type: "campbell"; epoch: number; campbell: Float64Array }
  | { type: "probeResult"; requestId: number; zM: number; rM: number; raw: Float64Array }
  | { type: "optResult"; requestId: number; raw: Float64Array; wallMs: number }
  | {
      type: "audioChunk";
      requestId: number;
      requestedFrames: number;
      samples: Float32Array;
      forPlayback: boolean;
      audioEpoch: number;
    }
  | { type: "engineError"; epoch: number; message: string; frame: TelemetryFrame }
  | { type: "fatal"; message: string };

export interface WorkerHostAdapter {
  nowMs: () => number;
  post: (reply: WorkerReply, transfer: ArrayBuffer[]) => void;
  schedule: (fn: () => void, delayMs: number) => number;
  cancel: (handle: number) => void;
}

function isOwnedBuffer(view: ArrayBufferView): view is ArrayBufferView<ArrayBuffer> {
  return (
    view.buffer instanceof ArrayBuffer &&
    view.byteOffset === 0 &&
    view.byteLength === view.buffer.byteLength
  );
}

function ownedF64(arr: Float64Array): Float64Array {
  return isOwnedBuffer(arr) ? arr : arr.slice();
}

function ownedF32(arr: Float32Array): Float32Array {
  return isOwnedBuffer(arr) ? arr : arr.slice();
}

function ownedU32(arr: Uint32Array): Uint32Array {
  return isOwnedBuffer(arr) ? arr : arr.slice();
}

function addTransfer(set: Set<ArrayBuffer>, view: ArrayBufferView | undefined): void {
  if (!view || view.byteLength === 0) return;
  if (isOwnedBuffer(view)) {
    set.add(view.buffer);
  }
}

function addFrameTransfers(set: Set<ArrayBuffer>, frame: TelemetryFrame): void {
  addTransfer(set, frame.snapshots);
  addTransfer(set, frame.stageProfile);
  addTransfer(set, frame.continuumField);
  addTransfer(set, frame.orbitHistory);
  addTransfer(set, frame.mollierPath);
}

/** Collect every unique owned ArrayBuffer inside a reply so `postMessage` transfers zero-copy. */
export function collectReplyTransfers(reply: WorkerReply): ArrayBuffer[] {
  const set = new Set<ArrayBuffer>();
  switch (reply.type) {
    case "ready":
      addTransfer(set, reply.geometryReceipt);
      addTransfer(set, reply.femCertificate);
      addTransfer(set, reply.limits);
      addTransfer(set, reply.designParams);
      addTransfer(set, reply.micSettings);
      addTransfer(set, reply.mollierDome);
      addTransfer(set, reply.campbell);
      addTransfer(set, reply.geometry.continuumGridDims);
      addTransfer(set, reply.geometry.bladeRows);
      for (const m of reply.geometry.meshes) {
        addTransfer(set, m.positions);
        addTransfer(set, m.normals);
        addTransfer(set, m.uvs);
        addTransfer(set, m.indices);
      }
      addFrameTransfers(set, reply.frame);
      break;
    case "frame":
      addFrameTransfers(set, reply);
      break;
    case "stateReset":
      addFrameTransfers(set, reply.frame);
      addTransfer(set, reply.campbell);
      addTransfer(set, reply.designParams);
      addTransfer(set, reply.micSettings);
      addTransfer(set, reply.mollierDome);
      addTransfer(set, reply.bladeRows);
      break;
    case "campbell":
      addTransfer(set, reply.campbell);
      break;
    case "probeResult":
      addTransfer(set, reply.raw);
      break;
    case "optResult":
      addTransfer(set, reply.raw);
      break;
    case "audioChunk":
      addTransfer(set, reply.samples);
      break;
    case "engineError":
      addFrameTransfers(set, reply.frame);
      break;
    case "fatal":
      break;
  }
  return Array.from(set);
}

/** Extract all static boot meshes and initial NURBS blade rows as owned TypedArrays. */
export function extractBootGeometry(sim: SteamTurbineSim): BootGeometryBundle {
  const count = sim.mesh_count();
  const meshes: MeshPayload[] = [];
  for (let id = 0; id < count; id++) {
    meshes.push({
      positions: ownedF32(sim.mesh_positions(id)),
      normals: ownedF32(sim.mesh_normals(id)),
      uvs: ownedF32(sim.mesh_uvs(id)),
      indices: ownedU32(sim.mesh_indices(id)),
      capStart: sim.mesh_cap_start(id),
    });
  }
  return {
    meshes,
    continuumGridDims: ownedF64(sim.continuum_grid_dims()),
    bladeRows: ownedF64(sim.blade_rows_flat()),
  };
}

/** Return the last snapshot slice from a packed `TelemetryFrame`. */
export function latestSnapshotSlice(frame: TelemetryFrame): Float64Array {
  const count = frame.stepCount > 0 ? frame.stepCount : 1;
  const start = (count - 1) * frame.snapshotLen;
  return frame.snapshots.subarray(start, start + frame.snapshotLen);
}

/**
 * Stateful fixed-step simulation controller driven inside a dedicated Web Worker
 * (or directly inside a Node test harness).
 */
export class TurbineWorkerController {
  private readonly sim: SteamTurbineSim;
  private readonly host: WorkerHostAdapter;
  private disposed = false;
  private timer: number | null = null;
  private running = true;
  private simRate = 1.0;
  private simDebtS = 0;
  private fastForwardRemainingS = 0;
  private lastTickWallMs: number;
  private epoch = 0;
  private wantDigest = false;
  private stepMs = 3.0;
  private hasMeasuredStep = false;
  private retakenSteps: RetakenStep[] = [];

  constructor(sim: SteamTurbineSim, host: WorkerHostAdapter) {
    this.sim = sim;
    this.host = host;
    this.lastTickWallMs = host.nowMs();
  }

  /** Emit the initial `ready` payload containing geometry, limits, certificates, and boot state. */
  public emitReady(): void {
    if (this.disposed) return;
    const sim = this.sim;
    const frame = this.buildFrame([], true);
    const reply: WorkerReply = {
      type: "ready",
      epoch: this.epoch,
      stepS: FIXED_DT_S,
      geometryReceipt: ownedF64(sim.geometry_receipt_flat()),
      femCertificate: ownedF64(sim.fem_shell_certificate_flat()),
      limits: ownedF64(sim.limits()),
      designParams: ownedF64(sim.design_params_flat()),
      micSettings: ownedF64(sim.mic_settings()),
      mollierDome: ownedF64(sim.mollier_dome()),
      campbell: ownedF64(sim.campbell_data()),
      geometry: extractBootGeometry(sim),
      frame,
    };
    this.emit(reply);
    this.lastTickWallMs = this.host.nowMs();
    this.armTimer();
  }

  public handleMessage(msg: WorkerRequest): void {
    if (this.disposed) return;
    switch (msg.type) {
      case "boot":
        return;
      case "dispose":
        this.dispose();
        return;
      case "setRunning":
        this.running = Boolean(msg.running);
        if (this.running) {
          this.lastTickWallMs = this.host.nowMs();
          this.simDebtS = 0;
          this.armTimer();
        } else if (!this.hasFastForward()) {
          this.simDebtS = 0;
          this.clearTimer();
        }
        return;
      case "setRate":
        if (Number.isFinite(msg.rate) && msg.rate > 0) {
          this.simRate = Math.max(MIN_RATE, Math.min(MAX_RATE, msg.rate));
          if (this.running && !this.hasFastForward()) {
            this.clearTimer();
            this.armTimer();
          }
        }
        return;
      case "setDigestWanted":
        this.wantDigest = Boolean(msg.wanted);
        if (this.wantDigest && !this.running && !this.hasFastForward()) {
          this.emit(this.buildFrame([], true));
        }
        return;
      case "fastForward":
        if (Number.isFinite(msg.seconds) && msg.seconds > 0) {
          this.fastForwardRemainingS = Math.min(3600, this.fastForwardRemainingS + msg.seconds);
          this.simDebtS = 0;
          this.clearTimer();
          this.armTimer(0);
        }
        return;
      case "cancelFastForward":
        this.fastForwardRemainingS = 0;
        this.lastTickWallMs = this.host.nowMs();
        if (!this.running) {
          this.clearTimer();
        }
        return;
      case "control":
        this.applyControl(msg.name, msg.value);
        return;
      case "setMicPos":
        if (Number.isFinite(msg.x) && Number.isFinite(msg.y) && Number.isFinite(msg.z)) {
          this.sim.set_mic_pos(msg.x, msg.y, msg.z);
        }
        return;
      case "resetTrips":
        this.sim.set_manual_trip(false);
        this.sim.reset_trips();
        if (!this.running && !this.hasFastForward()) {
          this.emit(this.buildFrame([], this.wantDigest));
        }
        return;
      case "refreshCampbell":
        this.sim.refresh_campbell();
        this.emit({
          type: "campbell",
          epoch: this.epoch,
          campbell: ownedF64(this.sim.campbell_data()),
        });
        return;
      case "reset":
        this.beginRestart(msg.epoch);
        this.sim.reset(Boolean(msg.coldStart));
        if (msg.initialLoadSetpoint !== undefined && Number.isFinite(msg.initialLoadSetpoint)) {
          this.sim.set_load_setpoint(msg.initialLoadSetpoint);
        }
        this.sim.refresh_campbell();
        this.emit({
          type: "stateReset",
          epoch: this.epoch,
          label: msg.label,
          campbell: ownedF64(this.sim.campbell_data()),
          frame: this.buildFrame([], true),
        });
        this.armTimer();
        return;
      case "resetToDefaults":
        this.beginRestart(msg.epoch);
        this.sim.reset_to_defaults();
        this.sim.refresh_campbell();
        this.emit({
          type: "stateReset",
          epoch: this.epoch,
          label: msg.label,
          campbell: ownedF64(this.sim.campbell_data()),
          designParams: ownedF64(this.sim.design_params_flat()),
          micSettings: ownedF64(this.sim.mic_settings()),
          mollierDome: ownedF64(this.sim.mollier_dome()),
          bladeRows: ownedF64(this.sim.blade_rows_flat()),
          frame: this.buildFrame([], true),
        });
        this.armTimer();
        return;
      case "applyExperiment": {
        const exp = EXPERIMENTS.find((e) => e.id === msg.experimentId);
        if (!exp) {
          this.running = false;
          this.fastForwardRemainingS = 0;
          this.simDebtS = 0;
          this.clearTimer();
          this.emit({
            type: "engineError",
            epoch: msg.epoch,
            message: `Unknown experiment id: ${msg.experimentId}`,
            frame: this.buildFrame([], true),
          });
          return;
        }
        this.beginRestart(msg.epoch);
        exp.apply(this.sim);
        this.emit({
          type: "stateReset",
          epoch: this.epoch,
          label: msg.label,
          campbell: ownedF64(this.sim.campbell_data()),
          frame: this.buildFrame([], true),
        });
        this.armTimer();
        return;
      }
      case "applyDesign": {
        const p = msg.params;
        this.beginRestart(msg.epoch);
        this.sim.apply_design_params(
          p.tipClearanceMm,
          p.hpReaction,
          p.lpLastBladeHM,
          p.bearingClearanceUm,
          p.bearingPreload,
          p.casingWallMm,
        );
        this.sim.refresh_campbell();
        const applied = ownedF64(this.sim.design_params_flat());
        const tip = applied[0] ?? p.tipClearanceMm;
        const react = applied[1] ?? p.hpReaction;
        const lpBl = applied[2] ?? p.lpLastBladeHM;
        const brgC = applied[3] ?? p.bearingClearanceUm;
        const prel = applied[4] ?? p.bearingPreload;
        const wall = applied[5] ?? p.casingWallMm;
        this.emit({
          type: "stateReset",
          epoch: this.epoch,
          label:
            `Design applied: tip ${tip.toFixed(2)} mm, reaction ${react.toFixed(2)}, ` +
            `LP blade ${lpBl.toFixed(3)} m, bearing ${brgC.toFixed(0)} µm / ` +
            `preload ${prel.toFixed(2)}, wall ${wall.toFixed(0)} mm (plant rebuilt warm)`,
          campbell: ownedF64(this.sim.campbell_data()),
          designParams: applied,
          bladeRows: ownedF64(this.sim.blade_rows_flat()),
          frame: this.buildFrame([], true),
        });
        this.armTimer();
        return;
      }
      case "runOpt": {
        const obj = Math.trunc(msg.objectiveId);
        const evals = Math.max(1, Math.min(2000, Math.trunc(msg.maxEvals)));
        const t0 = this.host.nowMs();
        const raw = ownedF64(this.sim.run_design_optimization(obj, evals));
        const wallMs = Math.max(0, this.host.nowMs() - t0);
        // Do not convert wall time spent inside fs-dfo into a huge simulation-time debt spike.
        this.lastTickWallMs = this.host.nowMs();
        this.emit({ type: "optResult", requestId: msg.requestId, raw, wallMs });
        return;
      }
      case "probe": {
        if (!Number.isFinite(msg.zM) || !Number.isFinite(msg.rM)) {
          return;
        }
        const raw = ownedF64(this.sim.probe_continuum(msg.zM, msg.rM));
        this.emit({ type: "probeResult", requestId: msg.requestId, zM: msg.zM, rM: msg.rM, raw });
        return;
      }
      case "audioRequest": {
        const n = Math.max(1, Math.min(MAX_AUDIO_FRAMES, Math.trunc(msg.frames)));
        const samples = ownedF32(this.sim.render_audio_block(n));
        this.emit({
          type: "audioChunk",
          requestId: msg.requestId,
          requestedFrames: msg.frames,
          samples,
          forPlayback: Boolean(msg.forPlayback),
          audioEpoch: msg.audioEpoch,
        });
        return;
      }
    }
  }

  /** Execute one fixed-step scheduler slice (public so Node tests can step deterministically). */
  public tickOnce(): void {
    this.timer = null;
    if (this.disposed) return;

    const nowMs = this.host.nowMs();
    const rawWallS = Math.max(0, (nowMs - this.lastTickWallMs) * 0.001);
    const dtWallS = Math.min(MAX_WALL_DT_S, rawWallS);
    this.lastTickWallMs = nowMs;

    const accepted: Float64Array[] = [];
    const burstStartMs = nowMs;
    let failed = false;

    if (this.hasFastForward()) {
      this.simDebtS = 0;
      while (this.hasFastForward()) {
        if (accepted.length > 0 && this.host.nowMs() - burstStartMs >= FAST_FORWARD_BUDGET_MS) {
          break;
        }
        const snap = this.advanceSingleFixedStep();
        if (!snap) {
          failed = true;
          this.fastForwardRemainingS = 0;
          break;
        }
        accepted.push(snap);
        this.fastForwardRemainingS -= FIXED_DT_S;
      }
      if (!this.hasFastForward()) {
        this.fastForwardRemainingS = 0;
      }
      // Reset wall reference so leaving fast-forward starts live debt cleanly from zero.
      this.lastTickWallMs = this.host.nowMs();
    } else if (this.running) {
      this.simDebtS += dtWallS * this.simRate;
      while (this.simDebtS > FIXED_DT_S - 1e-9) {
        if (
          accepted.length >= MAX_LIVE_STEPS_PER_BURST ||
          (accepted.length > 0 && this.host.nowMs() - burstStartMs >= WORKER_TICK_BUDGET_MS)
        ) {
          // Engine cannot keep up with the requested rate: cap residual debt instead of spiraling;
          // the page's measured RTF reflects the achieved rate directly from the engine clock.
          this.simDebtS = Math.min(this.simDebtS, FIXED_DT_S);
          break;
        }
        const snap = this.advanceSingleFixedStep();
        if (!snap) {
          failed = true;
          this.simDebtS = 0;
          break;
        }
        accepted.push(snap);
        this.simDebtS -= FIXED_DT_S;
      }
    } else {
      this.simDebtS = 0;
      return;
    }

    if (failed) {
      this.running = false;
      this.fastForwardRemainingS = 0;
      this.simDebtS = 0;
      this.clearTimer();
      this.emit({
        type: "engineError",
        epoch: this.epoch,
        message: this.sim.last_error() || "the engine refused the step",
        frame: this.buildFrame(accepted, true),
      });
      return;
    }

    if (accepted.length > 0) {
      this.emit(this.buildFrame(accepted, this.wantDigest));
    }

    this.armTimer();
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.clearTimer();
    this.sim.free();
  }

  private hasFastForward(): boolean {
    return this.fastForwardRemainingS > 0.5 * FIXED_DT_S;
  }

  private beginRestart(epoch: number): void {
    this.clearTimer();
    this.epoch = epoch;
    this.simDebtS = 0;
    this.fastForwardRemainingS = 0;
    this.retakenSteps = [];
    this.lastTickWallMs = this.host.nowMs();
  }

  private advanceSingleFixedStep(): Float64Array | null {
    const t0 = this.host.nowMs();
    const pieces = this.advance(FIXED_DT_S, MAX_STEP_HALVINGS);
    const dtMs = Math.max(0, this.host.nowMs() - t0);
    if (pieces === 0) return null;
    this.stepMs = this.hasMeasuredStep ? 0.85 * this.stepMs + 0.15 * dtMs : dtMs;
    this.hasMeasuredStep = true;
    const snap = this.sim.snapshot();
    if (pieces > 1) this.retakenSteps.push({ timeS: snap[0]!, pieces });
    return snap;
  }

  /**
   * Cover `dtS` with as few engine steps as the engine accepts; returns their number, or 0 when
   * even the smallest one is refused. A refused step leaves the plant unchanged, so its interval
   * can be taken again in two halves; each half passes the same conservation audits.
   */
  private advance(dtS: number, halvingsLeft: number): number {
    if (this.sim.step(dtS)) return 1;
    if (halvingsLeft === 0) return 0;
    const first = this.advance(0.5 * dtS, halvingsLeft - 1);
    if (first === 0) return 0;
    const second = this.advance(0.5 * dtS, halvingsLeft - 1);
    return second === 0 ? 0 : first + second;
  }

  private buildFrame(accepted: Float64Array[], includeDigest: boolean): TelemetryFrame {
    const stepCount = accepted.length;
    let snapshots: Float64Array;
    let snapshotLen: number;
    if (stepCount === 0) {
      const s = ownedF64(this.sim.snapshot());
      snapshots = s;
      snapshotLen = s.length;
    } else if (stepCount === 1) {
      const s = ownedF64(accepted[0]!);
      snapshots = s;
      snapshotLen = s.length;
    } else {
      snapshotLen = accepted[0]!.length;
      snapshots = new Float64Array(stepCount * snapshotLen);
      for (let i = 0; i < stepCount; i++) {
        snapshots.set(accepted[i]!, i * snapshotLen);
      }
    }
    const retakenSteps = this.retakenSteps;
    this.retakenSteps = [];
    return {
      type: "frame",
      epoch: this.epoch,
      retakenSteps,
      snapshots,
      snapshotLen,
      stepCount,
      stageProfile: ownedF64(this.sim.stage_profile_flat()),
      continuumField: ownedF32(this.sim.continuum_field_flat()),
      orbitHistory: ownedF32(this.sim.orbit_history()),
      mollierPath: ownedF64(this.sim.mollier_path()),
      stateDigest: includeDigest ? this.sim.state_digest_hex() : null,
      fastForwardRemainingS: this.fastForwardRemainingS,
      stepMs: this.stepMs,
    };
  }

  private applyControl(name: ControlName, value: number | boolean): void {
    const sim = this.sim;
    if (name === "grid_breaker") {
      sim.set_grid_breaker(Boolean(value));
      return;
    }
    if (name === "manual_trip") {
      sim.set_manual_trip(Boolean(value));
      return;
    }
    const v = Number(value);
    if (!Number.isFinite(v)) return;
    switch (name) {
      case "load_setpoint":
        sim.set_load_setpoint(v);
        break;
      case "extraction_demand":
        sim.set_extraction_demand(v);
        break;
      case "live_steam_bar":
        sim.set_live_steam_bar(v);
        break;
      case "live_steam_temp_c":
        sim.set_live_steam_temp_c(v);
        break;
      case "speed_ref_rpm":
        sim.set_speed_ref_rpm(v);
        break;
      case "excitation_pu":
        sim.set_excitation_pu(v);
        break;
      case "condenser_air_fraction":
        sim.set_condenser_air_fraction(v);
        break;
      case "cw_flow_frac":
        sim.set_cw_flow_frac(v);
        break;
      case "cw_inlet_temp_c":
        sim.set_cw_inlet_temp_c(v);
        break;
      case "rotor_unbalance_g_mm":
        sim.set_rotor_unbalance_g_mm(v);
        break;
      case "oil_whip_destabilize":
        sim.set_oil_whip_destabilize(v);
        sim.refresh_campbell();
        this.emit({ type: "campbell", epoch: this.epoch, campbell: ownedF64(sim.campbell_data()) });
        break;
      case "lube_oil_pressure_frac":
        sim.set_lube_oil_pressure_frac(v);
        sim.refresh_campbell();
        this.emit({ type: "campbell", epoch: this.epoch, campbell: ownedF64(sim.campbell_data()) });
        break;
      case "mic_gain":
        sim.set_mic_gain(v);
        break;
    }
  }

  private armTimer(explicitDelayMs?: number): void {
    if (this.disposed || this.timer !== null) return;
    if (!this.running && !this.hasFastForward()) return;
    let delayMs: number;
    if (explicitDelayMs !== undefined) {
      delayMs = Math.max(0, explicitDelayMs);
    } else if (this.hasFastForward()) {
      delayMs = 0;
    } else {
      const remainingSimS = Math.max(0, FIXED_DT_S - this.simDebtS);
      const targetMs = (remainingSimS / Math.max(MIN_RATE, this.simRate)) * 1000;
      delayMs = Math.max(0, Math.min(20, Math.floor(targetMs)));
    }
    this.timer = this.host.schedule(() => this.tickOnce(), delayMs);
  }

  private clearTimer(): void {
    if (this.timer !== null) {
      this.host.cancel(this.timer);
      this.timer = null;
    }
  }

  private emit(reply: WorkerReply): void {
    if (this.disposed) return;
    this.host.post(reply, collectReplyTransfers(reply));
  }
}
