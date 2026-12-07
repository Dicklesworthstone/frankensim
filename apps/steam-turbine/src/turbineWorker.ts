// Dedicated ES-module Web Worker hosting the FrankenSim Steam Turbine WASM engine.
//
// Owns the single `SteamTurbineSim` instance off the browser main thread, advances the plant
// in fixed 20 ms steps (`FIXED_DT_S`), streams every accepted snapshot plus GPU continuum/orbit/
// stage-profile buffers back via zero-copy transferables, and services probes, 48 kHz audio
// blocks, and fs-dfo CMA-ES + Nelder-Mead optimizations without stalling WebGL rendering.

import initWasm, { SteamTurbineSim } from "./wasm-pkg/fs_steam_turbine";
import {
  TurbineWorkerController,
  type WorkerReply,
  type WorkerRequest,
} from "./turbineWorkerCore";

const workerScope = self as unknown as {
  postMessage: (message: WorkerReply, transfer?: Transferable[]) => void;
  addEventListener: (type: "message", listener: (event: MessageEvent<WorkerRequest>) => void) => void;
};

let controller: TurbineWorkerController | null = null;
let booting = false;
const queuedBeforeReady: WorkerRequest[] = [];

function postFatal(err: unknown): void {
  const message = err instanceof Error ? err.message : String(err);
  workerScope.postMessage({ type: "fatal", message });
}

async function bootEngine(): Promise<void> {
  if (controller !== null || booting) return;
  booting = true;
  try {
    await initWasm();
    const sim = new SteamTurbineSim();
    const ctrl = new TurbineWorkerController(sim, {
      nowMs: () => performance.now(),
      post: (reply, transfer) => workerScope.postMessage(reply, transfer),
      schedule: (fn, delayMs) =>
        self.setTimeout(() => {
          try {
            fn();
          } catch (err) {
            postFatal(err);
          }
        }, delayMs),
      cancel: (handle) => self.clearTimeout(handle),
    });
    controller = ctrl;
    ctrl.emitReady();
    while (queuedBeforeReady.length > 0) {
      const next = queuedBeforeReady.shift()!;
      ctrl.handleMessage(next);
    }
  } catch (err) {
    booting = false;
    queuedBeforeReady.length = 0;
    postFatal(err);
  }
}

workerScope.addEventListener("message", (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (!msg) return;
  if (msg.type === "boot") {
    void bootEngine();
    return;
  }
  if (controller === null) {
    if (msg.type === "dispose") {
      queuedBeforeReady.length = 0;
      return;
    }
    queuedBeforeReady.push(msg);
    return;
  }
  try {
    controller.handleMessage(msg);
  } catch (err) {
    postFatal(err);
  }
});
