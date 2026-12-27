/** One requested sample at a time. Rendering and slider input never wait for a cycle solve. */
import { createInitialCarrierState, createInitialWalkinState, type CarrierConfig, type CarrierState, type WalkinConfig, type WalkinState } from "./physicsKernels";
import { loadKitchenPhysics } from "./wasmBridge";
import { WasmColdChainDriver, type WasmColdChainOptions, type WasmColdChainTelemetry } from "./wasmLiveDrivers";

export type ColdRequest = {
  mode: "walkin" | "carrier";
  trial: number;
  dt: number;
  walkin: WalkinConfig;
  carrier: CarrierConfig;
  options: WasmColdChainOptions;
};

export type ColdReply =
  | { mode: "walkin"; trial: number; state: WalkinState; cycle: WasmColdChainTelemetry }
  | { mode: "carrier"; trial: number; state: CarrierState }
  | { mode: "unavailable" };

const scope = self as unknown as {
  onmessage: (e: MessageEvent<ColdRequest>) => void;
  postMessage(reply: ColdReply): void;
};

// Rust advances both submodels together and resets both if pan depth changes.
// Keep the inactive inputs frozen in each rig until its own trial restarts.
const runs: Partial<Record<ColdRequest["mode"], { setup: ColdRequest; driver: WasmColdChainDriver }>> = {};

scope.onmessage = async ({ data }) => {
  const { mode, trial, dt } = data;
  try {
    let run = runs[mode];
    if (!run) {
      const driver = new WasmColdChainDriver(await loadKitchenPhysics(), data.walkin, data.carrier, data.options);
      run = runs[mode] = { setup: data, driver };
    } else if (run.setup.trial !== trial) {
      run.driver.syncConfig(data.walkin, data.carrier, true, data.options);
      run.setup = data;
    }
    const { walkin, carrier, options } = run.setup;
    if (mode === "walkin") {
      const state = createInitialWalkinState();
      const cycle = run.driver.stepWalkin(dt, walkin, carrier, state, options);
      scope.postMessage({ mode, trial, state, cycle });
    } else {
      const state = createInitialCarrierState(carrier);
      run.driver.stepCarrier(dt, walkin, carrier, state, options);
      scope.postMessage({ mode, trial, state });
    }
  } catch {
    scope.postMessage({ mode: "unavailable" });
  }
};
