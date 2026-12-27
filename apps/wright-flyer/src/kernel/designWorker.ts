// The design worker: a copy of the engine's package that flies nothing. It says how an aircraft moves in pitch
// before anyone flies it, so that a flight and the drawing never wait for the answer.

import init, * as pkg from "../wasm-pkg/fs_flyer_wasm.js";
import { loadFlyerWasmBytes } from "./wasmVariant.ts";

/** One question: a design's six numbers (`designValues`). */
export interface DesignAsk {
  id: number;
  design: Float64Array;
}

/** The engine's `flyer_pitch_stability`; why it refuses the design; or what is wrong with the engine itself. */
export type DesignReply = { id: number } & ({ stability: string } | { refused: string } | { fault: string });

let ready: Promise<unknown> | null = null;

const words = (err: unknown): string => (err instanceof Error ? err.message : String(err));

async function loadWasm(): Promise<void> {
  const { bytes } = await loadFlyerWasmBytes("auto", {
    plain: new URL("../wasm-pkg/fs_flyer_wasm_bg.wasm", import.meta.url),
    simd: new URL("../wasm-pkg/fs_flyer_wasm_simd_bg.wasm", import.meta.url),
  });
  await init({ module_or_path: bytes });
}

self.addEventListener("message", (event: MessageEvent<DesignAsk>) => {
  const { id, design } = event.data;
  const post = (reply: DesignReply): void => (self as unknown as Worker).postMessage(reply);
  ready ??= loadWasm();
  ready.then(
    () => {
      try {
        post({ id, stability: pkg.flyer_pitch_stability(design) });
      } catch (err) {
        // The engine returns its refusals as text. An error is a broken engine, which the next question loads afresh.
        if (typeof err === "string") {
          post({ id, refused: err });
        } else {
          ready = null;
          post({ id, fault: words(err) });
        }
      }
    },
    (err: unknown) => {
      ready = null;
      post({ id, fault: words(err) });
    },
  );
});
