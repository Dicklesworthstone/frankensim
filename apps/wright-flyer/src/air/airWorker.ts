// The air worker: a second copy of the engine's package that flies nothing. It answers the page's
// questions about the air, so that the flight and the drawing never wait for them.

import init, * as pkg from "../wasm-pkg/fs_flyer_wasm.js";
import { loadFlyerWasmBytes } from "../kernel/wasmVariant.ts";
import type { AirAsk, AirReply } from "./airProtocol.ts";
import { AirTracer } from "./airTracer.ts";

let ready: Promise<AirTracer> | null = null;

async function load(): Promise<AirTracer> {
  const { bytes } = await loadFlyerWasmBytes("auto", {
    plain: new URL("../wasm-pkg/fs_flyer_wasm_bg.wasm", import.meta.url),
    simd: new URL("../wasm-pkg/fs_flyer_wasm_simd_bg.wasm", import.meta.url),
  });
  await init({ module_or_path: bytes });
  return new AirTracer(pkg.FlyerAirView);
}

function post(reply: AirReply): void {
  const buffers: ArrayBufferLike[] = [];
  if ("ms" in reply) {
    for (const words of [
      reply.forces,
      reply.wind?.at,
      reply.wind?.velocity,
      reply.streamlines?.at,
      reply.streamlines?.speed,
      reply.vortices,
      reply.smoke?.at,
      reply.track,
      reply.probe?.history,
    ]) {
      if (words !== null && words !== undefined) buffers.push(words.buffer);
    }
  }
  (self as unknown as Worker).postMessage(reply, buffers as ArrayBuffer[]);
}

self.addEventListener("message", (event: MessageEvent<AirAsk>) => {
  const ask = event.data;
  ready ??= load();
  ready
    .then((tracer) => post(tracer.answer(ask)))
    .catch((err: unknown) => {
      // Built again on the next question: a step the engine cannot read leaves nothing half done behind.
      ready = null;
      post({ id: ask.id, fault: err instanceof Error ? err.message : String(err) });
    });
});
