// Runs kitchen-run and kitchen-whatif (fs-cli's kitchen modules compiled to wasm32) off the main
// thread. The request and change set arrive as text and the reports leave as text; nothing is
// fetched except the module itself.
import init, { kitchenRun, kitchenWhatIf } from "./wasm-pkg-run/fs_kitchen_run.js";

const started = performance.now();
const ready = init({ module_or_path: new URL("./wasm-pkg-run/fs_kitchen_run_bg.wasm", import.meta.url) }).then(
  () => {
    self.postMessage({ type: "ready", loadMs: performance.now() - started });
  },
  (e) => {
    self.postMessage({ type: "failed", error: String((e && e.message) || e) });
    throw e;
  },
);

self.onmessage = async ({ data }) => {
  const { id, request, changes } = data;
  try {
    await ready;
    const t = performance.now();
    if (changes) {
      const w = kitchenWhatIf(request, changes);
      const [json, html] = [w.json, w.html];
      w.free();
      self.postMessage({ type: "result", id, kind: "whatif", json, html, ms: performance.now() - t });
    } else {
      const json = kitchenRun(request);
      self.postMessage({ type: "result", id, kind: "run", json, ms: performance.now() - t });
    }
  } catch (e) {
    self.postMessage({ type: "error", id, error: String((e && e.message) || e) });
  }
};
