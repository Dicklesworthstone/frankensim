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

// Older engines accept an exhaust_fan request but silently use the rated airflow.
// A comparison omits the base hood rows. Check the base once on that path until
// this worker has actually seen the engine solve a requested fan.
let observedFan = false;
function missingFan(id) {
  throw new Error(`No exhaust fan result for ${id}. Check the hood inputs and use an engine with exhaust fan support.`);
}

function checkExhaustFans(request, report, changes) {
  const hoods = JSON.parse(request).operation?.ventilation?.hoods ?? {};
  if (changes) {
    // A new fan has no base reading, so its power must appear in that
    // option's metric changes even if the objective is unrelated to airflow.
    let options;
    for (const [index, option] of JSON.parse(changes).options.entries()) {
      const added = new Set();
      for (const { op, patch } of option.ops) {
        if (op !== "set_operation") continue;
        const ventilation = patch.ventilation;
        if (ventilation === null || ventilation?.hoods === null) added.clear();
        for (const [id, hood] of Object.entries(ventilation?.hoods ?? {})) {
          if (hood === null || hood.exhaust_fan === null) added.delete(id);
          else if (Object.hasOwn(hood, "exhaust_fan") && !hoods[id]?.exhaust_fan) added.add(id);
        }
      }
      for (const id of added) {
        options ??= JSON.parse(report).options;
        const path = `ventilation.hoods[${id}].exhaust_fan.electrical_power_w`;
        if (!options[index]?.metric_changes?.some((m) => m.path === path && Number.isFinite(m.after))) missingFan(id);
      }
    }
    if (observedFan) return;
  }
  const requested = Object.keys(hoods).filter((id) => hoods[id]?.exhaust_fan);
  if (!requested.length) return;
  const rows = JSON.parse(changes ? kitchenRun(request) : report).ventilation?.hoods ?? [];
  for (const id of requested) {
    if (!rows.some((row) => row.hood_id === id && Number.isFinite(row.exhaust_fan?.electrical_power_w))) missingFan(id);
  }
  observedFan = true;
}

self.onmessage = async ({ data }) => {
  const { id, request, changes } = data;
  try {
    await ready;
    const t = performance.now();
    if (changes) {
      const w = kitchenWhatIf(request, changes);
      const [json, html] = [w.json, w.html];
      w.free();
      checkExhaustFans(request, json, changes);
      self.postMessage({ type: "result", id, kind: "whatif", json, html, ms: performance.now() - t });
    } else {
      const json = kitchenRun(request);
      checkExhaustFans(request, json);
      self.postMessage({ type: "result", id, kind: "run", json, ms: performance.now() - t });
    }
  } catch (e) {
    self.postMessage({ type: "error", id, error: String((e && e.message) || e) });
  }
};
