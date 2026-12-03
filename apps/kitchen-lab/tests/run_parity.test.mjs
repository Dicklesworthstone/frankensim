/**
 * WASM side of the browser build's parity (bead frankensim-hzfis.17).
 *
 * Loads the built `public/live/wasm-pkg-run/fs_kitchen_run_bg.wasm` (fs-cli's kitchen modules,
 * compiled unchanged for wasm32) in Node, runs kitchen-run and kitchen-whatif on the five exemplar
 * fixtures in crates/fs-cli/tests/kitchen_wasm_parity/, and checks every output's SHA-256 against
 * parity.json, the digests crates/fs-cli/tests/kitchen_wasm_parity.rs checks the native binary's
 * files against. Equal digests mean byte-identical reports. Also checks the module's size against
 * the kitchen twin module the lab page already loads.
 *
 * One log line per exemplar: native digest, WASM digest, bytes, ms.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PKG = path.resolve(HERE, "../public/live/wasm-pkg-run");
const FIXTURES = path.resolve(HERE, "../../../crates/fs-cli/tests/kitchen_wasm_parity");
const MANIFEST = path.resolve(HERE, "../public/live/wasm-manifest.json");
const EXEMPLARS = [
  "mall_qsr_400",
  "freestanding_qsr_1450",
  "fast_casual_1100",
  "fine_dining_950",
  "commissary_catering_3200",
];

const sha256 = (text) => createHash("sha256").update(text).digest("hex");
const bytes = (text) => Buffer.byteLength(text, "utf8");

let modPromise = null;
function load() {
  if (!modPromise) {
    modPromise = (async () => {
      const mod = await import(path.join(PKG, "fs_kitchen_run.js"));
      await mod.default({ module_or_path: readFileSync(path.join(PKG, "fs_kitchen_run_bg.wasm")) });
      return mod;
    })();
  }
  return modPromise;
}

test("the module is no larger than the kitchen twin module the lab page loads", () => {
  const manifest = JSON.parse(readFileSync(MANIFEST, "utf8"));
  const run = manifest.engines.kitchen_run;
  const twin = manifest.engines.kitchen_twin;
  const wasm = readFileSync(path.join(PKG, "fs_kitchen_run_bg.wasm"));
  assert.equal(wasm.length, run.bytes, "wasm-manifest.json bytes");
  assert.equal(createHash("sha256").update(wasm).digest("hex"), run.sha256, "wasm-manifest.json sha256");
  console.log(`case=kitchen-wasm-size run_bytes=${wasm.length} twin_bytes=${twin.bytes}`);
  assert.ok(wasm.length < twin.bytes, `${wasm.length} bytes is over the ${twin.bytes}-byte budget`);
});

for (const name of EXEMPLARS) {
  test(`${name}: kitchen-run and kitchen-whatif bytes equal the native binary's`, async () => {
    const { kitchenRun, kitchenWhatIf } = await load();
    const parity = JSON.parse(readFileSync(path.join(FIXTURES, "parity.json"), "utf8"));
    const want = parity.cases[name];
    const request = readFileSync(path.join(FIXTURES, `${name}.request.json`), "utf8");
    const changes = readFileSync(path.join(FIXTURES, `${name}.changes.json`), "utf8");
    assert.equal(sha256(request), want.request_sha256, "fixture changed since parity.json");
    assert.equal(sha256(changes), want.changes_sha256, "fixture changed since parity.json");

    let t = performance.now();
    const run = kitchenRun(request);
    const runMs = performance.now() - t;
    t = performance.now();
    const whatif = kitchenWhatIf(request, changes);
    const [json, html] = [whatif.json, whatif.html];
    whatif.free();
    const whatifMs = performance.now() - t;

    const got = {
      kitchen_run_sha256: sha256(run),
      kitchen_whatif_sha256: sha256(json),
      report_html_sha256: sha256(html),
    };
    console.log(
      `case=kitchen-wasm-parity side=wasm exemplar=${name}` +
        ` kitchen_run native=${want.kitchen_run_sha256} wasm=${got.kitchen_run_sha256} bytes=${bytes(run)}` +
        ` whatif native=${want.kitchen_whatif_sha256} wasm=${got.kitchen_whatif_sha256} bytes=${bytes(json)}` +
        ` report_html native=${want.report_html_sha256} wasm=${got.report_html_sha256} bytes=${bytes(html)}` +
        ` run_ms=${runMs.toFixed(1)} whatif_ms=${whatifMs.toFixed(1)}`,
    );
    assert.equal(bytes(run), want.kitchen_run_bytes, "kitchen_run.json bytes");
    assert.equal(got.kitchen_run_sha256, want.kitchen_run_sha256, "kitchen_run.json");
    assert.equal(got.kitchen_whatif_sha256, want.kitchen_whatif_sha256, "kitchen_whatif.json");
    assert.equal(got.report_html_sha256, want.report_html_sha256, "report.html");
  });
}

test("a malformed request is refused with kitchen-run's own message", async () => {
  const { kitchenRun } = await load();
  assert.throws(() => kitchenRun("{}"), /request schema must be/);
  assert.throws(() => kitchenRun("not json"), /request JSON/);
});
