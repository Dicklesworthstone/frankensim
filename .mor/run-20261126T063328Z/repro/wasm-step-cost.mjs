// Throwaway probe: wall time of one kernel step inside V8 (same engine as Chrome),
// using the web-target wasm-bindgen package built by `npm run wasm`.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const pkg = process.argv[2];
const bytes = readFileSync(`${pkg}/fs_flyer_wasm_bg.wasm`);
const mod = await import(pathToFileURL(`${pkg}/fs_flyer_wasm.js`).href);
const wasm = await mod.default({ module_or_path: bytes });
function bench(label, make, dt, steps) {
  const sim = make();
  for (let i = 0; i < 6; i += 1) sim.advance(dt, 1);
  const t0 = performance.now();
  let ok = 0;
  try {
    for (let i = 0; i < steps; i += 1) { sim.advance(dt, 1); ok += 1; }
  } catch (e) {
    console.log(`  ${label}: refused after ${ok} steps: ${String(e).slice(0, 200)}`);
  }
  const ms = (performance.now() - t0) / Math.max(ok, 1);
  const s = JSON.parse(sim.snapshot_json()).ok;
  console.log(`${label.padEnd(14)} dt=${dt.toFixed(4)}  ${ms.toFixed(2).padStart(7)} ms/step  x=${s.x_m.toFixed(2)} h=${s.altitude_m.toFixed(2)} V=${s.airspeed_mps.toFixed(2)} lattice=${s.used_weissinger_bemt}`);
}
console.log(`node ${process.version} ${process.arch} | wasm ${bytes.length} bytes`);
for (const dt of [1 / 120, 1 / 60, 1 / 30]) bench("rail->flight", () => new mod.FlyerDynamicAircraft(), dt, 90);
for (const dt of [1 / 60, 1 / 30]) bench("catapult", () => mod.FlyerDynamicAircraft.huffman_catapult(), dt, 60);
