import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadKitchenBilling, loadKitchenWasmRuntime } from "./wasmBridge";
import { compareDemand } from "./fleetBills";
import { panCooling, panReading, pans } from "./panStudy";
import { EXEMPLARS } from "./exemplars";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PARITY_DIR = path.resolve(HERE, "../../../../crates/fs-cli/tests/kitchen_wasm_parity");

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

describe("apps/kitchen-web real compiled Rust/WASM physics & CLI parity", () => {
  test("the six measured setups use the correct pan, room and insert", () => {
    expect(pans.length).toBe(6);
    for (const row of pans) {
      const cooling = panCooling(row);
      expect(cooling.products[0].card).toBe("sauce-marinara-tomato");
      expect(cooling.containers[0].food_depth_m).toBe(row.id.includes("2in") ? 0.051 : 0.076);
      const device = cooling.devices[0];
      expect(device.air_speed_m_s).toBe(row.id.endsWith("freezer") ? 2.563 : 1.341);
      if (row.id.endsWith("ice-bath")) {
        expect(device.insert_m![2]).toBeCloseTo(row.id.includes("2in") ? 0.102 : 0.152, 9);
      } else {
        expect(device.air_k).toBeCloseTo(row.id.endsWith("freezer") ? 255.35 : 277.05, 9);
      }
    }
  });

  test("the 3-inch freezer pan reports the actual probe, warmest point and missed crossings", async () => {
    const engine = await loadKitchenBilling();
    const row = pans.find((p) => p.id.endsWith("3in-walkin-freezer"))!;
    const request = JSON.parse(readFileSync(path.join(PARITY_DIR, "mall_qsr_400.request.json"), "utf8"));
    request.operation.cooling = panCooling(row);
    const report = engine.runKitchenScreen(JSON.stringify(request));
    const source = JSON.parse(report).cooling.runs[0];
    const result = panReading(report, row);
    expect(result.core).toEqual([source.core.stage1_min.toFixed(1), source.core.total_min.toFixed(1)]);
    expect(result.warmest).toEqual([source.worst.stage1_min.toFixed(1), source.worst.total_min.toFixed(1)]);
    expect(result.core).not.toEqual(result.warmest);
    expect(result.passes).toBe(source.worst.stage1_min <= 120 && source.worst.total_min <= 360);
    expect(() => panReading(report, pans.find((p) => p.depth_cm === 5.1)!)).toThrow();
    const slower = pans.find((p) => p.id.endsWith("3in-walkin-refrigerator"))!;
    request.operation.cooling = panCooling(slower);
    request.operation.cooling.horizon_h = 6;
    const short = panReading(engine.runKitchenScreen(JSON.stringify(request)), slower);
    expect(short.core[1]).toBe("Unreached");
    expect(short.passes).toBe(false);
  }, 120_000);

  test("fleet bills price the five actual schedules and replay the rate change", async () => {
    const engine = await loadKitchenBilling();
    const parity = JSON.parse(readFileSync(path.join(PARITY_DIR, "parity.json"), "utf8"));
    for (const { id } of EXEMPLARS) {
      const request = readFileSync(path.join(PARITY_DIR, id + ".request.json"), "utf8");
      const changes = readFileSync(path.join(PARITY_DIR, id + ".changes.json"), "utf8");
      const reference = engine.runKitchenWhatIf(request, changes);
      expect(sha256Hex(reference.json)).toBe(parity.cases[id].kitchen_whatif_sha256);
      const expected = JSON.parse(reference.json).options[0].objective;
      const cost = compareDemand(engine, request, 25);
      expect([cost.before, cost.after, cost.delta]).toEqual([expected.before, expected.after, expected.delta]);
      expect(engine.runKitchenWhatIf(request, cost.changes).html).toBe(cost.html);
      expect(compareDemand(engine, request, cost.originalRate).delta).toBe(0);
      expect(compareDemand(engine, request, 0).delta).toBeCloseTo(-cost.originalRate * cost.peak, 1);
      const unpriced = JSON.parse(request);
      delete unpriced.operation.tariff;
      expect(() => compareDemand(engine, JSON.stringify(unpriced), 25)).toThrow();
    }
  }, 30_000);
  test("loads fs_kitchen_engine_bg.wasm with 21 FrankenSim crates, conservation ledger closure, and bit-exact determinism", async () => {
    const rt = await loadKitchenWasmRuntime();
    expect(rt.engineInfo).toContain("21 FrankenSim crates");
    expect(rt.engineInfo).toContain("10 embedded kitchen-v1 matdb packs");
    expect(rt.matdbCatalogDigest.length).toBeGreaterThanOrEqual(16);
    expect(rt.studioSchemaVersion).toBeGreaterThanOrEqual(1);
    expect(rt.studioFallbackMask).toBe(0);

    const simA = rt.createKitchenTwin();
    const simB = rt.createKitchenTwin();
    try {
      // Step Lab 1 (cast-iron induction + 10-cell ALE steak + fs-system Ledger) for 180 s
      // (matching apps/kitchen-lab/tests/wasm_engine.test.mjs so pan reaches full sear heat).
      for (let i = 0; i < 90; i++) {
        expect(simA.step_frame(2.0)).toBeGreaterThan(0);
        expect(simB.step_frame(2.0)).toBeGreaterThan(0);
      }
      expect(simA.last_error()).toBe("");
      expect(simA.state_digest_hex()).toBe(simB.state_digest_hex());

      const snap = simA.snapshot();
      expect(snap.length).toBe(128);
      // Cast-iron induction coupled power > 1.8 kW, core warms > 18 C, sear face leads core.
      expect(snap[18]).toBeGreaterThan(1800);
      expect(snap[4]).toBeGreaterThan(18.0);
      expect(snap[5]).toBeGreaterThan(snap[4] + 20.0);
      // First Law fs-system::Ledger energy closure < 1e-5, Second Law dS_irr > 0, porous defects < 1e-10.
      expect(Math.abs(snap[41])).toBeLessThan(1e-5);
      expect(snap[42]).toBeGreaterThan(0.0);
      expect(snap[43]).toBeLessThan(1e-10);
      expect(snap[44]).toBeLessThan(1e-10);

      // 13% ABV wine NRTL + Schluender-Thome deglaze quench cools pan & flashes vapor.
      const panBefore = snap[3];
      simA.trigger_deglaze(120.0);
      for (let i = 0; i < 6; i++) simA.step_frame(0.5);
      const deg = simA.snapshot();
      expect(deg[15]).toBeGreaterThan(5.0);
      expect(deg[3]).toBeLessThan(panBefore);
      expect(deg[35]).toBeLessThan(0.9);

      // Pure Aluminum on induction -> genuine CutoutLowImpedance (code 3, 0 W).
      simA.set_stove_config(0, "aluminum", "canola", 0.85, 220.0, 24.0, 101325.0, 4.0, 450.0, 0.15, true);
      for (let i = 0; i < 4; i++) simA.step_frame(0.5);
      const al = simA.snapshot();
      expect(Math.round(al[22])).toBe(3);
      expect(al[18]).toBe(0.0);

      // Lab 2 (10-cell ALE bread oven spring > 1.01x).
      simA.select_lab(1);
      for (let i = 0; i < 25; i++) simA.step_frame(0.5);
      const oven = simA.snapshot();
      expect(oven[57]).toBeGreaterThan(1.01);
    } finally {
      simA.free();
      simB.free();
    }
  });

  test("StudioKitchenKernel runs real FrankenSim owners with zero fallback and deterministic digest", async () => {
    const rt = await loadKitchenWasmRuntime();
    const k1 = rt.createStudioKernel();
    const k2 = rt.createStudioKernel();
    try {
      expect(k1.fallback_mask()).toBe(0);
      expect(k1.step(1.0)).toBeGreaterThan(0);
      expect(k2.step(1.0)).toBeGreaterThan(0);
      expect(k1.state_digest_hex()).toBe(k2.state_digest_hex());
      const snap = k1.evaluate_snapshot();
      expect(snap.length).toBe(60);
      expect(Array.from(snap).every(Number.isFinite)).toBe(true);
      const whatif = k1.evaluate_whatif(true, 0.75, 1800, 15, 26, 101325, 0.5, 0.15, 10, 4, true, 40);
      expect(whatif.length).toBe(60);
      expect(Array.from(whatif).every(Number.isFinite)).toBe(true);
      expect(k1.fallback_mask()).toBe(0);
    } finally {
      k1.free();
      k2.free();
    }
  });

  test("fs_kitchen_run_bg.wasm achieves bit-exact SHA-256 parity with native frankensim kitchen-run and kitchen-whatif", async () => {
    const rt = await loadKitchenWasmRuntime();
    const parity = JSON.parse(
      readFileSync(path.join(PARITY_DIR, "parity.json"), "utf8"),
    ) as {
      cases: Record<
        string,
        {
          kitchen_run_bytes: number;
          kitchen_run_sha256: string;
          kitchen_whatif_bytes: number;
          kitchen_whatif_sha256: string;
          report_html_bytes: number;
          report_html_sha256: string;
        }
      >;
    };

    for (const exemplar of ["mall_qsr_400", "fast_casual_1100", "commissary_models_3200"]) {
      const req = readFileSync(path.join(PARITY_DIR, `${exemplar}.request.json`), "utf8");
      const changes = readFileSync(path.join(PARITY_DIR, `${exemplar}.changes.json`), "utf8");
      const expected = parity.cases[exemplar];
      expect(expected).toBeDefined();

      const runJson = rt.runKitchenScreen(req);
      expect(Buffer.byteLength(runJson, "utf8")).toBe(expected.kitchen_run_bytes);
      expect(sha256Hex(runJson)).toBe(expected.kitchen_run_sha256);

      const wi = rt.runKitchenWhatIf(req, changes);
      expect(Buffer.byteLength(wi.json, "utf8")).toBe(expected.kitchen_whatif_bytes);
      expect(sha256Hex(wi.json)).toBe(expected.kitchen_whatif_sha256);
      expect(Buffer.byteLength(wi.html, "utf8")).toBe(expected.report_html_bytes);
      expect(sha256Hex(wi.html)).toBe(expected.report_html_sha256);
    }
  }, 45_000);
});
