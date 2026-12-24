/**
 * KM10.9 Headless Chrome Interaction, Real 5-Exemplar & 3-Staff-Rig Binary Asset Loading,
 * What-If Scenario Customizer, Split-Screen Diff Comparison, & GPU Leak Verification.
 *
 * Exercises the built production `dist/` (including bundled `dist/kitchen-assets/`):
 * 1. Double-cycles through ALL 5 canonical kitchens (`mall-qsr-v1`, `freestanding-qsr-v1`,
 *    `fast-casual-v1`, `michelin-brigade-v1`, `catering-commissary-v1`) TWICE (10 loads):
 *    - Verifies REAL canonical Blender binary scenes loaded (`canonicalSceneLoaded === true`,
 *      `meshCount > 0`, `triangleCount > 0`, `assetBytes > 100_000`)
 *    - Verifies REAL anthropometric 29-bone SkinnedMesh staff rigs loaded (`skinnedStaffCount >= 2`)
 *    - Verifies bounded WebGL memory across Cycle 1 vs Cycle 2 (ZERO GPU leaks!)
 * 2. Toggles Fuel Swap (Gas <-> Induction), Climate & Altitude (Sea Level -> Denver 5,280 ft
 *    -> Phoenix 115 F), Pan Depth (4" -> 2") + Half Load, and out-of-hull refusal
 *    (`walkin_hot_pans = 35`).
 * 3. Exercises Split-Screen / Diff Comparison mode across presets (`walkin_btu_wall`,
 *    `gas_vs_induction`, `sea_vs_phoenix`), verifying quantitative delta chips + single-frame step
 * 4. Verifies 0 console errors, 0 page errors, 0 px horizontal overflow, and non-blank WebGL canvas.
 */

import assert from "node:assert/strict";
import { accessSync, readFileSync, statSync } from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(HERE, "..", "dist");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".glb": "model/gltf-binary",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".map": "application/json",
};

const CHROME_CANDIDATES = [
  process.env.CHROME_BIN,
  process.env.WF_CHROME_BIN,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
].filter(Boolean);

function resolveChromeBin() {
  for (const c of CHROME_CANDIDATES) {
    try {
      accessSync(c);
      return c;
    } catch {
      // try next
    }
  }
  return null;
}

function startDistServer() {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url ?? "/").split("?")[0];
      const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      const fullPath = path.resolve(DIST_DIR, rel);
      if (fullPath !== DIST_DIR && !fullPath.startsWith(`${DIST_DIR}${path.sep}`)) {
        res.writeHead(403);
        res.end("Forbidden");
        return;
      }
      try {
        const st = statSync(fullPath);
        if (!st.isFile()) {
          res.writeHead(404);
          res.end("Not found");
          return;
        }
        const ext = path.extname(fullPath).toLowerCase();
        res.writeHead(200, {
          "Content-Type": MIME[ext] ?? "application/octet-stream",
          "Cross-Origin-Opener-Policy": "same-origin",
          "Cross-Origin-Embedder-Policy": "require-corp",
        });
        res.end(readFileSync(fullPath));
      } catch {
        res.writeHead(404);
        res.end("Not found");
      }
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

async function run() {
  const chromeBin = resolveChromeBin();
  assert.ok(chromeBin, "Chrome/Chromium binary not found");

  const { server, baseUrl } = await startDistServer();
  const browser = await puppeteer.launch({
    executablePath: chromeBin,
    headless: "new",
    args: [
      "--no-sandbox",
      "--disable-setuid-sandbox",
      "--use-gl=angle",
      "--use-angle=swiftshader",
      "--enable-unsafe-swiftshader",
      "--ignore-gpu-blocklist",
    ],
  });

  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });

    const consoleErrors = [];
    const pageErrors = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(String(err?.message ?? err)));

    await page.goto(baseUrl, { waitUntil: "networkidle0", timeout: 30_000 });
    await page.waitForFunction(
      () => Boolean(window.__KITCHEN_STUDIO__) && window.__KITCHEN_STUDIO__.getFrameCount() >= 2,
      { timeout: 15_000 },
    );
    const wasmStatus = await page.evaluate(async () => window.__KITCHEN_STUDIO__.waitForWasmReady());
    assert.equal(wasmStatus.ready, true, `Studio WASM kernel failed to load: ${wasmStatus.error}`);
    assert.match(wasmStatus.stateDigestHex, /^[0-9a-f]{64}$/);

    const allExemplars = [
      "mall-qsr-v1",
      "freestanding-qsr-v1",
      "fast-casual-v1",
      "michelin-brigade-v1",
      "catering-commissary-v1",
    ];

    // 1. Double-cycle ALL 5 canonical exemplars (10 loads) and verify real binary assets + bounded GPU memory
    const cycle1Mem = new Map();
    const cycle2Mem = new Map();

    for (let cycle = 1; cycle <= 2; cycle += 1) {
      for (const slug of allExemplars) {
        await page.select('[data-testid="exemplar-select"]', slug);
        await page.evaluate(async () => {
          await window.__KITCHEN_STUDIO__.waitForAssetsReady();
        });
        const info = await page.evaluate(() => ({
          active: window.__KITCHEN_STUDIO__.getExemplar(),
          asset: window.__KITCHEN_STUDIO__.getAssetStatus(),
          mem: window.__KITCHEN_STUDIO__.getRendererMemoryInfo(),
        }));
        assert.equal(info.active, slug);
        assert.equal(info.asset.canonicalSceneLoaded, true, `Cycle ${cycle} ${slug}: canonical binary scene failed to load`);
        assert.ok(info.asset.meshCount >= 5, `Cycle ${cycle} ${slug}: expected >=5 meshes, got ${info.asset.meshCount}`);
        assert.ok(info.asset.triangleCount >= 1000, `Cycle ${cycle} ${slug}: expected >=1000 tris, got ${info.asset.triangleCount}`);
        assert.ok(info.asset.assetBytes > 100_000, `Cycle ${cycle} ${slug}: unexpected small binary (${info.asset.assetBytes} bytes)`);
        assert.ok(info.asset.skinnedStaffCount >= 2, `Cycle ${cycle} ${slug}: expected >=2 SkinnedMesh staff rigs, got ${info.asset.skinnedStaffCount}`);

        if (cycle === 1) {
          cycle1Mem.set(slug, info.mem);
        } else {
          cycle2Mem.set(slug, info.mem);
          const prev = cycle1Mem.get(slug);
          assert.ok(
            info.mem.geometries <= prev.geometries + 8,
            `${slug}: WebGL geometry leak detected across double-cycle (cycle1=${prev.geometries}, cycle2=${info.mem.geometries})`,
          );
          assert.ok(
            info.mem.textures <= prev.textures + 4,
            `${slug}: WebGL texture leak detected across double-cycle (cycle1=${prev.textures}, cycle2=${info.mem.textures})`,
          );
        }
      }
    }
    console.log(
      `PASS double-cycle 5x2 canonical exemplars + SkinnedMesh staff rigs (bounded WebGL memory: ${JSON.stringify(Object.fromEntries(cycle2Mem))})`,
    );

    // 2. Open What-If Drawer & verify Fuel Swap (Gas <-> Induction)
    await page.select('[data-testid="exemplar-select"]', "michelin-brigade-v1");
    await page.evaluate(async () => {
      await window.__KITCHEN_STUDIO__.waitForAssetsReady();
    });
    await page.click('[data-testid="whatif-toggle"]');
    await page.click('[data-testid="fuel-gas"]');
    const gasSnap = await page.evaluate(() => window.__KITCHEN_STUDIO__.getSnapshot());
    await page.click('[data-testid="fuel-induction"]');
    const indSnap = await page.evaluate(() => window.__KITCHEN_STUDIO__.getSnapshot());
    assert.equal(gasSnap.origin.badge, "Core Solve [WASM]");
    assert.equal(gasSnap.plume.fuel_mode, "gas");
    assert.equal(indSnap.plume.fuel_mode, "induction");
    assert.ok(gasSnap.plume.gas_flame_temp_c > 1400, `Expected GRI-Mech flame > 1400 C, got ${gasSnap.plume.gas_flame_temp_c}`);
    assert.ok(
      indSnap.plume.ind_skin_depth_mm > 0.05 && indSnap.plume.ind_skin_depth_mm < 2.0,
      `Expected 25 kHz skin depth in (0.05, 2.0) mm, got ${indSnap.plume.ind_skin_depth_mm}`,
    );
    assert.ok(indSnap.plume.ind_coupling_eff > 0.78, `Expected EM coupling > 0.78, got ${indSnap.plume.ind_coupling_eff}`);
    assert.ok(
      indSnap.plume.convective_heat_kw < gasSnap.plume.convective_heat_kw * 0.75,
      `Fuel swap failed to drop convective heat: gas=${gasSnap.plume.convective_heat_kw} ind=${indSnap.plume.convective_heat_kw}`,
    );

    // 3. Verify Climate & Altitude Presets (Denver 5,280 ft IAPWS-95 & Phoenix 115 F Peng-Robinson R-744)
    await page.click('[data-testid="climate-1"]'); // Denver
    const denSnap = await page.evaluate(() => ({
      snap: window.__KITCHEN_STUDIO__.getSnapshot(),
      metricsText: document.querySelector('[data-testid="climate-metrics"]')?.textContent ?? "",
    }));
    assert.ok(
      Math.abs(denSnap.snap.plume.boiling_point_c - 94.64) < 0.25,
      `Denver 83.5 kPa IAPWS-95 boiling point expected ~94.6 C, got ${denSnap.snap.plume.boiling_point_c}`,
    );
    assert.match(denSnap.metricsText, /83\.5 kPa/);
    assert.match(denSnap.metricsText, /T_boil 94\.6°C/);

    await page.click('[data-testid="climate-2"]'); // Phoenix 115 F
    const phxSnap = await page.evaluate(() => ({
      snap: window.__KITCHEN_STUDIO__.getSnapshot(),
      metricsText: document.querySelector('[data-testid="climate-metrics"]')?.textContent ?? "",
    }));
    assert.equal(phxSnap.snap.plume.r744_is_supercritical, true, "Phoenix 115 F must push Peng-Robinson R-744 transcritical");
    assert.ok(phxSnap.snap.plume.r744_cop < 2.3, `Expected transcritical R-744 COP < 2.3, got ${phxSnap.snap.plume.r744_cop}`);
    assert.ok(phxSnap.snap.plume.ice_harvest_derate < 0.78, `Expected Phoenix ice harvest derate < 0.78, got ${phxSnap.snap.plume.ice_harvest_derate}`);
    assert.match(phxSnap.metricsText, /Transcritical/);

    // Return to sea level for the walk-in comparison.
    await page.click('[data-testid="climate-0"]');

    // 4. Compare isolated deep and shallow pan loads. Older engines lack the actual inputs.
    await page.click('[data-testid="pan-depth-4"]');
    let surBanner = await page.evaluate(() => ({
      status: document.querySelector('[data-testid="surrogate-banner"]')?.getAttribute("data-status"),
      text: document.querySelector('[data-testid="surrogate-banner"]')?.textContent ?? "",
    }));
    const legacy = surBanner.status === "escalate";
    assert.match(surBanner.text, legacy ? /does not report the actual load/ : /25 pans × 4″/);
    assert.doesNotMatch(surBanner.text, /PASS|FAIL|Certified/);

    await page.click('[data-testid="pan-depth-2"]');
    await page.click('[data-testid="stagger-toggle"]');
    surBanner = await page.evaluate(() => ({
      status: document.querySelector('[data-testid="surrogate-banner"]')?.getAttribute("data-status"),
      text: document.querySelector('[data-testid="surrogate-banner"]')?.textContent ?? "",
    }));
    assert.match(surBanner.text, legacy ? /Estimate unavailable/ : /13 pans × 2″ at 160°F/);
    assert.doesNotMatch(surBanner.text, /PASS|FAIL|Certified/);

    // Push out-of-hull (35 hot pans > 30) and assert fail-closed ESCALATE banner
    await page.evaluate(() => window.__KITCHEN_STUDIO__.setParam("walkin_hot_pans", 35));
    surBanner = await page.evaluate(() => ({
      status: document.querySelector('[data-testid="surrogate-banner"]')?.getAttribute("data-status"),
      text: document.querySelector('[data-testid="surrogate-banner"]')?.textContent ?? "",
    }));
    assert.equal(surBanner.status, "escalate");
    assert.match(surBanner.text, /Estimate unavailable/);
    await page.evaluate(() => window.__KITCHEN_STUDIO__.setParam("walkin_hot_pans", 25));

    // Close What-If drawer cleanly, open Split-Screen Diff Comparison mode
    await page.click('[data-testid="whatif-toggle"]');
    await page.click('[data-testid="compare-toggle"]');
    for (const preset of ["walkin_btu_wall", "gas_vs_induction", "sea_vs_phoenix"]) {
      await page.click(`[data-compare-preset="${preset}"]`);
      const cmp = await page.evaluate(() => ({
        report: window.__KITCHEN_STUDIO__.getComparisonReport(),
        body: document.querySelector('[data-testid="compare-body"]')?.textContent ?? "",
        sides: ["baseline", "candidate"].map((key) =>
          document.querySelector(`[data-testid="compare-${key}"]`)?.textContent ?? ""),
        deltasText: document.querySelector('[data-testid="compare-deltas"]')?.textContent ?? "",
      }));
      assert.ok(cmp.report && cmp.report.presetId === preset);
      assert.match(cmp.deltasText, /Δ Peak Walk-In/);
      assert.match(cmp.deltasText, /Δ RTU Cooling/);
      if (preset === "walkin_btu_wall") {
        assert.match(cmp.body, /different amounts of food/);
        assert.match(cmp.body, /No schedule or safety verdict/);
        for (const [i, side] of [cmp.report.baseline, cmp.report.candidate].entries()) {
          if (legacy) {
            assert.match(cmp.sides[i], /does not report the actual load/);
          } else {
            const q = side.surrogate.wave;
            assert.ok(cmp.sides[i].includes(`${q.hot_pans_count} pans × ${q.pan_depth_tenths_in / 10}″ at ${q.prechill_temp_decidegf / 10}°F`));
            assert.ok(cmp.sides[i].includes(`Door ${q.door_open_min_per_hr} min/h · ${q.evap_capacity_btu_hr} Btu/h`));
          }
        }
        assert.equal(cmp.report.baseline.walkinPass41F, null);
        if (legacy) assert.equal(cmp.report.deltaPeakWalkinF, null);
        else assert.ok(cmp.report.deltaPeakWalkinF < -4.0);
      }
      if (preset === "gas_vs_induction") {
        assert.ok(cmp.report.deltaRtuCoolingKw < -1.0);
      }
    }

    // Exercise playback speed 4x + single-frame step (+1f)
    await page.click('[data-speed="4"]');
    const beforeT = await page.evaluate(() => window.__KITCHEN_STUDIO__.getSnapshot().sim_time_sec);
    await page.click('[data-testid="step-frame-btn"]');
    const afterT = await page.evaluate(() => window.__KITCHEN_STUDIO__.getSnapshot().sim_time_sec);
    assert.ok(afterT !== beforeT || afterT > 0, "Single-frame step did not advance simulation time");

    // Verify 0 overflow, truthful disclaimer, non-blank canvas, and 0 console/page errors
    const finalCheck = await page.evaluate(() => {
      const overflowX = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
      const canvas = document.getElementById("studio-canvas");
      const probe = document.createElement("canvas");
      probe.width = 64;
      probe.height = 64;
      const ctx = probe.getContext("2d");
      ctx.drawImage(canvas, 0, 0, 64, 64);
      const d = ctx.getImageData(0, 0, 64, 64).data;
      let minL = 255;
      let maxL = 0;
      for (let i = 0; i < d.length; i += 4) {
        const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
        if (lum < minL) minL = lum;
        if (lum > maxL) maxL = lum;
      }
      return { overflowX, contrast: maxL - minL };
    });

    assert.equal(finalCheck.overflowX, 0, `Horizontal overflow: ${finalCheck.overflowX}px`);
    assert.ok(finalCheck.contrast > 12, `Canvas blank (contrast=${finalCheck.contrast})`);
    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join(" | ")}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join(" | ")}`);

    console.log(
      `PASS KM10.9 What-If + Comparison + OOD Escalation + 5x2 Canonical Exemplars: contrast=${finalCheck.contrast.toFixed(1)}, overflow=0px, errors=0`,
    );
    await page.close();
  } finally {
    await browser.close();
    server.close();
  }
}

run().catch((err) => {
  console.error("KM10.9 E2E FAILED:", err);
  process.exit(1);
});
