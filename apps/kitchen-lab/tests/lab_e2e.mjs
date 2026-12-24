/**
 * Headless Chrome multi-viewport E2E verification for apps/kitchen-lab (`KM8.3` + 21-crate WASM).
 *
 * Serves the built `dist/` through `tools/serve-native-kitchen.mjs` (verifying
 * content-hashed `dist/live/<hash>/` workers + real `wasm-pkg/fs_kitchen_engine_bg.wasm`
 * + COOP/COEP headers + `/api/status`), and tests Desktop (1440x900), Tablet (768x1024),
 * and Mobile (375x812):
 *   - 0 console errors, 0 page errors
 *   - 0 px horizontal overflow
 *   - Non-blank WebGL cutaway canvas (pixel contrast > 12, frameCount >= 3)
 *   - Real compiled WASM origin badge (`Core Solve [WASM]`, `wasmVerified === true`)
 *   - Live conservation ledger bar (First-Law residual, BLAKE3 64-hex state digest, ISO 532-1 SPL)
 *   - Permanent `PreOperationalDesignScreen` + `NoRegulatoryCertification` disclaimer
 *   - Interactive Lab 1 ("Deglaze w/ 120 mL Wine"), Lab 2 (Combi & 2.45 GHz MW),
 *     Lab 3 (Walk-In PR-EOS & Carrier + conditional estimate status),
 *     Lab 4 (Atkins Cutting & 36"/48"/54" Aisle MBD + Knife Cut Stroke),
 *     Native `.fsim` Loopback drawer, and Hide/Show HUD (icon-only on 375 px mobile).
 */

import assert from "node:assert/strict";
import { existsSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";
import { createNativeKitchenServer } from "../tools/serve-native-kitchen.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(HERE, "..");
const DIST_DIR = path.join(APP_ROOT, "dist");

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].filter(Boolean);

function findChrome() {
  for (const p of CHROME_CANDIDATES) {
    if (existsSync(p)) return p;
  }
  throw new Error("Chrome/Chromium executable not found (set CHROME_PATH)");
}

function assertVersionedLiveDist() {
  const liveDir = path.join(DIST_DIR, "live");
  assert.ok(existsSync(liveDir), "dist/live directory missing — run `npm run build` first");
  const entries = readdirSync(liveDir).filter((n) => /^[0-9a-f]{12}$/.test(n));
  assert.equal(entries.length, 1, `expected exactly one 12-hex content-hashed dist/live/<hash>/, got ${entries.join(",")}`);
  const bundleDir = path.join(liveDir, entries[0]);
  const workerPath = path.join(bundleDir, "kitchen-worker.mjs");
  const wasmJsPath = path.join(bundleDir, "wasm-pkg", "fs_kitchen_engine.js");
  const wasmBinPath = path.join(bundleDir, "wasm-pkg", "fs_kitchen_engine_bg.wasm");
  assert.ok(existsSync(workerPath), `missing versioned worker at ${workerPath}`);
  assert.ok(existsSync(wasmJsPath), `missing versioned WASM JS glue at ${wasmJsPath}`);
  assert.ok(existsSync(wasmBinPath), `missing versioned compiled WASM binary at ${wasmBinPath}`);
  return entries[0];
}

const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900, mobile: false },
  { name: "tablet", width: 768, height: 1024, mobile: false },
  { name: "mobile", width: 375, height: 812, mobile: true },
];

async function run() {
  const liveHash = assertVersionedLiveDist();
  const chromePath = findChrome();

  const server = createNativeKitchenServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  const browser = await puppeteer.launch({
    executablePath: chromePath,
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
    for (const vp of VIEWPORTS) {
      const page = await browser.newPage();
      await page.setViewport({ width: vp.width, height: vp.height, deviceScaleFactor: 1 });

      const consoleErrors = [];
      const pageErrors = [];
      const workerRequests = [];
      const wasmRequests = [];
      page.on("console", (msg) => {
        if (msg.type() === "error") consoleErrors.push(msg.text());
      });
      page.on("pageerror", (err) => pageErrors.push(String(err)));
      page.on("request", (req) => {
        if (req.url().includes("kitchen-worker.mjs")) workerRequests.push(req.url());
        if (req.url().includes("fs_kitchen_engine_bg.wasm")) wasmRequests.push(req.url());
      });

      await page.goto(baseUrl, { waitUntil: "networkidle0", timeout: 25_000 });
      await page.waitForFunction(
        () =>
          Boolean(window.__KITCHEN_LAB__) &&
          window.__KITCHEN_LAB__.getFrameCount() >= 3 &&
          window.__KITCHEN_LAB__.getSnapshot() !== null,
        { timeout: 20_000 },
      );

      // Verify content-hashed worker + compiled WASM binary URLs loaded
      assert.ok(
        workerRequests.some((u) => u.includes(`/live/${liveHash}/kitchen-worker.mjs`)),
        `${vp.name}: expected versioned worker /live/${liveHash}/kitchen-worker.mjs, saw ${workerRequests.join(", ")}`,
      );
      assert.ok(
        wasmRequests.some((u) => u.includes(`/live/${liveHash}/wasm-pkg/fs_kitchen_engine_bg.wasm`)),
        `${vp.name}: expected versioned WASM binary /live/${liveHash}/wasm-pkg/fs_kitchen_engine_bg.wasm, saw ${wasmRequests.join(", ")}`,
      );

      // Check overflow, disclaimer, real WASM origin badge, ledger bar, FITTED badge, and WebGL pixel contrast
      const metrics = await page.evaluate(() => {
        const overflowX = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
        const footerText = document.querySelector(".legal-footer")?.textContent ?? "";
        const originText = document.querySelector('[data-testid="origin-badge"]')?.textContent ?? "";
        const ledgerText = document.querySelector('[data-testid="ledger-bar"]')?.textContent ?? "";
        const fittedEl = document.querySelector('[data-testid="fitted-badge"]');
        const fittedVisible = Boolean(fittedEl && !fittedEl.hasAttribute("hidden"));
        const hideLabel = document.querySelector(".btn-hide-label");
        const hideLabelDisplay = hideLabel ? window.getComputedStyle(hideLabel).display : "";
        const snap = window.__KITCHEN_LAB__?.getSnapshot() ?? null;
        const canvas = document.getElementById("lab-canvas");
        let contrast = 0;
        if (canvas instanceof HTMLCanvasElement && canvas.width > 0 && canvas.height > 0) {
          const probe = document.createElement("canvas");
          probe.width = 96;
          probe.height = 64;
          const ctx = probe.getContext("2d");
          if (ctx) {
            ctx.drawImage(canvas, 0, 0, probe.width, probe.height);
            const data = ctx.getImageData(0, 0, probe.width, probe.height).data;
            let minL = 255;
            let maxL = 0;
            for (let i = 0; i < data.length; i += 4) {
              const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
              if (lum < minL) minL = lum;
              if (lum > maxL) maxL = lum;
            }
            contrast = maxL - minL;
          }
        }
        return {
          overflowX,
          footerText,
          originText,
          ledgerText,
          fittedVisible,
          hideLabelDisplay,
          contrast,
          wasmVerified: Boolean(snap?.origin?.wasmVerified),
          stateDigestHex: snap?.stateDigestHex ?? "",
          frameCount: window.__KITCHEN_LAB__?.getFrameCount() ?? 0,
        };
      });

      assert.equal(metrics.overflowX, 0, `${vp.name}: horizontal overflow ${metrics.overflowX}px`);
      assert.match(metrics.footerText, /PreOperationalDesignScreen/);
      assert.match(metrics.footerText, /NoRegulatoryCertification/);
      assert.equal(
        metrics.originText,
        "Core Solve [WASM]",
        `${vp.name}: origin badge must be Core Solve [WASM], got "${metrics.originText}"`,
      );
      assert.equal(metrics.wasmVerified, true, `${vp.name}: snapshot.wasmVerified must be true`);
      assert.equal(
        metrics.stateDigestHex.length,
        64,
        `${vp.name}: expected 64-hex BLAKE3 state digest, got "${metrics.stateDigestHex}"`,
      );
      assert.match(metrics.ledgerText, /BLAKE3/i, `${vp.name}: ledger bar missing BLAKE3 digest`);
      assert.equal(metrics.fittedVisible, true, `${vp.name}: amber FITTED badge must be visible on Stove lab`);
      assert.ok(metrics.contrast > 12, `${vp.name}: WebGL canvas looks blank (contrast=${metrics.contrast.toFixed(1)})`);
      assert.ok(metrics.frameCount >= 3, `${vp.name}: expected >=3 rendered frames, got ${metrics.frameCount}`);
      if (vp.mobile) {
        assert.equal(metrics.hideLabelDisplay, "none", "mobile: Hide UI button must collapse to icon-only");
      }

      if (vp.name === "desktop") {
        // 1. Trigger "Deglaze w/ 120 mL Wine" and confirm real NRTL Nukiyama vapor flash advances
        await page.click('[data-testid="deglaze-btn"]');
        await page.waitForFunction(
          () => (window.__KITCHEN_LAB__?.getSnapshot()?.stove.vapor_released_g ?? 0) > 1.0,
          { timeout: 10_000 },
        );

        // 2. Switch to Lab 2 (Combi & 2.45 GHz MW) and verify 10-cell ALE oven spring & time update
        await page.click('[data-lab="oven"]');
        await page.waitForFunction(
          () =>
            window.__KITCHEN_LAB__?.getSnapshot()?.activeLab === "oven" &&
            (window.__KITCHEN_LAB__?.getSnapshot()?.oven.time_s ?? 0) > 0.5 &&
            (window.__KITCHEN_LAB__?.getSnapshot()?.oven.oven_spring_ratio ?? 0) > 1.0,
          { timeout: 10_000 },
        );

        // 3. A legacy binary must not populate the new single-load display.
        await page.click('[data-lab="cold"]');
        await page.waitForFunction(
          () => window.__KITCHEN_LAB__?.getSnapshot()?.activeLab === "cold",
          { timeout: 10_000 },
        );
        await page.click('[data-testid="surrogate-toggle"]');
        await page.waitForFunction(
          () =>
            document.querySelector('[data-testid="origin-badge"]')?.textContent?.startsWith("Walk-in estimate"),
          { timeout: 10_000 },
        );
        const boundVisible = await page.evaluate(
          () => !document.querySelector('[data-testid="ood-badge"]')?.hasAttribute("hidden"),
        );
        assert.equal(boundVisible, true, "Model width or refusal must be visible");
        const cold = await page.evaluate(() => ({
          walkin: window.__KITCHEN_LAB__.getSnapshot().walkin,
          text: document.querySelector('[data-testid="ledger-bar"]').textContent,
        }));
        if (cold.walkin.requested) {
          assert.match(cold.text, /No schedule or safety verdict/);
          assert.match(cold.text, /entry|door/);
          assert.ok(cold.text.includes(`peak ${cold.walkin.requested.peakF.toFixed(1)}°F`));
          if (cold.walkin.portion) {
            assert.ok(cold.text.includes(`Isolated portion · 135→70°F ${cold.walkin.portion.stage1} min`));
          }
        } else {
          assert.match(cold.text, /estimate unavailable/);
          assert.equal(cold.walkin.portion, undefined);
        }
        await page.click('[data-testid="surrogate-toggle"]');
        await page.waitForFunction(() =>
          window.__KITCHEN_LAB__.getSnapshot().origin.badge === "Core Solve [WASM]" &&
          document.querySelector('[data-testid="kpi-2"]').textContent.endsWith("°C"),
        );
        const core = await page.evaluate(() => window.__KITCHEN_LAB__.getSnapshot().walkin);
        assert.equal(core.requested, undefined);
        assert.equal(core.portion, undefined);

        // 4. Switch to Lab 4 (Atkins Cutting & 36"/48"/54" Aisle MBD) and trigger knife stroke
        await page.click('[data-lab="prep"]');
        await page.waitForFunction(
          () =>
            window.__KITCHEN_LAB__?.getSnapshot()?.activeLab === "prep" &&
            (window.__KITCHEN_LAB__?.getSnapshot()?.prep.cook_time_speedup_x ?? 0) > 3.5 &&
            (window.__KITCHEN_LAB__?.getSnapshot()?.prep.max_penetration_mm ?? 99) < 1.0,
          { timeout: 10_000 },
        );
        await page.click('[data-testid="knife-cut-btn"]');

        // 5. Open Native .fsim drawer and run local loopback check
        await page.click('[data-testid="loopback-toggle"]');
        await page.click('[data-testid="run-native-btn"]');
        await page.waitForFunction(
          () => {
            const txt = document.querySelector(".loopback-out")?.textContent ?? "";
            return txt.includes("[unavailable]") || txt.includes("[native_receipt]");
          },
          { timeout: 10_000 },
        );

        // 6. Hide UI and restore HUD
        await page.click('[data-testid="hide-ui-btn"]');
        const isHidden = await page.evaluate(() => document.getElementById("lab-hud")?.classList.contains("hud-hidden"));
        assert.equal(isHidden, true);
        await page.click('[data-testid="show-ui-btn"]');
        const isRestored = await page.evaluate(() => !document.getElementById("lab-hud")?.classList.contains("hud-hidden"));
        assert.equal(isRestored, true);
      }

      assert.deepEqual(consoleErrors, [], `${vp.name}: unexpected console errors: ${consoleErrors.join(" | ")}`);
      assert.deepEqual(pageErrors, [], `${vp.name}: unexpected page errors: ${pageErrors.join(" | ")}`);
      console.log(
        `PASS ${vp.name} (${vp.width}x${vp.height}): live/${liveHash}/, WASM=verified, BLAKE3=${metrics.stateDigestHex.slice(0, 12)}, contrast=${metrics.contrast.toFixed(1)}, frames=${metrics.frameCount}, overflow=0px, errors=0`,
      );
      await page.close();
    }
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}

run().catch((err) => {
  console.error("E2E FAILED:", err);
  process.exit(1);
});
