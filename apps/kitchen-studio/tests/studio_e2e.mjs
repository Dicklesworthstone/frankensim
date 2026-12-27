/**
 * Headless Chrome E2E verification for FrankenSim Kitchen Studio (KM10.7).
 *
 * Serves the real Vite production build (`dist/`) over local HTTP with COOP/COEP
 * headers and audits Desktop (1440x900), Tablet (768x1024), and Mobile (375x812):
 * - Zero console errors and zero uncaught page errors
 * - Zero horizontal overflow on every viewport
 * - Non-blank WebGL canvas rendering & live animation frame counter
 * - Permanent PreOperationalDesignScreen / NoRegulatoryCertification footer
 * - Truthful OriginBadge (never claims WASM without probed export)
 * - All 5 exemplars, all 4 real-physics overlays, all 6 camera presets,
 *   Click-to-Inspect HUD, and Hide/Show UI toggle.
 */

import assert from "node:assert/strict";
import { accessSync, readFileSync, statSync } from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";
import { EXEMPLAR_ASSET_DIR_MAP } from "../loaders/kitchenAssetLoader.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(process.env.STUDIO_DIST_DIR ?? path.join(HERE, "..", "dist"));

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
      if (!fullPath.startsWith(DIST_DIR)) {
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
        const ext = path.extname(fullPath);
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
      resolve({
        server,
        baseUrl: `http://127.0.0.1:${addr.port}`,
      });
    });
  });
}

async function sleep(ms) {
  await new Promise((r) => setTimeout(r, ms));
}

async function run() {
  const chromeBin = resolveChromeBin();
  if (!chromeBin) {
    console.error("E2E skipped/refused: Chrome binary not found");
    process.exit(5);
  }

  const { server, baseUrl } = await startDistServer();
  const browser = await puppeteer.launch({
    executablePath: chromeBin,
    userDataDir: process.env.STUDIO_CHROME_PROFILE,
    headless: true,
    args: [
      "--disable-background-networking",
      "--renderer-process-limit=2",
      "--num-raster-threads=1",
      "--mute-audio",
      "--disable-dev-shm-usage",
      "--enable-webgl",
      "--ignore-gpu-blocklist",
      "--use-gl=angle",
      "--window-size=1440,900",
    ],
  });

  try {
    const viewports = [
      { name: "desktop", width: 1440, height: 900 },
      { name: "tablet", width: 768, height: 1024 },
      { name: "mobile", width: 375, height: 812 },
    ];

    for (const vp of viewports) {
      const page = await browser.newPage();
      // With phone emulation the footer takes two lines, as on a phone. In a merely narrow window it keeps to one.
      const handheld = vp.name !== "desktop";
      await page.setViewport({ width: vp.width, height: vp.height, deviceScaleFactor: 1, isMobile: handheld, hasTouch: handheld });
      const consoleErrors = [];
      const pageErrors = [];
      page.on("console", (msg) => {
        if (msg.type() === "error") {
          consoleErrors.push(msg.text());
        }
      });
      page.on("pageerror", (err) => {
        pageErrors.push(String(err?.message ?? err));
      });

      await page.goto(baseUrl, { waitUntil: "networkidle0", timeout: 30000 });
      await page.waitForFunction(() => Boolean(window.__KITCHEN_STUDIO__) && window.__KITCHEN_STUDIO__.getFrameCount() >= 2, {
        timeout: 15000,
      });
      await page.evaluate(async () => {
        await window.__KITCHEN_STUDIO__.waitForWasmReady();
      });
      await sleep(180);

      const audit = await page.evaluate(() => {
        const doc = document.documentElement;
        const canvas = document.getElementById("studio-canvas");
        const footerText = document.querySelector(".legal-footer")?.textContent ?? "";
        const badgeText = document.querySelector('[data-testid="origin-badge"]')?.textContent ?? "";
        const wasmStatus = window.__KITCHEN_STUDIO__.getWasmStatus();
        const snap = window.__KITCHEN_STUDIO__.getSnapshot();
        const fallbackHidden = document.getElementById("webgl-fallback")?.hidden ?? false;
        const hideLabelDisplay = getComputedStyle(document.querySelector(".btn-hide-label")).display;
        const box = (selector) => document.querySelector(selector).getBoundingClientRect();
        const lines = (bar) => new Set([...bar.children].map((button) => Math.round(button.getBoundingClientRect().top))).size;

        // Sample rendered pixels from canvas via 2D blit to verify non-blank WebGL output
        const probe = document.createElement("canvas");
        probe.width = 64;
        probe.height = 64;
        const ctx = probe.getContext("2d");
        ctx.drawImage(canvas, 0, 0, 64, 64);
        const pixels = ctx.getImageData(0, 0, 64, 64).data;
        let minL = 255;
        let maxL = 0;
        for (let i = 0; i < pixels.length; i += 4) {
          const lum = 0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2];
          if (lum < minL) minL = lum;
          if (lum > maxL) maxL = lum;
        }

        return {
          scrollWidth: doc.scrollWidth,
          innerWidth: window.innerWidth,
          canvasWidth: canvas.width,
          canvasHeight: canvas.height,
          frameCount: window.__KITCHEN_STUDIO__.getFrameCount(),
          footerText,
          badgeText,
          wasmReady: wasmStatus.ready,
          stateDigestHex: snap.plume.state_digest_hex ?? "",
          fallbackHidden,
          hideLabelDisplay,
          controlsBottom: box(".timeline-card").bottom,
          footerTop: box(".legal-footer").top,
          toolbarLines: [...document.querySelectorAll(".toolbar-group")].map(lines),
          pixelContrast: maxL - minL,
        };
      });

      assert.equal(consoleErrors.length, 0, `${vp.name}: console errors: ${consoleErrors.join("; ")}`);
      assert.equal(pageErrors.length, 0, `${vp.name}: page errors: ${pageErrors.join("; ")}`);
      assert.ok(
        audit.scrollWidth <= audit.innerWidth,
        `${vp.name}: horizontal overflow (${audit.scrollWidth} > ${audit.innerWidth})`,
      );
      assert.ok(
        audit.controlsBottom <= audit.footerTop,
        `${vp.name}: the footer (from ${audit.footerTop}) covers the playback controls (to ${audit.controlsBottom})`,
      );
      assert.equal(audit.fallbackHidden, true, `${vp.name}: WebGL fallback unexpectedly visible`);
      assert.ok(audit.canvasWidth > 0 && audit.canvasHeight > 0, `${vp.name}: zero-sized canvas`);
      assert.ok(audit.frameCount >= 2, `${vp.name}: rAF loop did not render`);
      assert.ok(audit.pixelContrast > 12, `${vp.name}: canvas appears blank (contrast=${audit.pixelContrast})`);
      assert.ok(audit.footerText.includes("PreOperationalDesignScreen"));
      assert.ok(audit.footerText.includes("NoRegulatoryCertification"));
      assert.equal(audit.wasmReady, true, `${vp.name}: live 21-crate WASM kernel did not initialize`);
      assert.equal(audit.badgeText, "Core Solve [WASM]");
      assert.match(audit.stateDigestHex, /^[0-9a-f]{64}$/, `${vp.name}: missing live BLAKE3 state digest`);

      if (vp.name === "mobile") {
        assert.equal(audit.hideLabelDisplay, "none", "Mobile 375px Hide UI button must collapse to icon-only");
        assert.deepEqual(audit.toolbarLines, [1, 1], "on a phone each toolbar takes one line");
      }

      if (vp.name === "desktop") {
        // Exercise all 5 exemplars
        const exemplars = [
          "mall-qsr-v1",
          "freestanding-qsr-v1",
          "fast-casual-v1",
          "michelin-brigade-v1",
          "catering-commissary-v1",
        ];
        for (const ex of exemplars) {
          await page.select('[data-testid="exemplar-select"]', ex);
          const { scene, ids, clearance } = await page.evaluate(async () => {
            const studio = window.__KITCHEN_STUDIO__;
            await studio.waitForAssetsReady();
            const snap = studio.getSnapshot();
            return { scene: studio.getAssetStatus(), ids: snap.equipment.map(e => e.fixture_id), clearance: snap.clearance };
          });
          const dir = EXEMPLAR_ASSET_DIR_MAP[ex];
          assert.equal(scene.exemplar, ex);
          assert.ok(scene.canonicalSceneLoaded, `Missing GLB for ${ex}`);
          assert.equal(scene.assetDir, dir);
          const manifest = path.join(DIST_DIR, "kitchen-assets", "exemplars", dir, `${dir}.scene3d.v1.json`);
          assert.deepEqual(ids, JSON.parse(readFileSync(manifest, "utf8")).fixtures.map(f => f.fixture_id));
          assert.ok(clearance.min_clearance_mm > 0, `${ex}: ${clearance.bottleneck_pair}`);
        }

        // Exercise all 4 overlays (verify Thermal IR scale bar toggles on/off)
        for (const ov of ["thermal", "airflow", "collision", "pbr"]) {
          await page.click(`[data-overlay="${ov}"]`);
          await sleep(60);
          const state = await page.evaluate(() => ({
            overlay: window.__KITCHEN_STUDIO__.getOverlay(),
            legendVisible: !document.querySelector('[data-testid="thermal-legend"]').hidden,
          }));
          assert.equal(state.overlay, ov);
          assert.equal(state.legendVisible, ov === "thermal");
        }

        // Exercise all 6 camera presets
        for (const cam of ["cookline", "pass", "coldchain", "chef_pov", "security_4k", "isometric"]) {
          await page.click(`[data-camera="${cam}"]`);
          await sleep(50);
          const activeCam = await page.evaluate(() => window.__KITCHEN_STUDIO__.getCamera());
          assert.equal(activeCam, cam);
        }

        // Exercise Click-to-Inspect & colorized governing equations
        await page.evaluate(() => {
          const snap = window.__KITCHEN_STUDIO__.getSnapshot();
          window.__KITCHEN_STUDIO__.selectFixture(snap.equipment[0].fixture_id);
        });
        await sleep(50);
        const inspectorState = await page.evaluate(() => {
          const dock = document.getElementById("inspector-dock");
          return {
            visible: !dock.hidden,
            hasEq: Boolean(dock.querySelector(".eq-block")),
            text: dock.textContent ?? "",
          };
        });
        assert.equal(inspectorState.visible, true, "Inspector dock failed to open");
        assert.equal(inspectorState.hasEq, true, "Inspector dock missing colorized governing equation");

        // Verify InspectorPanel preserves its Close button DOM identity across live 60 fps ticks and closes on click
        await page.evaluate(() => {
          window.__INSPECTOR_CLOSE_REF__ = document.querySelector('[data-testid="inspector-close-btn"]');
        });
        await sleep(160);
        const closeBtnPreserved = await page.evaluate(
          () => window.__INSPECTOR_CLOSE_REF__ === document.querySelector('[data-testid="inspector-close-btn"]'),
        );
        assert.equal(closeBtnPreserved, true, "Inspector close button was recreated during live frame ticks");
        await page.click('[data-testid="inspector-close-btn"]');
        await sleep(40);
        assert.equal(
          await page.evaluate(() => document.getElementById("inspector-dock").hidden),
          true,
          "Clicking inspector close button failed to close inspector dock",
        );

        // Verify programmatic audio toggle keeps HUD audio button aria-pressed synchronized
        const audioSync = await page.evaluate(() => {
          const started = window.__KITCHEN_STUDIO__.toggleAudio();
          const btn = document.querySelector('[data-testid="audio-toggle"]');
          const pressedAfterStart = btn?.getAttribute("aria-pressed");
          const afterSecondToggle = window.__KITCHEN_STUDIO__.toggleAudio();
          const pressedAfterStop = btn?.getAttribute("aria-pressed");
          return { started, pressedAfterStart, afterSecondToggle, pressedAfterStop };
        });
        assert.equal(audioSync.pressedAfterStart, audioSync.started ? "true" : "false");
        assert.equal(audioSync.afterSecondToggle, false);
        assert.equal(audioSync.pressedAfterStop, "false");

        // Exercise Hide UI / Show HUD toggle
        await page.click('[data-testid="hide-ui-btn"]');
        await sleep(30);
        assert.equal(
          await page.evaluate(() => document.getElementById("hud-overlay").classList.contains("hud-hidden")),
          true,
        );
        await page.click('[data-testid="show-ui-btn"]');
        await sleep(30);
        assert.equal(
          await page.evaluate(() => document.getElementById("hud-overlay").classList.contains("hud-hidden")),
          false,
        );
      }

      console.log(
        `[PASS] ${vp.name} (${vp.width}x${vp.height}): 0 errors, 0px overflow, frames=${audit.frameCount}, contrast=${audit.pixelContrast.toFixed(1)}`,
      );
      await page.close();
    }
  } finally {
    await browser.close();
    server.close();
  }
}

run().catch((err) => {
  console.error("[FAIL] studio_e2e:", err);
  process.exit(1);
});
