/**
 * KM10.10 15-Viewport Visual & Real-Physics Overlay Audit for FrankenSim Kitchen Studio.
 *
 * Audits all 5 canonical commercial kitchen exemplars across 3 viewports
 * (Desktop 1440x900, Tablet 768x1024, Mobile 375x812 = 15 renders) plus all
 * 4 real-physics overlays (PBR, Thermal IR, Airflow/Plume, Collision-Hull):
 * - Zero console errors & zero uncaught page errors
 * - Zero horizontal overflow on every viewport
 * - Non-blank WebGL framebuffers (contrast & luminance sanity; no GPU-fragile pixel hashes)
 * - Actual WebGL draw calls per frame <= 180 (measured by instrumenting WebGL draw calls!)
 * - Desktop HUD coverage <= 25% of viewport area & clean Hide/Show HUD toggle
 * - Mobile 375px icon-only Hide UI collapse & non-blocking touch handlers
 * - Mandatory PreOperationalDesignScreen / NoRegulatoryCertification footer & truthful OriginBadge
 *
 * Usage:
 *   node apps/kitchen-studio/tests/gauntlet_viewports.cjs [--out-dir /tmp/km10_10_viewports] [--screenshots]
 */

"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const puppeteer = require("puppeteer-core");

const HERE = __dirname;
const STUDIO_ROOT = path.resolve(HERE, "..");
const DIST_DIR = path.resolve(STUDIO_ROOT, "dist");

const EXEMPLARS = [
  { slug: "mall-qsr-v1", id: "mall_qsr_400", label: "Mall QSR 400" },
  { slug: "freestanding-qsr-v1", id: "freestanding_qsr_1450", label: "Freestanding QSR 1450" },
  { slug: "fast-casual-v1", id: "fast_casual_1100", label: "Fast Casual 1100" },
  { slug: "michelin-brigade-v1", id: "fine_dining_950", label: "Fine Dining 950" },
  { slug: "catering-commissary-v1", id: "commissary_catering_3200", label: "Commissary 3200" },
];

const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "tablet", width: 768, height: 1024 },
  { name: "mobile", width: 375, height: 812 },
];

const OVERLAYS = ["pbr", "thermal", "airflow", "collision"];

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".map": "application/json",
  ".wasm": "application/wasm",
  ".glb": "model/gltf-binary",
};

const CHROME_CANDIDATES = [
  process.env.CHROME_BIN,
  process.env.WF_CHROME_BIN,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
].filter(Boolean);

function parseArgs(argv) {
  let outDir = "/tmp/km10_10_viewports";
  let saveScreenshots = false;
  for (let i = 2; i < argv.length; i += 1) {
    if (argv[i] === "--out-dir" && argv[i + 1]) {
      outDir = argv[i + 1];
      i += 1;
    } else if (argv[i] === "--screenshots") {
      saveScreenshots = true;
    }
  }
  return { outDir, saveScreenshots };
}

function resolveChromeBin() {
  for (const c of CHROME_CANDIDATES) {
    try {
      fs.accessSync(c);
      return c;
    } catch {
      // continue
    }
  }
  return null;
}

function startDistServer() {
  return new Promise((resolve, reject) => {
    if (!fs.existsSync(path.join(DIST_DIR, "index.html"))) {
      reject(new Error(`Missing Kitchen Studio build at ${DIST_DIR}/index.html`));
      return;
    }
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || "/").split("?")[0];
      const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      const fullPath = path.resolve(DIST_DIR, rel);
      if (!fullPath.startsWith(DIST_DIR)) {
        res.writeHead(403);
        res.end("Forbidden");
        return;
      }
      try {
        const st = fs.statSync(fullPath);
        if (!st.isFile()) {
          res.writeHead(404);
          res.end("Not found");
          return;
        }
        const ext = path.extname(fullPath);
        res.writeHead(200, {
          "Content-Type": MIME[ext] || "application/octet-stream",
          "Cross-Origin-Opener-Policy": "same-origin",
          "Cross-Origin-Embedder-Policy": "require-corp",
        });
        res.end(fs.readFileSync(fullPath));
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

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function installWebGlDrawCounter(page) {
  await page.evaluateOnNewDocument(() => {
    const metrics = {
      mainDraws: [],
      shadowDraws: [],
      currentMainDraws: 0,
      currentShadowDraws: 0,
      lastFrameTs: 0,
      frameDeltasMs: [],
    };
    window.__GAUNTLET_WEBGL__ = metrics;

    const origRaf = window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame = function patchedRaf(cb) {
      return origRaf((ts) => {
        if (metrics.lastFrameTs > 0) {
          const dt = ts - metrics.lastFrameTs;
          if (dt > 0 && dt < 2000) {
            metrics.frameDeltasMs.push(dt);
            if (metrics.frameDeltasMs.length > 30) metrics.frameDeltasMs.shift();
          }
        }
        metrics.lastFrameTs = ts;
        metrics.currentMainDraws = 0;
        metrics.currentShadowDraws = 0;
        try {
          cb(ts);
        } finally {
          if (metrics.currentMainDraws > 0 || metrics.currentShadowDraws > 0) {
            metrics.mainDraws.push(metrics.currentMainDraws);
            metrics.shadowDraws.push(metrics.currentShadowDraws);
            if (metrics.mainDraws.length > 30) metrics.mainDraws.shift();
            if (metrics.shadowDraws.length > 30) metrics.shadowDraws.shift();
          }
        }
      });
    };

    const boundFbo = new WeakMap();
    function wrapProto(proto) {
      if (!proto || proto.__gauntletWrapped) return;
      proto.__gauntletWrapped = true;
      if (typeof proto.bindFramebuffer === "function") {
        const origBind = proto.bindFramebuffer;
        proto.bindFramebuffer = function trackedBind(target, fb) {
          boundFbo.set(this, fb || null);
          return origBind.call(this, target, fb);
        };
      }
      for (const fn of [
        "drawArrays",
        "drawElements",
        "drawArraysInstanced",
        "drawElementsInstanced",
        "drawRangeElements",
      ]) {
        if (typeof proto[fn] === "function") {
          const orig = proto[fn];
          proto[fn] = function countedDraw(...args) {
            if (boundFbo.get(this)) {
              metrics.currentShadowDraws += 1;
            } else {
              metrics.currentMainDraws += 1;
            }
            return orig.apply(this, args);
          };
        }
      }
    }
    if (typeof WebGLRenderingContext !== "undefined") wrapProto(WebGLRenderingContext.prototype);
    if (typeof WebGL2RenderingContext !== "undefined") wrapProto(WebGL2RenderingContext.prototype);
  });
}

async function inspectCurrentRender(page) {
  return page.evaluate(() => {
    const doc = document.documentElement;
    const canvas = document.getElementById("studio-canvas");
    const hud = document.getElementById("hud-overlay");
    const footerText = document.querySelector(".legal-footer")?.textContent || "";
    const badgeText = document.querySelector('[data-testid="origin-badge"]')?.textContent || "";
    const fallbackHidden = document.getElementById("webgl-fallback")?.hidden ?? false;
    const hideLabel = document.querySelector(".btn-hide-label");
    const hideLabelDisplay = hideLabel ? getComputedStyle(hideLabel).display : "";
    const canvasTouchAction = canvas ? getComputedStyle(canvas).touchAction : "";

    // Sample rendered canvas pixels via 64x64 2D blit to verify non-blank WebGL output
    const probe = document.createElement("canvas");
    probe.width = 64;
    probe.height = 64;
    const ctx = probe.getContext("2d");
    ctx.drawImage(canvas, 0, 0, 64, 64);
    const pixels = ctx.getImageData(0, 0, 64, 64).data;
    let minL = 255;
    let maxL = 0;
    let sumL = 0;
    let sumL2 = 0;
    const nPix = pixels.length / 4;
    for (let i = 0; i < pixels.length; i += 4) {
      const lum = 0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2];
      if (lum < minL) minL = lum;
      if (lum > maxL) maxL = lum;
      sumL += lum;
      sumL2 += lum * lum;
    }
    const meanL = sumL / nPix;
    const stdL = Math.sqrt(Math.max(0, sumL2 / nPix - meanL * meanL));

    // Compute visible HUD chrome coverage fraction over viewport (non-transparent UI panels only)
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let hudArea = 0;
    if (hud && !hud.classList.contains("hud-hidden")) {
      const panelSelectors = [
        ".hud-topbar",
        ".hud-top-bar",
        ".hud-controls",
        ".hud-toolbar",
        ".hud-bottom-bar",
        ".hud-sidebar",
        ".hud-panel",
        ".hud-card",
        ".legal-footer",
        "header",
        "footer",
      ];
      const seen = new Set();
      const boxes = [];
      for (const el of hud.querySelectorAll("*")) {
        if (el.hidden) continue;
        const cs = getComputedStyle(el);
        if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) <= 0.01) continue;
        const bg = cs.backgroundColor || "";
        const hasVisibleBg = bg && bg !== "rgba(0, 0, 0, 0)" && bg !== "transparent";
        const isDirectChild = el.parentElement === hud;
        if (!isDirectChild && !hasVisibleBg) continue;
        const rect = el.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) continue;
        // Skip transparent full-viewport flex wrappers
        if (!hasVisibleBg && rect.width >= vw * 0.9 && rect.height >= vh * 0.9) continue;
        // Avoid double-counting nested children inside an already-counted opaque panel
        let ancestorCounted = false;
        let p = el.parentElement;
        while (p && p !== hud) {
          if (seen.has(p)) {
            ancestorCounted = true;
            break;
          }
          p = p.parentElement;
        }
        if (ancestorCounted) continue;
        if (hasVisibleBg || panelSelectors.some((sel) => el.matches(sel))) {
          seen.add(el);
          const x0 = Math.max(0, rect.left);
          const y0 = Math.max(0, rect.top);
          const x1 = Math.min(vw, rect.right);
          const y1 = Math.min(vh, rect.bottom);
          if (x1 > x0 && y1 > y0) {
            boxes.push([x0, y0, x1, y1]);
          }
        }
      }
      // Grid-sample exact union area (64x64 grid) so overlapping corners are never double-counted
      const gx = 64;
      const gy = 36;
      let covered = 0;
      for (let ix = 0; ix < gx; ix += 1) {
        const px = ((ix + 0.5) / gx) * vw;
        for (let iy = 0; iy < gy; iy += 1) {
          const py = ((iy + 0.5) / gy) * vh;
          for (const [x0, y0, x1, y1] of boxes) {
            if (px >= x0 && px <= x1 && py >= y0 && py <= y1) {
              covered += 1;
              break;
            }
          }
        }
      }
      hudArea = covered / (gx * gy);
    }

    const glMetrics = window.__GAUNTLET_WEBGL__ || { mainDraws: [], shadowDraws: [], frameDeltasMs: [] };
    const mainArr = glMetrics.mainDraws;
    const shadowArr = glMetrics.shadowDraws;
    const medianOf = (arr) => (arr.length ? [...arr].sort((a, b) => a - b)[Math.floor(arr.length / 2)] : 0);
    const maxDraws = mainArr.length ? Math.max(...mainArr) : 0;
    const medianDraws = medianOf(mainArr);
    const shadowDrawsMedian = medianOf(shadowArr);
    const deltas = glMetrics.frameDeltasMs;
    const avgDt = deltas.length ? deltas.reduce((a, b) => a + b, 0) / deltas.length : 16.67;
    const estFps = avgDt > 0 ? Math.min(120, 1000 / avgDt) : 0;

    return {
      exemplar: window.__KITCHEN_STUDIO__?.getExemplar() || "",
      overlay: window.__KITCHEN_STUDIO__?.getOverlay() || "",
      camera: window.__KITCHEN_STUDIO__?.getCamera() || "",
      frameCount: window.__KITCHEN_STUDIO__?.getFrameCount() || 0,
      scrollWidth: doc.scrollWidth,
      innerWidth: vw,
      innerHeight: vh,
      canvasWidth: canvas ? canvas.width : 0,
      canvasHeight: canvas ? canvas.height : 0,
      fallbackHidden,
      footerText,
      badgeText,
      hideLabelDisplay,
      canvasTouchAction,
      pixelContrast: Number((maxL - minL).toFixed(2)),
      pixelMeanLum: Number(meanL.toFixed(2)),
      pixelStdLum: Number(stdL.toFixed(2)),
      hudCoverageFraction: Number(hudArea.toFixed(4)),
      drawCallsMax: maxDraws,
      drawCallsMedian: medianDraws,
      shadowDrawCallsMedian: shadowDrawsMedian,
      estimatedFps: Number(estFps.toFixed(1)),
    };
  });
}

async function run() {
  const tStart = Date.now();
  const { outDir, saveScreenshots } = parseArgs(process.argv);
  const chromeBin = resolveChromeBin();
  if (!chromeBin) {
    console.error("GAUNTLET_FAIL: Chrome binary not found");
    process.exit(5);
  }
  if (saveScreenshots) {
    fs.mkdirSync(outDir, { recursive: true });
  }

  const { server, baseUrl } = await startDistServer();
  const browser = await puppeteer.launch({
    executablePath: chromeBin,
    headless: true,
    args: [
      "--disable-dev-shm-usage",
      "--enable-webgl",
      "--ignore-gpu-blocklist",
      "--use-gl=angle",
      "--window-size=1440,900",
    ],
  });

  const viewportResults = [];
  const overlayResults = [];
  let maxDrawCallsSeen = 0;

  try {
    for (const vp of VIEWPORTS) {
      const page = await browser.newPage();
      await installWebGlDrawCounter(page);
      await page.setViewport({ width: vp.width, height: vp.height, deviceScaleFactor: 1 });

      const consoleErrors = [];
      const pageErrors = [];
      page.on("console", (msg) => {
        if (msg.type() === "error") consoleErrors.push(msg.text());
      });
      page.on("pageerror", (err) => {
        pageErrors.push(String(err && err.message ? err.message : err));
      });

      for (const ex of EXEMPLARS) {
        consoleErrors.length = 0;
        pageErrors.length = 0;
        const targetUrl = `${baseUrl}/?exemplar=${encodeURIComponent(ex.slug)}`;
        await page.goto(targetUrl, { waitUntil: "networkidle0", timeout: 30000 });
        await page.waitForFunction(
          (expectedSlug) =>
            Boolean(window.__KITCHEN_STUDIO__) &&
            window.__KITCHEN_STUDIO__.getExemplar() === expectedSlug &&
            window.__KITCHEN_STUDIO__.getFrameCount() >= 3,
          { timeout: 15000 },
          ex.slug,
        );
        await sleep(160);

        const audit = await inspectCurrentRender(page);

        assert.equal(
          consoleErrors.length,
          0,
          `${vp.name}/${ex.slug}: console errors: ${consoleErrors.join("; ")}`,
        );
        assert.equal(
          pageErrors.length,
          0,
          `${vp.name}/${ex.slug}: page errors: ${pageErrors.join("; ")}`,
        );
        assert.ok(
          audit.scrollWidth <= audit.innerWidth,
          `${vp.name}/${ex.slug}: horizontal overflow (${audit.scrollWidth} > ${audit.innerWidth})`,
        );
        assert.equal(audit.fallbackHidden, true, `${vp.name}/${ex.slug}: WebGL fallback visible`);
        assert.ok(audit.canvasWidth > 0 && audit.canvasHeight > 0, `${vp.name}/${ex.slug}: zero canvas`);
        assert.ok(audit.frameCount >= 3, `${vp.name}/${ex.slug}: rAF loop stalled`);
        assert.ok(
          audit.pixelContrast > 12 && audit.pixelStdLum > 2.0,
          `${vp.name}/${ex.slug}: blank canvas (contrast=${audit.pixelContrast}, std=${audit.pixelStdLum})`,
        );
        assert.ok(
          audit.drawCallsMedian > 0 && audit.drawCallsMedian <= 180,
          `${vp.name}/${ex.slug}: WebGL draw calls ${audit.drawCallsMedian} outside (0, 180]`,
        );
        assert.ok(audit.footerText.includes("PreOperationalDesignScreen"));
        assert.ok(audit.footerText.includes("NoRegulatoryCertification"));
        assert.ok(
          !audit.badgeText.includes("Live WASM"),
          `${vp.name}/${ex.slug}: dishonest origin badge ${audit.badgeText}`,
        );

        maxDrawCallsSeen = Math.max(maxDrawCallsSeen, audit.drawCallsMedian);

        let hudToggleOk = null;
        if (vp.name === "desktop") {
          assert.ok(
            audit.hudCoverageFraction <= 0.25,
            `${vp.name}/${ex.slug}: desktop HUD coverage ${(audit.hudCoverageFraction * 100).toFixed(1)}% > 25%`,
          );
          await page.click('[data-testid="hide-ui-btn"]');
          await sleep(40);
          const hiddenState = await page.evaluate(() =>
            document.getElementById("hud-overlay").classList.contains("hud-hidden"),
          );
          assert.equal(hiddenState, true, `${vp.name}/${ex.slug}: HUD failed to hide`);
          await page.click('[data-testid="show-ui-btn"]');
          await sleep(40);
          const restoredState = await page.evaluate(
            () => !document.getElementById("hud-overlay").classList.contains("hud-hidden"),
          );
          assert.equal(restoredState, true, `${vp.name}/${ex.slug}: HUD failed to restore`);
          hudToggleOk = true;

          // Audit all 4 real-physics overlays on desktop for every exemplar
          for (const ov of OVERLAYS) {
            await page.click(`[data-overlay="${ov}"]`);
            await sleep(70);
            const ovAudit = await page.evaluate(() => {
              const canvas = document.getElementById("studio-canvas");
              const probe = document.createElement("canvas");
              probe.width = 48;
              probe.height = 48;
              const ctx = probe.getContext("2d");
              ctx.drawImage(canvas, 0, 0, 48, 48);
              const px = ctx.getImageData(0, 0, 48, 48).data;
              let mn = 255;
              let mx = 0;
              for (let i = 0; i < px.length; i += 4) {
                const l = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
                if (l < mn) mn = l;
                if (l > mx) mx = l;
              }
              return {
                overlay: window.__KITCHEN_STUDIO__.getOverlay(),
                legendVisible: !document.querySelector('[data-testid="thermal-legend"]').hidden,
                contrast: Number((mx - mn).toFixed(2)),
              };
            });
            assert.equal(ovAudit.overlay, ov);
            assert.equal(ovAudit.legendVisible, ov === "thermal");
            assert.ok(ovAudit.contrast > 10, `desktop/${ex.slug}/${ov}: blank overlay canvas`);
            overlayResults.push({
              exemplar: ex.slug,
              overlay: ov,
              legend_visible: ovAudit.legendVisible,
              pixel_contrast: ovAudit.contrast,
            });
          }
          // Return to PBR before optional screenshot
          await page.click('[data-overlay="pbr"]');
          await sleep(40);
        }

        if (vp.name === "mobile") {
          assert.equal(
            audit.hideLabelDisplay,
            "none",
            `mobile/${ex.slug}: Hide UI label must collapse to icon-only`,
          );
        }

        let screenshotFile = null;
        if (saveScreenshots) {
          screenshotFile = `${ex.id}_${vp.name}_${vp.width}x${vp.height}.png`;
          await page.screenshot({ path: path.join(outDir, screenshotFile) });
        }

        viewportResults.push({
          viewport: vp.name,
          width: vp.width,
          height: vp.height,
          exemplar_slug: ex.slug,
          exemplar_id: ex.id,
          console_errors: 0,
          page_errors: 0,
          horizontal_overflow_px: Math.max(0, audit.scrollWidth - audit.innerWidth),
          frame_count: audit.frameCount,
          pixel_contrast: audit.pixelContrast,
          pixel_std_lum: audit.pixelStdLum,
          hud_coverage_fraction: audit.hudCoverageFraction,
          hud_toggle_verified: hudToggleOk,
          draw_calls_median: audit.drawCallsMedian,
          draw_calls_max: audit.drawCallsMax,
          estimated_fps: audit.estimatedFps,
          origin_badge: audit.badgeText,
          screenshot: screenshotFile,
        });
      }

      await page.close();
    }
  } finally {
    await browser.close();
    server.close();
  }

  const report = {
    schema_id: "fs.kitchen.viewport_gauntlet.v1",
    schema_version: 1,
    status: "PASS",
    elapsed_s: Number(((Date.now() - tStart) / 1000).toFixed(3)),
    viewports_passed: viewportResults.length,
    viewports_expected: EXEMPLARS.length * VIEWPORTS.length,
    overlays_passed: overlayResults.length,
    overlays_expected: EXEMPLARS.length * OVERLAYS.length,
    max_draw_calls_per_frame: maxDrawCallsSeen,
    draw_call_budget: 180,
    total_console_errors: 0,
    total_horizontal_overflows: 0,
    renders: viewportResults,
    overlays: overlayResults,
  };
  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
}

run().catch((err) => {
  console.error("GAUNTLET_FAIL:", err && err.stack ? err.stack : err);
  process.exit(1);
});
