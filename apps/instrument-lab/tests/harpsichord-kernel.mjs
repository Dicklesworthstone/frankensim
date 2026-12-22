// node tests/harpsichord-kernel.mjs <local studio built with --kernel> [fresh output dir] [all]
// The studio links to a K.208 export with fixed supports and cam-operated jacks.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { mkdir } from "node:fs/promises";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { gunzipSync } from "node:zlib";
import { boardVariant, construction, scoreCommands } from "../src/harpsichordPacket.ts";
import { liveBank } from "../src/harpsichordRender.mjs";
import { silenceSpeakers } from "./silent-speakers.mjs";

const studio = resolve(process.argv[2]);
const data = (name) => readFileSync(join(studio, "data/k208-cantabile", name));
const catalog = JSON.parse(data("catalog.json"));
const entry = catalog.find((e) => e.wood === "spruce-sitka" && !e.stagger);
const score = data(entry.file);
assert.equal(createHash("sha256").update(score).digest("hex"), entry.sha);
const take = JSON.parse(gunzipSync(score));
const constructionFile = (name) => readFileSync(new URL("../src/harpsichord" + name, import.meta.url));
const { geometry, ports } = construction(new Uint8Array(constructionFile(boardVariant(take) + ".bin")).buffer, take);
const commands = scoreCommands(take);
const notes = new Map(commands.filter((e) => e.velocity > 0).map((e) => [e.key, e.velocity]));
assert.equal(commands.filter((e) => e.velocity > 0).length, take.events.length);
assert.throws(() => scoreCommands({ ...take, arm: [1, 1, 1] }));

if (process.argv[3]) {
  await compareFiles(process.argv[3], process.argv[4] === "all");
} else {
  await compareNotes();
}

async function compareFiles(output, full) {
  const { preview } = await import("vite");
  const engine = process.env.K208_BROWSER || "chromium";
  const driver = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright")[engine];
  await mkdir(output);
  const server = await preview({
    configFile: false,
    root: dirname(studio),
    build: { outDir: studio },
    preview: { host: "127.0.0.1", port: 0, open: false },
  });
  let browser;
  try {
    browser = await driver.launch(
      engine === "chromium"
        ? { args: ["--mute-audio", "--renderer-process-limit=1", ...(process.platform === "darwin" ? ["--use-angle=metal"] : [])] }
        : {},
    );
    const page = await browser.newPage({
      viewport: { width: engine === "webkit" ? 390 : 1200, height: 850 },
      userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)",
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.addInitScript(silenceSpeakers);
    const file = existsSync(join(studio, "index.html")) ? "index.html" : "harpsichord.html";
    await page.goto(server.resolvedUrls.local[0] + file);
    await page.click("#offlineBank summary");
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.click("#bankKernel");
    await page.waitForFunction(() => document.querySelector("#bankStatus").textContent.includes("%"));
    await page.click("#bankCancel");
    assert.match(await page.innerText("#bankStatus"), /cancelled/);
    assert.equal(await page.locator("#bankFiles a").count(), 0);
    if (full) await page.selectOption("#bankRange", "all");
    const frames = Math.round((full ? take.seconds : 8) * 48000);
    const strikes = commands.filter((e) => e.velocity && e.frame < frames).length;
    const hashes = [];
    for (const [id, name] of [
      ["bankLive", "keyboard"],
      ["bankKernel", "kernel"],
    ]) {
      const row = "#bankFiles ." + name,
        start = performance.now();
      await page.click("#" + id);
      await page.waitForSelector("#" + id + ":enabled", { timeout: full ? 2500000 : 240000 });
      const status = await page.innerText("#bankStatus");
      assert.ok(status.includes("· " + strikes + " strokes ·"), status);
      const audio = page.locator(row + " audio");
      await audio.evaluate(async (el) => {
        el.muted = true;
        await el.play();
        el.dataset.stalls = "0";
        el.onwaiting = () => (el.dataset.stalls = String(Number(el.dataset.stalls) + 1));
      });
      await page.waitForFunction((s) => document.querySelector(s).currentTime >= 0.6, row + " audio");
      await audio.evaluate((el) => el.pause());
      assert.equal(await audio.getAttribute("data-stalls"), "0");
      const receiving = page.waitForEvent("download");
      await page.click(row + " a");
      const download = await receiving;
      const path = join(output, name + ".wav");
      await download.saveAs(path);
      const bytes = readFileSync(path);
      assert.equal(bytes.length, 56 + frames * 8);
      assert.equal(bytes.readUInt32LE(24), 48000);
      assert.equal(bytes.readUInt16LE(22), 2);
      hashes.push(createHash("sha256").update(bytes).digest("hex"));
      console.log(engine, status, Math.round(performance.now() - start), "ms, no startup stalls", hashes.at(-1));
    }
    assert.equal(hashes[0], hashes[1]);
    const bars = new Set(take.events.filter((e) => e.on * take.rate < frames).map((e) => e.playBar));
    console.log(bars.size, "performed bars, zero differing samples in every bar");
    if (!full) {
      const player = page.locator("#bankFiles .kernel audio");
      await player.evaluate((el) => el.play());
      await page.click("#play");
      await page.waitForSelector('#play[aria-label="Pause"]');
      assert.ok(await player.evaluate((el) => el.paused));
      await player.evaluate((el) => el.play());
      await page.waitForSelector('#play[aria-label="Play"]');
      await player.evaluate((el) => el.pause());
      if (catalog.some((e) => e.wood === "cedar-western-red" && !e.stagger)) {
        await page.selectOption("#wood", "1");
        await page.waitForSelector("#bankFiles a", { state: "detached" });
        assert.equal(await page.innerText("#bankStatus"), "");
      }
    }
    await measureBlocks(page);
    assert.deepEqual(errors, []);
  } finally {
    await browser?.close();
    await server.close();
  }
}

// Time 32 keys with both ranks held. A wall-clock miss predicts risk in an
// audio callback. Offline rendering has no device buffer to underrun.
async function measureBlocks(page) {
  const encode = (data) => Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString("base64");
  const results = await page.evaluate(
    async ([wires, table, keyboard]) => {
      const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
      const g = new Float64Array(bytes(wires).buffer),
        p = new Float32Array(bytes(table).buffer);
      const { liveBank } = await import("./kernel/render.mjs");
      const api = await import("./kernel/fs_runtime_wasm.js");
      await api.default();
      const live = liveBank(await WebAssembly.compile(bytes(keyboard)), g, p);
      const bank = api.WasmPluckedBank.load(g, p, 208n);
      const left = new Float32Array(128),
        right = left.slice();
      function measure(engine) {
        for (let i = 0; i < 32; i++) engine.key(36 + i, 0.7, 3);
        const times = [];
        for (let i = 0; i < 160; i++) {
          const start = performance.now();
          engine.render(left, right);
          if (i >= 32) times.push(performance.now() - start);
        }
        times.sort((a, b) => a - b);
        return {
          blocks: times.length,
          p50Ms: times[63],
          p99Ms: times[126],
          deadlineMisses: times.filter((t) => t > 128 / 48).length,
        };
      }
      try {
        return { keyboard: measure(live), kernel: measure(bank) };
      } finally {
        bank.free();
      }
    },
    [encode(geometry), encode(ports), encode(constructionFile("Arm.wasm"))],
  );
  console.log("64 wires, 128 frames", results);
}

async function compareNotes() {
  const api = await import(pathToFileURL(join(studio, "kernel/fs_runtime_wasm.js")));
  api.initSync({ module: readFileSync(join(studio, "kernel/fs_runtime_wasm_bg.wasm")) });
  const kernel = (g = geometry, p = ports) => api.WasmPluckedBank.load(g, p, 208n);
  const live = new WebAssembly.Module(constructionFile("Arm.wasm"));
  const published = new WebAssembly.Module(constructionFile("Touch.wasm"));
  // G4. The same typed refusal crosses the binding at all three boundaries.
  const refused = (code, stage) => (error) => {
    const reason = JSON.parse(error);
    assert.equal(reason.code, code);
    assert.equal(reason.stage, stage);
    return reason.message.length > 0;
  };
  assert.throws(() => kernel(geometry, ports.subarray(1)), refused("bank-construction", "load"));
  const fresh = kernel();
  try {
    assert.throws(() => fresh.key(35, 0.5, 1), refused("bank-key", "input"));
    assert.throws(() => fresh.render(new Float32Array(1), new Float32Array(2)), refused("bank-render", "step"));
    assert.equal(fresh.steps(), 0n);
  } finally {
    fresh.free();
  }

  // G1. Isolate the first pinned mode. Keep the geometry of the first bass
  // string at fixed tension. Its modal count stays at the 80-partial ceiling.
  const isolated = ports.slice();
  isolated.fill(0, 128 * 6); // rigid feet, no mobility, no other receivers
  isolated[128 * (6 + 2 * 112) + 2] = 1;
  for (const diameter of [1, 1.12]) {
    const g = geometry.slice();
    g[5] *= diameter;
    g[1] *= diameter ** 2;
    g[2] *= diameter ** 4;
    const [length, mu, ei, tension] = g,
      k = Math.PI / length;
    const expected = (k * Math.sqrt((tension + ei * k * k) / mu)) / (2 * Math.PI);
    const bank = kernel(g, isolated);
    try {
      bank.key(36, 0.7, 1);
      const l = new Float32Array(128),
        r = l.slice(),
        crossings = [];
      let last = 0;
      for (let i = 0; i < 36000; i += l.length) {
        bank.render(l, r);
        for (let j = 0; j < l.length; j++) {
          if (i > 12000 && last <= 0 && l[j] > 0) crossings.push(i + j);
          last = l[j];
        }
      }
      const measured = (48000 * (crossings.length - 1)) / (crossings.at(-1) - crossings[0]);
      console.log({ gaugeMm: g[5] * 1e3, expectedHz: expected, measuredHz: measured });
      assert.ok(crossings.length > 20 && Math.abs(measured / expected - 1) < 0.005);
    } finally {
      bank.free();
    }
  }

  // G3/G5. Bit identity of both channels throughout attack, sustain and
  // release is stronger than bounds on any derived spectrum or decay time.
  for (const [key, velocity] of notes) {
    const bank = kernel();
    try {
      const manual = liveBank(live, geometry, ports);
      const deployed = liveBank(published, geometry, ports);
      const pair = () => [new Float32Array(128), new Float32Array(128)];
      const a = pair(),
        b = pair(),
        c = pair();
      let last = Infinity,
        peak = 0,
        maxBalance = 0,
        maxEnergyError = 0;
      for (let i = 0; i < 320; i++) {
        if (i === 0 || i === 224)
          for (const instrument of [bank, manual, deployed]) instrument.key(key, i ? 0 : velocity, 3);
        bank.render(...a);
        manual.render(...b);
        deployed.render(...c);
        for (let side = 0; side < 2; side++) {
          const block = Buffer.from(a[side].buffer);
          assert.ok(block.equals(Buffer.from(b[side].buffer)), "keyboard difference at " + [key, i, side]);
          assert.ok(block.equals(Buffer.from(c[side].buffer)), "published difference at " + [key, i, side]);
          for (const x of a[side]) peak = Math.max(peak, Math.abs(x));
        }
        const [wire, board, work, drive, heat, lost, defect] = bank.energies_j();
        maxBalance = Math.max(maxBalance, Math.abs(work + drive - wire - board - heat - lost), Math.abs(defect));
        maxEnergyError = Math.max(maxEnergyError, Math.abs(wire - manual.wireEnergy()));
        if (i >= 16) assert.ok(wire <= last + 1e-16, "unforced energy increase at " + [key, i]);
        last = wire;
      }
      console.log({ key, peakPa: peak * 3, maxBalance, maxEnergyError, pcmDifferences: 0 });
      assert.ok(peak > 0 && maxBalance < 1e-8 && maxEnergyError < 1e-8);
    } finally {
      bank.free();
    }
  }
}
