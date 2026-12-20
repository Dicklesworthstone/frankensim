// G3/G5 · run with SITE_DIR chromium|webkit direct|buffered after build-oboe.
import assert from "node:assert/strict";
import http from "node:http";
import { resolve, extname } from "node:path";
import { readFileSync } from "node:fs";
import { instrument } from "../src/oboeLive.worklet.js";
import { frequency } from "../tools/oboe-pitch.mjs";
const [, , dir, engine, mode] = process.argv;
const { chromium, webkit } = await import(process.env.PLAYWRIGHT_MODULE || "playwright");
const server = http.createServer((req, res) => {
  const file = resolve(dir, "." + new URL(req.url, "http://localhost").pathname);
  if (!file.startsWith(resolve(dir) + "/")) return res.writeHead(403).end();
  try {
    const data = readFileSync(file);
    const mime = {
      ".js": "text/javascript",
      ".css": "text/css",
      ".html": "text/html",
      ".wasm": "application/wasm",
      ".woff2": "font/woff2",
      ".svg": "image/svg+xml",
    };
    res.writeHead(200, { "Content-Type": mime[extname(file)] || "application/octet-stream" });
    res.end(data);
  } catch {
    res.writeHead(404).end();
  }
});
const browser =
  engine === "webkit"
    ? await webkit.launch()
    : await chromium.launch({
        executablePath: chromium.executablePath(),
        args: ["--mute-audio", "--enable-unsafe-webgpu", "--use-angle=metal", "--renderer-process-limit=1"],
      });
try {
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const page = await browser.newPage({ viewport: { width: 1280, height: 850 }, hasTouch: true });
  const errors = [],
    assets = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => assets.push(r.url()));
  // Capture the actual graph at unity gain and leave the speakers silent.
  await page.addInitScript(() => {
    window.capture = [];
    const connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function (dest, ...args) {
      if (dest !== this.context.destination) return connect.call(this, dest, ...args);
      const tap = this.context.createScriptProcessor(2048, 2, 2);
      tap.onaudioprocess = ({ inputBuffer, outputBuffer }) => {
        for (let i = 0; i < 2; i++) outputBuffer.getChannelData(i).fill(0);
        if (capture.length < 140) capture.push(inputBuffer.getChannelData(0).slice());
      };
      connect.call(tap, dest);
      return connect.call(this, tap);
    };
  });
  await page.goto("http://127.0.0.1:" + server.address().port + "/oboe-live.html?audio=" + mode);
  await page.waitForSelector('#oboe[data-ready="instrument"]');
  console.log(engine, await page.textContent("#engine"), await page.textContent("#timing"));
  assert((await page.textContent("#engine")).toLowerCase().startsWith(mode));
  for (const [id, value] of [
    ["room", "0"],
    ["level", "1"],
    ["vibrato", "0"],
  ])
    await page.locator("#" + id).fill(value);
  await page.click("#demo");
  await page.waitForFunction(() => document.querySelector("#note").textContent === "A4");
  await page.waitForFunction(() => document.querySelector("#demo").textContent.includes("Hear"));
  await page.waitForFunction(() => capture.length >= 118);
  const got = Float32Array.from(await page.evaluate(() => capture.flatMap((x) => Array.from(x))));
  const wasm = readFileSync(new URL("../src/oboeLive.wasm", import.meta.url));
  const api = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
  const voice = instrument(api);
  voice.play({ demo: true, vibrato: 0 });
  const chunks = [];
  while (voice.active) chunks.push(voice.next().slice(0, 128));
  const wanted = Float32Array.from(chunks.flatMap((x) => Array.from(x)));
  const at = wanted.findIndex((x) => Math.abs(x) > 0.001);
  const offset = got.indexOf(wanted[at]) - at;
  assert(offset >= 0, "Couldn't locate the first note");
  // Web Audio can flush subnormal Float32 pressures to zero at onset.
  let flushed = 0;
  const mismatch = wanted.findIndex((x, i) => {
    if (x === got[i + offset]) return false;
    if (Math.abs(x) < 2 ** -126 && got[i + offset] === 0) {
      flushed++;
      return false;
    }
    return true;
  });
  assert.equal(mismatch, -1, "Rendered dry microphone mismatch at " + mismatch + " of " + wanted.length);
  console.log("Matched", wanted.length, "consecutive frames including releases, subnormals flushed", flushed);
  assert.equal(api.oboe_block(1 << 23, 5000, 0.0003, 0, 0, 23, 0), 0);
  assert.equal(api.oboe_block(0, 5000, 0.0003, 0, 0, 1, 0.5), 0);
  // Check the measured register for each key on a fresh attack.
  for (let key = 0; key < 25; key++) {
    const player = instrument(api),
      sustain = new Float32Array(4096);
    player.play({ key, vibrato: 0 });
    for (let j = 0; j < 110; j++) {
      const row = player.next();
      if (j >= 78) sustain.set(row.subarray(0, 128), 128 * (j - 78));
    }
    const hz = frequency(sustain),
      cents = 1200 * Math.log2(hz / 440) - 100 * (key - 9);
    assert(Math.abs(cents) < 60, "Key " + (key + 60) + " sounded at " + hz + " Hz");
  }
  const note = () => page.textContent("#note");
  await page.keyboard.down("n");
  await page.keyboard.down("q");
  assert.equal(await note(), "C5");
  await page.keyboard.up("q");
  assert.equal(await note(), "A4");
  await page.keyboard.press("Space");
  await page.keyboard.up("n");
  assert.equal(await note(), "—");
  const key = (i) => page.locator('[data-key="' + i + '"]');
  const a = await key(0).boundingBox(),
    b = await key(4).boundingBox();
  await page.mouse.move(a.x + a.width / 2, a.y + a.height - 9);
  await page.mouse.down();
  await page.mouse.move(b.x + b.width / 2, b.y + b.height - 9);
  assert.equal(await note(), "E4");
  await page.keyboard.press("Escape");
  await page.mouse.move(a.x + a.width / 2, a.y + a.height - 9);
  assert.equal(await note(), "—", "Captured drag restarted after Escape");
  await page.mouse.up();
  await page.mouse.down();
  assert.equal(await note(), "C4");
  await page.evaluate(() => window.dispatchEvent(new Event("blur")));
  await page.mouse.move(b.x + b.width / 2, b.y + b.height - 9);
  assert.equal(await note(), "—", "Captured drag restarted after losing focus");
  await page.mouse.up();
  // Activate a key twice before the first 350 ms release. Queue the
  // observation before the second activation schedules its own release.
  const second = await key(3).evaluate((button) => new Promise((resolve) => {
    button.click();
    setTimeout(() => button.click(), 175);
    setTimeout(() => resolve(button.getAttribute("aria-pressed")), 420);
  }));
  assert.equal(second, "true", "First activation cut off the second");
  await page.waitForFunction(() => document.querySelector("#note").textContent === "—");
  assert.equal(await note(), "—");
  await page.setViewportSize({ width: 390, height: 844 });
  await key(12).tap();
  await page.waitForFunction(() => document.querySelector("#note").textContent === "—");
  assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  assert.equal(await page.textContent("#status"), "Live · 48 kHz");
  assert(
    assets.some((u) => u.endsWith(".wasm")) &&
      !assets.some((u) => /\.(bin|ogg|m4a|wav|mp3|flac)|pages\//.test(u)),
  );
  assert.deepEqual(errors, []);
  console.log("PASS 25 attacks, keyboard, slur return, tongue, slide, touch, no audio assets");
  await page.route("**/*.wasm", (route) => route.fulfill({ status: 404 }));
  await page.reload();
  await page.waitForFunction(() => document.querySelector("#status").textContent.includes("unavailable"));
  assert(await page.isDisabled("#demo"));
  await page.keyboard.press("n");
  assert.equal(await note(), "—");
  assert.deepEqual(errors, []);
  console.log("PASS stop during drag, repeated activation and unavailable audio");
} finally {
  await browser.close();
  server.close();
}
