// Usage: node tests/oboe.mjs SITE_DIR TAKE_DIR CHROMIUM_OR_WEBKIT NEW_SCREENSHOT_PREFIX [GOLD_DIR FOIL_DIR [CANTABILE_DIR]]
// Set PLAYWRIGHT_MODULE to the installed Playwright entry point if needed.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import http from "node:http";
import { resolve, extname } from "node:path";
import { gunzipSync } from "node:zlib";
const [, , root, folder, engine, prefix, gold, foil, line] = process.argv;
const { chromium, webkit } = await import(process.env.PLAYWRIGHT_MODULE || "playwright");
const index = JSON.parse(readFileSync(resolve(folder, "pages/index.json")));
const block = (hash) => gunzipSync(readFileSync(resolve(folder, "pages", hash + ".bin")));
const audioWidth = 6 * 48000,
  stride = audioWidth + 4 * 253 * 132 + 3000 + 4 * 289;
assert.equal(index.format, 2);
assert.equal(index.notes.length, 2109);
assert.equal(index.studies.length, 2);
let swap = false;
const server = http.createServer((req, res) => {
  const pathname = new URL(req.url, "http://localhost").pathname;
  const file = resolve(root, "." + (pathname === "/" ? "/index.html" : pathname));
  if (!file.startsWith(resolve(root) + "/")) return res.writeHead(403).end();
  try {
    const bad = swap && file.endsWith(".bin");
    const data = readFileSync(bad ? resolve(folder, "pages", index.takes[1].pages[0] + ".bin") : file);
    const mime = { ".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".woff2": "font/woff2" };
    res.writeHead(200, { "Content-Type": mime[extname(file)] || "application/octet-stream" });
    res.end(data);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const browser =
  engine === "webkit"
    ? await webkit.launch()
    : await chromium.launch({
        executablePath: chromium.executablePath(),
        args: ["--mute-audio", "--enable-unsafe-webgpu", "--use-angle=metal", "--renderer-process-limit=1"],
      });
try {
  const page = await browser.newPage({
    viewport: { width: 1360, height: 960 },
    userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)",
  });
  const local = "http://127.0.0.1:" + server.address().port + "/";
  const publicSite = process.env.OBOE_PUBLIC_URL;
  page.setDefaultTimeout(publicSite ? 50000 : 16000);
  let requests = 0;
  page.on("request", (r) => { if (r.url().endsWith(".bin")) requests++; });
  const errors = [];
  page.on("pageerror", (e) => {
    errors.push(e.message);
    console.log(e.message);
  });
  await page.addInitScript(() => {
    // Observe buffers scheduled on the real graph. Keep the speaker silent.
    window.buffers = [];
    window.rendered = [];
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      const ctx = this.context;
      window.buffers.push({
        args,
        samples: this.buffer.getChannelData(0).slice(),
        right: this.buffer.numberOfChannels === 2 ? this.buffer.getChannelData(1).slice() : null,
      });
      this.disconnect();
      if (!window.tap) {
        const tap = (window.tap = ctx.createScriptProcessor(2048, 2, 1));
        tap.onaudioprocess = (event) => {
          if (!window.captured && window.rendered.length < 100)
            window.rendered.push(event.inputBuffer.getChannelData(0).slice());
          event.outputBuffer.getChannelData(0).fill(0);
        };
        tap.connect(ctx.destination);
      }
      this.connect(window.tap);
      return start.apply(this, args);
    };
  });
  await page.goto(publicSite || local, { waitUntil: "domcontentloaded" });
  await page.waitForSelector('#oboe[data-ready="instrument"]');
  const snap = async (name) => {
    assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
    if (prefix) await page.screenshot({ path: prefix + "-" + name + ".png" });
  };
  await snap("initial");
  if (line) {
    assert.equal(await page.getAttribute('[data-gas="4"]', "aria-pressed"), "true");
    assert.equal(await page.locator("#room").evaluate((select) => select.selectedIndex), 0);
  }
  await page.click("#tags");
  assert(await page.isHidden("#atReed"));
  await page.click("#tags");
  await page.click("#atBell");
  await page.waitForSelector('#oboe[data-ready="vents"]');
  await page.click('[data-view="instrument"]');
  await page.waitForSelector('#oboe[data-ready="instrument"]');
  await page.click("#atReed");
  await page.waitForSelector('#oboe[data-ready="reed"]');
  await page.click('[data-view="instrument"]');
  console.log(engine, await page.textContent("#renderer"));
  await page.click("#play");
  await page.waitForFunction(
    () => window.buffers.length >= 2 && parseFloat(document.querySelector("#stamp").textContent) > 1.5,
  );
  const [a, b] = await page.evaluate(() => buffers.map((x) => x.args));
  assert(Math.abs(b[0] - a[0] - 4) < 1e-6);
  const hash = index.takes[0].pages[0];
  const raw = block(hash);
  const alt = line && JSON.parse(readFileSync(resolve(line, "pages/index.json")));
  const secondReading = alt && gunzipSync(readFileSync(resolve(line, "pages", alt.takes[0].pages[0] + ".bin")));
  const played = await page.evaluate(() => Array.from(buffers[0].samples.slice(40000, 42000)));
  assert.deepEqual(
    played,
    Array.from({ length: 2000 }, (_, i) =>
      Math.fround((secondReading || raw).readFloatLE(((line ? 0 : 4 * 48000) + i + 40000) * 4) / 20)),
  );
  await page.waitForFunction(() => rendered.some((block) => block.some((x) => Math.abs(x) > 0.001)));
  // The graph may start on any output quantum. Match a complete sounding
  // block in the first scheduled source without assuming an output latency.
  assert(
    await page.evaluate(() => {
      window.captured = true;
      const wave = buffers[0].samples;
      for (const block of rendered) {
        const anchor = block.findIndex((x) => Math.abs(x) > 0.001);
        if (anchor < 0) continue;
        for (let i = anchor; i < wave.length; i++) {
          if (wave[i] === block[anchor] && block.every((v, j) => v === wave[i - anchor + j])) return true;
        }
      }
      return false;
    }),
    "Rendered samples differ from the verified page",
  );
  let stereo = 0;
  if (line) {
    assert(await page.evaluate(() => buffers[0].right === null));
    await page.click("#play");
    await page.click('[data-gas="0"]');
    await page.waitForSelector('#oboe[data-variant="breath"][data-ready="instrument"]');
    await page.selectOption("#room", { index: 4 });
    await page.waitForFunction(() => !document.querySelector("#load").textContent);
    stereo = await page.evaluate(() => buffers.length);
    await page.click("#play");
    await page.waitForFunction((n) => buffers.length > n, stereo);
  }
  const [left, right] = await page.evaluate((n) =>
    [buffers[n].samples, buffers[n].right].map((x) => Array.from(x.slice(40000, 42000))), stereo);
  for (const [i, actual] of [left, right].entries())
    assert.deepEqual(actual, Array.from({ length: 2000 }, (_, j) =>
      Math.fround(raw.readFloatLE(((4 + i) * 48000 + j + 40000) * 4) / 20)));
  assert.notDeepEqual(right, left);
  await page.click("#slow");
  await page.waitForSelector('#oboe[data-ready="reed"]');
  await page.locator("#scrub").fill("53");
  await page.click("#focus");
  assert.equal(await page.textContent("#focus"), "Full");
  const measured = parseFloat(await page.textContent("#stamp"));
  const sec = Math.floor(measured);
  const q = Math.floor(measured * 4) % 4;
  assert(Math.abs(measured - sec - q * 0.25 - 0.1 - 53 / 12000) < 0.000006);
  const gap = raw.readFloatLE((sec * stride + audioWidth + (253 * q + 59) * 132 + 2) * 4);
  assert.equal(await page.textContent("#slit"), Math.round(gap * 1e6) + " µm");
  await snap("slit");
  const beforeSeat = requests;
  await page.selectOption("#room", { index: 2 });
  await page.waitForFunction(() => !document.querySelector("#load").textContent);
  assert.equal(requests - beforeSeat, 1, "Changing seats should only fetch the new microphone");
  assert.equal(await page.textContent("#slit"), Math.round(gap * 1e6) + " µm");
  const flags = index.takes[0].pitches[2].filter(
    (f, i) => f && Math.abs(1200 * Math.log2(f / 440) - 100 * (index.notes[i][2] - 69)) > 150,
  );
  assert((await page.textContent("#comparison")).startsWith("Small club · 1.5 m · " + flags.length + " of "));
  for (const mode of ["force", "loop", "work", "tone", "spectrum", "wave"]) {
    await page.click('[data-mode="' + mode + '"]');
    assert(!(await page.textContent("#reading")).includes("NaN"));
    if (mode === "tone") {
      const bin = Math.floor((measured - sec) * 50);
      const start = sec * stride + 2 * 48000 + bin * 960;
      let energy = 0;
      for (let i = 0; i < 960; i++) energy += raw.readFloatLE(4 * (start + i)) ** 2;
      const level = (1000 * Math.sqrt(energy / 960)).toFixed(2);
      assert((await page.textContent("#reading")).includes(level + " mPa RMS"));
    }
    if (mode !== "wave") await snap(mode);
  }
  await page.click("#forward");
  assert.equal(await page.inputValue("#scrub"), "54");
  await page.click("#back");
  assert.equal(await page.inputValue("#scrub"), "53");
  await page.click('[data-view="player"]');
  await page.click('[data-span=".2"]');
  await page.waitForFunction(() => {
    const c = document.querySelector("#player");
    const pixels = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    return pixels.some((v, i) => i % 4 === 0 && v > 240);
  });
  await snap("player");
  for (const view of ["keys", "octave", "vents", "bore", "instrument"]) {
    await page.click('[data-view="' + view + '"]');
    await page.waitForSelector('#oboe[data-ready="' + view + '"]');
    if (view === "keys") {
      await page.locator("#ports button").nth(14).click();
      assert((await page.textContent("#cue")).startsWith("Hole 15"));
    }
    if (view === "bore") {
      await page.locator("#station").fill("32");
      assert.equal(await page.textContent("#cue"), "Tap · 328 mm");
      const p = raw.readFloatLE(4 * (sec * stride + audioWidth + (253 * q + 59) * 132 + 51 + 32));
      const reading = Number((await page.textContent("#gauge")).split(" ")[0].replace("−", "-"));
      assert(Math.abs(reading - p / 1000) <= 0.00501);
      await page.click("#extremes");
      assert.equal(await page.getAttribute("#extremes", "aria-pressed"), "false");
      await page.click("#extremes");
      assert.equal(await page.getAttribute("#extremes", "aria-pressed"), "true");
    }
    if (view !== "instrument") await snap(view);
  }
  await page.click("#slow");
  await page.click('[data-mode="tone"]');
  await page.locator("#plot").click({ position: { x: 1, y: 12 } });
  await page.waitForFunction(() => document.querySelector("#reading").textContent.startsWith("At 0.010 s"));
  await page.locator("#plot").press("ArrowRight");
  await page.waitForFunction(() => document.querySelector("#reading").textContent.startsWith("At 0.030 s"));
  await page.click('[data-mode="wave"]');
  const firstClub = await page.evaluate(() => buffers.length);
  await page.click("#play");
  await page.waitForFunction((i) => buffers.length > i, firstClub);
  const club = await page.evaluate((i) => Array.from(buffers[i].samples.slice(52000, 54000)), firstClub);
  assert.deepEqual(
    club,
    Array.from({ length: 2000 }, (_, i) => Math.fround(raw.readFloatLE((stride + 96000 + 4000 + i) * 4) / 20)),
  );
  await page.click("#play");
  await page.selectOption("#room", { index: 1 });
  const firstHall = await page.evaluate(() => buffers.length);
  await page.click("#play");
  await page.waitForFunction((i) => buffers.length > i, firstHall);
  const hall = await page.evaluate((i) => Array.from(buffers[i].samples.slice(52000, 54000)), firstHall);
  assert.deepEqual(
    hall,
    Array.from({ length: 2000 }, (_, i) => Math.fround(raw.readFloatLE((stride + 48000 + 4000 + i) * 4) / 20)),
  );
  await page.click("#play");
  for (const channel of [3, 0]) {
    await page.selectOption("#room", { index: channel });
    const n = await page.evaluate(() => buffers.length);
    await page.click("#play");
    await page.waitForFunction((i) => buffers.length > i, n);
    const sample = await page.evaluate((i) => Array.from(buffers[i].samples.slice(52000, 54000)), n);
    assert.deepEqual(
      sample,
      Array.from({ length: 2000 }, (_, i) =>
        Math.fround(raw.readFloatLE((stride + channel * 48000 + 4000 + i) * 4) / 20),
      ),
    );
    await page.click("#play");
  }
  await page.click("#study");
  await page.waitForSelector('#oboe[data-ready="octave"]');
  await page.click("#freeze");
  await page.waitForFunction(() => document.querySelector("#stamp").textContent === "2.11000 s");
  assert.equal(await page.textContent("#portLabel"), "Hole 3 · 0% lift");
  assert.match(await page.textContent("#note"), /7\d\d\.\d Hz/);
  await page.click('[data-take="1"]');
  await page.waitForFunction(() => document.querySelector("#note").textContent.includes("39"));
  assert.equal(await page.textContent("#stamp"), "2.11000 s");
  assert.equal(await page.textContent("#portLabel"), "Hole 3 · 0% lift");
  await page.click('[data-take="0"]');
  await page.click("#recover");
  await page.waitForFunction(() => document.querySelector("#stamp").textContent === "2.36000 s");
  assert.match(await page.textContent("#note"), /39\d\.\d Hz/);
  await page.click('[data-view="waves"]');
  await page.click("#waves", { position: { x: 143, y: 131 } });
  assert.notEqual(await page.inputValue("#scrub"), "120");
  await snap("waves");
  await page.click('[data-view="field"]');
  await page.selectOption("#harmonic", "4");
  await page.click("#amplitude");
  await page.click('[data-mode="spectrum"]');
  await snap("interference");
  // Independent polar sum at the initial marker, using the stored complex
  // flows from the vented solve after the octave has fallen.
  const vent = block(index.studies[0].pages[0]);
  const base = 2 * stride + audioWidth + 4 * 253 * 132 + 3000 + 289;
  const omega = 2 * Math.PI * 4 * vent.readFloatLE(4 * base);
  const [w, h] = await page.locator("#field").evaluate((e) => [e.clientWidth, e.clientHeight]);
  const span = Math.max(1.22, (1.34 * w) / h),
    length = index.geometry.bore.at(-1)[0];
  let u = 0,
    v = 0,
    sum = 0;
  [...index.geometry.holes.map((hole) => hole[0]), length].forEach((x, j) => {
    const offset = 4 * (base + 1 + 3 * 48 + j * 2);
    const a = vent.readFloatLE(offset),
      b = vent.readFloatLE(offset + 4);
    const distance = Math.hypot(length / 2 + 0.19 * span - x, (0.2 * span * h) / w);
    const peak = (1.204 * omega * Math.hypot(a, b)) / (4 * Math.PI * distance);
    const phase = Math.atan2(b, a) - (omega * distance) / 343;
    u += peak * Math.cos(phase);
    v += peak * Math.sin(phase);
    sum += peak;
  });
  assert.equal(await page.textContent("#probePeak"), (1000 * Math.hypot(u, v)).toFixed(2) + " mPa peak");
  assert.equal(
    await page.textContent("#cancel"),
    (100 * (1 - Math.hypot(u, v) / sum)).toFixed(1) + "% cancellation",
  );
  const original = await page.textContent("#probeRange");
  await page.click("#field", { position: { x: 130, y: 160 } });
  assert.notEqual(await page.textContent("#probeRange"), original);
  await page.click("#solo");
  assert.equal(await page.textContent("#cancel"), "One outlet");
  await page.click("#amplitude");
  await snap("field");
  const plot = page.locator("#plot");
  const middle = await plot.evaluate((e) => ({ x: 37 + (e.clientWidth - 45) / 2, y: e.clientHeight * 0.8 }));
  await plot.click({ position: middle });
  await page.waitForFunction(
    () => Math.abs(parseFloat(document.querySelector("#stamp").textContent) - 2) < 0.04,
  );
  await page.click('[data-mode="wave"]');
  await page.click("#study");
  await page.waitForSelector('#oboe[data-ready="instrument"]');
  assert(await page.isVisible("#score canvas"));
  await page.click("#next");
  await page.waitForFunction(() => document.querySelector("#bar").selectedIndex === 1);
  await page.click("#repeat");
  const firstLoop = await page.evaluate(() => buffers.length);
  await page.click("#play");
  await page.waitForFunction((i) => buffers.length >= i + 3, firstLoop);
  const times = await page.evaluate((i) => buffers.slice(i).map((x) => x.args), firstLoop);
  assert.equal(times[0][1], times[2][1]);
  assert(Math.abs(times[2][0] - times[0][0] - times[0][2] - times[1][2]) < 1e-6);
  await page.click("#play");
  await page.click("#repeat");
  if (prefix) {
    const pcm = await page.evaluate(() =>
      Array.from(Float32Array.from(rendered.flatMap((chunk) => Array.from(chunk)))),
    );
    writeFileSync(prefix + ".f32", Buffer.from(Float32Array.from(pcm).buffer), { flag: "wx" });
  }
  await page.click('[data-dance="3"]');
  await page.waitForFunction(
    (t) => Math.abs(parseFloat(document.querySelector("#stamp").textContent) - t) < 0.02,
    index.dances[3][1] / 48000,
  );
  await page.click('[data-gas="1"]');
  await page.waitForFunction(() => !document.querySelector("#load").textContent);
  const firstDry = await page.evaluate(() => buffers.length);
  await page.click("#play");
  await page.waitForFunction((i) => buffers.length > i, firstDry);
  await page.click("#play");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.click('[data-view="vents"]');
  await page.waitForSelector('#oboe[data-ready="vents"]');
  await snap("narrow");
  await page.click("#focus");
  assert.equal(await page.getAttribute("#seek", "min"), "0");
  const cues = page.locator("#passages .line button");
  assert.equal(await cues.count(), 6);
  const bookmarks = page.locator("#passages .landmark");
  assert.equal(await bookmarks.count(), 6);
  for (const [i, time] of [0.6, 175.6, 183.1, 313.35, 469.85, 553.6].entries()) {
    await bookmarks.nth(i).click();
    await page.waitForSelector("#questionBar");
    const t = parseFloat(await page.textContent("#stamp"));
    assert(t >= time && t < time + 0.02);
    assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
    if (i === 2 || i === 4) {
      assert.match(await page.textContent("#portLabel"), /4[89]%|5[01]%/);
      await page.waitForSelector('#oboe[data-ready="' + (i === 2 ? "vents" : "octave") + '"]');
      assert.equal(await page.getAttribute("#oboe", "aria-busy"), null);
      await snap("half-lift-" + i);
    }
    if (!i) {
      const aperture = block(index.takes[1].pages[0]);
      const gaps = Array.from({ length: 240 }, (_, j) =>
        aperture.readFloatLE(4 * (audioWidth + (2 * 253 + 6 + j) * 132 + 2)),
      );
      assert.equal(Number(await page.inputValue("#scrub")), gaps.indexOf(Math.min(...gaps)));
    }
  }
  await cues.first().click();
  assert.equal(await page.isVisible("#questionBar"), false);
  await page.waitForSelector('#oboe[data-ready="reed"]');
  await page.waitForFunction(
    () =>
      document.querySelector("#play").getAttribute("aria-label") === "Pause" &&
      parseFloat(document.querySelector("#stamp").textContent) < 4,
  );
  await page.click("#play");
  if (await page.isEnabled("#jump")) {
    await page.click("#jump");
    await page.waitForFunction(() => document.querySelector("#play").getAttribute("aria-label") === "Pause");
    await page.click("#play");
  }
  if ((await page.getAttribute("#focus", "aria-pressed")) === "true") await page.click("#focus");
  // Pause can win a race with a pending pitch-flag seek. The score and
  // full-piece slider adopt their new domain when that page is verified.
  await page.waitForFunction(
    (s) => !document.querySelector("#load").textContent && Number(document.querySelector("#seek").max) === s,
    index.seconds,
  );
  assert.equal(await page.getAttribute("#seek", "min"), "0");
  await page.locator("#seek").fill(String(index.seconds - 0.55));
  await page.waitForFunction(
    (s) => parseFloat(document.querySelector("#stamp").textContent) > s - 1,
    index.seconds,
  );
  await page.click("#play");
  await page.waitForFunction(
    (s) =>
      parseFloat(document.querySelector("#stamp").textContent) > s - 0.02 &&
      document.querySelector("#play").getAttribute("aria-label") === "Play",
    index.seconds,
  );
  if (gold && foil) {
    await page.selectOption("#room", { index: 4 });
    await page.click("#material");
    await page.click("#listenGold");
    const inspected = async (cut) => {
      await page.waitForSelector('#oboe[data-variant="' + cut + '"][data-ready="reed"]');
      await page.waitForFunction(() => document.querySelector("#stamp").textContent === "0.61000 s");
      await page.waitForSelector("#atelier:not([aria-busy])");
    };
    await inspected("gold");
    assert.equal(await page.getAttribute('[data-cut="2"]', "aria-pressed"), "true");
    // Independent 1 µm axial quadrature of the unperforated profile
    // gives 3.70269 kg at the card density, before fitting the keywork.
    assert.match(await page.textContent("#cutFoot"), /3\.70 kg .*Static wall at 328 mm/);
    await page.click('[data-view="bore"]');
    await page.locator("#station").fill("0");
    assert.match(await page.textContent("#cutFoot"), /Tap before the body/);
    await page.locator("#station").fill("63");
    assert.match(await page.textContent("#cutFoot"), /Static wall at 648 mm/);
    await page.click('[data-view="reed"]');
    await inspected("gold");
    assert(await page.isVisible("#goldMethod"));
    const cards = await page.locator(".specimens small").allTextContents();
    assert.match(cards[0], /41\.1 mL\/s\s+410 mPa/);
    assert.match(cards[1], /106\.9 mL\/s\s+2\.07 mPa/);
    assert.match(cards[2], /39\.8 mL\/s\s+499 mPa/);
    for (const [dir, cut, index] of [[foil, "foil", 3], [gold, "gold", 2]]) {
      await page.click('[data-cut="' + index + '"]');
      await inspected(cut);
      if (cut === "gold") assert(await page.isDisabled("#touch"));
      await snap(cut);
      const recording = JSON.parse(readFileSync(resolve(dir, "pages/index.json")));
      const data = gunzipSync(readFileSync(resolve(dir, "pages", recording.takes[0].pages[0] + ".bin")));
      const first = await page.evaluate(() => buffers.length);
      await page.click("#play");
      await page.waitForFunction((n) => buffers.length > n, first);
      await page.click("#play");
      for (const [key, mic] of [["samples", 4], ["right", 5]]) {
        const samples = await page.evaluate(([n, k]) => Array.from(buffers[n][k].slice(28800, 30800)), [first, key]);
        assert.deepEqual(samples, Array.from({ length: 2000 }, (_, i) =>
          Math.fround(data.readFloatLE(4 * (mic * 48000 + 28800 + i)) / 20)));
      }
      await page.click("#listenGold");
      await inspected(cut);
    }
    await page.click('[data-cut="0"]');
    await inspected("breath");
    await page.click("#tip");
    await page.locator("#scrub").fill("22");
    await page.click("#touch");
    assert.equal(await page.inputValue("#scrub"), "25");
    assert.equal(await page.textContent("#cue"), "Open width · 88%");
    await snap("contact");
    await page.click("#magnify");
    await page.waitForSelector("#substep");
    assert.equal(await page.inputValue("#substep"), "163");
    assert.equal(await page.textContent("#openness"), "98.8% open");
    await page.click("#less");
    assert.equal(await page.textContent("#openness"), "100.0% open");
    await page.click("#enlarge");
    await page.click("#crest");
    assert.equal(await page.inputValue("#substep"), "200");
    await page.click("#pinch");
    assert.equal(await page.inputValue("#substep"), "204");
    assert.equal(await page.textContent("#openness"), "63.2% open");
    await snap("native");
    await page.click("#lift");
    assert.equal(await page.inputValue("#substep"), "247");
    await page.selectOption("#nativeTake", { index: 2 });
    await page.waitForSelector("#firstTouch:disabled");
    await page.selectOption("#nativeTake", { index: 3 });
    await page.waitForSelector("#firstTouch:enabled");
    assert.equal(await page.inputValue("#substep"), "111");
    await page.click("#subplay");
    await page.waitForFunction(() => document.querySelector("#substep").valueAsNumber > 115);
    await page.click("#subplay");
    await page.click("#native summary");
    if (line) {
      await page.click('[data-gas="4"]');
      await page.waitForSelector('#oboe[data-variant="cantabile"][data-ready="reed"]');
      assert.equal(await page.isVisible("#atelier"), false);
      assert.notEqual(alt.controls, index.controls);
      assert.deepEqual(alt.notes, index.notes);
      const first = await page.evaluate(() => buffers.length);
      await page.click("#play");
      await page.waitForFunction((n) => buffers.length > n, first);
      await page.click("#play");
      for (const [key, mic] of [["samples", 4], ["right", 5]]) {
        const played = await page.evaluate(([n, k]) => Array.from(buffers[n][k].slice(28800, 30800)), [first, key]);
        assert.deepEqual(played, Array.from({ length: 2000 }, (_, i) =>
          Math.fround(secondReading.readFloatLE(4 * (mic * 48000 + 28800 + i)) / 20)));
      }
      console.log("PASS Cantabile clock and stereo microphones");
      await page.selectOption("#room", { index: 0 });
      await page.waitForFunction(() => !document.querySelector("#load").textContent);
      const start = index.dances[2][1] / 48000;
      const phrasePage = Math.floor(start / index.step);
      for (const [take, id, dir] of [[index, 0, folder], [alt, 4, line]]) {
        const n = await page.evaluate(() => buffers.length);
        await page.click('[data-phrase="' + id + '"]');
        await page.waitForFunction((i) => buffers.length > i, n);
        const [offset, pcm] = await page.evaluate((i) => [
          buffers[i].args[1],
          Array.from(buffers[i].samples.slice(86400, 93600)),
        ], n);
        assert.equal(offset, start - phrasePage * index.step);
        assert.equal(await page.getAttribute('[data-mode="tone"]', "aria-pressed"), "true");
        const hash = take.takes[0].pages[phrasePage];
        const phrase = gunzipSync(readFileSync(resolve(dir, "pages", hash + ".bin")));
        // G3. Late in the same A (309.80–309.95 s), over the keys.
        // The low component should survive even as the pressure recedes.
        assert.deepEqual(pcm, Array.from({ length: 7200 }, (_, i) =>
          Math.fround(phrase.readFloatLE(4 * (stride + 38400 + i)) / 20)));
        const windowed = pcm.map((v, i) => v * (1 - Math.cos(2 * Math.PI * i / (pcm.length - 1))) / 2);
        const band = (lo, hi) => {
          let power = 0;
          for (let k = lo; k < hi; k++) {
            const c = 2 * Math.cos(2 * Math.PI * k / pcm.length);
            let u = 0, v = 0;
            for (const sample of windowed) {
              const next = sample + c * u - v;
              v = u;
              u = next;
            }
            power += u * u + v * v - c * u * v;
          }
          return power;
        };
        // 6⅔ Hz bins around the fundamental and octave. This only tests
        // the change of register balance at this seat, not realism.
        const low = band(60, 74), octave = band(120, 146);
        assert(low > 0 && octave > 0);
        assert(id === 4 ? low > octave : low < octave, "Unexpected A4 balance for take " + id);
        await page.click("#play");
      }
      console.log("PASS both Sarabande gestures at the same frame and seat");
    }
    console.log("PASS single native steps and the loading peak before minimum aperture");
    console.log("PASS matching score time, 3 reed measurements, contact, gold and foil stereo samples");
  }
  swap = true;
  // Keep the corrupted-page challenge local even after exercising production.
  await page.goto(local);
  await page.waitForFunction(() =>
    document.querySelector("#notice").textContent.includes("verification failed"),
  );
  assert.equal(await page.evaluate(() => buffers.length), 0);
  assert.deepEqual(errors, []);
  console.log(
    "PASS microphone buffers, rendered block, page and loop clocks, microscope, 9 views, 6 scopes, vent pair, score, seek, air, narrow layout, mismatched page refused",
  );
} finally {
  await browser.close();
  server.close();
}
