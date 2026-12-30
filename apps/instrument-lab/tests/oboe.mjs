// Usage: node tests/oboe.mjs SITE_DIR TAKE_DIR CHROMIUM_OR_WEBKIT NEW_SCREENSHOT_PREFIX [GOLD_DIR FOIL_DIR [CANTABILE_DIR [SOAKED_DIR]]]
// Set PLAYWRIGHT_MODULE to the installed Playwright entry point if needed.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { silenceSpeakers } from "./silent-speakers.mjs";
import { readFileSync, writeFileSync } from "node:fs";
import http from "node:http";
import { resolve, extname } from "node:path";
import { gunzipSync } from "node:zlib";
import { frequency } from "../tools/oboe-pitch.mjs";
const [, , root, folder, engine, prefix, gold, foil, line, soaked] = process.argv;
const { chromium, webkit } = await import(process.env.PLAYWRIGHT_MODULE || "playwright");
const index = JSON.parse(readFileSync(resolve(folder, "pages/index.json")));
const block = (hash) => gunzipSync(readFileSync(resolve(folder, "pages", hash + ".bin")));
// A visitor hears the solver's pressure in 16-bit steps of the seat's full
// scale: never more than half a step from the number in the native take.
const heard = (pressure, fullScale) => {
  const sample = Math.round(pressure / fullScale * 32768) / 32768 + 0;
  assert(Math.abs(sample) < 1 && Math.abs(sample - pressure / fullScale) <= 2 ** -16);
  return sample;
};
const audioWidth = 6 * 48000,
  stride = audioWidth + 4 * 253 * 132 + 3000 + 4 * 289;
assert.equal(index.format, 2);
assert.equal(index.notes.length, 2109);
assert.equal(index.studies.length, 2);
// G1. At the small-club seat the first E of the turn can be about
// 14 dB below its octave. A lone upper tone must still read as high.
for (const level of [0, 0.18]) {
  const wave = Float32Array.from({ length: 960 }, (_, i) => {
    const phase = 2 * Math.PI * 659 * i / 48000;
    return level * Math.sin(phase) + Math.sin(2 * phase);
  });
  const hz = frequency(wave, { liveMic: true });
  assert(hz && Math.abs(hz - (level ? 659 : 1318)) < 3, "Mic octave choice at " + hz);
}
let swap = false;
// Faults of the sound that leave the page itself in order. The test goes on
// to its end, then fails and names them.
const faults = [];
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
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(() => {
    // Observe buffers scheduled on the real graph. Keep the speaker silent.
    window.buffers = [];
    window.rendered = [];
    const records = new WeakMap();
    const stop = AudioBufferSourceNode.prototype.stop;
    AudioBufferSourceNode.prototype.stop = function (when = 0) {
      const record = records.get(this);
      if (record) record.stop = when;
      return stop.call(this, when);
    };
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      const ctx = this.context;
      window.buffers.push({
        args,
        hz: this.buffer.sampleRate,
        speed: this.playbackRate.value,
        cents: this.detune.value,
        samples: this.buffer.getChannelData(0).slice(),
        right: this.buffer.numberOfChannels === 2 ? this.buffer.getChannelData(1).slice() : null,
      });
      records.set(this, window.buffers.at(-1));
      this.disconnect();
      if (!window.tap) {
        // Give the test's main-thread recorder time to copy each buffer
        // even while the 3D view is uploading geometry.
        const tap = (window.tap = ctx.createScriptProcessor(16384, 2, 1));
        tap.onaudioprocess = (event) => {
          if (window.rendered.length < (window.captureBuffers ?? 5))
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
  // An environment map used to leave the Cinematic badge intact but
  // route the entire instrument through unjittered native node draws.
  const cinematic = (await page.getAttribute("#oboe", "data-preset")) === "cinematic";
  if (cinematic) {
    await page.waitForFunction(() => {
      const { samples, idle } = document.querySelector("#oboe").dataset;
      return Number(samples) === 8 || idle === "converged-reuse";
    });
    assert.notEqual(await page.getAttribute("#oboe", "data-idle"), "node-frame");
  }
  const snap = async (name) => {
    assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
    if (cinematic) assert.equal(await page.getAttribute("#oboe", "data-preset"), "cinematic", name);
    if (prefix) await page.screenshot({ path: prefix + "-" + name + ".png" });
  };
  await snap("initial");
  if (line) {
    assert.equal(await page.getAttribute(soaked ? '[data-gas="5"]' : '[data-gas="4"]', "aria-pressed"), "true");
    assert.equal(await page.locator("#room").evaluate((select) => select.selectedIndex), 4);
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
    () => window.buffers.length >= 2 && rendered.length === 5 &&
      parseFloat(document.querySelector("#stamp").textContent) > 1.5,
  );
  const [a, b] = await page.evaluate(() => buffers.map((x) => x.args));
  assert(Number.isInteger(a[0] * 128), "First source may interpolate whole frames in WebKit");
  assert(Math.abs(b[0] - a[0] - 4) < 1e-6);
  if (line) await page.click("#play");
  const hash = index.takes[0].pages[0];
  const raw = block(hash);
  const alt = line && JSON.parse(readFileSync(resolve(line, "pages/index.json")));
  const secondReading = alt && gunzipSync(readFileSync(resolve(line, "pages", alt.takes[0].pages[0] + ".bin")));
  const trial = soaked && JSON.parse(readFileSync(resolve(soaked, "pages/index.json")));
  const contacts = trial?.takes[0].contacts ?? 0;
  const playedStride = stride + 4 * 253 * contacts;
  const opening = trial
    ? gunzipSync(readFileSync(resolve(soaked, "pages", trial.takes[0].pages[0] + ".bin")))
    : secondReading || raw;
  if (trial) {
    // Both pages of the opening must reach the default player in order,
    // at concert speed, including the four-second change of buffer.
    const scheduled = await page.evaluate(async () => {
      const pair = buffers.slice(0, 2);
      const pcm = new Float32Array(8 * 48000);
      for (const [i, part] of pair.entries()) pcm.set(part.samples, i * 4 * 48000);
      return {
        clocks: pair.map(x => [x.hz, x.speed, x.cents, x.samples.length, x.args[1] ?? 0]),
        digest: Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", pcm))),
      };
    });
    assert.deepEqual(scheduled.clocks, Array(2).fill([48000, 1, 0, 4 * 48000, 0]));
    const second = gunzipSync(readFileSync(resolve(soaked, "pages", trial.takes[0].pages[1] + ".bin")));
    const expected = Float32Array.from({ length: 8 * 48000 }, (_, i) => {
      const record = i < 4 * 48000 ? opening : second;
      const sec = Math.floor(i / 48000) % 4;
      return heard(record.readFloatLE(4 * (sec * playedStride + 4 * 48000 + i % 48000)), index.fs[4]);
    });
    assert.deepEqual(scheduled.digest, Array.from(createHash("sha256").update(expected).digest()));
  }
  const played = await page.evaluate(() => Array.from(buffers[0].samples.slice(40000, 42000)));
  assert.deepEqual(
    played,
    Array.from({ length: 2000 }, (_, i) =>
      heard(opening.readFloatLE((4 * 48000 + i + 40000) * 4), index.fs[4])),
  );
  // Allow leading silence from scheduling. Check every subsequent frame,
  // including transitions between callbacks, before the pause can enter the tap.
  const capture = await page.evaluate(() => {
    const wave = buffers[0].samples;
    const pcm = Float32Array.from(rendered.flatMap((chunk) => Array.from(chunk)));
    const anchor = (x) => Math.abs(x) > 0.001;
    const first = pcm.findIndex(anchor);
    const lead = first - wave.findIndex(anchor);
    const mismatch = pcm.findIndex((v, i) => v !== (i < lead ? 0 : wave[i - lead]));
    return { first, lead, frames: pcm.length - lead, mismatch };
  });
  assert(capture.first >= 0 && capture.lead >= 0 && capture.frames >= 72000 && capture.mismatch === -1,
    "Rendered samples differ from the verified page " + JSON.stringify(capture));
  let stereo = 0;
  if (line) {
    // The page opens on the hall's pair of microphones.
    assert(await page.evaluate(() => buffers[0].right !== null));
    // A slow page load can put the pause on the second four-second
    // block. Start the stereo comparison at the first frame in either case.
    await page.locator("#seek").fill("0");
    await page.waitForFunction(() => !document.querySelector("#load").textContent &&
      parseFloat(document.querySelector("#stamp").textContent) === 0);
    // Before the first sound there is no loudest pitch and no loudest outlet.
    await page.click('[data-mode="spectrum"]');
    await page.waitForFunction(() => document.querySelector("#reading").textContent.startsWith("Nothing above −72 dB"));
    assert.match(await page.textContent("#portLabel"), /^Auto · Hole 8 ·/);
    await page.click('[data-mode="wave"]');
    if (contacts === 63 || contacts === 67) {
      const track = trial.takes[0];
      assert(track.breaths.length);
      await page.click("#bodyTab");
      await page.selectOption("#grip", "8");
      await page.waitForSelector('#oboe[data-ready="hands"]');
      assert.match(await page.textContent("#bodyReading"), /Hole 3 .*Stroke .*Flexor /s);
      await page.selectOption("#grip", "9");
      let load = 0.69 * 9.80665 / Math.sqrt(2);
      for (let i = 0; i < 9; i++) {
        load += (i === 8 ? -1 : 1) * opening.readFloatLE(4 * (stride + 5*i + 2));
      }
      const [rest, pulp] = (await page.textContent("#bodyReading")).split("\n");
      assert.equal(rest, "Rest ≈ " + load.toFixed(2) + " N");
      const d = parseFloat(pulp.split("≈ ")[1]) / 1000;
      assert(Math.abs(220 * d + 1.2e8 * d ** 3 - load) < 0.05, pulp);
      await page.selectOption("#grip", "8");
      await page.click('[data-body="lips"]');
      // The lines to the oboe's own labels belong to the oboe view.
      assert.equal(await page.isVisible("#leaders"), false);
      await page.click("#findBreath");
      // Compare with the actual chamber and mouth observations saved
      // at this attack-free frame, including a seek across page edges.
      const f = track.breaths[0];
      const native = gunzipSync(readFileSync(resolve(soaked, "pages", track.pages[Math.floor(f / 192000)] + ".bin")));
      const times = Array.from({length: 48000}, (_, i) => i).filter(i => i % 800 === 0 ||
        (i % 12000 >= 4800 && i % 12000 < 5760 && i % 4 === 0));
      const at = times.indexOf(f % 48000);
      assert(at >= 0 && f % 800 === 0);
      const pose = (Math.floor(f / 48000) % 4) * playedStride + stride + at * contacts;
      const read = (field) => native.readFloatLE(4 * (pose + field));
      const inflow = "Inhale " + (1000 * read(61)).toFixed(2) + " L/s";
      await page.waitForFunction(() => !document.querySelector("#load").textContent &&
        document.querySelector("#bodyReading").textContent.startsWith("Inhale "));
      assert.equal(await page.textContent("#bodyReading"), inflow + "\nLip corners " + (1000 * read(62)).toFixed(2) + " mm");
      await page.click('[data-body="chest"]');
      await page.waitForSelector('#oboe[data-ready="chest"]');
      assert.equal(await page.textContent("#bodyReading"), inflow + "\nLungs " + Math.round(1e6 * (read(55) + read(56))) + " mL");
      // The whole player reads the same breath, with the load of all nine digits.
      await page.click('[data-body="whole"]');
      await page.waitForSelector('#oboe[data-ready="whole"]');
      const held = [...Array(9).keys()].reduce((sum, i) => sum + read(5 * i + 2), 0);
      const force = (n) => n > 0 && n < 0.001 ? "<0.001 N" : n.toFixed(n > 0 && n < 0.1 ? 3 : 2) + " N";
      assert.equal(await page.textContent("#bodyReading"), inflow + " · Tongue " + (read(45) > 0 ? force(read(45)) : "clear")
        + "\nLips " + force(read(49)) + " / " + force(read(50)) + " · Keys " + force(held));
      await page.click('[data-body="mouth"]');
      // A poised tongue can stay on the blades for more than 20 ms.
      // Verify both edges against actual 12 kHz contact observations,
      // even when they are seen in different microscope windows.
      let touched = false, lifted = false;
      for (let k = 0; k < 8 && !(touched && lifted); k++) {
        const previous = await page.textContent("#stamp");
        await page.click("#findStroke");
        await page.waitForFunction(stamp => !document.querySelector("#load").textContent &&
          !document.querySelector("#tongueSteps").hidden && document.querySelector("#stamp").textContent !== stamp,
        previous);
        const q = Math.floor(4 * parseFloat(await page.textContent("#stamp")));
        const hash = track.pages[Math.floor(q / 16)];
        const bytes = gunzipSync(readFileSync(resolve(soaked, "pages", hash + ".bin")));
        const row = Math.floor(q / 4) % 4 * playedStride + stride + (253 * (q % 4) + 6) * contacts;
        const loadAt = i => bytes.readFloatLE(4 * (row + contacts * i + 45));
        const step = async id => {
          await page.click('[data-stroke-frame="' + id + '"]');
          return Number(await page.inputValue("#scrub"));
        };
        const peak = await step(2);
        assert.match(await page.textContent("#bodyReading"), /^Tongue load /);
        assert(loadAt(peak) > 0);
        let first = peak, last = peak;
        while (first > 0 && loadAt(first - 1) > 0) first--;
        while (last < 239 && loadAt(last + 1) > 0) last++;
        for (let j = first; j <= last; j++) assert(loadAt(j) <= loadAt(peak));
        assert.equal(await page.isEnabled('[data-stroke-frame="1"]'), first > 0);
        assert.equal(await page.isEnabled('[data-stroke-frame="3"]'), last < 239);
        if (first > 0) {
          assert.equal(await step(1), first);
          assert.match(await page.textContent("#bodyReading"), /^Tongue load /);
          touched = true;
        }
        if (last < 239) {
          assert.equal(await step(3), last + 1);
          assert.match(await page.textContent("#bodyReading"), /^Tongue clearance /);
          lifted = true;
        }
      }
      assert(touched && lifted, "Missing observed tongue contact or lift");
      await page.click('[data-view="instrument"]');
      await page.locator("#seek").fill("0");
      await page.waitForFunction(() => !document.querySelector("#load").textContent &&
        parseFloat(document.querySelector("#stamp").textContent) === 0);
    }
    await page.click('[data-gas="0"]');
    await page.waitForSelector('#oboe[data-variant="breath"][data-ready="instrument"]');
    await page.selectOption("#room", { index: 4 });
    await page.waitForFunction(() => !document.querySelector("#load").textContent);
    stereo = await page.evaluate(() => buffers.length);
    await page.click("#play");
    await page.waitForFunction((n) => buffers.length > n, stereo);
    assert.equal(await page.evaluate((i) => buffers[i].args[1], stereo), 0);
  }
  const [left, right] = await page.evaluate((n) =>
    [buffers[n].samples, buffers[n].right].map((x) => Array.from(x.slice(40000, 42000))), stereo);
  for (const [i, actual] of [left, right].entries())
    assert.deepEqual(actual, Array.from({ length: 2000 }, (_, j) =>
      heard(raw.readFloatLE(((4 + i) * 48000 + j + 40000) * 4), index.fs[4 + i])));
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
      for (let i = 0; i < 960; i++)
        energy += (index.fs[2] * heard(raw.readFloatLE(4 * (start + i)), index.fs[2])) ** 2;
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
  const playSeat = async () => {
    const first = await page.evaluate(() => buffers.length);
    await page.click("#play");
    try {
      await page.waitForFunction((i) => buffers.length > i ||
        document.querySelector("#notice").textContent.includes("Playback stopped"), first);
      assert(await page.evaluate((i) => buffers.length > i, first), await page.textContent("#notice"));
      return first;
    } catch (error) {
      console.log("Seat switch", await page.evaluate(() =>
        ["room", "play", "load", "notice"].map((id) => {
          const e = document.getElementById(id);
          return e.value || e.textContent.trim();
        })));
      throw error;
    }
  };
  const firstClub = await playSeat();
  const club = await page.evaluate((i) => Array.from(buffers[i].samples.slice(52000, 54000)), firstClub);
  assert.deepEqual(
    club,
    Array.from({ length: 2000 }, (_, i) => heard(raw.readFloatLE((stride + 96000 + 4000 + i) * 4), index.fs[2])),
  );
  await page.click("#play");
  await page.selectOption("#room", { index: 1 });
  const firstHall = await playSeat();
  const hall = await page.evaluate((i) => Array.from(buffers[i].samples.slice(52000, 54000)), firstHall);
  assert.deepEqual(
    hall,
    Array.from({ length: 2000 }, (_, i) => heard(raw.readFloatLE((stride + 48000 + 4000 + i) * 4), index.fs[1])),
  );
  await page.click("#play");
  for (const channel of [3, 0]) {
    await page.selectOption("#room", { index: channel });
    const n = await playSeat();
    const sample = await page.evaluate((i) => Array.from(buffers[i].samples.slice(52000, 54000)), n);
    assert.deepEqual(
      sample,
      Array.from({ length: 2000 }, (_, i) =>
        heard(raw.readFloatLE((stride + channel * 48000 + 4000 + i) * 4), index.fs[channel]),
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
  for (const [i, time] of [0.6, 175.85, 183.1, 313.35, 469.85, 553.6].entries()) {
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
    if (index.takes[0].wall) {
      // The comparison opens at 0.600 s even when looking at a later
      // instant in the aperture. Read tap 32 from the native solve.
      for (const [dir, stock, cut] of [[folder, "breath", 0], [gold, "gold", 2], [foil, "foil", 3]]) {
        const rings = readFileSync(resolve(dir, stock + ".dbr.wall"));
        const pm = rings.readFloatLE(4 + 4 * (36 * 64 + 32)) * 1e12;
        assert.equal(await page.textContent('[data-cut="' + cut + '"] .movement'),
          (pm > 0 ? "+" : "") + pm.toFixed(1) + " pm");
      }
    }
    await page.click('[data-view="bore"]');
    await page.locator("#station").fill("0");
    assert.match(await page.textContent("#cutFoot"), /Tap before the body/);
    await page.locator("#station").fill("63");
    assert.match(await page.textContent("#cutFoot"), /Static wall at 648 mm/);
    await page.click('[data-view="reed"]');
    await inspected("gold");
    assert(await page.isVisible("#goldMethod"));
    const cards = await page.locator(".specimens small").allTextContents();
    // The page opens on the hall's left microphone, 1.7 m from the bell.
    assert.match(cards[0], /41\.1 mL\/s\s+173 mPa/);
    assert.match(cards[1], /106\.9 mL\/s\s+0\.61 mPa/);
    assert.match(cards[2], /39\.8 mL\/s\s+210 mPa/);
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
          heard(data.readFloatLE(4 * (mic * 48000 + 28800 + i)), recording.fs[mic])));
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
    // The wall and column exchange a little volume before impact.
    // On the compliant bore the first partially seated width is
    // 0.99046654. The contact and release steps stay unchanged.
    assert.equal(await page.textContent("#openness"), index.takes[0].wall ? "99.0% open" : "98.8% open");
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
          heard(secondReading.readFloatLE(4 * (mic * 48000 + 28800 + i)), index.fs[mic])));
      }
      console.log("PASS Cantabile clock and stereo microphones");
      await page.selectOption("#room", { index: 0 });
      await page.waitForFunction(() => !document.querySelector("#load").textContent);
      const pairs = [[index, 0, folder], [alt, 4, line]];
      function windowAt(note, delayMs, length, hann = true) {
        let pageId, raw;
        return Float64Array.from({ length }, (_, i) => {
          const frame = trial.notes[note][0] + delayMs * 48 + i;
          const sec = Math.floor(frame / 48000);
          const hash = trial.takes[0].pages[Math.floor(sec / trial.step)];
          if (hash !== pageId) {
            pageId = hash;
            raw = gunzipSync(readFileSync(resolve(soaked, "pages", hash + ".bin")));
          }
          return raw.readFloatLE(4 * ((sec % trial.step) * playedStride + frame % 48000)) *
            (hann ? 0.5 - 0.5 * Math.cos(2 * Math.PI * i / length) : 1);
        });
      }
      // The player tongues the first of the two opening fourths and slurs
      // the second.
      const leaps = soaked && trial.notes.filter((n, i, all) =>
        n[4] === 1 && n[3] === 1 && n[2] === 81 && all[i - 1]?.[2] === 76);
      if (soaked) {
        assert(trial.geometry.bore.length > index.geometry.bore.length);
        // This player tunes to A = 445.6 Hz, 22 cents above 440.
        const tone = midi => 445.6 * 2 ** ((midi - 69) / 12);
        // Every odd partial of a low note lies between those of its octave.
        // The fundamental alone won't do: the reed favours the partials
        // above it and the hall can hide it. A low D that has jumped an
        // octave keeps its odd partials 20 dB and more below the even ones.
        const speaksLow = (wave, midi) => {
          const sum = first => [0, 2, 4, 6, 8].reduce((s, k) =>
            s + power(tone(midi) * (first + k) - 12, tone(midi) * (first + k) + 12, wave), 0);
          return 10 * Math.log10(sum(1) / sum(2));
        };
        // G3. Check overblown low notes, the lower branch under high A
        // and the weak B flat, Cs and held F sharps in earlier runs.
        // Locate the same attacks in either reading by dance, bar and
        // one-based written note. Their wall times change with the pulse.
        const writtenIndex = (dance, bar, ordinal) => {
          const start = trial.notes.findIndex(n => n[4] === dance && n[3] === bar);
          const i = start + ordinal - 1;
          assert(start >= 0 && trial.notes[i][3] === bar && trial.notes[i][4] === dance);
          return i;
        };
        if (trial.reading === "phrased") {
          assert.equal(trial.notes[writtenIndex(2, 17, 7)][5], true);
          // G3. The last high A can pass a pitch check with a second,
          // unrelated tone as the lip rolls back. Look during the decay.
          const highA = writtenIndex(1, 47, 9);
          const highATail = windowAt(highA, 2020, 9600);
          const leak = power(1160, 1240, highATail) / power(1660, 1860, highATail);
          assert(leak < 0.003, "Lower tone in the high A release, power ratio " + leak);
          // Listen from tongue release through the first 130 ms.
          // The old attack gave more energy to the lower mode than to A.
          const attackA = windowAt(highA, 160, 6240);
          const splitA = power(1150, 1300, attackA) / power(1660, 1860, attackA);
          assert(splitA < 1, "Lower mode dominates the high A attack, power ratio " + splitA);
          console.log("PASS high A, lower tone in dB at attack and release",
            [splitA, leak].map(x => (10 * Math.log10(x)).toFixed(1)));
          // G3. A reliable pitch in the middle of D used to hide an
          // octave at the start. Check the first 20–85 ms at the mic.
          for (const [bar, ordinal] of [[4, 13], [26, 9], [27, 1], [27, 9], [28, 1]]) {
            const i = writtenIndex(1, bar, ordinal);
            assert.deepEqual([trial.notes[i - 1][2], trial.notes[i][2]], [69, 62]);
            const low = speaksLow(windowAt(i, 20, 3120), 62);
            assert(low > -12, "Octave over low D in Allemande bar " + bar + " note " + ordinal + ", " + low + " dB");
          }
          const lowSharp = windowAt(writtenIndex(4, 54, 2), 20, 3120);
          assert(power(332, 404, lowSharp) > 0.1 * power(684, 764, lowSharp), "Missing low F sharp in Bourrée turn");
          // Check the first 35 ms after the register change, before the
          // pitch estimate in the body of the note can hide an upper start.
          for (const bar of [2, 3]) {
            const i = writtenIndex(1, bar, 5);
            assert.deepEqual(trial.notes.slice(i - 1, i + 1).map(n => n[2]), [77, 68]);
            const onset = windowAt(i, 10, 1680);
            assert(power(390, 480, onset) > power(770, 840, onset), "High G sharp attack in Allemande bar " + bar);
          }
          // In all three statements E gives time to the answering A.
          // Check the sounding transition too. The E can ring over the
          // new fingering even with correct dates in the written score.
          for (const bar of [1, 5, 35]) {
            const i = writtenIndex(3, bar, 5);
            const phrase = trial.notes.slice(i - 1, i + 2);
            assert.deepEqual(phrase.map(n => n[2]), [76, 68, 69]);
            assert(phrase[2][1] > phrase[0][1] + 0.08 * 48000);
            const before = frequency(windowAt(i, -70, 1920, false));
            const after = frequency(windowAt(i, 60, 1920, false));
            // Within half a semitone of this player's E5 and G sharp 4.
            assert(before > 648 && before < 688 && after > 408 && after < 433,
              "Sarabande bar " + bar + " E–G sharp at " + before + " and " + after + " Hz");
            // A pitch estimate near 425 Hz can hide a second line near
            // 805 Hz. Keep the real second harmonic outside this band.
            const onset = windowAt(i, 40, 4560);
            const split = power(770, 822, onset) / power(390, 456, onset);
            assert(split < 0.1, "Competing G sharp in Sarabande bar " + bar + ", power ratio " + split);
          }
          // Compare the returning C–E–F across unequal bar clocks.
          // The soft answer must still speak at the over-keys seat.
          const powerAt = (bar) => {
            const i = writtenIndex(1, bar, 2);
            const frames = trial.notes[i + 3][0] - trial.notes[i][0];
            return windowAt(i, 0, frames, false).reduce((s, x) => s + x * x, 0) / frames;
          };
          const echo = 10 * Math.log10(powerAt(3) / powerAt(2));
          assert(echo > -12 && echo < -3, "Allemande reply was " + echo + " dB");
          // A short B after the breath made the next leap rush ahead.
          const highB = writtenIndex(1, 17, 2);
          assert.equal(trial.notes[highB][2], 83);
          assert(trial.notes[highB][1] > 0.36 * 48000);
          const sharp = writtenIndex(3, 28, 5);
          const [held, flick, next] = trial.notes.slice(sharp, sharp + 3);
          assert.deepEqual([held[2], flick[2], next[2]], [80, 81, 68]);
          assert(held[1] > 0.75 * 48000 && flick[1] < 0.15 * 48000);
          assert(next[0] - flick[0] - flick[1] > 0.55 * 48000);
          const power60 = (i, ms) => windowAt(i, ms, 2880, false).reduce((sum, x) => sum + x * x, 0);
          // In the recording the note gives way around 1.0–1.5 s and
          // swells once more at 1.6–1.9 s. One instant says little: its
          // two microphones differ there by 9 dB.
          const mean = (i, from, to) => windowAt(i, from, (to - from) * 48, false)
            .reduce((s, x) => s + x * x, 0) / (to - from);
          assert(mean(highA, 1600, 1900) > 1.4 * mean(highA, 1000, 1500), "Missing last swell on high A");
          // Compare every 10 ms across the key change with the mean
          // power 60–120 ms into the new note, at the same microphone.
          const checkSlur = (i, leadMs, minFraction, message) => {
            const crossing = windowAt(i, -leadMs, (leadMs + 40) * 48, false);
            const body = power60(i, 60) / 6;
            for (let f = 0; f < crossing.length; f += 480) {
              const energy = crossing.subarray(f, f + 480).reduce((s, x) => s + x * x, 0);
              assert(energy > body * minFraction, message);
            }
          };
          // G3. Carry the five Sarabande replies through the key change
          // and build toward the next note without sounding a B first.
          // The recording grows by 3.6, 2.6, 6.4, 6.4 and 5.4 dB.
          const grows = [];
          for (const [bar, ordinal] of [[1, 5], [3, 1], [5, 5], [19, 3], [35, 5]]) {
            const i = writtenIndex(3, bar, ordinal);
            assert.equal(trial.notes[i][2], 68);
            checkSlur(i, 20, 1 / 16, "Break before G sharp in Sarabande bar " + bar);
            const onset = windowAt(i, 0, 1440);
            assert(power(395, 460, onset) > power(470, 515, onset), "High start in Sarabande bar " + bar);
            const late = Math.floor(trial.notes[i][1] / 48) - 105;
            grows.push(10 * Math.log10(power60(i, late) / power60(i, 60)));
            assert(grows.at(-1) > 1, "No swell into the reply in Sarabande bar " + bar);
          }
          assert(grows.reduce((a, b) => a + b) / 5 > 2.5, "Flat replies, growth in dB " + grows);
          console.log("PASS five rising G sharps in the Sarabande");
          // G3. Check the whole first statement and answer, including
          // the change of register after F. A pitch near the centre of
          // each note missed a B flat before G sharp and both high As
          // falling a semitone early. Search for the period without
          // telling the detector what the next note ought to be.
          const openingLine = [76, 81, 80, 81, 84, 81, 76, 69, 76, 81, 80, 81, 84, 81, 76, 69, 72, 76, 77, 68];
          const phrase = trial.notes.slice(0, openingLine.length);
          assert.deepEqual(phrase.map(n => n[2]), openingLine);
          const last = phrase.at(-1);
          const lineStart = phrase[0][0];
          const samples = windowAt(0, 0, last[0] + last[1] - lineStart, false);
          let windows = 0, worst = 0, played = 0, seated = true;
          // Once the tongue is back on the reed only the hall sounds.
          const strokes = [];
          for (const line of gunzipSync(readFileSync(resolve(soaked, "pages", trial.takes[0].commands + ".bin")))
            .toString().trimEnd().split("\n")) {
            const [frames, , , , tongue] = line.split(" ").map(Number);
            if (tongue && !seated) strokes.push(played);
            seated = tongue > 0;
            played += frames;
          }
          for (const [i, [start, written, midi]] of phrase.entries()) {
            const expected = tone(midi);
            const duration = Math.min(written, strokes.find((at) => at > start + 25 * 48) - start);
            // A 20 ms window every 5 ms, starting 15 ms into the
            // attack and reaching to within 6–11 ms of the next key
            // or the next touch of the tongue.
            // Any earlier and the note before still rings: read at
            // +20 ms, the recording's own two microphones are over 50
            // cents off in 8 and 11 of 31 such notes.
            assert(duration >= 36 * 48);
            for (let ms = 25; ms * 48 <= duration - 16 * 48; ms += 5) {
              const frame = start - lineStart + ms * 48;
              const hz = frequency(samples.subarray(frame - 480, frame + 480), { liveMic: true });
              const cents = 1200 * Math.log2(hz / expected);
              // Nearer to its own pitch than to the next semitone.
              if (!(hz && Math.abs(cents) < 50)) faults.push(
                `Opening note ${i + 1} at +${ms} ms, expected MIDI ${midi}, heard ${hz} Hz (${Math.round(cents)} cents)`);
              worst = Math.max(worst, Math.abs(cents));
              windows++;
            }
          }
          console.log("PASS opening intonation", windows, "windows, worst", worst.toFixed(1), "cents");
          // G3. The first E should speak softly and grow before the leap.
          // Compare the two slurred As at the same age, well before G sharp.
          // The answer is the softer one. By how much the recording leaves
          // open: its two microphones give -7.6 and +1.6 dB.
          const swell = 10 * Math.log10(power60(0, 280) / power60(0, 90));
          const response = 10 * Math.log10(power60(9, 90) / power60(1, 90));
          assert(swell > 5 && swell < 15, "First E growth was " + swell + " dB");
          assert(response < -1 && response > -10, "Opening A response was " + response + " dB");
          // G3. A late first E can pass the swell check. Listen 40–100 ms
          // into E, then compare the third harmonic of the slurred A to
          // its fundamental over 40–160 ms, before the quieter answer.
          assert(power60(0, 40) > power60(0, 280) / 16, "First E barely speaks after tongue release");
          // A louder A is a brighter one, so judge it beside the others of
          // the movement that are long enough: the median, and 6 dB.
          const thirdOf = (i) => {
            const tone = windowAt(i, 40, 5760);
            return power(2540, 2740, tone) / power(820, 940, tone);
          };
          const third = thirdOf(1);
          const usual = trial.notes.flatMap(([, length, m, , dance], i) =>
            i > 1 && m === 81 && dance === 1 && length >= 8160 ? [thirdOf(i)] : []).sort((a, b) => a - b);
          const middling = usual[usual.length >> 1];
          if (!(third < 4 * middling)) faults.push("First high A has a strong third harmonic, power ratio " +
            third.toFixed(4) + " beside " + middling.toFixed(4));
          console.log("Opening E swell, first A third harmonic and that of the other As in dB",
            [swell, 10 * Math.log10(third), 10 * Math.log10(middling)].map(x => x.toFixed(1)));
          // G3. The A–E returns could go quiet for 50 ms even when
          // both rising fourths passed. Check continuity and make sure
          // it's the new E sounding, not the old A ringing over it.
          for (const ordinal of [7, 15]) {
            const i = writtenIndex(1, 1, ordinal);
            assert.deepEqual([trial.notes[i - 1][2], trial.notes[i][2]], [81, 76]);
            // Only a slur has no gap. The reading says which joins are slurred.
            if (trial.notes[i][5]) checkSlur(i, 20, 1 / 16, "Break in opening A–E slur at note " + ordinal);
            const onset = windowAt(i, 20, 1200);
            assert(power(615, 715, onset) > 4 * power(825, 925, onset), "Late E at note " + ordinal);
          }
          console.log("PASS both descending fourths in the opening slur");
          // In the opening slur the reed used to lose its oscillation
          // just as the pad moved. Check the onset against the new E.
          const connected = writtenIndex(3, 2, 2);
          const heldF = connected - 1;
          assert.deepEqual(trial.notes[heldF].slice(2), [65, 2, 3, true]);
          // G3. Let the A grow without starving the F after the fingers
          // move. The first 30 ms alone can still contain the ringing A.
          const risingA = heldF - 1;
          assert.equal(trial.notes[risingA][2], 69);
          // The recording grows by 3.4 and 2.1 dB at its two microphones.
          assert(power60(risingA, 390) > 1.6 * power60(risingA, 60), "Flat A after the opening G sharp");
          assert(power60(heldF, 20) > power60(heldF, 120) / 3, "Late F after the rising A");
          const energy30 = ms => windowAt(heldF, ms, 1440, false).reduce((sum, x) => sum + x * x, 0);
          assert(energy30(-15) > energy30(120) / 5, "Tongue cut the A–F slur in Sarabande bar 2");
          assert.equal(trial.notes[connected][2], 64);
          assert.equal(trial.notes[connected][5], true);
          assert(power60(connected, 0) > 0.10 * power60(connected, 120),
            "Sarabande E drops out after the held F");
          // Seven connected fingerings. With both vents changing on every
          // alternation the microphone lost over 12 dB between D and E.
          const trill = writtenIndex(3, 8, 2);
          const roll = windowAt(trill, 50, 84 * 480, false);
          const energy = Array.from({ length: 84 }, (_, i) =>
            roll.subarray(i * 480, (i + 1) * 480).reduce((s, v) => s + v * v, 0));
          assert(Math.min(...energy) > 0.1 * energy.reduce((s, x) => s + x, 0) / energy.length,
            "The Sarabande D–E trill breaks apart");
          for (const [ms, expected] of [[70, 74], [305, 76], [405, 74], [505, 76],
            [595, 74], [695, 76], [855, 74]]) {
            const hz = frequency(roll.subarray((ms - 50) * 48, ms * 48));
            assert(hz && Math.abs(1200 * Math.log2(hz / tone(expected))) < 50,
              "Sarabande trill at +" + ms + " ms sounded at " + hz + " Hz");
          }
          // G3. The staff has a single E at each turn. Check the order
          // of the strokes that sound, down to the short ones and
          // including the F-led turn, whatever their clock.
          for (const [bar, ordinal, order] of [[6, 2, "EFEFEFEFE"], [15, 6, "FEFEFEFE"], [36, 2, "EFEFEFEFE"]]) {
            const i = writtenIndex(3, bar, ordinal);
            assert.equal(trial.notes[i][2], 76);
            const sound = windowAt(i, 0, trial.notes[i][1], false);
            let heard = "";
            // An F slurred into the turn rings on in the hall for 60 ms,
            // in the recording too. It is not a stroke of the turn.
            const rings = trial.notes[i][5] && trial.notes[i - 1][2] === 77;
            for (let ms = rings ? 80 : 30; (ms + 15) * 48 < sound.length; ms += 5) {
              const hz = frequency(sound.subarray((ms - 12) * 48, (ms + 12) * 48), { liveMic: true });
              const stroke = [["E", 76], ["F", 77]].find(([, midi]) =>
                hz && Math.abs(1200 * Math.log2(hz / tone(midi))) < 40)?.[0];
              if (stroke && stroke !== heard.at(-1)) heard += stroke;
            }
            assert.equal(heard, order, "Strokes of the turn in Sarabande bar " + bar);
          }
          const release = power60(sharp + 1, 20) / power60(sharp, 180);
          assert(release > 0.01 && release < 0.4, "Sarabande A release power ratio " + release);
          // Compare the two broken chords and their quieter repetition.
          const phrasePower = bar => {
            const i = writtenIndex(4, bar, 1);
            const frames = trial.notes[i + 16][0] - trial.notes[i][0];
            return windowAt(i, 0, frames, false).reduce((s, x) => s + x * x, 0) / frames;
          };
          const answer = 10 * Math.log10(phrasePower(9) / phrasePower(7));
          assert(answer > -12 && answer < -4, "Bourrée first echo was " + answer + " dB");
          for (const [ordinal, midi] of [[2, 79], [8, 77]]) {
            const i = writtenIndex(4, 10, ordinal);
            assert.equal(trial.notes[i][2], midi);
            const hz = frequency(windowAt(i, 30, 2880, false));
            assert(hz && Math.abs(1200 * Math.log2(hz / tone(midi))) < 50,
              "Wrong upper note in Bourrée bar 10 at " + ordinal + ", got " + hz);
          }
          // The usual pitch estimate looks well past both attacks. Listen
          // for an E still up an octave and a D lost under the preceding A.
          const e = writtenIndex(2, 14, 12);
          const d = writtenIndex(4, 34, 3);
          const lowE = frequency(windowAt(e, 20, 2880, false));
          assert(lowE > 315 && lowE < 345, "Corrente E attack at " + lowE + " Hz");
          // G3. Listen across each descent. The old tongue strokes lost
          // 17–20 dB even though the pitch in the body was correct.
          for (const [bar, ordinal] of [[10, 2], [16, 1], [17, 6], [28, 4], [34, 11], [40, 12]]) {
            const i = writtenIndex(2, bar, ordinal);
            const midi = bar === 16 ? 69 : 67;
            assert.deepEqual(trial.notes[i].slice(2), [midi, bar, 2, true]);
            checkSlur(i, 30, 1 / 25, "Broken descent in Corrente bar " + bar);
            const hz = frequency(windowAt(i, 30, 2880, false));
            assert(hz && Math.abs(1200 * Math.log2(hz / tone(midi))) < 50,
              "Corrente bar " + bar + " descent sounded at " + hz + " Hz");
          }
          console.log("PASS six connected Corrente descents");
          // G3. The two G–F descents must speak through the change
          // even though only the first F releases into a breath.
          for (const [bar, ordinal] of [[34, 12], [41, 1]]) {
            const i = writtenIndex(2, bar, ordinal);
            const [g, f, e] = trial.notes.slice(i - 1, i + 2);
            assert.deepEqual([g[2], f[2], e[2]], [67, 65, bar === 34 ? 64 : 76]);
            if (f[5]) checkSlur(i, 30, 1 / 16, "Break before F in Corrente bar " + bar);
            const hz = frequency(windowAt(i, 30, 2880, false));
            assert(hz > 338 && hz < 362, "Corrente F landed at " + hz + " Hz");
            const gap = e[0] - f[0] - f[1];
            if (bar === 34) {
              assert(gap > 0.35 * 48000 && gap < 0.42 * 48000);
              assert(power60(i, 320) > power60(i, 60) / 4, "Low F faded before the breath");
              assert.equal(await page.textContent("#breathGap"), Math.round(gap / 48) + " ms");
              const second = trial.notes[writtenIndex(2, 41, 1)];
              assert.equal((await page.textContent("#secondFall")).includes("tongue"), !second[5]);
            } else assert.equal(gap, 0);
          }
          checkSlur(writtenIndex(2, 34, 9), 20, 1 / 25, "Break before B in Corrente bar 34");
          console.log("PASS both Corrente F attacks, release and pickup");
          // G3. A bass attack can sound in the upper register and
          // settle before the first long window. Follow each fork
          // and the three E–G sharp answers from tongue release.
          // The bar that opens on low F takes its third note, F, above.
          for (const [dance, bar, ordinal, midi] of [
            [2, 3, 1, 65], [2, 23, 2, 66], [2, 25, 1, 66], [2, 29, 3, 65],
            [2, 60, 4, 66], [2, 60, 6, 66], [3, 1, 5, 68], [3, 5, 5, 68],
            [3, 35, 5, 68], [4, 13, 1, 65], [4, 13, 3, 77],
          ]) {
            const i = writtenIndex(dance, bar, ordinal);
            assert.equal(trial.notes[i][2], midi);
            const sound = windowAt(i, 0, 82 * 48, false);
            const expected = tone(midi);
            // The recording's two microphones still hear the old note
            // at 20–24 ms in 1 and 5 of these eleven.
            for (let ms = 28; ms <= 72; ms += 4) {
              const hz = frequency(sound.subarray((ms - 10) * 48, (ms + 10) * 48), { liveMic: true });
              const cents = 1200 * Math.log2(hz / expected);
              const words = `Dance ${dance} bar ${bar} note ${ordinal} +${ms} ms, expected MIDI ${midi}, heard ${hz} Hz`;
              assert(hz && Math.abs(cents) < 100, words);
              if (Math.abs(cents) >= 50) faults.push(words);
            }
          }
          console.log("PASS eleven attacks in their register through the first 72 ms, within a semitone");
          // The repeated Cs lead to a high G sharp. The second G sharp
          // answers the low D an octave below the first.
          for (const [ordinal, pitch] of [[5, 80], [8, 62], [9, 68]]) {
            const i = writtenIndex(2, 15, ordinal);
            assert.equal(trial.notes[i][2], pitch);
            const hz = frequency(windowAt(i, 50, 2880, false));
            assert(hz && Math.abs(1200 * Math.log2(hz / tone(pitch))) < 50,
              "Corrente bar 15, note " + ordinal + " at " + hz + " Hz");
          }
          assert.deepEqual(trial.notes.slice(d - 1, d + 1).map(n => n[2]), [69, 62]);
          // G3. A late pitch check can miss the octave that lingers
          // over the bass attack. Test the fundamental against its octave.
          for (const [dance, bar, ordinal, ms] of [[2, 15, 8, 20], [4, 34, 3, 50], [4, 48, 4, 50]]) {
            const i = writtenIndex(dance, bar, ordinal);
            assert.equal(trial.notes[i][2], 62);
            const low = speaksLow(windowAt(i, ms, 3120), 62);
            assert(low > -12, "Octave over low D in dance " + dance + " bar " + bar + ", " + low + " dB");
          }
          // The upper voice now lifts before D. Compare with the
          // sounding part of A, before the player lets the wind fall.
          assert(power60(d, 20) > power60(d, -250) / 4, "Bourrée low D more than 6 dB below A");
          // Where the player slurs G into F sharp across the beat, a stray
          // stroke leaves a 12–14 dB hole relative to the 100 ms mean.
          for (const bar of [39, 40, 41, 42]) {
            const i = writtenIndex(4, bar, bar === 41 ? 6 : 5);
            assert.deepEqual(trial.notes.slice(i - 1, i + 1).map(n => n[2]), [79, 78]);
            if (!trial.notes[i][5]) continue;
            const crossing = windowAt(i, -50, 4800, false);
            const mean = crossing.reduce((sum, x) => sum + x * x, 0) / 10;
            for (let t = 0; t < crossing.length; t += 480) {
              const power = crossing.subarray(t, t + 480).reduce((sum, x) => sum + x * x, 0);
              assert(power > mean / 5, "Break before F sharp in Bourrée bar " + bar);
            }
          }
          // The low D faded early and C could split at its release.
          // Test the tail as well as the body of each bass answer.
          for (const [bar, midi] of [[48, 62], [50, 60]]) {
            const i = writtenIndex(4, bar, 4);
            assert.equal(trial.notes[i][2], midi);
            assert(power60(i, 220) > power60(i, 90) / 2, "Short bass in Bourrée bar " + bar);
            for (const ms of [30, 230]) {
              const pitch = frequency(windowAt(i, ms, 2400, false));
              assert(pitch && Math.abs(1200 * Math.log2(pitch / tone(midi))) < 50,
                "Bourrée bar " + bar + " bass at +" + ms + " ms sounded at " + pitch + " Hz");
            }
          }
          // Low C used to split near 777 Hz, between the pitch
          // windows above. Keep it clear of the third partial near 804 Hz.
          const bassC = windowAt(writtenIndex(4, 50, 4), 135, 5280);
          assert(power(725, 780, bassC) < 0.1 * power(784, 836, bassC), "Split C in Bourrée bar 50");
          // A–B–A, then hold G sharp until a single late turn.
          const turn = writtenIndex(4, 69, 7);
          for (const [note, ms, midi] of [
            [turn - 1, 17, 69], [turn - 1, 88, 71], [turn - 1, 157, 69],
            [turn, 180, 68], [turn, 360, 68],
            // In the middle of the turn's two strokes, which move a little with the lead into the last A.
            [turn, 560, 69], [turn, 620, 68], [turn + 1, 120, 69],
          ]) {
            const hz = frequency(windowAt(note, ms, 1920, false));
            assert(hz && Math.abs(1200 * Math.log2(hz / tone(midi))) < 50,
              "Bourrée cadence at note " + note + " + " + ms + " ms sounded at " + hz + " Hz");
          }
          // This long F sharp settles before the normal pitch window
          // even when the first half second is an octave too high.
          const descent = writtenIndex(3, 42, 1);
          const low = frequency(windowAt(descent, 210, 4800, false));
          assert(low > 350 && low < 390, "Sarabande F sharp began at " + low + " Hz");
          // The later pitch window can miss an octave sounding over
          // the first half of the short low E. Check both statements.
          for (const bar of [3, 57]) {
            const i = writtenIndex(4, bar, 5);
            assert.deepEqual(trial.notes.slice(i - 1, i + 1).map(n => n[2]), [76, 64]);
            const hz = frequency(windowAt(i, 30, 2400, false));
            assert(hz > 315 && hz < 345, "Bourrée bar " + bar + " low E began at " + hz + " Hz");
            assert.deepEqual(trial.notes.slice(i + 1, i + 3).map(n => [n[2], n[5]]), [[65, true], [64, true]]);
            assert(power60(i + 2, -35) > power60(i + 2, 20) / 2, "Tongue cut the return from F to E");
          }
          // Bar 60 has two high As. The audible lift belongs between
          // them. A breath after the second A used to cut it short.
          const secondA = writtenIndex(4, 60, 4);
          const [lighter, longer, pickup] = trial.notes.slice(secondA - 1, secondA + 2);
          assert.deepEqual([lighter[2], longer[2], pickup[2]], [81, 81, 76]);
          assert.equal(longer[0] + longer[1], pickup[0]);
          assert(longer[1] > lighter[1]);
          const firstPower = power60(secondA - 1, 80);
          assert(power60(secondA, -70) < firstPower / 4, "High As ran together");
          assert(power60(secondA, 80) > firstPower, "Second high A lost its accent");
          assert(power60(secondA + 1, -100) > firstPower / 4, "Breath before the E pickup");
        }
        for (const [dance, bar, ordinal, midi, tolerance = 75] of [
          [1, 15, 5, 66], [1, 22, 5, 63], [1, 47, 9, 93], [2, 17, 1, 87, 50],
          // The tongue can throw the final G–F sharp descent up an octave.
          ...(trial.reading === "phrased" ? [
            [2, 17, 7, 66, 50], [2, 14, 12, 64], [2, 15, 8, 62], [4, 50, 4, 60],
          ] : []),
          [2, 31, 11, 82], [2, 33, 1, 66], [2, 33, 11, 84], [2, 53, 9, 84],
          [3, 10, 1, 67], [3, 34, 2, 66], [3, 42, 1, 66],
          // Two detached C sharps fell more than half a semitone flat
          // before the breath change in the Bourrée.
          [4, 24, 6, 73, 50], [4, 25, 6, 73, 50],
        ]) {
          const i = writtenIndex(dance, bar, ordinal);
          assert.equal(trial.notes[i][2], midi);
          const at = trial.notes[i][0] / 48000;
          const hz = trial.takes[0].pitches[0][i], a = trial.reading === "phrased" ? 445.6 : 440;
          assert(hz && Math.abs(1200 * Math.log2(hz / a) - 100 * (midi - 69)) < tolerance,
            "Unexpected over-keys pitch at " + at + " s, got " + hz);
        }
        // The sustained G passed the pitch check even with an audible
        // second line at 758 Hz beside its second harmonic. Compare band
        // energies 165–665 ms into G on the unscaled over-keys microphone.
        const samples = windowAt(writtenIndex(3, 10, 1), 165, 24000);
        function power(lo, hi, wave = samples) {
          let total = 0;
          for (let hz = lo; hz < hi; hz += 2) {
            const step = 2 * Math.PI * hz / 48000;
            let re = 0, im = 0;
            for (let i = 0; i < wave.length; i++) {
              re += wave[i] * Math.cos(step * i);
              im += wave[i] * Math.sin(step * i);
            }
            total += re * re + im * im;
          }
          return total;
        }
        const ratio = power(720, 772) / power(772, 840);
        assert(ratio < 0.1, "Competing line on G4, relative power " + ratio);
        console.log("PASS sustained G4, lower band", (10 * Math.log10(ratio)).toFixed(1), "dB");
        // G3. The slurred fourth used to break as the lip moved ahead of
        // the fingers. Compare the quietest 10 ms on both sides, including
        // the page's first second seam, with the A it leads to. The first
        // fourth has a tongue stroke between its notes.
        assert.equal(leaps.length, 2);
        const floors = leaps.map(([t]) => {
          let floor = Infinity;
          for (let f = t - 2400; f < t + 2400; f += 480) {
            let square = 0;
            for (let i = f; i < f + 480; i++)
              square += opening.readFloatLE(4 * (Math.floor(i / 48000) * playedStride + i % 48000)) ** 2;
            floor = Math.min(floor, Math.sqrt(square / 480));
          }
          return floor;
        });
        const slurred = leaps.findIndex(n => n[5]);
        const landed = Math.sqrt(windowAt(trial.notes.indexOf(leaps[slurred]), 60, 2880, false)
          .reduce((s, x) => s + x * x, 0) / 2880);
        assert(floors[slurred] > landed / 4, "Opening E–A slur lost support");
        console.log("PASS opening slur, quietest 10 ms", (20 * Math.log10(floors[slurred] / landed)).toFixed(1), "dB");
        // The old attack on the first low A briefly favoured an unrelated
        // 827 Hz mode. Listen 10–45 ms after the tongue releases.
        const bass = trial.notes.find(([, , m]) => m === 69);
        const start = bass[0] + 480;
        const attackA = Float64Array.from({ length: 1680 }, (_, i) =>
          opening.readFloatLE(4 * (Math.floor(start / 48000) * playedStride + start % 48000 + i)) *
          (0.5 - 0.5 * Math.cos(2 * Math.PI * i / 1680)));
        const competing = power(770, 840, attackA), fundamental = power(410, 480, attackA);
        assert(fundamental > competing, "Opening A4 is split at the attack");
        console.log("PASS first A4, competing band", (10 * Math.log10(competing / fundamental)).toFixed(1), "dB");
        // G3. The middle of the Corrente D sharp passed while the
        // attack spoke C for nearly 200 ms. Listen 43–143 ms after onset.
        const attack = windowAt(writtenIndex(2, 17, 1), 43, 4800);
        const lower = power(995, 1095, attack), upper = power(1195, 1295, attack);
        assert(upper > 10 * lower, "High D sharp starts in the wrong mode, C/D sharp power " + lower / upper);
        console.log("PASS Corrente D sharp attack, C/D sharp power", (10 * Math.log10(lower / upper)).toFixed(1), "dB");
        pairs.push([trial, 5, soaked]);
      }
      for (const [take, id, dir] of pairs) {
        // Each player may reach the Sarabande at a second of its own.
        const opening = take.dances[2][1], start = opening / 48000;
        const phrasePage = Math.floor(start / index.step);
        // 852 ms after the attack: 309.80 s on the first take's clock.
        const late = opening + 40918 - phrasePage * index.step * 48000;
        assert(late + 7200 <= index.step * 48000);
        const n = await page.evaluate(() => buffers.length);
        await page.click('[data-phrase="' + id + '"]');
        await page.waitForFunction((i) => buffers.length > i, n);
        const [offset, pcm] = await page.evaluate(([i, a]) => [
          buffers[i].args[1],
          Array.from(buffers[i].samples.slice(a, a + 7200)),
        ], [n, late]);
        assert.equal(offset, start - phrasePage * index.step);
        assert.equal(await page.getAttribute('[data-mode="tone"]', "aria-pressed"), "true");
        const hash = take.takes[0].pages[phrasePage];
        const phrase = gunzipSync(readFileSync(resolve(dir, "pages", hash + ".bin")));
        // G3. Late in the same A, over the keys.
        // The low component should survive even as the pressure recedes.
        assert.deepEqual(pcm, Array.from({ length: 7200 }, (_, i) =>
          heard(phrase.readFloatLE(4 * ((take === trial ? playedStride : stride) *
            Math.floor((late + i) / 48000) + (late + i) % 48000)), 20)));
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
        assert(id === 0 ? low < octave : low > octave, "Unexpected A4 balance for take " + id);
        await page.click("#play");
      }
      if (soaked) {
        await page.click('[data-view="bore"]');
        await page.waitForSelector('#oboe[data-variant="soaked"][data-ready="bore"]');
        await snap("soaked");
        const at = await page.textContent("#stamp"), bar = await page.inputValue("#bar");
        await page.click("#material");
        await page.waitForSelector('#oboe[data-variant="gold"][data-ready="bore"]');
        assert.equal(await page.textContent("#leaveGold"), "Return to Soaked reed");
        await page.click('[data-cut="0"]');
        await page.waitForSelector('#oboe[data-variant="breath"][data-ready="bore"]');
        await page.click("#leaveGold");
        await page.waitForSelector('#oboe[data-variant="soaked"][data-ready="bore"]');
        assert.equal(await page.textContent("#stamp"), at);
        assert(await page.isHidden("#atelier"));
        await page.click('[data-gas="4"]');
        await page.waitForSelector('#oboe[data-variant="cantabile"][data-ready="bore"]');
        // Each performance has a clock of its own. The place in the music is what stays.
        const cantabileAt = await page.textContent("#stamp");
        assert.equal(await page.inputValue("#bar"), bar);
        await page.click("#material");
        await page.waitForSelector('#oboe[data-variant="gold"][data-ready="bore"]');
        await page.click("#material");
        await page.waitForSelector('#oboe[data-variant="cantabile"][data-ready="bore"]');
        assert.equal(await page.textContent("#stamp"), cantabileAt);
        assert.equal(await page.inputValue("#bar"), bar);
        console.log("PASS return from 14K keeps the player and score frame");
        const lastA = trial.notes.filter(([, , m, , dance]) => m === 69 && dance === 3).at(-1);
        const count = await page.evaluate(() => buffers.length);
        await page.click("#heldA");
        await page.waitForFunction((i) => buffers.length > i, count);
        const offset = await page.evaluate((i) => buffers[i].args[1], count);
        assert.equal(Math.round(offset * 48000), lastA[0] % (trial.step * 48000));
        // The first soaked player got the pitch right but sounded like
        // repeated attacks. Compare consecutive 30 ms RMS values inside
        // the held A, excluding its attack and release. A vibrato that
        // swings 3 dB each way varies by 0.25; struck notes go past that.
        // It used to be compared with a take that hardly had any vibrato.
        // In the hall Park's A varies by 0.46 and 0.38 at the two
        // microphones, this player's by 0.49 and 0.48.
        const vibrato = 0.25;
        const rmsWindows = (samples) => {
          const rms = [];
          for (let i = 0; i < samples.length; i += 1440) {
            let sum = 0;
            for (let j = i; j < i + 1440; j++) sum += samples[j] ** 2;
            rms.push(Math.sqrt(sum / 1440));
          }
          return rms;
        };
        const average = (values) => values.reduce((a, b) => a + b) / values.length;
        const variationOf = (rms) => {
          const mean = average(rms);
          return Math.sqrt(rms.reduce((a, b) => a + (b - mean) ** 2, 0) / rms.length) / mean;
        };
        const held = windowAt(trial.notes.indexOf(lastA), 300, 115200, false);
        // Dying away across 2.4 s raises the whole-note deviation. Check
        // *every* 270 ms (at least one 4–6 Hz breath cycle) for chatter,
        // and independently require the end to be softer.
        const cycles = (rms) => rms.slice(8).map((_, i) => variationOf(rms.slice(i, i + 9)));
        const current = rmsWindows(held), local = cycles(current);
        assert(Math.max(...local) < vibrato, "Excessive pulsing on sustained A4, " + Math.max(...local));
        if (contacts === 67) {
          // An earlier reading swelled here. Park holds this A for 1.3 s,
          // within 2 dB, then lets it die: the end is 10 dB softer.
          assert(average(current.slice(-8)) < 0.7 * average(current.slice(0, 40)),
            "The final Sarabande A does not die away");
        }
        console.log("PASS held Sarabande A, peak local RMS variation", Math.max(...local).toFixed(3));
        if (trial.reading === "phrased") {
          // G3. The two breath oscillations made the held D in bar 4
          // sound repeatedly struck. Measure half a second of raw RMS.
          // In the hall Park's varies by 0.16 and 0.22, this one by 0.16
          // and 0.18.
          const d = trial.notes.findIndex(n => n[4] === 3 && n[3] === 4 && n[2] === 74);
          assert(d >= 0 && trial.notes[d][1] >= 0.61 * 48000);
          const variation = variationOf(rmsWindows(windowAt(d, 100, 17 * 1440, false)));
          assert(variation < vibrato, "Pulsing D5 at the start of Sarabande bar 4, " + variation);
          console.log("PASS sustained D5 RMS variation", variation.toFixed(3));
        }
        for (const id of ['[data-mode="tone"]', '[data-view="player"]', '[data-span="4"]', '[data-gas="5"]'])
          assert.equal(await page.getAttribute(id, "aria-pressed"), "true");
        await page.click("#play");
        await snap("sustained-A");
        const firstEcho = await page.evaluate(() => buffers.length);
        await page.click("#echo");
        await page.waitForFunction((n) => buffers.length >= n + 3, firstEcho);
        const [call, answer] = [39, 41].map(bar => trial.notes.find(n => n[3] === bar && n[4] === 4)[0]);
        const level = await page.evaluate(([n, call, answer]) => {
          const page = 4 * 48000;
          const block = Math.floor(call / page);
          if (Math.round(buffers[n].args[1] * 48000) !== call % page) throw Error("Wrong bar");
          function energy(start) {
            let sum = 0;
            for (let i = start; i < start + 2 * 48000; i++)
              sum += buffers[n + Math.floor(i / page) - block].samples[i % page] ** 2;
            return sum;
          }
          return 10 * Math.log10(energy(answer) / energy(call));
        }, [firstEcho, call, answer]);
        assert(Number.isFinite(level) && level < 0, "Bourrée answer must be softer at the stand");
        console.log("PASS Bourrée echo", level.toFixed(1), "dB");
        await page.click("#play");
        await snap("echo");
        // G3. The D runs into B only in the soaked reading.
        const first = index.notes.findIndex(n => n[3] === 53 && n[4] === 2);
        assert(first >= 0);
        const last = first + 11;
        if (trial.reading === "phrased") {
          // Park breathes AFTER the cadential note, including the low E
          // in the middle of bar 54 before the Bourrée pickup.
          for (const [dance, bar, midi, next] of [[1,21,64,71],[2,17,87,69],[2,22,64,71],
            [3,40,64,66],[4,54,64,76]]) {
            const i = trial.notes.findIndex(n => n[4] === dance && n[3] === bar && n[2] === midi);
            assert(i > 0 && trial.notes[i + 1][2] === next);
            assert.equal(trial.notes[i][0], trial.notes[i - 1][0] + trial.notes[i - 1][1]);
            assert(trial.notes[i + 1][0] - trial.notes[i][0] - trial.notes[i][1] > 0.4 * 48000);
            assert.equal(trial.notes[i + 1][5], false);
          }
          const climb = await page.locator("#highAGuide").evaluate(e => !e.hidden) ? [["lastLeap",1,47]] : [];
          for (const [id, dance, bar] of [...climb,["answerSharp",3,1],["cadence",1,20],["turn",3,33],["octaves",2,14],
            ["fallRest",2,34],["fallLeap",2,40],["bassLine",4,48],["brokenChords",4,7]]) {
            const n = await page.evaluate(() => buffers.length);
            await page.click("#" + id);
            await page.waitForFunction(i => buffers.length > i, n);
            const t = trial.notes.find(v => v[4] === dance && v[3] === bar)[0];
            assert.equal(Math.round((await page.evaluate(i => buffers[i].args[1], n)) * 48000), t % 192000);
            await page.click("#play");
          }
          // The loaded tongue seals the soaked slit. A bevel without
          // that full seal can still pass air around the central contact.
          await page.click("#windReturn");
          const pickup = trial.notes.find(n => n[4] === 2 && n[3] === 35)[0];
          // Find the strokes in the player's own commands. The tongue may leave the
          // reed up to 65 ms before the note that it starts (G4), and up to 11 ms after
          // the beat of a low one, whose octave speaks first.
          const strokes = [];
          let elapsed = 0, seated;
          for (const line of gunzipSync(readFileSync(resolve(soaked, "pages", trial.takes[0].commands + ".bin")))
            .toString().trimEnd().split("\n")) {
            const [frames, , , , tongue] = line.split(" ").map(Number);
            if (tongue > 0) seated ??= elapsed;
            else if (seated !== undefined) {
              strokes.push([seated, elapsed]);
              seated = undefined;
            }
            elapsed += frames;
          }
          const strokeInto = (start, early = 70) => strokes.findLast(([, off]) => off - start <= 12 * 48 && start - off <= early * 48);
          const freed = strokeInto(pickup)[1];
          await page.waitForFunction(t => document.querySelector("#stamp").textContent === t,
            (Math.floor((freed - 55 * 48) / 800) / 60).toFixed(5) + " s");
          assert.equal(await page.evaluate(() => document.activeElement.id), "player");
          assert.equal(await page.getAttribute('[data-gas="5"]', "aria-pressed"), "true");
          assert(Math.abs(Number(await page.inputValue("#seek")) - (freed / 48000 - 0.055)) <= 0.0005);
          assert.equal(await page.textContent("#score .written"), "Breath");
          assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
          assert.equal(await page.getAttribute('[data-span=".2"]', "aria-pressed"), "true");
          assert(parseFloat(await page.textContent("#slit")) < 0);
          const jet = async () => parseFloat((await page.textContent("#flow")).split(" ")[1]);
          if (contacts === 63 || contacts === 67) assert.equal(await jet(), 0);
          else assert(await jet() > 0);
          await snap("wind-return");
          await page.click("#windRelease");
          await page.waitForFunction(t => document.querySelector("#stamp").textContent === t,
            ((Math.floor(Math.max(pickup, freed) / 800) + 1) / 60).toFixed(5) + " s");
          assert.equal(await page.textContent("#score .written"), "E4");
          assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
          assert(parseFloat(await page.textContent("#slit")) > 0);
          assert(await jet() > 0);
          await page.setViewportSize({ width: 320, height: 650 });
          await page.click("#sharpTouch");
          const gSharp = trial.notes.find(n => n[4] === 3 && n[3] === 1 && n[2] === 68)[0];
          await page.waitForFunction(() => document.activeElement.id === "player"
            && document.querySelector("#score .written").textContent === "E5");
          const [touched, left] = strokeInto(gSharp);
          assert(left - touched <= 80 * 48);
          assert.equal(await page.textContent("#sharpMs"), String(Math.round((left - touched) / 48)));
          assert(Math.abs(Number(await page.inputValue("#seek")) - (touched + left) / 96000) <= 0.0005);
          assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
          assert(await page.locator("#player").evaluate(e => e.getBoundingClientRect().bottom <= innerHeight + 1));
          await snap("sharp-touch");
          // On the first clock 8,286,961 / 48000 * 48000 lands just shy of the A5.
          // A paused bar seek must agree with the written score.
          await page.selectOption("#bar", { label: "Bar 47" });
          const fieldStamp = frame => (Math.floor(frame / 800) / 60).toFixed(5);
          const barA = trial.notes.find(n => n[4] === 1 && n[3] === 47)[0];
          await page.waitForFunction(t => document.querySelector("#score .written").textContent === "A5"
            && document.querySelector("#stamp").textContent === t, fieldStamp(barA) + " s");
          assert.match(await page.textContent("#note"), /^A5 · Mic /);
          // A fingering that opens the third-octave vents under the tongue and
          // leaves them open has no closing vent to follow.
          const vented = await page.locator("#highAGuide").evaluate(e => !e.hidden);
          // Switch through the player faster than the next camera can draw.
          if (vented) {
            await page.click('[data-view="reed"]');
            await page.waitForSelector('#oboe[data-ready="reed"]');
            await page.evaluate(() => {
              document.querySelector("#sharpTouch").click();
              document.querySelector("#followVent").click();
            });
            await page.waitForFunction(() => document.activeElement.id === "oboe");
            const vent = page.locator("#ventSteps button");
            const highA = trial.notes.findIndex(n => n[4] === 1 && n[3] === 47 && n[2] === 93);
            const levels = [];
            // Find in the player's own commands where the vent starts to close
            // once the tongue has let the reed go for A6. That can be a little
            // before the beat. The steps are the last field sample before it,
            // the next one and one 100 ms later.
            // It speaks slowest of all, tongued 161 ms before its beat.
            const spoken = strokeInto(trial.notes[highA][0], 170)[1];
            let commanded = 0, closing, wasOpen = false;
            for (const line of gunzipSync(readFileSync(resolve(soaked, "pages", trial.takes[0].commands + ".bin")))
              .toString().trimEnd().split("\n")) {
              const [frames, pads, , , tongue] = line.split(" ").map(Number);
              const open = (pads & 2) !== 0;
              if (wasOpen && !open && !tongue && commanded > spoken &&
                  commanded < trial.notes[highA + 1][0]) closing ??= commanded;
              wasOpen = open;
              commanded += frames;
            }
            const ventTimes = [-1, 0, 6].map(i => fieldStamp((Math.ceil(closing / 800) + i) * 800));
            for (const [i, time] of ventTimes.entries()) {
              if (i) await vent.nth(i).click();
              await page.waitForFunction(t => document.querySelector("#stamp").textContent === t + " s", time);
              await page.waitForSelector('#oboe[data-ready="octave"]');
              assert.equal(await vent.nth(i).getAttribute("aria-pressed"), "true");
              assert.equal(await page.isVisible("#viewHint"), false);
              // Open, then shut or plainly on its way down, then shut. The picture falls
              // anywhere from 0 to 17 ms after the command (4.9 ms in L115, 3.7 ms in
              // L133), so how far the key has come by then differs from take to take.
              const label = await page.textContent("#portLabel");
              if (i === 1) assert(parseInt(label.split(" · ")[1]) <= 80, "Not closing: " + label);
              else assert.equal(label, "Hole 2 · " + (i ? 0 : 100) + "% lift");
              if (Number(time) * 48000 >= trial.notes[highA][0])
                assert.equal(await page.textContent("#score .written"), "A6");
              assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
              // Compare both meters against the same 960 samples, as they are heard.
              const start = Math.floor(Number(time) * 50) * 960;
              const samples = windowAt(highA, (start - trial.notes[highA][0]) / 48, 960, false)
                .map(x => trial.fs[0] * heard(x, trial.fs[0]));
              const level = (1000 * Math.sqrt(samples.reduce((s, x) => s + x * x, 0) / 960)).toFixed(2);
              assert.equal(await page.textContent("#ventLevel"), "Mic " + level + " mPa");
              assert((await page.textContent("#reading")).includes(level + " mPa RMS"));
              levels.push(Number(level));
              if (i !== 1) await snap("high-a-" + i);
            }
            assert(levels[2] > 2 * Math.max(levels[0], levels[1]), "High A did not grow after vent closure");
            await page.setViewportSize({ width: 390, height: 844 });
            await page.click('[data-mode="wave"]');
            await vent.first().click();
            await page.waitForFunction(t => document.querySelector("#stamp").textContent === t + " s", ventTimes[0]);
            assert.equal(await page.textContent("#ventLevel"), "Mic " + levels[0].toFixed(2) + " mPa");
            // Same camera name, different experiment and key.
            await page.click("#study");
            await page.waitForSelector('#oboe[data-variant="vent"][data-ready="octave"]');
            assert.match(await page.textContent("#portLabel"), /^Hole 3 ·/);
            await page.locator("#ports button").nth(1).click();
            await page.click("#freeze");
            await page.waitForFunction(() => document.querySelector("#stamp").textContent === "2.11000 s");
            assert.equal(await page.textContent("#portLabel"), "Hole 3 · 0% lift");
            console.log("PASS high A vent, microphone in mPa RMS", levels);
          } else await page.setViewportSize({ width: 390, height: 844 });
          await page.click("#followTrill");
          await page.waitForSelector('#oboe[data-ready="keys"]');
          const pitches = [];
          for (const [i, lift] of [0, 100, 0].entries()) {
            const stop = page.locator("#trillSteps button").nth(i);
            if (i) await stop.click();
            await page.waitForFunction(i =>
              document.querySelectorAll("#trillSteps button")[i].getAttribute("aria-pressed") === "true", i);
            assert.equal(await page.textContent("#score .written"), "E5");
            assert.equal(await page.textContent("#portLabel"), "Hole 16 · " + lift + "% lift");
            assert.equal(await page.isVisible("#viewHint"), false);
            const label = await page.textContent("#trillPitch");
            assert.equal(await page.textContent("#note"), "E5 · " + label);
            const hz = Number(label.split(" ")[1]);
            // E5 and F5 at this player's A = 445.6 Hz.
            assert(Math.abs(hz - 445.6 * 2 ** ((lift ? 8 : 7) / 12)) < 12, label);
            pitches.push(hz);
            await snap("trill-" + i);
          }
          console.log("PASS one written E, hole 16 closed, open and closed again in Hz", pitches);
          const sharpHole = Number(await page.textContent("#sharpVent"));
          // One vent apart, whichever hole this fingering uses for it.
          assert(sharpHole === 2 || sharpHole === 3);
          for (const [id, name, lift, hole, view] of [
            ["upperSharp", "G♯5", 100, sharpHole, "octave"], ["lowerSharp", "G♯4", 0, sharpHole, "octave"],
            ["bassD", "D4", 100, 19, "keys"], ["bassC", "C4", 0, 19, "keys"],
          ]) {
            await page.click("#" + id);
            await page.waitForSelector('#oboe[data-variant="soaked"][data-ready="' + view + '"]');
            await page.waitForFunction(name => document.querySelector("#score .written").textContent === name, name);
            assert.equal(await page.textContent("#portLabel"), "Hole " + hole + " · " + lift + "% lift");
            assert.equal(await page.isVisible("#ventSteps"), false);
            assert.equal(await page.isVisible("#trillSteps"), false);
            assert.equal(await page.isVisible("#viewHint"), true);
            assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
            assert((await page.textContent("#note")).startsWith(name + " · Mic "));
            await snap(id);
          }
          // A low C needs its own ledger line and pitch comparator.
          // Check that the roll and staff agree after a long seek.
          await page.click("#focus");
          await page.waitForFunction(s => Number(document.querySelector("#seek").max) === s, trial.seconds);
          // The time label follows the most recent 60 Hz field sample.
          const inside = (dance, bar, ordinal) => {
            const [start, length] = trial.notes[trial.notes.findIndex(n => n[4] === dance && n[3] === bar) + ordinal - 1];
            const at = Math.round((start + length / 2) / 480) / 100;
            return [String(at), (Math.floor(at * 60 + 1e-6) / 60).toFixed(5) + " s"];
          };
          for (const [ordinal, name] of [[2, "G5"], [8, "F5"]]) {
            const [at, stamp] = inside(4, 10, ordinal);
            await page.locator("#seek").fill(at);
            await page.waitForFunction(t => document.querySelector("#stamp").textContent === t, stamp);
            assert.equal(await page.textContent("#score .written"), name);
            assert((await page.textContent("#note")).startsWith(name + " · Mic "));
          }
          const [lowC, lowStamp] = inside(4, 50, 4);
          await page.locator("#seek").fill(lowC);
          await page.waitForFunction(t => document.querySelector("#stamp").textContent === t, lowStamp);
          assert.equal(await page.textContent("#score .written"), "C4");
          assert.match(await page.textContent("#note"), /^C4 · Mic 2(6\d|7[0-2]) Hz/); // 265 Hz is this player's C
          await snap("low-c");
        } else {
          for (let i = first; i <= last; i++) {
            const [t, d, ...score] = index.notes[i];
            assert.deepEqual(trial.notes[i], [t + (i - first) * 960, d + 960, ...score]);
          }
          assert.deepEqual(trial.notes[last + 1], index.notes[last + 1]);
        }
        assert.equal(trial.notes[last][0] + trial.notes[last][1], trial.notes[last + 1][0]);
        const reply = await page.evaluate(() => buffers.length);
        await page.click("#reply");
        const phrases = [31, 32].map(bar => trial.notes.filter(n => n[3] === bar && n[4] === 3));
        assert.deepEqual(phrases.map(p => p.map(n => n[2])), [[74,84,83,86,80,81], [72,84,83,86,80,81]]);
        const [from, to] = [phrases[0][0][0], phrases[1].at(-1)[0] + phrases[1].at(-1)[1] - 1].map(at => Math.floor(at / 192000));
        await page.waitForFunction(i => buffers.length > i, reply + to - from);
        const response = await page.evaluate(([n, phrases]) => {
          const size = 48000 * 4, first = phrases[0][0][0];
          if (Math.round(buffers[n].args[1] * 48000) !== first % size) throw Error("Wrong Sarabande bar");
          const [call, answer] = phrases.map(notes => {
            let sum = 0, frames = 0;
            // Exclude the two different bass notes from this comparison.
            for (const [start, duration] of notes.slice(1)) {
              for (let i = start; i < start + duration; i++)
                sum += buffers[n + Math.floor(i / size) - Math.floor(first / size)].samples[i % size] ** 2;
              frames += duration;
            }
            return sum / frames;
          });
          return 10 * Math.log10(answer / call);
        }, [reply, phrases]);
        assert(Number.isFinite(response) && response < -2, "Sarabande high line needs a quieter answer");
        console.log("PASS Sarabande upper answer", response.toFixed(1), "dB");
        await page.click("#play");
        const levels = [];
        for (const [control, written, clock] of [["breathe", "Breath", index], ["carry", "D5", trial]]) {
          const n = await page.evaluate(() => buffers.length);
          await page.click("#" + control);
          await page.waitForFunction(i => buffers.length >= i + 2, n);
          await page.click("#play");
          // Compare the same 70 ms at both cadences, 160 ms before B.
          const probe = clock.notes[last + 1][0] - 7680;
          const [offset, energy] = await page.evaluate(([i, frame]) => {
            const start = frame % 192000;
            const part = buffers[i + 1].samples.subarray(start, start + 3360);
            if (part.length !== 3360) throw Error("Cadence outside second page");
            return [buffers[i].args[1], part.reduce((s, x) => s + x * x, 0)];
          }, [n, probe]);
          assert.equal(Math.round(offset * 48000), clock.notes[first][0] % (4 * 48000));
          levels.push(energy);
          await page.click("#focus");
          await page.waitForFunction(s => Number(document.querySelector("#seek").max) === s, clock.seconds);
          // Pick a 50 ms tick inside the probe so both the 1 ms slider
          // and the 60 Hz field readout can name the exact same instant.
          const time = Math.round((probe / 48000 + 0.035) * 20) / 20;
          await page.locator("#seek").fill(String(time));
          await page.waitForFunction(t => document.querySelector("#stamp").textContent === t,
            time.toFixed(5) + " s");
          assert.equal(await page.textContent("#score .written"), written);
          assert.equal((await page.textContent("#note")).split(" · ")[0], written === "Breath" ? "Rest" : written);
          await snap(control);
          const next = await page.evaluate(() => buffers.length);
          await page.locator("#score canvas").press("Enter");
          await page.waitForFunction(i => buffers.length > i, next);
          const jumped = await page.evaluate(i => buffers[i].args[1], next);
          assert.equal(Math.round(jumped * 48000), clock.notes[last][0] % (4 * 48000));
          await page.click("#play");
        }
        assert(levels[1] > levels[0], "Missing sustained D at the breath");
        console.log("PASS Corrente breath, sustained D, both score clocks and note seeks");
        await page.click("#opening");
        await page.waitForFunction(() => document.querySelector("#play").getAttribute("aria-label") === "Pause");
        for (const [i, id] of ["firstSlur", "secondSlur"].entries()) {
          await page.click("#" + id);
          const at = leaps[i][0] / 48000;
          // The score and the command cursor seek by sample. The probe
          // readout names the last available 60 Hz measurement.
          await page.waitForFunction(t => document.querySelector("#stamp").textContent === t,
            (Math.floor(leaps[i][0] / 800) / 60).toFixed(5) + " s");
          assert(Math.abs(Number(await page.inputValue("#seek")) - at) <= 0.0005);
          assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
          assert.equal(await page.getAttribute('[data-span=".2"]', "aria-pressed"), "true");
          assert.equal(await page.textContent("#score .written"), "A5");
          assert.equal(await page.evaluate(() => document.activeElement.id), "player");
          if (!i) await snap("slur");
          // A click on the white line must stay at this note, within
          // one pointer pixel plus half a slider step. At the first leap
          // using the preceding probe for the chart lost over 6 ms.
          const player = page.locator("#player");
          const width = await player.evaluate(e => e.clientWidth - 28);
          await player.click({ position: { x: 14 + width * 0.36, y: 48 } });
          await page.waitForFunction(() => !document.querySelector("#load").textContent);
          assert(Math.abs(Number(await page.inputValue("#seek")) - at) <= 0.2 / width + 0.0005);
        }
        console.log("PASS both opening slurs, command cursor and sampled response clocks");
        if (trial.reading === "phrased") {
          for (const [dance, hole] of [[2, 6], [4, 3]]) {
            await bookmarks.nth(dance).click();
            await page.waitForSelector("#questionBar");
            await page.waitForFunction(() => !document.querySelector("#load").textContent);
            const at = 48000 * parseFloat(await page.textContent("#stamp"));
            assert(trial.notes.some((n, i) => i && n[4] === dance && trial.notes[i - 1][4] === dance &&
              Math.abs(n[0] - at) < 2400), "No change of note where hole " + hole + " moves");
            const label = await page.textContent("#portLabel");
            assert(label.startsWith("Hole " + hole + " · "));
            assert.match(label, /4[89]%|5[01]%/);
          }
        }
      }
      console.log("PASS", pairs.length, "Sarabande gestures at the same frame and seat");
    }
    console.log("PASS single native steps and the loading peak before minimum aperture");
    console.log("PASS matching score time, 3 reed measurements, contact, gold and foil stereo samples");
  }
  // Explorer fits the iframe to the entire page. Expanding the stage must
  // still use the visible window, even after a height-only resize.
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.route(local + "studio-host", route => route.fulfill({
    contentType: "text/html",
    body: '<body style="margin:0"><iframe src="/?embed" style="display:block;width:100%;border:0;height:930px"></iframe>',
  }));
  await page.goto(local + "studio-host");
  const studio = page.frameLocator("iframe");
  await studio.locator("#oboe[data-ready]").waitFor();
  const fitted = (height) => page.waitForFunction(expected => {
    const frame = document.querySelector("iframe");
    const doc = frame.contentDocument;
    return frame.clientHeight === Math.ceil(doc.querySelector("main").getBoundingClientRect().height)
      && doc.querySelector("#oboe").clientHeight === expected;
  }, height);
  await fitted(400);
  await studio.locator("#expand").click();
  await fitted(560);
  await page.setViewportSize({ width: 1280, height: 960 });
  await fitted(672);
  await studio.locator("#expand").click();
  await fitted(480);
  console.log("PASS embedded stage follows the outer viewport through expansion, resize and collapse");
  // Returning from the keyboard must not leave the standalone Partita
  // inside Explorer's full-document iframe without its embed query.
  await studio.getByRole("link", { name: /Play live/ }).click();
  await page.waitForURL(local + "oboe-live.html");
  await page.getByRole("link", { name: /Bach’s Partita/ }).click();
  await page.waitForURL(local);
  await page.waitForSelector("#oboe[data-ready]");
  await page.click("#expand");
  await page.waitForFunction(() => document.querySelector("#oboe").clientHeight === 672);
  console.log("PASS live keyboard round trip keeps the expanded stage at 70% of the window");
  // A high-DPI plot can feed its old bitmap height back into the grid.
  // Shrink through a fractional height and check again after canvas redraws.
  await page.click("#expand");
  for (const height of [1050, 861, 800]) {
    await page.setViewportSize({ width: 1440, height });
    const stageHeight = await page.evaluate(async () => {
      for (let i = 0; i < 6; i++) await new Promise(requestAnimationFrame);
      return document.querySelector("#oboe").clientHeight;
    });
    assert.equal(stageHeight, Math.round(height / 2), "Plot stretched the stage at " + height);
  }
  if (soaked) {
    // G3. Hold the new microphone in transit. The old graph and clock
    // must keep moving until both sources can meet on the same sample.
    await page.goto(local);
    await page.evaluate(() => { window.captureBuffers = 14; });
    await page.click("#play");
    await page.waitForFunction(() => buffers.length >= 2 && parseFloat(document.querySelector("#stamp").textContent) > 0.1);
    const holdNext = async () => {
      let arrived;
      const waiting = new Promise((resolve, reject) => {
        const timeout = setTimeout(() => reject(Error("No new performance data requested")), 10000);
        arrived = route => { clearTimeout(timeout); resolve(route); };
      });
      await page.route("**/*.bin", route => arrived(route), { times: 1 });
      return { waiting };
    };
    const delayed = await holdNext();
    await page.selectOption("#room", { index: 1 });
    const route = await delayed.waiting;
    const before = parseFloat(await page.textContent("#stamp"));
    await page.waitForFunction(s => parseFloat(document.querySelector("#stamp").textContent) > s + 0.2, before);
    assert.equal(await page.evaluate(() => buffers[0].stop), undefined);
    assert.match(await page.textContent("#comparison"), /^Stereo · hall/); // the seat the take opens on
    await route.continue();
    await page.waitForFunction(() => document.querySelector("#comparison").textContent.startsWith("Recital hall"));
    const join = await page.evaluate(() => {
      const first = buffers[0];
      const next = buffers.find(b => b.args[0] === first.stop);
      if (!next) return null;
      const [when, offset] = next.args;
      return [when * 128, (when - first.args[0] - offset) * 48000];
    });
    assert(join && Number.isInteger(join[0]) && Math.abs(join[1]) < 1e-5,
      "Discontinuous microphone change " + JSON.stringify(join));
    await page.waitForFunction(() =>
      rendered.length * 16384 > (buffers[0].stop - buffers[0].args[0]) * 48000 + 16384);
    const discontinuity = await page.evaluate(() => {
      const first = buffers[0], next = buffers.find(b => b.args[0] === first.stop);
      const pcm = Float32Array.from(rendered.flatMap(chunk => Array.from(chunk)));
      const sound = v => Math.abs(v) > 0.001;
      const cut = Math.round(next.args[1] * 48000);
      // A loaded machine can lose a block of 128 frames from this capture well before
      // the switch (one run in eight at a load of 300). So find the start again on the
      // first 64 frames compared below, a whole number of blocks away.
      const near = pcm.findIndex(sound) - first.samples.findIndex(sound);
      const lost = [0, 1, 2, 3, 4, 5, 6, 7, 8].find(k => {
        const at = near - 128 * k + cut - 1024;
        return first.samples.subarray(cut - 1024, cut - 960).every((v, i) => v === pcm[at + i]);
      }) ?? 0;
      const start = near - 128 * lost;
      for (let i = cut - 1024; i < cut + 1024; i++) {
        if (pcm[start + i] !== (i < cut ? first : next).samples[i]) return i - cut;
      }
      return null;
    });
    assert.equal(discontinuity, null, "Wrong rendered sample relative to the microphone switch");
    const lost = await holdNext();
    await page.click("#material");
    await (await lost.waiting).abort();
    await page.waitForFunction(() => document.querySelector("#notice").textContent.includes("Still playing"));
    assert.equal(await page.getAttribute("#play", "aria-label"), "Pause");
    assert.equal(await page.getAttribute('[data-gas="5"]', "aria-pressed"), "true");
    const retry = await holdNext();
    await page.click("#material");
    const slow = await retry.waiting;
    await page.click("#play");
    await slow.continue();
    // A pause stops the sound. The oboe asked for just before still comes.
    await page.waitForSelector('#material[aria-pressed="true"]');
    await page.waitForSelector('[data-cut="2"][aria-pressed="true"]');
    assert.equal(await page.getAttribute("#play", "aria-label"), "Play");
    await page.click("#play");
    await page.click("#material");
    await page.waitForSelector('[data-gas="5"][aria-pressed="true"]');
    assert.equal(await page.getAttribute("#material", "aria-pressed"), "false");
    assert.equal(await page.getAttribute("#play", "aria-label"), "Pause");
    await page.click("#play");
    console.log("PASS same-sample microphone switch, failed comparison, pause and retry");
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
  assert.deepEqual(faults, [], "Faults of the sound");
} finally {
  await browser.close();
  server.close();
}
