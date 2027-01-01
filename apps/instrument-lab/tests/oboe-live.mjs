// G3/G5 · run with SITE_DIR chromium|webkit direct|buffered after build-oboe.
import assert from "node:assert/strict";
import { silenceSpeakers } from "./silent-speakers.mjs";
import http from "node:http";
import { resolve, extname } from "node:path";
import { readFileSync } from "node:fs";
import { instrument } from "../src/oboeLive.worklet.js";
import { oboeGesture } from "../src/oboeMidi.ts";
import { frequency } from "../tools/oboe-pitch.mjs";
import { Group, MeshStandardMaterial } from "three";
import { keywork, portLayout } from "../src/oboeMechanism.ts";
const [, , dir, engine, mode, url] = process.argv;
// Serve the same headers as the standalone studio. Exercise the fallback
// used in an unisolated embed separately with OBOE_PORT_ONLY=1.
const isolated = !process.env.OBOE_PORT_ONLY;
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
    res.writeHead(200, {
      "Content-Type": mime[extname(file)] || "application/octet-stream",
      ...(isolated && extname(file) === ".html" ? {
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
      } : {}),
    });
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
  const page = await browser.newPage({ viewport: { width: 1280, height: 850 }, hasTouch: true,
    userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)",
  });
  const errors = [],
    assets = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => assets.push(r.url()));
  await page.addInitScript(silenceSpeakers);
  // Capture on the audio thread. A delayed paint must not drop samples.
  await page.addInitScript(() => {
    window.capture = [];
    // Observe the actual messages on their way to either audio route.
    for (const port of [Worker.prototype, MessagePort.prototype]) {
      const post = port.postMessage;
      port.postMessage = function (data, ...args) {
        if (Number.isInteger(data?.key) && Number.isFinite(data.stamp)) window.lastStrike = data;
        if (Number.isFinite(data?.tongueHz) && Number.isFinite(data.stamp)) window.lastShape = data;
        return post.call(this, data, ...args);
      };
    }
    const source = new Blob([`registerProcessor("capture", class extends AudioWorkletProcessor {
      constructor() {
        super();
        this.batch = new Float32Array(2048);
        this.cursor = 0;
      }
      process(inputs) {
        const block = inputs[0][0];
        if (!block) return true;
        this.batch.set(block, this.cursor);
        this.cursor += block.length;
        if (this.cursor === this.batch.length) {
          this.port.postMessage(this.batch);
          this.cursor = 0;
        }
        return true;
      }
    })`], { type: "text/javascript" });
    const add = Worklet.prototype.addModule, connect = AudioNode.prototype.connect;
    Worklet.prototype.addModule = async function (...args) {
      await add.call(this, URL.createObjectURL(source));
      return add.apply(this, args);
    };
    AudioNode.prototype.connect = function (dest, ...args) {
      if (dest !== this.context.destination) return connect.call(this, dest, ...args);
      const tap = new AudioWorkletNode(this.context, "capture");
      window.testContext = this.context;
      tap.port.onmessage = ({ data }) => {
        if (capture.length < 150 && (capture.length || data.some(Boolean))) capture.push(data);
      };
      connect.call(tap, dest);
      return connect.call(this, tap);
    };
  });
  // Exercise the real Web MIDI subscription, decoder, gesture map and
  // audio paths without asking for a device on the machine running CI.
  await page.addInitScript((granted) => {
    const access = Object.assign(new EventTarget(), { inputs: new Map() });
    window.requests = 0;
    Object.defineProperty(navigator, "permissions", {
      configurable: true, value: { query: async () => ({ state: granted ? "granted" : "prompt" }) },
    });
    navigator.requestMIDIAccess = async ({ sysex }) => {
      if (sysex !== false) throw Error("Unexpected SysEx request");
      window.requests++;
      if (!granted && window.requests === 1) throw new Error("MIDI permission denied");
      return access;
    };
    window.plug = (id, name) => {
      const input = Object.assign(new EventTarget(), {
        id, name, state: "connected", connection: "closed",
        async open() { this.connection = "open"; return this; },
      });
      if (name) access.inputs.set(id, input);
      else access.inputs.delete(id);
      access.dispatchEvent(new Event("statechange"));
    };
    window.send = (id, bytes) => {
      const event = Object.assign(new Event("midimessage"), { data: Uint8Array.from(bytes) });
      access.inputs.get(id).dispatchEvent(event);
    };
    plug("a", "Reed keys");
  }, mode === "direct");
  const address = url || "http://127.0.0.1:" + server.address().port + "/oboe-live.html";
  await page.goto(address + "?audio=" + mode);
  await page.waitForSelector('#oboe[data-ready="instrument"]');
  const timing = await page.textContent("#timing");
  const transport = await page.locator("#engine").getAttribute("data-transport");
  console.log(engine, await page.textContent("#engine"), timing, transport);
  assert.equal(await page.evaluate(() => crossOriginIsolated), isolated);
  if (mode === "direct") assert.equal(transport, "direct");
  else if (!isolated || parseFloat(timing) > 2.67) assert.equal(transport, "port");
  else if (parseFloat(timing) < 2.67) assert.equal(transport, "shared");
  page.on("console", (m) => { if (m.text().startsWith("Audio buffer")) console.log(m.text()); });
  await page.evaluate(() => {
    const status = document.querySelector("#status");
    window.dry = 0;
    new MutationObserver(() => {
      if (status.textContent.startsWith("Audio buffer")) window.dry++;
      if (status.classList.contains("warn"))
        console.log(status.textContent, window.testContext?.currentTime, document.querySelector("#note").textContent,
          document.querySelector("#device").textContent, document.querySelector("#pa").textContent);
    }).observe(status, { childList: true });
  });
  assert((await page.textContent("#engine")).toLowerCase().startsWith(mode));
  for (const [id, value] of [
    ["room", "0"],
    ["level", "1"],
    ["vibrato", "0"],
  ])
    await page.locator("#" + id).fill(value);
  assert(await page.evaluate(() => window.speakersSilenced));
  const send = (...messages) => page.evaluate((list) => {
    for (const message of list) send("a", message);
  }, messages);
  const ready = (name) => page.waitForFunction((s) => document.querySelector("#ports").textContent.includes(s), name);
  if (mode === "direct") {
    await ready("Reed keys");
    await send([0x90, 69, 80]);
    assert(await page.isVisible("#enable"));
    assert.equal(await page.textContent("#note"), "—");
    await send([0x90, 69, 0]);
  } else assert.equal(await page.evaluate(() => requests), 0);
  await page.click("#demo");
  await page.waitForFunction(() => document.querySelector("#note").textContent === "A4");
  await page.waitForFunction(() => document.querySelector("#demo").textContent.includes("Hear"));
  const wasm = readFileSync(new URL("../src/oboeLive.wasm", import.meta.url));
  const api = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
  const voice = instrument(api);
  // G1. The cup and remote spatula rotate about different arms. Check
  // travel at the fingertip, including the middle of a partial stroke.
  const metal = new MeshStandardMaterial();
  const keys = keywork(new Group(), portLayout(voice.geometry.holes, [[0, 12], [648, 15]]), metal, metal);
  for (const i of [2, 20, 21]) {
    // The solver lifts a cup by half the hole's radius, never less than 1 mm.
    const mm = Math.max(1, 250 * voice.geometry.holes[i][1]);
    const { button, lift } = keys[i];
    const height = () => button.position.clone().applyQuaternion(button.parent.quaternion).y;
    const start = height();
    for (const fraction of [0.25, 0.5, 0.965, 1, 0]) {
      lift(fraction);
      assert(Math.abs(height() - start - mm * fraction) < 1e-8, "Spatula travel at hole " + (i + 1));
    }
  }
  voice.play({ demo: true, vibrato: 0 });
  const chunks = [];
  while (voice.active) chunks.push(voice.next().slice(0, 128));
  const wanted = Float32Array.from(chunks.flatMap((x) => Array.from(x)));
  await page.waitForFunction((n) => capture.length >= n, Math.ceil(wanted.length / 2048) + 1);
  const got = Float32Array.from(await page.evaluate(() => capture.flatMap((x) => Array.from(x))));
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
  if (mismatch >= 0) console.error("First mismatch", {
    offset, observed: got[offset + mismatch], expected: wanted[mismatch],
    nextMatch: got.indexOf(wanted[mismatch], offset + mismatch), status: await page.textContent("#status"),
  });
  assert.equal(mismatch, -1, "Rendered dry microphone mismatch at " + mismatch + " of " + wanted.length);
  console.log("Matched", wanted.length, "consecutive frames including releases, subnormals flushed", flushed);
  await page.click('[data-view="mouth"]');
  await page.click("#inside");
  assert.equal(await page.getAttribute("#inside", "aria-pressed"), "true");
  assert(await page.isEnabled("#replay"));
  const inspection = await page.locator("#position").evaluate((range) => {
    const steps = [];
    for (let i = 0; i <= +range.max; i++) {
      range.value = String(i);
      range.dispatchEvent(new Event("input"));
      steps.push(document.querySelector("#contact").textContent);
    }
    return steps;
  });
  const contact = inspection.findIndex((s) => /^Tip .* N · .* ms/.test(s));
  assert(contact >= 0 && inspection.slice(contact).some((s) => /^Tip .* mm · .* ms/.test(s)),
    "The mouth replay must include both touch and lift");
  // A slur changes fingers without a stroke. Inspect the same contact
  // on both cameras even if the last two captures differ.
  await page.locator("#position").evaluate((s, frame) => {
    s.value = String(frame);
    s.dispatchEvent(new Event("input"));
  }, contact);
  const atTip = await page.getAttribute("#position", "aria-valuetext");
  assert(atTip?.includes("tongue " + inspection[contact].split(" · ")[0].slice(4)));
  await page.click('[data-view="hands"]');
  await page.waitForSelector('#oboe[data-ready="hands"]');
  assert.equal(await page.getAttribute("#position", "aria-valuetext"), atTip);
  assert(atTip.endsWith((await page.textContent("#contact")).split(" · ").at(-1)));
  await page.click('[data-view="mouth"]');
  await page.waitForSelector('#oboe[data-ready="mouth"]');
  assert.equal(await page.textContent("#contact"), inspection[contact]);
  await page.click("#replay");
  assert.match(await page.textContent("#contact"), /Live/);
  await page.click('[data-view="chest"]');
  assert.match(await page.textContent("#contact"), /Right .* mL\nDiaphragm/);
  const full = "Left 1800 · Right 2200 mL";
  await page.keyboard.down("n");
  await page.waitForFunction(text => !document.querySelector("#contact").textContent.startsWith(text), full);
  await page.click("#inside");
  await page.waitForFunction(() =>
    /Muscles .* · Recoil .* kPa\nFlow [1-9]\d* mL\/s · Δp -?\d+ Pa/.test(document.querySelector("#contact").textContent));
  await page.click("#inside");
  await page.keyboard.up("n");
  await page.waitForFunction(text => document.querySelector("#contact").textContent.startsWith(text), full);
  // The whole player empties the same two lungs, and fills them again.
  await page.click('[data-view="whole"]');
  await page.waitForSelector('#oboe[data-ready="whole"]');
  await page.waitForFunction(() => /^Lungs 4000 mL\nLips \d\.\d\d · Keys \d+\.\d\d N$/.test(document.querySelector("#contact").textContent));
  await page.keyboard.down("n");
  // The refill follows the audio clock. After a short note it is over before a loaded machine draws it.
  await page.waitForFunction(() => /^Lungs 3[0-5]\d\d mL/.test(document.querySelector("#contact").textContent));
  await page.keyboard.up("n");
  await page.waitForFunction(() => /^Inhale /.test(document.querySelector("#contact").textContent));
  await page.waitForFunction(() => document.querySelector("#contact").textContent.startsWith("Lungs 4000 mL"));
  await page.click('[data-view="hands"]');
  for (const [key, digit, port] of [["z", "4", 15], ["z", "5", 17], ["e", "8", 3]]) {
    await page.selectOption("#digit", digit);
    await page.keyboard.down(key);
    await page.waitForFunction((hole) => {
      const [label, load] = document.querySelector("#contact").textContent.split("\n");
      return label === "Hole " + hole + " · Live" && parseFloat(load) > 0 &&
        parseFloat(load.split(" · ")[1]) > 0;
    }, port);
    await page.keyboard.up(key);
  }
  await page.selectOption("#digit", "9");
  await page.keyboard.down("z");
  const rest = () => page.locator("#contact").evaluate(el => {
    const [label, values] = el.textContent.split("\n");
    if (label !== "Rest · Live") throw Error(label);
    return values.slice(1).split(" · ").map(s => parseFloat(s));
  });
  await page.waitForFunction(() => document.querySelector("#contact").textContent.startsWith("Rest · Live"));
  await page.waitForTimeout(420);
  const [lowForce, lowDepth] = await rest();
  await page.keyboard.down("e");
  await page.keyboard.up("z");
  await page.waitForTimeout(420);
  const [highForce, highDepth] = await rest();
  await page.keyboard.up("e");
  assert(lowForce > highForce && highForce > 0 && lowDepth > highDepth && highDepth > 0,
    JSON.stringify({lowForce, highForce, lowDepth, highDepth}));
  await page.click("#replay");
  await page.waitForFunction(() => document.querySelector("#contact").textContent.startsWith("Rest · 1/18"));
  await page.click("#replay");
  await page.selectOption("#digit", "-1");
  await page.click('[data-view="instrument"]');
  assert.equal(api.oboe_block(1 << 23, 5000, 0.0003, 0, 0, 23, 0), 0);
  assert.equal(api.oboe_block(0, 5000, 0.0003, 0, 0, 1, 0.5), 0);
  // G3/G5. Split a tongue, lip bend, pad change and release across
  // unrelated render boundaries. Compare the entire microphone and
  // final probes. Removing a late contact must preserve the prefix.
  const oral = 119 + 9 * 5;
  function render(size, contact) {
    const p = instrument(api);
    p.play({ key: 9, stamp: 73000 });
    p.play({ lip: -0.6, travel: 0.5, stamp: 73793 });
    p.play({ key: 11, stamp: 75113 });
    if (contact) p.play({ key: 11, tongue: true, stamp: 76591 });
    p.play({ key: null }, 6809);
    const samples = new Float32Array(9977 + oral + 22);
    for (let i = 0; i < 9977; i += size) {
      const n = Math.min(size, 9977 - i);
      const packet = p.next(n);
      samples.set(packet.subarray(0, n), i);
      if (i + n === 9977) samples.set(packet.subarray(128), 9977);
    }
    return samples;
  }
  const timed = render(128, true);
  assert.deepEqual(timed, render(53, true));
  const plain = render(128, false);
  assert.deepEqual(timed.subarray(0, 3591), plain.subarray(0, 3591));
  assert(timed.some((x, i) => i >= 3591 && i < 6809 && x !== plain[i]));
  // G3/G5. Automatic strokes must equal the same finger held and
  // re-tongued by hand. 7 Hz has a fractional sample period. Release
  // on the fifth deadline so an extra contact cannot hide in the tail.
  function repeated(size, manual) {
    const p = instrument(api);
    p.play({ key: 9, articulation: "detached", tongueHz: manual ? 0 : 7 });
    const at = j => Math.round(j * 48000 / 7);
    if (manual) for (let j = 1; j < 5; j++) p.play({ key: 9, tongue: true }, at(j));
    p.play({ key: null }, at(5));
    const audio = new Float32Array(at(5) + 84 * 128);
    const forces = new Float32Array(5);
    for (let i = 0; i < audio.length; i += size) {
      const n = Math.min(size, audio.length - i);
      const packet = p.next(n);
      audio.set(packet.subarray(0, n), i);
      const j = Math.floor((i + n - 1) * 7 / 48000);
      if (j < 5) forces[j] = Math.max(forces[j], packet[128 + oral]);
    }
    assert(forces.every(force => force > 0.03), "Five distinct tongue contacts");
    assert(!p.active, "CC92 must stop at release");
    return audio;
  }
  assert.deepEqual(repeated(91, false), repeated(128, true));
  assert.equal(api.oboe_span(128, 129), 0);
  assert.equal(api.oboe_begin(0, 0, 0.0003, 0, 0, 23, 0, 0), 0);

  // G0. Prepare the airway before the first sound. A bad command
  // cannot change an established contact or move a sleeping tongue.
  assert.ok(api.oboe_init());
  assert.equal(api.oboe_posture(0.00095, 0.985, 0.02), 0);
  assert.ok(api.oboe_touch(0.5));
  assert.ok(api.oboe_breath(0));
  assert.equal(api.oboe_posture(-0.001, 0.985, 0.02), 0);
  assert.equal(api.oboe_posture(0.00095, 1.1, 0.02), 0);
  assert.equal(api.oboe_posture(0.00095, 0.985, NaN), 0);
  assert.ok(api.oboe_posture(0.00095, 0.985, 0.02));
  assert.ok(api.oboe_block(0, 0, 0.00032, 0, 0, 23, 0));
  assert.equal(api.oboe_posture(0.002, 1, 0), 0);

  // G3. Split an unchanged motor ramp halfway through. A
  // moving lip can lag its command by tens of micrometres. Resuming
  // from the displaced grip instead would change the air column.
  function pressureRamp(split) {
    assert.ok(api.oboe_init());
    assert.ok(api.oboe_touch(0.5));
    assert.ok(api.oboe_breath(0));
    assert.ok(api.oboe_posture(0.00095, 0.985, 0.02));
    const pads = 7602176, start = 2 ** -12, end = 3 * 2 ** -13;
    assert.ok(api.oboe_block(pads, 0, start, 0, 0.6, 23, 0));
    assert.ok(api.oboe_begin(pads, 6144, end, 0, 0, 23, 0, 128));
    assert.ok(api.oboe_span(0, 64));
    if (split) assert.ok(api.oboe_begin(pads, 6144, end, 0, 0, 23, 0, 64));
    const address = api.oboe_span(64, 128);
    assert.ok(address);
    const packets = [new Float32Array(api.memory.buffer, address, 128 + oral + 22).slice()];
    for (let i = 0; i < 8; i++) {
      const at = api.oboe_block(pads, 6144, end, 0, 0, 23, 0);
      assert.ok(at);
      packets.push(new Float32Array(api.memory.buffer, at, 128 + oral + 22).slice());
    }
    return packets;
  }
  assert.deepEqual(pressureRamp(true), pressureRamp(false));

  // A real key cancels the worker's unsent part of the demo. The
  // moving tongue, breath, future events and microphone must agree
  // with a player that never ran past the interruption.
  function interrupt(ahead) {
    const p = instrument(api);
    p.play({ demo: true, stamp: 31844 });
    for (let i = 0; i < 48; i++) p.next();
    p.play({ key: 7, stamp: 31844 + 48 * 128 + 51 });
    if (ahead) {
      const resume = p.checkpoint();
      for (let i = 0; i < 64; i++) p.next();
      resume();
    }
    p.play({ key: 4, stamp: 31844 + 48 * 128 + 91 });
    return Array.from({ length: 48 }, () => p.next().slice());
  }
  assert.deepEqual(interrupt(true), interrupt(false));
  // Keep the air during a slur. A light stroke, a detached attack and
  // the legato pedal must differ at the tongue itself. Listen for the
  // new note using the actual microphone below.
  const lung = (p) => p[128 + oral + 10] + p[128 + oral + 11];
  for (const articulation of ["natural", "slur", "portato", "detached"]) {
    const p = instrument(api);
    p.play({ key: 9, articulation, stamp: 24000 });
    function contact(count) {
      let highest = 0;
      for (let j = 0; j < count; j++) {
        const frame = p.next();
        const load = frame[128 + oral], gap = frame[128 + oral + 1];
        assert(load >= 0 && gap >= 0 && load * gap === 0);
        assert(frame[128 + oral + 4] > 0 && frame[128 + oral + 5] > 0);
        highest = Math.max(highest, load);
      }
      return highest;
    }
    assert(contact(55) > 0);
    assert.equal(api.oboe_breath(48000), 0, "Cannot inhale under pressure");
    assert.equal(api.oboe_recovery(), 0);
    p.play({ key: 12 });
    const brush = contact(32);
    if (articulation === "natural" || articulation === "slur") assert.equal(brush, 0);
    else assert(brush > 0);
    p.play({ key: 16, legato: true });
    assert.equal(contact(35), 0, "CC68 across registers");
    p.play({ key: 16, tongue: true });
    assert(contact(32) > 0, "A repeated fingering should sound again");
    p.play({ key: null, release: 22 });
    let reserve, n = 0;
    while (p.active && ++n <= 90) reserve = lung(p.next());
    assert(!p.active && reserve < 0.004);
    const restore = p.checkpoint();
    const rows = p.recovery();
    assert.equal(rows.length, 200 * 7);
    assert(rows[5] > 0 && rows[6] > 0);
    assert(Math.abs(rows.at(-7) + rows.at(-6) - 0.004) < 1e-9);
    // Looking ahead through a long pause must not spend the whole
    // breath if the next MIDI gesture interrupts after just 1 ms.
    const resume = () => {
      p.play({ key: 7, stamp: 24000 + (154 + n) * 128 + 48 });
      return p.next().slice();
    };
    const observed = resume();
    assert(lung(observed) > reserve && lung(observed) < 0.004);
    restore();
    assert.deepEqual(resume(), observed);
    restore();
    // Spend a real second at rest on the event clock. The midpoint of
    // the last substep need not be exactly zero in double precision.
    p.play({ key: 7, stamp: 24000 + (154 + n) * 128 + 48000 });
    const back = lung(p.next());
    assert(back > reserve && back <= 0.004001, "Restore only the air spent");
  }
  // Check the measured register for each key on a fresh attack.
  for (let key = 0; key < 25; key++) {
    const player = instrument(api),
      sustain = new Float32Array(4096);
    player.play({ key, vibrato: 0 });
    for (let j = 0; j < 110; j++) {
      const row = player.next();
      if (j >= 78) sustain.set(row.subarray(0, 128), 128 * (j - 78));
      if (j === 109 && (key === 0 || key === 16)) {
        const r = row.subarray(128);
        const force = (i) => r[119 + 5 * i + 2];
        if (key === 0) {
          // Every hole shut down to the bell, whose three vents stand open.
          for (let i = 0; i < 6; i++) assert(force(i) > 0);
          for (let i = 0; i < 23; i++) assert.equal(r[5 + i], Number(i > 19));
        } else {
          assert(force(6) === 0 && force(7) === 0 && force(8) > 0);
          assert(r[5+21] === 1 && r[5+20] === 1 && r[5+2] === 1);
        }
      }
    }
    const hz = frequency(sustain),
      cents = 1200 * Math.log2(hz / 440) - 100 * (key - 9);
    assert(Math.abs(cents) < 60, "Key " + (key + 60) + " sounded at " + hz + " Hz");
  }
  // G3. The vibrato at its usual depth used to move a held note by 0 to 2 cents.
  // It must be heard as pitch, and not as a swell and fade.
  for (const key of [4, 8, 13, 21, 24]) {
    const player = instrument(api), sound = new Float32Array(560 * 128), pitch = [], level = [];
    player.play({ key, breath: 1, vibrato: 0.45 });
    for (let j = 0; j < 560; j++) sound.set(player.next().subarray(0, 128), 128 * j);
    const f = 440 * 2 ** ((key - 9) / 12);
    let last;
    // Phase of the fundamental every 10 ms over the last three swings, 0.6 s.
    for (let at = sound.length - 30720; at + 1920 <= sound.length; at += 480) {
      let re = 0, im = 0, power = 0;
      for (let i = 0; i < 1920; i++) {
        const x = sound[at + i] * (1 - Math.cos(2 * Math.PI * i / 1920)), a = 2 * Math.PI * f * (at + i) / 48000;
        re += x * Math.cos(a);
        im -= x * Math.sin(a);
        power += x * x;
      }
      const phase = Math.atan2(im, re);
      if (last !== undefined) pitch.push(1200 * Math.log2(1 + Math.asin(Math.sin(phase - last)) * 100 / (2 * Math.PI * f)));
      level.push(10 * Math.log10(power));
      last = phase;
    }
    const span = (x) => Math.max(...x) - Math.min(...x);
    assert(span(pitch) > 4 && span(level) < 6, "Vibrato on MIDI " + (key + 60) + " moves the pitch by "
      + span(pitch).toFixed(1) + " cents and the level by " + span(level).toFixed(1) + " dB");
  }
  // G3. The same swing threw a held low C up to its octave and back.
  for (const breath of [0.65, 1]) {
    const player = instrument(api), sound = new Float32Array(720 * 128);
    player.play({ key: 0, breath, vibrato: 1 });
    for (let j = 0; j < 720; j++) sound.set(player.next().subarray(0, 128), 128 * j);
    for (let at = 280 * 128; at + 2048 <= sound.length; at += 960) {
      const hz = frequency(sound.subarray(at, at + 2048), { liveMic: true });
      assert(hz > 250 && hz < 285, "Low C with vibrato at breath " + breath + " sounded at " + hz + " Hz");
    }
  }
  // G3. On a slit a little too wide the reed only trembles and the note goes hollow. A flat 4 stood
  // 14 dB under the G beside it at the same soft breath.
  const steady = (key) => {
    const player = instrument(api);
    let power = 0;
    player.play({ key, breath: 0.6, vibrato: 0 });
    for (let j = 0; j < 300; j++) {
      const sound = player.next().subarray(0, 128);
      if (j >= 220) for (const x of sound) power += x * x;
    }
    return 10 * Math.log10(power);
  };
  const held = [7, 8, 9, 10, 11].map(steady);
  assert(Math.max(...held) - Math.min(...held) < 8, "G 4 to B 4 on one soft breath, dB: " + held.map((v) => v.toFixed(1)));
  // G3. Held on the breath that starts them, D 4 to F sharp 4 stood 9 dB over those five.
  const long = [2, 3, 4, 5, 6].map(steady), mean = (x) => x.reduce((a, b) => a + b) / x.length;
  assert(mean(long) - mean(held) < 5, "D 4 to F sharp 4 on the same breath, dB: " + long.map((v) => v.toFixed(1)));
  // G3. C sharp 4 stood 10 dB over those five on the breath that starts it.
  const sharp = steady(1) - mean(long);
  assert(sharp < 8, "C sharp 4 over D 4 to F sharp 4 on the same breath: " + sharp.toFixed(1) + " dB");
  // G3. With the breath let down sooner, the third of three soft C sharps stayed up its octave until 490 ms. It comes down by 250.
  {
    const player = instrument(api), sound = new Float32Array(338 * 128);
    for (const blocks of [200, 200, 338]) {
      player.play({ key: 1, breath: 0.45, vibrato: 0.45, tongue: true });
      for (let j = 0; j < blocks; j++) sound.set(player.next().subarray(0, 128), 128 * j);
    }
    for (let at = 12000; at + 2048 <= sound.length; at += 512) {
      const hz = frequency(sound.subarray(at, at + 2048), { liveMic: true });
      assert(hz > 265 && hz < 300, "The third C sharp 4 sounded at " + hz + " Hz, " + Math.round(at / 48) + " ms in");
    }
  }
  // G3. Let down too far, the same notes fall out of their register under a full vibrato.
  for (const key of [2, 4, 5]) {
    const player = instrument(api), sound = new Float32Array(600 * 128);
    player.play({ key, breath: 0.35, vibrato: 1 });
    for (let j = 0; j < 600; j++) sound.set(player.next().subarray(0, 128), 128 * j);
    for (let at = 280 * 128; at + 2048 <= sound.length; at += 3080) {
      const hz = frequency(sound.subarray(at, at + 2048), { liveMic: true });
      assert(hz && Math.abs(1200 * Math.log2(hz / 440) - 100 * (key - 9)) < 110,
        "MIDI " + (key + 60) + " with vibrato on a soft breath sounded at " + hz + " Hz");
    }
  }
  // G3. A hard strike plus pressure used to launch low C and E-flat
  // into other bore modes. Check the quiet end on the same fingerings.
  const controls = { breath: 1, vibrato: 0, attack: 64 / 127, bend: 0, lip: 0 };
  // A steady pitch alone missed octave starts after an earlier note.
  // Rearticulate without unloading the hand, or descend on moving air.
  for (const [from, to, velocity] of [[1, 1, 127], [4, 4, 1], [7, 4, 1], [9, 5, 64], [21, 9, 127]]) {
    const p = instrument(api);
    const play = (key) => p.play(oboeGesture(key, { ...controls, vibrato: 0.45 }, {
      velocity: velocity / 127, pressure: 0, bend: 0, timbre: 0, expression: 1, modulation: 0, soft: 0,
    }));
    play(from);
    for (let i = 0; i < 118; i++) p.next();
    play(to);
    const audio = new Float32Array(118 * 128);
    let stroke = 0, pressureChange = 0;
    for (let i = 0; i < 118; i++) {
      const row = p.next();
      audio.set(row.subarray(0, 128), i * 128);
      const mouth = row.subarray(128 + oral);
      if (i < 18) stroke = Math.max(stroke, mouth[0]);
      pressureChange = Math.max(pressureChange, Math.abs(mouth[21]));
      if (i === 117) {
        assert.equal(mouth.length, 22);
        assert(mouth[18] > 0 && mouth[19] > 0 && mouth[20] > 0, "Cheek, flow and recoil");
        assert.equal(mouth[0], 0, "Tongue must lift");
      }
    }
    assert(stroke > 0 && pressureChange > 0,
      `MIDI ${60 + from} to ${60 + to} at velocity ${velocity}, tongue ${stroke} N, load ${pressureChange} Pa`);
    for (const at of [47, 116]) {
      const hz = frequency(audio.subarray(128 * (at - 32), 128 * at), { liveMic: true });
      const cents = 1200 * Math.log2(hz / 440) - 100 * (to - 9);
      assert(Math.abs(cents) < 60, `MIDI ${60 + from} to ${60 + to} at block ${at} sounded at ${hz} Hz`);
    }
  }
  // G3. The softest rapid taps on the long column used to jump an
  // octave or leave the forked A flat. Listen after every release.
  for (const key of [0, 1, 4, 6, 9]) {
    const p = instrument(api);
    p.play({ ...oboeGesture(key, { ...controls, attack: 1 / 127, vibrato: 0.55, repeats: 1 }),
      articulation: "detached" });
    const audio = new Float32Array(4 * 48000 / 9);
    for (let i = 0; i < audio.length; i += 128) {
      const n = Math.min(128, audio.length - i);
      audio.set(p.next(n).subarray(0, n), i);
    }
    for (let j = 1; j <= 4; j++) {
      const end = Math.floor(j * 48000 / 9);
      const hz = frequency(audio.subarray(end - 3072, end), { liveMic: true });
      assert(hz && Math.abs(1200 * Math.log2(hz / 440) - 100 * (key - 9)) < 60,
        `Soft attack ${j} on MIDI ${key + 60} sounded at ${hz} Hz`);
    }
  }
  // G3. The second mode can persist well after the low B key closes.
  // Descend on the moving air, including a quiet attack from B4.
  for (const [from, velocity] of [[11, 1], [6, 64], [22, 64]]) {
    const p = instrument(api);
    const play = (key) => p.play({
      ...oboeGesture(key, { ...controls, vibrato: 0.45 }, {
        velocity: velocity / 127, pressure: 0, bend: 0, timbre: 0, expression: 1, modulation: 0, soft: 0,
      }),
      articulation: "slur",
    });
    play(from);
    for (let i = 0; i < 89; i++) p.next();
    play(0);
    const low = new Float32Array(4096);
    for (let i = 0; i < 130; i++) {
      const frame = p.next();
      assert.equal(frame[128 + oral], 0, "Tongue touched during the slur");
      if (i >= 98) low.set(frame.subarray(0, 128), (i - 98) * 128);
    }
    const hz = frequency(low, { liveMic: true });
    assert(Math.abs(1200 * Math.log2(hz / 440) + 900) < 50,
      "MIDI " + (from + 60) + " down to C4 sounded at " + hz + " Hz");
  }
  // G3. Slurred down from the second octave the long tube used to stay
  // there: 44 of 130 such falls ended an octave up, the D nearly always.
  // These six did. 4 of the 130 still do, so this list is no survey.
  for (const [from, to, breath] of [[20, 0, 0.65], [17, 1, 0.65], [23, 1, 0.4], [15, 2, 0.4], [18, 2, 0.65], [19, 3, 0.4]]) {
    const p = instrument(api);
    p.play({ key: from, breath, vibrato: 0 });
    for (let i = 0; i < 83; i++) p.next();
    p.play({ key: to, legato: true });
    const low = new Float32Array(30 * 128);
    for (let i = 0; i < 112; i++) {
      const frame = p.next();
      if (i >= 82) low.set(frame.subarray(0, 128), (i - 82) * 128);
    }
    const hz = frequency(low, { liveMic: true });
    assert(hz && Math.abs(1200 * Math.log2(hz / 440) - 100 * (to - 9)) < 60,
      `MIDI ${from + 60} slurred down to ${to + 60} at breath ${breath} sounded at ${hz} Hz`);
  }
  // G3. Tongued, F4 used to stand 70 cents under its pitch for 170 ms, all of a quick note. Read 101 to 165 ms in.
  for (const from of [null, 5, 9, 14]) {
    const p = instrument(api);
    if (from !== null) p.play({ key: from, breath: 0.8, vibrato: 0 });
    for (let i = 0; i < 60; i++) p.next();
    p.play({ key: 5, breath: 0.8, vibrato: 0, tongue: true });
    const early = new Float32Array(24 * 128);
    for (let i = 0; i < 62; i++) {
      const frame = p.next();
      if (i >= 38) early.set(frame.subarray(0, 128), (i - 38) * 128);
    }
    // Held, this F4 stands 20 cents over A 440's. The flat start read 43 under it here.
    const hz = frequency(early, { liveMic: true }), cents = 1200 * Math.log2(hz / 440) + 400;
    assert(hz && cents > -15 && cents < 50,
      `A quick F4 tongued ${from === null ? "from silence" : "after MIDI " + (from + 60)} sounded at ${hz} Hz`);
  }
  // G3. Held notes against the page's own scale, A at 445.6 Hz. Without the shading fingers B 4 and C 5 stood up to 19 cents
  // over it, and the G 5 up to 14 under.
  for (const key of [11, 12, 19]) for (const breath of [0.6, 0.9]) {
    const p = instrument(api), held = new Float32Array(4096);
    p.play({ key, breath, vibrato: 0 });
    for (let i = 0; i < 150; i++) {
      const frame = p.next();
      if (i >= 118) held.set(frame.subarray(0, 128), (i - 118) * 128);
    }
    const hz = frequency(held, { liveMic: true }), cents = 1200 * Math.log2(hz / 445.6) - 100 * (key - 9);
    assert(hz && Math.abs(cents) < 15, `MIDI ${key + 60} held at breath ${breath} stands ${cents.toFixed(0)} cents off`);
  }
  // G3. A breath controller swells a note up from nothing, or lets it fade and come back. These ended an octave up.
  for (const [key, from, to] of [[2, 0.03, 0.8], [3, 0.03, 0.8], [5, 0.03, 0.8], [6, 0.03, 0.8],
    [2, 0.8, 0.2], [5, 0.8, 0.2], [6, 0.8, 0.2]]) {
    const p = instrument(api), last = new Float32Array(4096);
    p.play({ key, breath: from, vibrato: 0 });
    for (let i = 0; i < 420; i++) {
      // Up in 300 ms; or down in 300 ms, 400 ms there, and up again.
      const u = from < to ? Math.min(1, i / 112) : i < 112 ? i / 112 : Math.max(0, Math.min(1, (375 - i) / 112));
      if (i % 3 === 0) p.play({ breath: from + (to - from) * u });
      const frame = p.next();
      if (i >= 388) last.set(frame.subarray(0, 128), (i - 388) * 128);
    }
    const hz = frequency(last, { liveMic: true });
    assert(hz && Math.abs(1200 * Math.log2(hz / 440) - 100 * (key - 9)) < 60,
      `MIDI ${key + 60} with the breath moving from ${from} to ${to} ended at ${hz} Hz`);
  }
  // G3. Slurred down from A flat to B on a middling breath, the long tube stood an octave up for 200 ms and more.
  for (const [from, to, breath] of [[8, 5, 0.5], [10, 5, 0.5], [11, 5, 0.5], [9, 5, 0.6], [11, 2, 0.7]]) {
    const p = instrument(api), early = new Float32Array(4096);
    p.play({ key: from, breath, vibrato: 0 });
    for (let i = 0; i < 130; i++) p.next();
    p.play({ key: to, legato: true });
    for (let i = 0; i < 95; i++) {
      const frame = p.next();
      if (i >= 63) early.set(frame.subarray(0, 128), (i - 63) * 128);
    }
    const hz = frequency(early, { liveMic: true });
    assert(hz && Math.abs(1200 * Math.log2(hz / 440) - 100 * (to - 9)) < 60,
      `MIDI ${from + 60} slurred to ${to + 60} at breath ${breath} sounded at ${hz} Hz`);
  }
  // G3. After these slurs the long tube stood an octave up, or hollow, for 200 to 500 ms. 150 ms in, partials 1 and 3
  // now stand over the second as they do in the held note.
  for (const [from, to, breath] of [[19, 5, 0.7], [11, 3, 0.55], [2, 6, 0.7]]) {
    const play = (...notes) => {
      const p = instrument(api), sound = new Float32Array(300 * 128);
      p.play({ breath, vibrato: 0, articulation: "slur" });
      for (const [key, blocks] of notes) {
        p.play({ key });
        for (let i = 0; i < blocks; i++) sound.set(p.next().subarray(0, 128), i * 128);
      }
      return sound;
    };
    const held = play([to, 300]), hz = frequency(held.subarray(held.length - 4096), { liveMic: true });
    const odd = (sound, at) => {
      const [first, second, third] = [1, 2, 3].map((k) => {
        let a = 0, b = 0;
        for (let i = 0; i < 2048; i++) {
          const x = sound[at + i] * (1 - Math.cos(2 * Math.PI * i / 2048)), turn = 2 * Math.PI * k * hz * i / 48000;
          a += x * Math.cos(turn);
          b += x * Math.sin(turn);
        }
        return a * a + b * b;
      });
      return 10 * Math.log10((first + third) / second);
    };
    const settled = odd(held, held.length - 2048), early = odd(play([from, 244], [to, 73]), 150 * 48);
    assert(early > settled - 7, `MIDI ${from + 60} to ${to + 60} at breath ${breath}: partials 1 and 3 stand ${
      early.toFixed(1)} dB over the second after 150 ms, ${settled.toFixed(1)} dB held`);
  }
  // G3. A key let go ends the note on the breath: 10 dB down after 80 to 190 ms, silent soon after, and in tune on the way.
  // It used to stop within 30 ms. A louder note takes longer. In the detached style the tongue still stops it at once.
  for (const key of [2, 7, 12, 19]) {
    const fall = (breath, articulation) => {
      const p = instrument(api), sound = new Float32Array(300 * 128);
      p.play({ key, breath, vibrato: 0, articulation });
      for (let i = 0; i < 300; i++) {
        if (i === 150) p.play({ key: null });
        sound.set(p.next().subarray(0, 128), i * 128);
      }
      const level = (ms) => {
        const at = 150 * 128 + ms * 48;
        return 10 * Math.log10(sound.subarray(at, at + 480).reduce((sum, x) => sum + x * x, 1e-12));
      };
      const held = level(-10);
      let down = 0;
      while (down < 400 && level(down) > held - 10) down += 10;
      return { down, silent: level(down + 100) - held, hz: frequency(sound.subarray(153 * 128, 153 * 128 + 4096), { liveMic: true }) };
    };
    const loud = fall(0.95), soft = fall(0.5), short = fall(0.95, "detached");
    for (const note of [loud, soft]) {
      assert(note.down >= 80 && note.down <= 190 && note.silent < -30, `MIDI ${key + 60} let go is 10 dB down after ${note.down} ms`);
      assert(note.hz && Math.abs(1200 * Math.log2(note.hz / 445.6) - 100 * (key - 9)) < 30, `MIDI ${key + 60} let go sinks to ${note.hz} Hz`);
    }
    assert(loud.down > soft.down, "A louder note takes longer to die away");
    assert(short.down <= 40, "The tongue stops a detached note at once");
  }
  // G3. A low key struck again while its note still fades used to answer an octave up for 70 to 140 ms.
  for (const [key, breath] of [[3, 0.9], [5, 0.9], [7, 0.55], [8, 0.55]]) {
    const p = instrument(api), early = new Float32Array(15 * 128);
    p.play({ key, breath, vibrato: 0 });
    for (let i = 0; i < 100; i++) p.next();
    p.play({ key: null });
    for (let i = 0; i < 34; i++) p.next();
    p.play({ key });
    for (let i = 0; i < 45; i++) {
      const frame = p.next();
      if (i >= 30) early.set(frame.subarray(0, 128), (i - 30) * 128);
    }
    const hz = frequency(early, { liveMic: true });
    assert(hz && Math.abs(1200 * Math.log2(hz / 440) - 100 * (key - 9)) < 60,
      `MIDI ${key + 60} struck again at breath ${breath} sounded at ${hz} Hz`);
  }
  for (const key of [0, 3, 4, 5, 7, 9]) for (const hard of [true, false]) {
    const player = instrument(api);
    player.play(oboeGesture(key, controls, {
      velocity: hard ? 1 : 1 / 127, pressure: Number(hard), bend: 0, timbre: 0,
      expression: 1, modulation: 0, soft: Number(!hard),
    }));
    const sustain = new Float32Array(4096);
    for (let j = 0; j < 154; j++) {
      const row = player.next();
      if (j >= 122) sustain.set(row.subarray(0, 128), (j - 122) * 128);
    }
    const hz = frequency(sustain);
    assert(Math.abs(1200 * Math.log2(hz / 440) - 100 * (key - 9)) < 60,
      "MIDI " + (key + 60) + (hard ? " under pressure" : " with soft pedal") + " sounded at " + hz + " Hz");
    if (key === 0) {
      // A faint fundamental below a whistling third harmonic can
      // still give the pitch tracker the correct repetition period.
      const amplitude = (f) => {
        let re = 0, im = 0;
        for (let i = 0; i < sustain.length; i++) {
          const a = 2 * Math.PI * f * i / 48000;
          const x = sustain[i] * (1 - Math.cos(2 * Math.PI * i / sustain.length));
          re += x * Math.cos(a);
          im += x * Math.sin(a);
        }
        return Math.hypot(re, im);
      };
      assert(4 * amplitude(hz) > amplitude(3 * hz), "Low C buried under the third harmonic");
    }
  }
  const note = () => page.textContent("#note");
  await page.keyboard.down("n");
  if (mode === "buffered") {
    assert.equal(await page.evaluate(() => requests), 0, "An ordinary key asked for MIDI permission");
    await page.click("#midi");
    await ready("denied");
    assert.equal(await note(), "A4");
    await page.click("#midi");
  }
  await ready("Reed keys");
  assert.equal(await page.evaluate(() => requests), mode === "direct" ? 1 : 2);
  await page.keyboard.down("q");
  assert.equal(await note(), "C5");
  await page.keyboard.up("q");
  assert.equal(await note(), "A4");
  await page.keyboard.press("Space");
  await page.keyboard.up("n");
  assert.equal(await note(), "—");
  // A single air column follows the newest finger. Real controller
  // bytes reach the same microphone through both audio routes.
  await send([0x90, 59, 127]);
  assert.match(await page.textContent("#device"), /outside/);
  assert.equal(await note(), "—");
  const pressure = (s) => page.waitForFunction((s) => document.querySelector("#pa").textContent === s, s);
  await send([0x90, 69, 64]);
  assert.equal(await note(), "A4");
  assert.match(await page.textContent("#device"), /Reed keys · Ch 1/);
  await pressure("6.25 kPa");
  await send([0xd0, 127]);
  await pressure("6.53 kPa");
  await send([0xa0, 69, 0]);
  await pressure("6.25 kPa");
  await send([0xb0, 67, 127]);
  await pressure("5.81 kPa");
  await send([0xb0, 67, 0], [0xb0, 11, 16], [0xb0, 43, 127]);
  await pressure("2.94 kPa");
  await send([0xb0, 11, 127], [0xb0, 43, 127]);
  await pressure("6.25 kPa");
  await send([0xe0, 0, 96]); // Half wheel, +/-2 on the manager.
  assert.equal(await note(), "A♯4");
  await send([0xb0, 101, 0], [0xb0, 100, 0], [0xb0, 6, 6]);
  assert.equal(await note(), "C5");
  // MPE sends a note's pressure ahead of it. Then +12 semitones.
  await send([0xb0, 121, 0], [0xd1, 0], [0x91, 72, 64], [0xe1, 0, 80]);
  assert.equal(await note(), "C6");
  await send([0xb0, 123, 0]);
  assert.equal(await note(), "C6", "All Notes Off crossed a channel");
  await send([0xb1, 64, 127], [0x81, 72, 94]);
  assert.equal(await note(), "C6");
  await send([0xb1, 120, 0]);
  assert.equal(await note(), "—");
  await send([0x90, 62, 45], [0xb0, 66, 127], [0x90, 64, 72], [0x90, 62, 0], [0x80, 64, 42]);
  assert.equal(await note(), "D4");
  await send([0xb0, 66, 0]);
  assert.equal(await note(), "—");
  await page.click('[data-stroke="detached"]');
  await send([0x90, 69, 64], [0xb0, 68, 127], [0x90, 76, 80]);
  assert.equal(await note(), "E5");
  assert(await page.evaluate(() => lastStrike.key === 16 && lastStrike.legato === true));
  await page.click("#tongue");
  assert(await page.evaluate(() => lastStrike.tongue === true));
  await send([0xb0, 68, 0], [0x80, 76, 50]);
  assert(await page.evaluate(() => lastStrike.key === 9 && !lastStrike.legato));
  await send([0x80, 69, 50]);
  await page.click('[data-stroke="portato"]');
  assert.equal(await page.getAttribute('[data-stroke="portato"]', "aria-pressed"), "true");
  await page.click('[data-stroke="natural"]');
  await page.evaluate(() => plug("b", "Breath box"));
  await ready("Breath box");
  await page.evaluate(() => send("b", [0xbf, 92, 127]));
  await send([0x90, 69, 64]);
  assert.equal(await page.evaluate(() => lastStrike.tongueHz), 9);
  assert.equal(await page.textContent("#repeatRate"), "9.0/s");
  await page.locator("#repeats").fill("64");
  await page.evaluate(() => send("b", [0xbf, 121, 0]));
  assert.equal(await page.textContent("#repeatRate"), "5.5/s");
  assert(await page.evaluate(() => !("key" in lastShape) && lastShape.tongueHz > 5));
  await page.locator("#repeats").fill("0");
  assert.equal(await page.evaluate(() => lastShape.tongueHz), 0);
  await page.evaluate(() => send("b", [0xb0, 2, 0]));
  await pressure("0.00 kPa");
  await page.evaluate(() => send("b", [0xb0, 2, 64]));
  await pressure("5.85 kPa");
  await page.keyboard.down("q");
  await page.evaluate(() => send("b", [0xb0, 2, 0]));
  await pressure("0.00 kPa");
  assert.equal(await note(), "C5");
  await page.evaluate(() => send("b", [0xbf, 92, 127]));
  await page.keyboard.up("q");
  assert.equal(await page.textContent("#repeatRate"), "9.0/s");
  await page.evaluate(() => plug("b"));
  await pressure("6.25 kPa");
  assert.equal(await page.textContent("#repeatRate"), "Off");
  await page.keyboard.down("q");
  await send([0x90, 69, 100], [0xb0, 64, 127], [0x80, 69, 90]);
  assert.equal(await note(), "A4");
  await page.evaluate(() => plug("a"));
  assert.equal(await note(), "C5", "Disconnect lost the typed key");
  await page.keyboard.up("q");
  await page.evaluate(() => plug("a", "New input"));
  await ready("New input");
  await send([0x9f, 84, 80]);
  assert.equal(await note(), "C6");
  await page.evaluate(() => plug("a", "Replacement"));
  await ready("Replacement");
  assert.equal(await note(), "—", "Reusing a port ID kept an old note");
  await send([0x9f, 84, 80]);
  assert.equal(await note(), "C6");
  await page.keyboard.press("Escape");
  assert.equal(await note(), "—");
  await send([0xbf, 1, 90]);
  assert.equal(await note(), "—");
  // Stopping ends the notes. A pedal still held down stays held.
  await send([0xb0, 67, 127], [0x90, 69, 64]);
  await pressure("5.81 kPa");
  await page.keyboard.press("Escape");
  assert.equal(await note(), "—");
  await send([0x90, 69, 64]);
  await pressure("5.81 kPa");
  await send([0x80, 69, 0], [0xb0, 67, 0]);
  assert.equal(await note(), "—");
  // A Mac reports no key coming up while Command is down.
  await page.keyboard.down("n");
  assert.equal(await note(), "A4");
  await page.keyboard.down("Meta");
  assert.equal(await note(), "—", "Command left a note sounding");
  await page.keyboard.up("Meta");
  await page.keyboard.up("n");
  // The sound taken away, a refused return, then the next key.
  await page.evaluate(() => testContext.suspend());
  await page.waitForFunction(() => document.querySelector("#status").textContent.startsWith("Audio paused"));
  assert(await page.isVisible("#enable"));
  await page.evaluate(() => { testContext.resume = () => Promise.reject(Error("Not now")); });
  await page.keyboard.press("n");
  await page.waitForTimeout(100);
  assert.match(await page.textContent("#status"), /^Audio paused/);
  assert(await page.isHidden("#retry"));
  await page.evaluate(() => { delete testContext.resume; });
  await page.keyboard.press("n");
  await page.waitForFunction(() => document.querySelector("#status").textContent === "Live · 48 kHz");
  console.log("PASS MIDI connection, MPE, RPN, note ownership, pedals, measured breath and hotplug");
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
  assert.equal(await page.evaluate(() => dry), 0, "The audio buffer ran dry");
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
