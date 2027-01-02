// node tests/trombone-play.mjs URL PACKED_TAKES [webkit] [port]
// Exercise the production page. Only the attached MIDI devices are virtual.
// Read the actual pre-room AudioWorklet stream independently of page paints.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { silenceSpeakers } from "./silent-speakers.mjs";
import { BATCH, LIVE_SCALE_PA, Performance, READINGS, liveCard } from "../src/trombone/perform.ts";
import { regular } from "../src/trombone/improvise.ts";
import { readScore } from "../src/trombone/score.ts";
import { performance as recital } from "../src/trombone/player.ts";
import { RATE } from "../src/trombone/solver.ts";
import { RingReader, RingWriter, ringMemory } from "../src/live/ring.ts";

const [url, takes, engine = "chromium", mode = "shared"] = process.argv.slice(2);
const file = name => readFileSync(join(takes, name));
const book = JSON.parse(file("book.json"));
const horn = JSON.parse(file(book.horn));
const wasm = new WebAssembly.Module(file(book.engine));
const band = liveCard(file(book.takes.brass.card).toString(), 1);
// A nasal recovery and a late intake at the lips must leave silence
// between them. Both must finish before the next attack.
function score(draws) {
  return readScore("events\n1\t1\tA\t0.3:A3 0.8:-mp/" + draws + " 3.1:C4 3.6:-p",
    "phrases\nA\tBreaths\tp\tmf\tp\t.5\tdraw twice");
}
assert.throws(() => score("n1.1-1.6/1.3-1.7"), /intake interval/);
assert.throws(() => score("2.8-3.08"), /onset/);
const part = recital(score("n1.1-1.6/2.7-3.0"), horn.metals.brass.load);
function preparation(time) {
  part.write(time, 48, part.row);
  return [part.row[1] < 0, part.row[3] > 0];
}
assert.deepEqual(preparation(1.35), [true, true]);
assert.deepEqual(preparation(2), [false, false]);
assert.deepEqual(preparation(2.85), [true, false]);
assert.deepEqual(preparation(3.06), [false, false]);

function play(blocks) {
  const voice = new Performance(wasm, band, LIVE_SCALE_PA, horn.metals.brass.load, packet => {
    // Like the actual worker, relinquish each completed display block.
    structuredClone(packet, { transfer: [packet.tip.buffer, packet.body.buffer, packet.field.buffer] });
  });
  const observe = voice.player.observe.bind(voice.player);
  voice.player.observe = (at, full) => {
    assert.ok(Number.isFinite(full), "lost the end-of-block lung reading at " + at);
    observe(at, full);
  };
  // Same rested opening as the browser. Two non-aligned events after
  // the comparison interval exercise the exact input clock as well.
  const start = 33 * BATCH;
  voice.pull(new Float32Array(start));
  const finger = note => ({ press: { note, touch: regular }, joined: false });
  voice.order(start, finger(57));
  voice.order(start + 25001, finger(62));
  voice.order(start + 34583, { lift: .5 });
  const audio = new Float32Array(RATE), inlet = new Float32Array(RATE);
  for (let n = 0, i = 0; n < RATE; i++) {
    const end = Math.min(RATE, n + blocks[i % blocks.length]);
    voice.pull(audio.subarray(n, end), inlet.subarray(n, end));
    n = end;
  }
  return [audio, inlet];
}
const pair = play([RATE]), [expected, breath] = pair;
assert.ok(breath.slice(0, 34583).every(x => x === 0));
assert.ok(breath.some(x => x > .001) && breath.some(x => x < -.001));
assert.deepEqual(play([0, 1, 83, 128]), pair);
// Exercise the existing single-source path too, across several wraps.
for (const channels of [1, 2]) {
  const memory = ringMemory(channels), send = new RingWriter(memory), receive = new RingReader(memory);
  const left = new Float32Array(128), right = channels === 2 ? new Float32Array(128) : undefined;
  send.hold(); send.play();
  for (let i = 0; i < RATE; i += 128) {
    const inputs = pair.map(x => x.subarray(i, i + 128));
    send.write(inputs[0], right && inputs[1]);
    receive.pull(left, i, right);
    assert.deepEqual(left, inputs[0]);
    if (right) assert.deepEqual(right, inputs[1]);
  }
  receive.pull(left, RATE, right);
  assert.ok(left.every(x => x === 0) && (!right || right.every(x => x === 0)));
}
const { chromium, webkit } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright-core");
const browser = engine === "webkit" ? await webkit.launch() : await chromium.launch({
  executablePath: process.env.CHROME, args: ["--mute-audio", "--renderer-process-limit=1"],
});
try {
  const page = await browser.newPage({
    userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)",
    viewport: engine === "webkit" ? { width: 390, height: 844 } : { width: 1380, height: 940 },
  });
  page.setDefaultTimeout(14000);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(({ port, granted, readings }) => {
    if (port) Object.defineProperty(globalThis, "crossOriginIsolated", { value: false });
    const access = Object.assign(new EventTarget(), { inputs: new Map() });
    Object.defineProperty(navigator, "permissions", { configurable: true,
      value: { query: async () => ({ state: granted ? "granted" : "prompt" }) } });
    window.requests = 0;
    Object.defineProperty(navigator, "requestMIDIAccess", { value: async ({ sysex }) => {
      if (sysex !== false) throw Error("No SysEx needed");
      if (++requests === 1 && !granted) throw Error("Permission denied");
      return access;
    } });
    window.attach = (id, on) => {
      if (on) access.inputs.set(id, Object.assign(new EventTarget(), {
        id, name: id, state: "connected", connection: "closed", async open() { this.connection = "open"; },
      }));
      else access.inputs.delete(id);
      access.dispatchEvent(new Event("statechange"));
    };
    window.emit = (id, data) => access.inputs.get(id).dispatchEvent(
      Object.assign(new Event("midimessage"), { data: Uint8Array.from(data) }));
    window.samples = [];
    window.inhaled = 0;
    window.flow = [];
    window.blade = [];
    window.moves = [];
    const post = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function(data, ...more) {
      if (data.command) moves.push(structuredClone(data.command));
      if (data.setup) {
        let last = 0, ready = false;
        const scale = 1e-6 * 48000 / data.setup.scale;
        this.addEventListener("message", ({ data: { packet: p, rest } }) => {
          if (rest !== undefined) ready = true;
          if (!p) return;
          // The warm-up picture isn't sent to the speaker. Seating
          // the fingers can generate a very small pressure pulse. Keep
          // its last flow as the initial state of the differentiator.
          if (!ready) { last = p.tip[p.tip.length - 9]; return; }
          for (let i = 0; i < p.tip.length && flow.length < 30000; i += 9) {
            const q = Math.fround((p.tip[i] - last) * scale);
            if (flow.length || Math.abs(q) >= 2 ** -126) flow.push(q);
            last = p.tip[i];
          }
          for (let i = 8; i < p.body.length; i += readings) blade.push(p.body[i]);
        });
      }
      return post.call(this, data, ...more);
    };
    const code = new Blob([`registerProcessor("read-duct", class extends AudioWorkletProcessor {
      process(input) {
        if (input[0][0]) this.port.postMessage(input[0]);
        return true;
      }
    })`], { type: "text/javascript" });
    const add = Worklet.prototype.addModule, tap = new WeakMap();
    Worklet.prototype.addModule = async function(...args) {
      if (!tap.has(this)) {
        const module = URL.createObjectURL(code);
        tap.set(this, add.call(this, module).finally(() => URL.revokeObjectURL(module)));
      }
      await tap.get(this);
      return add.apply(this, args);
    };
    const connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function(dest, ...args) {
      if (this instanceof AudioWorkletNode && dest instanceof GainNode) {
        const branch = new AudioWorkletNode(this.context, "read-duct");
        branch.port.onmessage = ({ data }) => {
          if (samples.length < 40000) for (const x of data[0]) if (samples.length || Math.abs(x) >= 2 ** -126) samples.push(x);
          if (data[1]) for (const x of data[1]) if (Math.abs(x) > .001) inhaled++;
        };
        connect.call(this, branch); connect.call(branch, this.context.destination);
        window.ctx = this.context;
      }
      return connect.call(this, dest, ...args);
    };
  }, { port: mode === "port", granted: engine !== "webkit", readings: READINGS });

  const wait = ms => page.waitForTimeout(ms);
  const tap = id => page.click("#" + id);
  const view = name => page.locator("#views button").filter({ hasText: name }).first().click();
  const enable = () => page.waitForSelector("#freeze:enabled");
  const down = k => page.keyboard.down(k), up = k => page.keyboard.up(k);
  const held = () => page.locator("#keyboard [aria-pressed=true]").evaluateAll(keys => keys.map(k => +k.dataset.midi));
  const midi = (data, id = "Keys") => page.evaluate(([id, data]) => emit(id, data), [id, data]);
  const tune = async f => {
    try {
      await page.waitForFunction(freq => Math.abs(parseFloat(document.querySelector("#tuner").textContent) - freq) < 3, f, { timeout: 4000 });
    } catch (e) {
      console.error("Expected", f, await page.evaluate(() => [moves.slice(-2), ...["held", "reach", "tuner", "load", "action"].map(id => document.getElementById(id).textContent)]));
      throw e;
    }
  };
  let resume;
  const start = new Promise(resolve => { resume = resolve; });
  await page.route("**/*.wasm", async route => { await start; await route.continue(); });
  await page.goto(url, { waitUntil: "domcontentloaded" });
  await page.waitForSelector("#horn[data-ready]");
  await tap("practice");
  await down("x"); await up("x"); await down("q"); await up("q");
  resume(); await enable();
  await wait(200);
  assert.equal(await page.evaluate(() => samples.length), 0, "a released startup tap sounded");
  await down("q"); await tune(220);
  await page.waitForFunction(() => samples.length >= 20000);
  const capture = await page.evaluate(() => samples.slice(0, 20000));
  assert.equal(await page.evaluate(() => inhaled), 0, "inlet must be silent on a first exhalation");
  const sent = await page.evaluate(() => flow.slice(0, 20000));
  const changed = capture.findIndex((q, i) => q !== sent[i]);
  assert.equal(changed, -1, `Audio thread changed frame ${changed} of ${sent.length}. ${await page.textContent("#load")}.`);
  const first = expected.findIndex(x => Math.abs(x) >= 2 ** -126);
  assert.ok(first >= 0);
  const delta = capture.map((q, i) => Math.abs(q - expected[first + i]));
  console.log("20,000 outlet samples", delta.filter(x => x > 1e-35).length, "different, peak", Math.max(...delta), await page.textContent("#load"));
  // Exact in the source engine. The JSC run also compares to the Node
  // (V8) run, allowing a difference of less than a third of a PCM16 step.
  assert.ok(Math.max(...delta) < (engine === "webkit" ? .00001 : 1e-35));
  await view("Player"); await view("Embouchure"); await view("Bore"); await view("Bell modes");
  await tune(220);
  await down("r"); await tune(294); await up("r"); await tune(220); await up("q");
  await page.waitForFunction(() => inhaled > 128);
  await page.locator('[data-midi="57"]').focus();
  await down("NumpadEnter"); await down("NumpadEnter"); await view("Slide");
  // A voice or switch activation has no pointer event. A held keyboard
  // key elsewhere must not swallow it. Its timer releases just that tap.
  await page.locator('[data-midi="62"]').evaluate(b => b.click());
  assert.deepEqual(await held(), [57, 62]);
  await wait(410);
  assert.deepEqual(await held(), [57]); await up("NumpadEnter"); assert.deepEqual(await held(), []);
  await tap("quiet"); await wait(220);
  await page.evaluate(() => { blade.length = 0; });
  await page.keyboard.press("q"); await wait(36); await down("q");
  await wait(435);
  const opens = await page.evaluate(() => blade.reduce((n, x, i) => n + (x > 2 && blade[i - 1] <= 2 ? 1 : 0), 0));
  assert.equal(opens, 2, "two taps of one key should release the tongue twice");
  await up("q");
  const pos = await page.locator('[data-midi="57"]').boundingBox();
  await page.mouse.move(pos.x + pos.width / 2, pos.y + pos.height - 8);
  await page.mouse.down(); assert.deepEqual(await held(), [57]);
  await page.keyboard.press("Escape");
  await page.mouse.move(pos.x + pos.width * 1.5, pos.y + pos.height - 8);
  await page.mouse.up(); assert.deepEqual(await held(), []);
  await tap("keep"); await tune(233);
  await view("Slide");
  const brace = page.locator("#brace");
  await brace.scrollIntoViewIfNeeded();
  const grip = await brace.boundingBox(), scene = await page.locator("#scene").boundingBox();
  const y = grip.y + grip.height / 2;
  await page.mouse.move(grip.x + grip.width / 2, y);
  await page.mouse.down();
  await page.mouse.move(scene.x + scene.width - 10, y, { steps: 9 });
  await page.mouse.up();
  assert.equal(await page.inputValue("#manual"), "605");
  assert.equal(await page.getAttribute("#auto", "aria-pressed"), "false");
  await tune(165);
  await tap("auto"); await tune(233);
  await page.locator("#manual").evaluate(el => { el.value = 590; el.dispatchEvent(new Event("input")); });
  await tune(166); await tap("freeze");
  const sample = () => page.locator("#history").evaluate(s => +s.value);
  const now = await sample(); await tap("earlier"); assert.equal(await sample(), now - 1);
  await tap("quiet"); await tap("freeze"); await tap("natural");

  await page.evaluate(() => { attach("Keys", true); attach("Breath", true); });
  if (engine === "webkit") {
    assert.equal(await page.evaluate(() => requests), 0);
    await tap("midi");
    await page.waitForSelector("#midi:text('Retry MIDI')");
    await tap("midi");
  }
  await page.waitForFunction(() => document.querySelector("#ports").textContent.includes("Breath"));
  await midi([0x90, 60, 95]); await tune(262);
  await midi([0xe0, 0, 0]); await tune(233);
  await midi([0xe0, 0, 64]); await tune(262);
  await midi([0xb0, 64, 127]); await midi([0x80, 60, 80]); assert.deepEqual(await held(), [60]);
  await midi([0xb0, 64, 0]); assert.deepEqual(await held(), []);
  await midi([0x91, 57, 75]); await midi([0x92, 62, 95]);
  await midi([0xb2, 123, 0]); assert.deepEqual(await held(), [57]);
  await midi([0xb1, 74, 112]); await midi([0xa1, 57, 97]); await midi([0xb0, 2, 95], "Breath");
  const e = await page.evaluate(() => moves.at(-1).change);
  assert.ok(e.timbre > .7 && e.pressure > .75 && e.breath > .7 && e.breath < .8);
  await page.evaluate(() => attach("Keys", false)); assert.deepEqual(await held(), []);
  await down("v"); await tune(110);
  await midi([0xb3, 2, 0], "Breath");
  assert.equal(await page.evaluate(() => moves.at(-1).change.breath), 0);
  await midi([0xb0, 2, 0], "Breath");
  await page.waitForFunction(() => document.querySelector("#tuner").textContent === "— Hz");
  await page.evaluate(() => attach("Breath", false)); await tune(110);
  await tap("swap"); await enable(); await tune(110); await up("v");
  await page.evaluate(() => ctx.suspend());
  await page.waitForSelector("#startLive:visible");
  assert.match(await page.textContent("#action"), /Retry audio/);
  await tap("startLive"); await enable(); await down("r"); await tune(294); await up("r");
  // A failed response for an abandoned microphone cannot change the
  // seat label, or put an error over a working room.
  let denied;
  const delayed = new Promise(resolve => { denied = resolve; });
  await page.route("**/" + book.responses.bell, route => denied(route));
  await page.selectOption("#seat", "bell");
  const firstRoom = await delayed;
  const hearing = page.waitForResponse("**/" + book.responses.player);
  await page.selectOption("#seat", "player");
  await (await hearing).finished();
  await firstRoom.fulfill({ status: 403, body: "" });
  await wait(200);
  assert.equal(await page.inputValue("#seat"), "player");
  assert.match(await page.textContent("#action"), /Live/);
  await tap("practice"); await tap("play");
  await page.waitForFunction(() => parseFloat(document.querySelector("#moment").textContent) > 1);
  await tap("play");
  await view("Bore");
  await page.locator("#scrub").evaluate(slider => {
    // This instant is on both the 48 kHz output and 12 kHz gas clocks.
    slider.value = "2.780"; slider.dispatchEvent(new Event("input"));
  });
  const tapControl = page.getByRole("slider", { name: "Pressure tap from mouthpiece to bell" });
  await page.waitForFunction(() => document.querySelector("#probeRate").textContent.includes("detail") &&
    parseFloat(document.querySelector("#moment").textContent) === 2.78);
  const stopped = await page.textContent("#moment");
  await tapControl.press("Home");
  await page.waitForFunction(() => document.querySelector("#tap b").textContent === "Tap 1 · 0 mm");
  // The first tap and cup pressure are the same physical port.
  const values = await page.locator(".trace output").evaluateAll(nodes =>
    nodes.map(n => parseFloat(n.textContent.replace("−", "-"))));
  assert.ok(Math.abs(values[0] - values[1]) < 2, "cup and tap must agree on the same field sample");
  await tapControl.press("End");
  await tapControl.press("ArrowLeft");
  assert.equal(await tapControl.getAttribute("aria-valuenow"), "80");
  assert.equal(await page.textContent("#moment"), stopped);
  // Reopening the wall resets the chooser to all modes. At a frozen
  // instant the shape must recompute before the first label is painted.
  await view("Bell modes");
  await page.waitForFunction(() => document.querySelector("#deflection")?.textContent.includes("Rim"));
  const all = await page.textContent("#deflection");
  await page.selectOption("#mode", "7");
  await page.waitForFunction(all => document.querySelector("#deflection").textContent !== all, all);
  await view("Bore"); await view("Bell modes");
  await page.waitForFunction(() => document.querySelector("#mode")?.value === "-1");
  assert.equal(await page.textContent("#deflection"), all);
  assert.equal(await page.textContent("#moment"), stopped);
  assert.deepEqual(errors, []);
  console.log("PASS", engine, mode, "startup, overlap, motion, capture, MIDI, metal, suspend, resume");
} finally {
  await browser.close();
}
