// Play a recording while it arrives and compare every sample with decodeAudioData's.
// PLAYWRIGHT_MODULE names a Playwright with Chromium and WebKit. Nothing is audible.
import assert from "node:assert/strict";
import test from "node:test";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import { silenceSpeakers } from "./silent-speakers.mjs";

const driver = await import(process.env.PLAYWRIGHT_MODULE ?? "playwright").catch(() => undefined);
// 10.2 s at 51.2 kHz, one channel.
const take = await readFile(new URL(
  "../../../data/instruments/descriptions/clarinet/performances/mozart-lab-5-stand.flac", import.meta.url));
const sha = createHash("sha256").update(take).digest("hex");

const bundle = driver && await build({
  configFile: false, logLevel: "error", publicDir: false,
  build: { write: false, lib: { entry: fileURLToPath(new URL("../src/arrivingSound.ts", import.meta.url)), formats: ["es"] } },
});
const script = driver && [bundle].flat()[0].output.find(f => f.type === "chunk").code;

async function listen(sha) {
  const { arrived, arrivingFlac, held, soon, voice, whole } = await import("/sound.js");
  const bytes = new Uint8Array(await (await fetch("/take.flac")).arrayBuffer());
  const rate = 51200, context = new AudioContext({ sampleRate: rate });
  await context.audioWorklet.addModule(URL.createObjectURL(await (await fetch("/tap.js")).blob()));
  const tap = new AudioWorkletNode(context, "tap", { outputChannelCount: [1] }), heard = [];
  tap.port.onmessage = e => heard.push(e.data);
  tap.connect(context.destination);
  // The file has 16 bits. Chromium decodes positive samples to n / 32767.
  const wanted = (await context.decodeAudioData(bytes.slice().buffer)).getChannelData(0)
    .map(x => Math.round(x * 32768) / 32768);
  // The line stops at 45 % until the player has run dry for a while.
  let states = [], open = () => {}, interrupted = 0;
  const slow = () => {
    const gate = Promise.withResolvers(), cut = Math.floor(bytes.length * .45);
    open = gate.resolve;
    return arrivingFlac(new Response(new ReadableStream({
      async start(out) {
        for (let at = 0; at < bytes.length; at += 9973) {
          if (at <= cut && at + 9973 > cut) await gate.promise;
          out.enqueue(bytes.slice(at, at + 9973));
          await new Promise(r => setTimeout(r, 3));
        }
        out.close();
      },
    })), sha);
  };
  context.onstatechange = () => {
    states.push(context.state);
    if (context.state === "suspended") setTimeout(open, 600);
    if (context.state !== "running" && !held(context)) interrupted++;
  };
  const listenTo = async ({ sound, at, lasts, loop, join }) => {
    heard.length = states.length = 0;
    const source = voice(context, sound), began = soon(context), over = Promise.withResolvers();
    source.connect(tap);
    source.onended = over.resolve;
    if (loop) Object.assign(source, { loop: true, loopStart: loop[0], loopEnd: loop[1] });
    source.start(began, at, lasts);
    if (loop) setTimeout(() => source.stop(), 2500);
    if (join) setTimeout(() => {
      const next = voice(context, join), when = soon(context);
      next.connect(tap);
      next.onended = over.resolve;
      source.onended = null;
      next.start(when, at + when - began);
      source.stop(when);
    }, 1200);
    await over.promise;
    await new Promise(r => setTimeout(r, 200));
    source.disconnect();
    // The capture may begin a little late, while the clock came to rest.
    const out = heard.flatMap(x => Array.from(x)), first = out.findIndex(x => x !== 0);
    const near = (a, b) => Math.abs(a - b) < 1e-9; // WebKit's own node can add 5e-14.
    const frame = i => {
      const k = Math.round(at * rate) + i;
      if (!loop) return k;
      const a = loop[0] * rate, b = loop[1] * rate;
      return k < b ? k : a + (k - a) % (b - a);
    };
    let late = 0;
    while (late < rate / 5) {
      let i = 0;
      while (i < 2000 && near(out[first + i], wanted[frame(late + i)])) i++;
      if (i === 2000) break;
      late++;
    }
    while (late && near(wanted[frame(late - 1)], 0)) late--;
    let equal = late;
    const end = first - late;
    while (near(out[end + equal] ?? 9, wanted[frame(equal)] ?? 8)) equal++;
    return {
      native: source instanceof AudioBufferSourceNode, late: late / rate, equal,
      after: out.slice(end + equal).some(x => x !== 0), states: states.slice(),
    };
  };
  const a = await slow(), b = await slow(), results = {
    waits: !!arrived(a, Infinity), here: !arrived(a, 2),
    middle: await listenTo({ sound: a, at: 1.303, lasts: .75 }),
    // From one arriving recording into another, over the stop and to the end.
    all: await listenTo({ sound: a, at: 0, join: b }),
  };
  await whole(b);
  results.again = await listenTo({ sound: b, at: 8.0625 });
  results.ahead = await listenTo({ sound: await slow(), at: 7.303 });
  results.loop = await listenTo({ sound: await slow(), at: 6.2, loop: [6, 6.5] });
  // These bars are there. The rest of the recording has still to come.
  results.bars = await listenTo({ sound: await slow(), at: 2.25, loop: [2, 2.5] });
  open();
  // The voices stopped the clock themselves. This time somebody else does.
  results.waited = interrupted;
  await context.suspend();
  await new Promise(r => setTimeout(r, 100));
  results.interrupted = interrupted;
  await context.resume();
  const fails = async (file, digest) => {
    try { await whole(await arrivingFlac(new Response(file), digest)); return "accepted"; } catch (e) { return e.message; }
  };
  const damaged = bytes.slice();
  damaged[200_000] ^= 1;
  return {
    ...results, length: wanted.length,
    damaged: await fails(damaged, sha), short: await fails(bytes.slice(0, -4000), sha), other: await fails(bytes, "0"),
  };
}
const tap = `registerProcessor("tap", class extends AudioWorkletProcessor {
  process([[x]]) { if (x) this.port.postMessage(x.slice()); return true; }
});`;

for (const engine of ["chromium", "webkit"])
  test("G3 · " + engine + " plays a recording that is still arriving, sample for sample", { skip: !driver }, async () => {
    const browser = await driver[engine].launch(engine === "chromium" ? {
      channel: "chromium", args: ["--mute-audio", "--autoplay-policy=no-user-gesture-required"],
    } : {});
    try {
      const page = await browser.newPage();
      await page.addInitScript(silenceSpeakers);
      const files = {
        "/": ["text/html", "<!doctype html><button>play</button>"], "/sound.js": ["text/javascript", script],
        "/tap.js": ["text/javascript", tap], "/take.flac": ["audio/flac", take],
      };
      await page.route("https://studio.test/**", route => {
        const [contentType, body] = files[new URL(route.request().url()).pathname] ?? ["text/plain", ""];
        return route.fulfill({ contentType, body });
      });
      await page.goto("https://studio.test/");
      await page.evaluate(`addEventListener("click", () => { window.result = (${listen})(${JSON.stringify(sha)}) }, { once: true })`);
      await page.click("button");
      const r = await page.evaluate(() => window.result);
      const shown = JSON.stringify(r);
      assert.ok(r.waits && r.here, shown);
      // Every sample from the start to the end, and nothing after it.
      assert.deepEqual([r.middle.equal, r.middle.late, r.middle.after], [38400, 0, false], shown);
      assert.deepEqual([r.all.equal, r.all.late, r.all.after], [r.length, 0, false], shown);
      assert.deepEqual([r.again.equal, r.again.late, r.again.after], [r.length - 8.0625 * 51200, 0, false], shown);
      assert.equal(r.ahead.equal, r.length - Math.round(7.303 * 51200), shown);
      assert.ok(r.loop.equal > 51200 && r.ahead.late < .1 && r.loop.late < .1, shown);
      assert.deepEqual([r.middle.native, r.all.native, r.again.native], [false, false, true]);
      // The clock stands still while something is missing, never otherwise.
      for (const part of [r.middle, r.again, r.bars]) assert.ok(!part.states.includes("suspended"), shown);
      assert.ok(r.bars.equal > 2 * 51200 && r.bars.late === 0, shown);
      assert.deepEqual([r.waited, r.interrupted], [0, 1], shown);
      for (const part of [r.all, r.ahead, r.loop]) assert.ok(part.states.includes("suspended"), shown);
      assert.match(r.damaged, /recording/);
      assert.match(r.short, /recording/);
      assert.equal(r.other, "Mismatched recording");
    } finally {
      await browser.close();
    }
  });
