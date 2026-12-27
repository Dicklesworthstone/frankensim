// A slow computer in a real browser: the player waits, says so, and then plays a roll without skipping or
// thinning anything; live keys keep their detail and the page says how many notes this computer holds.
//
//   PLAYWRIGHT_PATH=… CHROME=… node tests/score-ahead-browser.mjs http://127.0.0.1:5173/ [slowdown] [roll|keys]
//
// Every engine call is made `slowdown` times longer (default 4) by the page's own Workers: after each
// render they spin for the missing time. The browser is muted and its speakers get nothing.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { silenceSpeakers } from "./silent-speakers.mjs";

const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const [, , url, slow = "4", part] = process.argv;
assert.ok(url, "Pass the instrument lab URL");
const slowdown = Number(slow);
const t0 = performance.now();
const log = (text) => console.log(`${((performance.now() - t0) / 1000).toFixed(1).padStart(6)} s  ${text}`);

// a two-second roll in format 0: a piano phrase under the pedal, and a kick (General MIDI channel 10)
function roll() {
  const events = [];
  const at = (beat, ...bytes) => events.push([Math.round(beat * 480), bytes]);
  at(0, 0xff, 0x51, 3, 0x07, 0xa1, 0x20); // 120 beats a minute
  at(0, 0xb0, 64, 127);
  [[0, 45, 80], [0, 57, 70], [0.5, 61, 75], [1, 64, 85], [1.5, 69, 90], [2, 45, 80], [2.5, 73, 95], [3, 64, 70]].forEach(([b, key, velocity]) => {
    at(b, 0x90, key, velocity);
    at(b + 0.9, 0x80, key, 0);
  });
  at(3.95, 0xb0, 64, 0);
  for (let b = 0; b < 4; b++) { at(b, 0x99, 36, 100); at(b + 0.4, 0x89, 36, 0); }
  events.sort((a, b) => a[0] - b[0]);
  const track = [];
  let tick = 0;
  for (const [t, bytes] of [...events, [4 * 480, [0xff, 0x2f, 0]]]) {
    const d = t - tick;
    if (d > 127) track.push(0x80 | (d >> 7));
    track.push(d & 127, ...bytes);
    tick = t;
  }
  const u32 = (n) => [n >>> 24, (n >> 16) & 255, (n >> 8) & 255, n & 255];
  return Buffer.from([..."MThd"].map((c) => c.charCodeAt(0)).concat(u32(6), [0, 0, 0, 1, 1, 224], [..."MTrk"].map((c) => c.charCodeAt(0)), u32(track.length), track));
}

const browser = await chromium.launch({ executablePath: process.env.CHROME, args: ["--mute-audio", "--autoplay-policy=no-user-gesture-required"] });
const failures = [];
try {
  const page = await browser.newPage({ viewport: { width: 1220, height: 900 },
    userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)" });
  await page.addInitScript(silenceSpeakers);
  page.on("pageerror", (e) => failures.push(e.message));
  const slowed = new Set();
  await page.context().route(/\/live\/.*(piano|kit)\/engine\.js/, async (route) => {
    const response = await route.fetch();
    const name = /piano/.test(route.request().url()) ? "PianoEngine" : "KitPiece";
    slowed.add(name);
    await route.fulfill({ response, body: `${await response.text()}
{ const render = ${name}.prototype.render;
  ${name}.prototype.render = function (...args) {
    const t = performance.now(), samples = render.apply(this, args), until = performance.now() + ${slowdown - 1} * (performance.now() - t);
    while (performance.now() < until);
    return samples;
  }; }` });
  });
  await page.goto(url, { waitUntil: "domcontentloaded" });
  assert.equal(await page.evaluate(() => window.speakersSilenced), true, "the speakers must get nothing");

  // ---------------------------------------------------------------- the roll
  if (part !== "keys") {
    await page.locator("#player").scrollIntoViewIfNeeded();
    await page.locator(".pp-play").waitFor({ timeout: 60_000 });
    await page.evaluate(() => {
      const seen = (window.__seen = { said: [], rows: [], clocks: [], played: false, done: false });
      const status = document.querySelector(".pp-status"), clock = document.querySelector(".pp-clock");
      setInterval(() => {
        if (status.textContent && seen.said.at(-1) !== status.textContent) seen.said.push(status.textContent);
        if (seen.clocks.at(-1) !== clock.textContent) seen.clocks.push(clock.textContent);
        for (const r of document.querySelectorAll(".pp-lane")) {
          const { id, late, skipped, ready, rt } = r.dataset;
          const row = seen.rows.find((x) => x.id === id) ?? (seen.rows.push({ id, late: 0, skipped: 0, ready: 0, rt: 0 }), seen.rows.at(-1));
          row.late = Math.max(row.late, Number(late));
          if (Number(late) && !row.lostAt) row.lostAt = clock.textContent + ", " + status.textContent.slice(0, 40);
          row.skipped = Math.max(row.skipped, Number(skipped));
          row.ready = Math.max(row.ready, Number(ready));
          if (Number(rt)) row.rt = Number(rt);
        }
        const playing = Boolean(document.querySelector(".pp-playing"));
        const ahead = window.__pp?.ahead;
        if (ahead) seen.stops = ahead.log.again;
        if (playing) seen.played = true;
        else if (seen.played) seen.done = true;
      }, 50);
    });
    await page.locator('#player-root input[type="file"]').setInputFiles({ name: "slow-computer.mid", mimeType: "audio/midi", buffer: roll() });
    // a dropped roll starts by itself
    await page.waitForFunction(() => window.__seen.said.some((s) => /starts in about/.test(s)) || window.__seen.done, null, { timeout: 120_000 });
    if (process.env.SHOTS) await page.locator("#player-root .pp-side").screenshot({ path: `${process.env.SHOTS}/waiting.png` });
    await page.waitForFunction(() => window.__seen.done || /could not|stopped/i.test(document.querySelector(".pp-status").textContent), null, { timeout: 240_000 });
    const seen = await page.evaluate(() => window.__seen);
    for (const s of seen.said) log(`player: ${s}`);
    for (const r of seen.rows) log(`${r.id}: ${r.rt.toFixed(2)}x real time, up to ${r.ready.toFixed(1)} s ready, ${r.late} frames lost, ${r.skipped} skipped${r.lostAt ? `, first at ${r.lostAt}` : ""}`);
    log(`clock ${seen.clocks[0]} -> ${seen.clocks.at(-1)}, stops after the start: ${seen.stops}`);
    assert.deepEqual([...slowed].sort(), ["KitPiece", "PianoEngine"], "both engines ran slowed");
    assert.ok(seen.said.some((s) => /Computing ahead: the music starts in about/.test(s)), "the wait is announced before the music");
    assert.deepEqual(seen.rows.map((r) => r.id).sort(), ["kick", "piano"]);
    for (const r of seen.rows) assert.deepEqual([r.late, r.skipped], [0, 0], `${r.id} lost or skipped audio`);
    assert.ok(seen.clocks.some((c) => /^0:0[12]/.test(c)), "the roll played");
  }

  // ---------------------------------------------------------------- live keys
  if (part !== "roll") {
    await page.locator("#live-piano").scrollIntoViewIfNeeded();
    const start = page.locator("#live-piano .lp-start");
    await start.waitFor({ timeout: 60_000 });
    const stat = (key) => page.locator(`#live-piano [data-s="${key}"]`).innerText();
    const running = () => page.waitForFunction(() => document.querySelector("#live-piano .lp-running, #live-piano-root.lp-running")
      || /did not start/.test(document.querySelector("#live-piano .lp-note-status").textContent), null, { timeout: 120_000 });
    await start.click();
    for (const detail of ["full", "light"]) {
      if (detail === "light") await page.locator('#live-piano [data-detail="light"]').click();
      await running();
      assert.doesNotMatch(await page.innerText("#live-piano .lp-note-status"), /did not start/);
      await page.waitForFunction(() => /modes/.test(document.querySelector('#live-piano [data-s="quality"]').textContent), null, { timeout: 30_000 });
      const before = await stat("quality");
      // keys struck one after another under the pedal, more than a slowed computer holds
      await page.locator("#live-piano .lp-start, #live-piano-root").first().scrollIntoViewIfNeeded(); // the page plays keys only while the piano is in view
      const chord = ["KeyA", "KeyD", "KeyG", "KeyK", "KeyS", "KeyF"];
      for (const code of chord) { await page.keyboard.down(code); await page.waitForTimeout(150); }
      // six held keys: more than this computer holds, so the quietest end, and the page counts them
      const holds = Number(/about (\d+)/.exec(before)[1]);
      if (holds < chord.length) await page.waitForFunction((n) => Number(document.querySelector('#live-piano [data-s="forced"]').textContent) >= n, chord.length - holds, { timeout: 40_000 });
      else await page.waitForFunction((n) => Number(document.querySelector('#live-piano [data-s="voices"]').textContent) >= n, chord.length, { timeout: 40_000 });
      log(`${detail}: holds ${before.replace(/\s+/g, " ")}; ${await stat("voices")} keys sounding, ${(await stat("modes")).replace(/\s+/g, " ")} strings and modes, ${await stat("rtf")} real time, ${await stat("forced")} ended early`);
      log(`${detail}: "${await page.innerText("#live-piano .lp-demo-text")}"`);
      assert.equal(await stat("quality"), before, "the load changed a limit");
      assert.ok(await page.locator("#live-piano .lp-refusal").isHidden(), "the engine reported a problem");
      for (const code of chord) await page.keyboard.up(code);
      if (process.env.SHOTS) await page.locator("#live-piano-root").screenshot({ path: `${process.env.SHOTS}/keys-${detail}.png` });
      // The fixed example must keep all six after the fingers lift, even
      // on the very same two-note keyboard. Read actual sounding strings.
      const example = page.locator('#live-piano .lp-demo[data-demo="chord"]');
      await example.click();
      await page.waitForFunction(() => {
        const root = document.querySelector("#live-piano");
        return root.querySelector('[data-s="quality"]').textContent === "Full score"
          && root.querySelector('[data-s="voices"]').textContent === "6"
          && root.querySelector(".lp-pedal-out").textContent === "down"
          && root.querySelectorAll("[data-midi].held").length === 6;
      }, null, { timeout: 120_000 });
      assert.equal(await stat("forced"), "0");
      await page.keyboard.down("KeyA");
      await page.locator("#live-piano .lp-demo-stop").waitFor({ state: "hidden" });
      await page.waitForFunction(() => /modes/.test(document.querySelector('#live-piano [data-s="quality"]').textContent));
      assert.equal(await stat("quality"), before, "the score must leave the live voice limit unchanged");
      await page.keyboard.up("KeyA");
    }
    assert.match(await page.evaluate(() => document.querySelector("#live-piano-root .lp-honesty").textContent), /32 board coordinates/, "Light plays the light board");
  }
  assert.deepEqual(failures, []);
  log("ok");
} catch (error) {
  const page = browser.contexts()[0]?.pages()[0];
  if (page) {
    const state = () => ({ ...window.__seen, play: document.querySelector(".pp-play")?.outerHTML.slice(0, 120), status: document.querySelector(".pp-status")?.textContent });
    log(`page: ${JSON.stringify(await page.evaluate(state).catch(String))}`);
    if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/failed.png` }).catch(() => {});
  }
  log(`page errors: ${JSON.stringify(failures)}`);
  throw error;
} finally {
  await browser.close();
}
