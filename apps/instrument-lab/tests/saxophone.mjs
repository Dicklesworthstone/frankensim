// Run on a fresh Playwright page against a staged or deployed studio.
// The analyser listens upstream of the silence gate, including on WebKit.
import assert from "node:assert/strict";
import {silenceSpeakers} from "./silent-speakers.mjs";

export async function exercise(page, url) {
  const errors = [];
  const noteError = e => errors.push(e.message);
  page.on("pageerror", noteError);
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(() => {
    const original = AudioBufferSourceNode.prototype.start;
    window.starts = [];
    AudioBufferSourceNode.prototype.start = function(...args) {
      const meter = this.context.createAnalyser();
      meter.fftSize = 2048;
      this.connect(meter);
      window.starts.push({meter, offset:args[1], rate:this.buffer.sampleRate});
      return original.apply(this, args);
    };
    window.level = () => {
      const a = window.starts.at(-1)?.meter;
      if (!a) return 0;
      const x = new Float32Array(a.fftSize);
      a.getFloatTimeDomainData(x);
      return Math.max(...x);
    };
  });
  await page.goto(url, {waitUntil:"domcontentloaded", timeout:30000});
  const draw = () => page.evaluate(() => new Promise(r => requestAnimationFrame(() => r())));
  async function click(id) {
    await page.locator(id).click({timeout:8000});
    await draw();
  }
  async function settle() {
    await draw();
    await page.waitForFunction(() => {
      const gap = document.querySelector("#gap").textContent;
      return !document.querySelector("#status").textContent && (gap === "Closed" || gap.endsWith("mm"));
    }, null, {timeout:20000});
  }
  const value = () => page.locator("#seek").evaluate(el => el.valueAsNumber);
  const seek = frame => page.locator("#seek").evaluate((el, i) => {
    el.valueAsNumber = i;
    el.dispatchEvent(new Event("input", {bubbles:true}));
  }, frame);
  await settle();
  assert(await page.evaluate(() => window.speakersSilenced));
  assert.equal(await page.locator("#note").textContent(), "C5");
  const first = await page.evaluate(() => performance.now());
  await seek(1041600);
  await click("#play");
  await page.waitForFunction(() => window.level() > .001);
  const start = await value();
  for (const id of ["reed", "air", "spectrum", "bore", "portrait"]) {
    await click('[data-view="' + id + '"]');
    await page.waitForFunction(id => document.querySelector("main").dataset.view === id, id);
  }
  assert((await value()) > start);
  assert.deepEqual(await page.evaluate(() => window.starts.map(x => x.rate)), [48000]);
  await click("#play");
  const paused = await value();
  await page.waitForTimeout(90);
  assert.equal(await value(), paused);
  await click("#step");
  assert.equal(await value(), paused + 1);
  await click("#stepback");
  assert.equal(await value(), paused);
  await seek(1041600);
  await page.evaluate(() => {
    for (const k of ["shut", "brass", "gold"]) document.querySelector('[data-kind="' + k + '"]').click();
  });
  await settle();
  assert.equal(await page.locator('[data-kind="gold"]').getAttribute("aria-pressed"), "true");
  assert.equal(await value(), 1041600);
  await page.locator("#seat").selectOption("keys");
  await settle();
  assert.equal(await value(), 1041600);
  await click("#loop");
  await click("#loop");
  await click("#play");
  await page.waitForFunction(() => window.starts.length > 1 && window.level() > .001);
  await click("#play");
  assert.equal(await page.locator("#loop span").textContent(), "Figure");
  await click("#restart");
  assert.equal(await page.locator("#loop").getAttribute("aria-pressed"), "false");
  await click("#inspect");
  assert.equal(await page.locator("#rate").inputValue(), ".0025");
  const contact = await value();
  assert(contact > 0 && contact < 48000);
  await click("#play");
  await page.waitForTimeout(220);
  assert((await value()) > contact);
  assert.equal(await page.evaluate(() => window.starts.length), 2);
  await click("#play");
  await page.locator("#rate").selectOption("1");
  await click("#method");
  assert(await page.locator("#details").isVisible());
  await page.keyboard.press("Escape");
  page.off("pageerror", noteError);
  assert.deepEqual(errors, []);
  return {firstDrawMs:Math.round(first), contact, paused};
}
