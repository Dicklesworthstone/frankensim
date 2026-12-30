// node tests/duduk-browser.mjs <served duduk URL> <chromium|webkit>
// The recital on a bad line, in a hidden tab, from the keyboard and with two
// fingers, and the instrument opened before the recital has arrived.
// PLAYWRIGHT_PATH names a Playwright package.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { silenceSpeakers } from "./silent-speakers.mjs";

const [url, engine] = process.argv.slice(2);
if (!engine) throw Error("Expected the page's URL and chromium or webkit");
const pw = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH ?? "playwright");
const browser = await pw[engine].launch(engine === "chromium" ? { args: ["--mute-audio", "--use-angle=metal"] } : {});
const errors = [];
const phone = { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true };
async function open(options) {
  const page = await browser.newPage(options);
  page.setDefaultTimeout(60000);
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(silenceSpeakers);
  // Keep hold of the page's own audio: its player and its live clock.
  await page.addInitScript(() => {
    globalThis.clocks = [];
    const Element = Audio, Context = AudioContext;
    globalThis.Audio = class extends Element { constructor(...a) { super(...a); globalThis.player ??= this; } };
    globalThis.AudioContext = class extends Context {
      constructor(options) {
        super(options);
        clocks.push({ context: this, tapped: navigator.userActivation?.isActive ?? true });
      }
    };
  });
  return page;
}
const position = page => page.locator("#seek").evaluate(s => s.valueAsNumber / 48000);
const seekTo = (page, t) => page.locator("#seek").evaluate((s, t) => {
  s.value = String(t * 48000);
  s.dispatchEvent(new Event("input", { bubbles: true }));
}, t);
const ready = page => page.waitForFunction(() => !document.querySelector("#play").disabled &&
  document.querySelector(".shell").ariaBusy !== "true");
const step = (page, name) => { console.log(engine, name); return page; };

try {
  const page = await open({ viewport: { width: 1280, height: 800 } });
  await page.goto(url);
  await ready(page);

  // The arrows move by a second, the page keys by ten, and Space plays.
  await page.locator("#seek").focus();
  await page.keyboard.press("PageUp");
  await page.keyboard.press("PageUp");
  await page.keyboard.press("PageDown");
  await page.keyboard.press("ArrowRight");
  assert(Math.abs(await position(page) - 11) < .01);
  assert.equal(await page.getAttribute("#seek", "aria-valuetext"), "0:11");
  await ready(page);
  await page.keyboard.press("Space");
  await page.waitForFunction(() => document.querySelector("#play").ariaLabel === "Pause" && player.currentTime > 11.2);
  await page.keyboard.press("Space");
  await page.waitForFunction(() => document.querySelector("#play").ariaLabel === "Play");
  // Alt and an arrow go back in the browser's history, not in the music.
  await page.locator("body").evaluate(b => b.focus());
  const before = await position(page);
  await page.evaluate(() => document.body.dispatchEvent(
    new KeyboardEvent("keydown", { key: "ArrowLeft", code: "ArrowLeft", altKey: true, bubbles: true })));
  assert.equal(await position(page), before);
  step(page, "keys");

  // A line that drops is waited out. What was asked for arrives by itself.
  const offline = route => route.abort();
  await page.route("**/*.pack", offline);
  await seekTo(page, 200);
  await page.waitForFunction(() => document.querySelector("#notice").textContent.startsWith("The connection was lost"));
  assert(await page.locator("#retry").isHidden());
  await page.unroute("**/*.pack", offline);
  await page.waitForFunction(() => document.querySelector(".shell").ariaBusy !== "true" && !document.querySelector("#notice").textContent);
  assert(Math.abs(await position(page) - 200) < .01);
  // A file that is not there is said, with a way to ask again.
  const missing = route => route.fulfill({ status: 404 });
  await page.route("**/*.pack", missing);
  await seekTo(page, 300);
  await page.locator("#retry").waitFor({ state: "visible" });
  await page.unroute("**/*.pack", missing);
  await page.locator("#retry").click();
  await page.waitForFunction(() => document.querySelector(".shell").ariaBusy !== "true" && document.querySelector("#retry").hidden);
  step(page, "lost line and missing file");

  // A hidden tab draws nothing. The loop still turns.
  await page.selectOption("#cue", { index: 4 });
  await ready(page);
  const from = await position(page);
  await page.locator("#loop").click();
  await page.evaluate(() => {
    globalThis.requestAnimationFrame = () => 0;
    Object.defineProperty(document, "hidden", { configurable: true, get: () => true });
  });
  await page.locator("#play").click();
  await page.waitForFunction(t => player.currentTime > t + .5, from);
  const end = await page.evaluate(async () => {
    // Play to the end of the phrase from two seconds before it.
    const cue = document.querySelector("#cue"), next = cue.options[cue.selectedIndex + 1].text.split(" ")[0].split(":");
    const end = +next[0] * 60 + +next[1] - 1;
    player.currentTime = end - 1;
    return end;
  });
  await page.waitForFunction(([a, b]) => player.currentTime >= a - .1 && player.currentTime < b - 1.5, [from, end]);
  await page.close();
  console.log(engine, "loop in a hidden tab, back at", from.toFixed(2), "s");

  // Two fingers bring the picture nearer. They do not turn it or tap it.
  const touch = await open(phone);
  await touch.goto(url);
  assert.match(await touch.locator(".performance-cover").innerText(), /33 MB a minute/);
  await touch.locator(".performance-cover button").tap();
  await ready(touch);
  await touch.locator('[data-view="portrait"]').click();
  assert.match(await touch.locator("#hint").innerText(), /two fingers/i);
  await touch.waitForTimeout(1500);
  const wide = await touch.locator("#space").screenshot();
  await touch.evaluate(() => {
    const canvas = document.querySelector("#space"), box = canvas.getBoundingClientRect();
    canvas.setPointerCapture = () => {};
    const send = (type, id, x) => canvas.dispatchEvent(new PointerEvent(type, { pointerId: id, pointerType: "touch", isPrimary: id === 1,
      clientX: box.left + box.width / 2 + x, clientY: box.top + box.height / 2, bubbles: true }));
    send("pointerdown", 1, -20); send("pointerdown", 2, 20);
    send("pointermove", 1, -40); send("pointermove", 2, 40);
    send("pointerup", 2, 40); send("pointermove", 1, -10); send("pointerup", 1, -10);
  });
  await touch.waitForTimeout(800);
  assert.notDeepEqual(await touch.locator("#space").screenshot(), wide);
  assert.equal(await touch.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  await touch.close();
  step(touch, "two fingers");

  // "Play it" works while the page is still loading, from the cover on a
  // phone and from the header on a computer, and its one audio clock is made
  // inside the tap, which is where a phone allows it.
  for (const options of [phone, { viewport: { width: 1280, height: 800 } }]) {
    const live = await open(options);
    await live.route("**/low/index.json", async route => {
      await new Promise(done => setTimeout(done, 2500));
      await route.continue();
    });
    await live.goto(url);
    await live.locator("[data-mode=live]").click();
    assert.deepEqual(await live.evaluate(() => clocks.map(c => c.tapped)), [true]);
    await live.locator("#keys button").nth(5).waitFor();
    // The air column has solved blocks and says how fast.
    await live.waitForFunction(() => /^[\d.]+×/.test(document.querySelector("#speed").textContent));
    assert.equal(await live.locator("#notice").textContent(), "");
    assert.equal(await live.evaluate(() => clocks[0].context.state), "running");
    assert.equal(await live.evaluate(() => clocks.length), 1);
    await live.close();
  }
  step(null, "one audio clock, made in the tap");

  // On the public site the recording is a stream. One that never answers is
  // given up and the whole file taken. Only Chromium lets a test hold a stream.
  if (engine === "chromium" && !url.startsWith("https://frankensim.org/")) {
    const page = await open({ viewport: { width: 1280, height: 800 } });
    const home = "https://frankensim.org/duduk/";
    await page.route("https://frankensim.org/**", async route => {
      const asked = route.request().url();
      if (asked.includes("/listen/")) return;
      const response = await route.fetch({ url: asked.replace(home, url) });
      await route.fulfill({ response });
    });
    await page.goto(home);
    await page.waitForFunction(() => document.querySelector("#notice").textContent.startsWith("Loading the complete recording"));
    await ready(page);
    await page.locator("#play").click();
    await page.waitForFunction(() => player.currentTime > .3);
    await page.close();
    step(page, "a stream that never answers");
  }
  assert.deepEqual(errors, []);
  console.log("PASS", engine);
} finally { await browser.close(); }
