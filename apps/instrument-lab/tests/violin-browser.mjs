// node tests/violin-browser.mjs <served recital URL> <chromium|webkit>
// The recital on a bad line, from the keyboard, in a hidden tab, and through
// changes of seat and violin that are taken back, blocked and made.
// PLAYWRIGHT_PATH names a Playwright package.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { silenceSpeakers } from "./silent-speakers.mjs";

const [url, engine] = process.argv.slice(2);
if (!engine) throw Error("Expected the page's URL and chromium or webkit");
const pw = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH ?? "playwright");
const browser = await pw[engine].launch(engine === "chromium" ? { args: ["--mute-audio", "--use-angle=metal"] } : {});
const errors = [];
async function open(options = { viewport: { width: 1280, height: 800 } }) {
  const page = await browser.newPage(options);
  page.setDefaultTimeout(60000);
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(silenceSpeakers);
  await page.addInitScript(() => {
    globalThis.players = [];
    const Player = Audio;
    globalThis.Audio = class extends Player { constructor(...a) { super(...a); players.push(this); } };
    // A tab that the visitor left: no frame is drawn any more.
    globalThis.leave = away => {
      for (const [key, value] of [["hidden", away], ["visibilityState", away ? "hidden" : "visible"]])
        Object.defineProperty(document, key, { configurable: true, value });
      document.dispatchEvent(new Event("visibilitychange"));
    };
  });
  return page;
}
const lost = route => route.abort(), silent = () => {};
const sound = "**/assets/joined/**";
const position = page => page.locator("#time").evaluate(s => s.valueAsNumber);
const seekTo = (page, t) => page.locator("#time").evaluate((s, t) => { s.value = String(t); s.dispatchEvent(new Event("input")); }, t);
const says = (page, text) => page.waitForFunction(text => document.querySelector("#status").textContent.startsWith(text), text);
const button = (page, name) => page.waitForFunction(name => {
  const play = document.querySelector("#play");
  return !play.disabled && play.getAttribute("aria-label") === name;
}, name);
const plays = async (page, t) => {
  await button(page, "Pause");
  await page.waitForFunction(t => document.querySelector("#time").valueAsNumber > t, t);
};
const step = name => console.log(engine, name);

try {
  // Opened on a line that is down. The page says so and goes on by itself.
  const page = await open();
  await page.route("**/assets/*.bin", lost);
  await page.goto(url);
  await says(page, "The connection was lost");
  await page.unroute("**/assets/*.bin", lost);
  await button(page, "Play");
  await says(page, "96 kHz");
  step("a line that is down at the start");

  // The arrows move by a second, the page keys by ten, and Space plays.
  await page.locator("#time").focus();
  for (const key of ["PageUp", "PageUp", "PageDown", "ArrowRight"]) await page.keyboard.press(key);
  assert(Math.abs(await position(page) - 11) < .01);
  assert.match(await page.getAttribute("#time", "aria-valuetext"), /^0:11, bar \d+$/);
  await page.keyboard.press("Space");
  await plays(page, 11.2);
  assert.equal(await page.locator("output:not(#bin):not([aria-live=off])").count(), 0);
  step("keys");

  // The line drops while the piece plays. The page waits, says so, and plays on.
  await page.route(sound, lost);
  await seekTo(page, 700);
  await page.waitForFunction(() => /^(Waiting for the sound|The connection was lost)/.test(document.querySelector("#status").textContent));
  await button(page, "Pause");
  await page.unroute(sound, lost);
  await plays(page, 700.3);
  await says(page, "96 kHz");
  step("lost line");

  // Another seat whose sound never comes. The first one plays on and can be kept.
  await page.route(sound, silent);
  await page.locator("#seat").focus();
  await page.selectOption("#seat", { index: 1 });
  await says(page, "Moving to another seat");
  await plays(page, await position(page) + .3);
  assert(await page.locator("#seat").isEnabled());
  await page.locator("#gold").click();
  assert.equal(await page.locator("#seat").evaluate(s => s.selectedIndex), 0);
  await page.unroute(sound, silent);
  await plays(page, await position(page) + .3);
  // Made now, it takes the clock over, and the keyboard stays where it was.
  await page.locator("#seat").focus();
  await page.selectOption("#seat", { index: 1 });
  const from = await position(page);
  await page.waitForFunction(() => document.querySelector("#action").textContent.startsWith("What if"));
  assert.equal(await page.locator("#seat").evaluate(s => s.selectedIndex), 1);
  assert.equal(await page.evaluate(() => document.activeElement.id), "seat");
  await plays(page, from + .3);
  assert(await position(page) < from + 30);
  step("another seat, taken back and made");

  // A browser that will not start another sound outside a tap. One tap does it.
  await page.evaluate(() => {
    const play = HTMLMediaElement.prototype.play;
    HTMLMediaElement.prototype.play = function () {
      return this.started ? play.call(this) : Promise.reject(new DOMException("No tap", "NotAllowedError"));
    };
    players.at(-1).started = true;
  });
  await page.selectOption("#seat", { index: 2 });
  await says(page, "Press Play to go on");
  await button(page, "Play");
  await page.evaluate(() => { players.at(-1).started = true; });
  const cut = await position(page);
  await page.locator("#play").click();
  await plays(page, cut + .3);
  step("a start that is refused");

  // The music goes on in a tab that was left, and a loop still turns.
  await page.locator("#loop").click();
  const { start, end } = await page.evaluate(() => {
    leave(true);
    const player = players.findLast(p => !p.paused);
    globalThis.turns = 0;
    let last = player.currentTime;
    player.addEventListener("timeupdate", () => { if (player.currentTime < last - .5) turns++; last = player.currentTime; });
    return { start: last, end: player.duration };
  });
  assert(start < end);
  await page.waitForFunction(() => turns > 0);
  await page.evaluate(() => leave(false));
  await button(page, "Pause");
  await page.locator("#loop").click();
  await page.locator("#play").click();
  await button(page, "Play");
  step("a tab that is left");
  await page.close();

  // A picture whose program was lost on the way can be asked for again.
  const second = await open({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
  await second.route("**/violinStage-*.js", lost);
  await second.goto(url);
  await second.locator("#redraw").waitFor({ state: "visible" });
  if (process.env.SHOT) await second.screenshot({ path: process.env.SHOT.replace(".png", "-late.png") });
  await second.unroute("**/violinStage-*.js", lost);
  await second.locator("#redraw").tap();
  await second.locator("#model[data-ready]").waitFor();
  assert(await second.locator("#redraw").isHidden());
  assert.equal(await second.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  if (process.env.SHOT) await second.screenshot({ path: process.env.SHOT });
  await second.close();
  step("the picture on the second try");

  assert.deepEqual(errors, []);
  console.log("PASS", engine);
} finally { await browser.close(); }
