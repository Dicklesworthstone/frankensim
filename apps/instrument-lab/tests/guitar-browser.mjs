// node tests/guitar-browser.mjs <served guitar URL> <chromium|webkit>
// The performance on a bad line, from the keyboard and through an interruption,
// a change of guitar taken back, and the playable guitar.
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
    globalThis.clocks = [];
    const Context = AudioContext;
    globalThis.AudioContext = class extends Context { constructor(...a) { super(...a); clocks.push(this); } };
  });
  return page;
}
const lost = route => route.abort(), missing = route => route.fulfill({ status: 404 }), silent = () => {};
const position = page => page.locator("#seek").evaluate(s => s.valueAsNumber / 48000);
const seekTo = (page, t) => page.locator("#seek").evaluate((s, t) => {
  s.value = String(t * 48000);
  s.dispatchEvent(new Event("input"));
  s.dispatchEvent(new Event("change"));
}, t);
const ready = page => page.waitForFunction(() => !document.querySelector("#play").disabled);
const plays = (page, t) => page.waitForFunction(t => document.querySelector("#play").textContent === "Pause" &&
  document.querySelector("#seek").valueAsNumber > t * 48000, t);
const says = (page, text) => page.waitForFunction(text => document.querySelector("#status").textContent.startsWith(text), text);
const step = name => console.log(engine, name);

try {
  // Opened on a line that is down. The page says so, offers no control that
  // does nothing, and goes on by itself.
  const page = await open(), asked = [];
  page.on("request", r => asked.push(new URL(r.url()).pathname.split("/").at(-1)));
  await page.route("**/instruments.json", lost);
  await page.goto(url);
  await says(page, "The connection was lost");
  assert.equal(await page.locator(".workbench :is(button,select):enabled").count(), 0);
  await page.unroute("**/instruments.json", lost);
  await ready(page);
  assert(await page.locator("#error").isHidden());
  assert(await page.locator('[data-view="hands"]').isEnabled());
  step("a line that is down at the start");

  // The arrows move by a second, the page keys by ten, and Space plays.
  const start = await position(page), eleven = start + 11;
  await page.locator("#seek").focus();
  for (const key of ["PageUp", "PageUp", "PageDown", "ArrowRight"]) await page.keyboard.press(key);
  assert(Math.abs(await position(page) - eleven) < .01);
  assert.equal(await page.getAttribute("#seek", "aria-valuetext"), "0:" + Math.floor(eleven));
  await page.keyboard.press("Space");
  await plays(page, eleven + .2);
  await page.keyboard.press("ArrowLeft");
  await plays(page, eleven - .6);
  // The next eight seconds are asked for while these still play.
  await page.waitForFunction(() => document.querySelector("#seek").valueAsNumber < 14 * 48000);
  assert(asked.includes("ten-wood.8.16.bin"), asked.join(" "));
  // What changes with every note is not read out.
  assert.equal(await page.locator("#status").textContent(), "");
  assert.match(await page.locator("#reading").textContent(), /String/);
  await page.keyboard.press("Space");
  await page.waitForFunction(() => document.querySelector("#play").textContent === "Play");
  step("keys");

  // A line that drops is waited out. A part that is not there is said, and the
  // rest of the performance stays.
  await page.route("**/ten-wood.8.96.bin", lost);
  await seekTo(page, 100);
  await page.locator("#play").click();
  await says(page, "The connection was lost");
  assert(await page.locator("#error").isHidden());
  await page.unroute("**/ten-wood.8.96.bin", lost);
  await plays(page, 100.3);
  await page.locator("#play").click();
  await page.route("**/ten-wood.8.152.bin", missing);
  await seekTo(page, 155);
  await page.locator("#play").click();
  await page.locator("#error").waitFor({ state: "visible" });
  assert.match(await page.locator("#reason").textContent(), /did not arrive/);
  await seekTo(page, 101);
  await page.locator("#play").click();
  await plays(page, 101.2);
  await page.locator("#play").click();
  await seekTo(page, 155);
  await page.locator("#play").click();
  await page.locator("#error").waitFor({ state: "visible" });
  await page.unroute("**/ten-wood.8.152.bin", missing);
  await page.locator("#retry").click();
  await plays(page, 155.2);
  assert(await page.locator("#error").isHidden());
  step("lost line and missing part");

  // A call takes the sound away. The button says so and Play brings it back.
  await page.evaluate(() => clocks[0].suspend());
  await says(page, "The sound was interrupted");
  assert.equal(await page.locator("#play").textContent(), "Play");
  const cut = await position(page);
  await page.locator("#play").click();
  await plays(page, cut + .3);
  step("interruption");

  // The other guitar never comes. The first one plays on and can be kept.
  await page.route("**/ten-gold.8.*.bin", silent);
  await page.locator("#build").focus();
  await page.selectOption("#build", "gold");
  await says(page, "Loading");
  await plays(page, await position(page) + .2);
  await page.selectOption("#build", "wood");
  await page.waitForFunction(() => !document.querySelector("#rate").disabled);
  assert.equal(await page.evaluate(() => document.activeElement.id), "build");
  await page.unroute("**/ten-gold.8.*.bin", silent);
  // One that is missing leaves everything else in order.
  await page.route("**/ten-gold.8.*.bin", missing);
  await page.selectOption("#build", "gold");
  await page.locator("#error").waitFor({ state: "visible" });
  assert.equal(await page.locator("#build").inputValue(), "wood");
  await page.locator('[data-phrase="thumb"]').click();
  await page.waitForFunction(() => document.querySelector("#play").textContent === "Pause" && document.querySelector("#error").hidden);
  await page.unroute("**/ten-gold.8.*.bin", missing);
  await page.locator("#build").focus();
  await page.selectOption("#build", "gold");
  await page.waitForFunction(() => !document.querySelector("#rate").disabled);
  assert.equal(await page.locator("#build").inputValue(), "gold");
  assert(await page.locator("#error").isHidden());
  assert.equal(await page.evaluate(() => document.activeElement.id), "build");
  step("a change of guitar taken back, refused and made");

  // By hand. The keyboard stays where it was, and a pluck wakes the sound.
  await page.locator("#manual").focus();
  await page.keyboard.press("Enter");
  await page.locator("#pad").waitFor({ state: "visible" });
  assert.equal(await page.evaluate(() => document.activeElement.id), "pad");
  await page.waitForFunction(() => document.querySelector("#reading").textContent.startsWith("Playing by hand"));
  await page.keyboard.down("s");
  await page.waitForFunction(() => [...document.querySelectorAll("#strings button")]
    .some(b => parseFloat(b.style.getPropertyValue("--activity")) > 8));
  await page.keyboard.up("s");
  await page.evaluate(() => clocks.at(-1).suspend());
  await says(page, "The sound was interrupted. Pluck");
  await page.keyboard.down("d");
  await page.waitForFunction(() => clocks.at(-1).state === "running" && !document.querySelector("#status").textContent);
  await page.keyboard.up("d");
  await page.close();
  step("by hand");

  // A phone on its side can scroll past the picture. A picture whose program
  // was lost on the way can be asked for again.
  const phone = await open({ viewport: { width: 844, height: 390 }, hasTouch: true, isMobile: true });
  await phone.route("**/guitar-stage-*.js", lost);
  await phone.goto(url);
  await phone.waitForFunction(() => document.querySelector("#renderer").textContent.includes("Try again"));
  await phone.unroute("**/guitar-stage-*.js", lost);
  await phone.locator("#renderer").tap();
  await phone.locator("#model[data-ready]").waitFor();
  const { height } = await phone.locator("#window").boundingBox();
  assert(height > 200 && height < 260, String(height));
  assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  if (process.env.SHOT) await phone.screenshot({ path: process.env.SHOT });
  await phone.close();
  step("sideways, and the picture on the second try");

  assert.deepEqual(errors, []);
  console.log("PASS", engine);
} finally { await browser.close(); }
