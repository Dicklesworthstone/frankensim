// G3. Exercise real controls, the diaphragm worker, and the muted audio clock.
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const url = process.argv[2];
assert.ok(url, "Pass the instrument lab URL");
const browser = await chromium.launch({ executablePath: process.env.CHROME,
  args: ["--mute-audio", "--renderer-process-limit=1", "--use-angle=metal"] });
try {
  const page = await browser.newPage({ viewport: { width: 1220, height: 860 },
    userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)" });
  const errors = [], bindings = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", r => { if (/drum\/engine.*\.wasm/.test(r.url())) bindings.push(r.url()); });
  await page.goto(url);
  const playback = page.getByLabel("Kit playback scale");
  assert.equal(await playback.inputValue(), "monitor");
  for (const scale of ["headroom", "pressure", "monitor"]) {
    await playback.selectOption(scale);
    assert.equal(await playback.inputValue(), scale);
  }
  for (const force of [80, 0]) {
    await page.locator(`#live-kit [data-force="${force}"]`).click();
    assert.equal(await page.getByLabel("Hi-hat pedal force in newtons").inputValue(), String(force));
  }
  const toggle = page.locator("#live-drum > summary");
  const start = page.locator("#live-drum .ld-start");
  const density = page.locator('input[id$="-striker_density_kg_m3"]');
  const radius = page.locator('input[id$="-tip_radius_m"]');
  await toggle.click();
  await start.waitFor();
  assert.equal(bindings.length, 0);
  assert.ok(await density.isDisabled() && await radius.isDisabled());
  await start.click();
  await toggle.click();
  await toggle.click();
  await start.click();
  await page.waitForFunction(() => !document.querySelector(".ld-strike-btn").disabled ||
    document.querySelector(".ld-start").textContent === "Try again", null, { timeout: 60_000 });
  assert.ok(await page.locator(".ld-strike-btn").isEnabled(), await page.innerText(".ld-note-status"));
  assert.equal(await density.isEnabled(), await radius.isEnabled());
  if (await density.isEnabled()) {
    await density.press("ArrowRight");
    await radius.press("ArrowRight");
    await page.waitForFunction(() => document.querySelector(".ld-status").textContent.includes("Rebuilt"));
    assert.match(await page.innerText(".ld-status"), /eigen-solve reused/);
  }
  await page.locator(".ld-stage").press("Space");
  await page.waitForFunction(() => parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) > 0);
  assert.ok(parseFloat(await page.innerText('.ld [data-k="supplied"]')) > 0);
  assert.ok(bindings.length > 0);
  console.log(await page.innerText('.ld [data-s="peak"]'), await page.innerText('.ld [data-k="supplied"]'),
    await density.isEnabled() ? "impact parameters applied" : "older binding, impact inputs disabled");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForFunction(() => document.querySelector(".ld").clientWidth <= 390);
  assert.ok(await page.locator(".ld").evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await toggle.click();
  await toggle.click();
  await start.waitFor();
  assert.ok(await start.isEnabled());
  await start.click();
  await page.waitForFunction(() => !document.querySelector(".ld-strike-btn").disabled,
    null, { timeout: 60_000 });
  await page.locator(".ld-strike-btn").click();
  await page.waitForFunction(() => parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) > 0);
  // A linked panel can run the same description through the general assembly
  // runtime. No fallback to the fast diaphragm solver may hide a failed load.
  const before = bindings.length;
  const assembly = new URL(url);
  assembly.searchParams.set("engine", "assembly");
  assembly.hash = "live-drum";
  await page.goto(assembly.href);
  await start.click();
  await page.waitForFunction(() => !document.querySelector(".ld-strike-btn").disabled ||
    document.querySelector(".ld-start").textContent === "Try again", null, { timeout: 60_000 });
  assert.ok(await page.locator(".ld-strike-btn").isEnabled(), await page.innerText(".ld-note-status"));
  assert.match(await page.innerText(".ld-status"), /drum_strike\.fsim/);
  const scale = page.getByLabel("Assembly playback scale");
  assert.equal(await scale.inputValue(), "500");
  assert.ok(await page.locator(".ld").evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await page.locator(".ld-strike-btn").click();
  await page.waitForFunction(() => parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) > 0);
  assert.match(await page.innerText('.ld [data-k="relative"]'), /fs-runtime window ledger/);
  const rawPeak = parseFloat(await page.innerText('.ld [data-s="peak"]'));
  assert.ok(rawPeak < 500 && rawPeak > 50);
  for (const pressure of ["50", "500"]) {
    await scale.selectOption(pressure);
    // Rapid retriggers rewind a single simulation. The displayed pressure
    // comes from the probe and must stay independent of the listening scale.
    await page.locator(".ld-strike-btn").click({ clickCount: 4 });
    await page.waitForFunction(expected =>
      parseFloat(document.querySelector('.ld [data-s="peak"]').textContent) === expected, rawPeak);
  }
  assert.equal(bindings.length, before);
  console.log("Assembly", await page.innerText('.ld [data-s="peak"]'), await page.innerText('.ld [data-k="relative"]'));
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
