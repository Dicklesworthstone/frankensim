// Playwright is a development oracle. K208_SITE is a k208_build.mjs output.
import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { join, dirname } from "node:path";
import { preview } from "vite";
import { gunzipSync } from "node:zlib";
import { existsSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { createHash } from "node:crypto";

const dir = process.env.K208_SITE;
const sha = (b) => createHash("sha256").update(b).digest("hex");
const library = process.env.PLAYWRIGHT_MODULE ?? "playwright";
const read = (name) => readFile(join(dir, "data", "k208-cantabile", name));
test("G5. Both soundboards bind every audio and motion asset", { skip: !dir }, async () => {
  const [a, b, c, d] = JSON.parse(gunzipSync(await read("index.json.gz")));
  assert.deepEqual(a.events, b.events);
  assert.notEqual(a.assets.room.pcm, b.assets.room.pcm);
  assert.equal(new Set([a, b, c, d].map((t) => t.id)).size, 4);
  assert.notDeepEqual(a.frequencies, b.frequencies);
  assert.deepEqual(a.frequencies, c.frequencies);
  assert.deepEqual(b.frequencies, d.frequencies);
  assert.equal(a.card.stagger_m, 0);
  assert.equal(c.card.stagger_m, 0.00066);
  // Lowering one quill moves the two releases apart and changes the
  // fundamental much more than the octave. These are measured outputs.
  for (const [level, lowered] of [
    [a, c],
    [b, d],
  ]) {
    const gap = (t) => Math.abs(t.escapes[1][0] - t.escapes[0][0]);
    assert.ok(gap(level) < gap(lowered));
    const [f, g] = level.assets.room.partials_uPa[0],
      [h, i] = lowered.assets.room.partials_uPa[0];
    assert.ok(h / f < i / g && h / f < 0.5);
  }
  for (const t of [a, b, c, d]) {
    assert.deepEqual(t.events, a.events);
    assert.equal(t.volumes, 134);
    assert.equal(t.frequencies.length, 24);
    assert.equal(t.assets.room.channels, 2);
    assert.equal(t.assets.seat.channels, 1);
    assert.equal(t.assets.direct.channels, 1);
    assert.ok(t.assets.modes && t.assets["cycle-0"] && t.assets["wave-0"]);
    for (const field of ["cycle", "wave", "jack"]) {
      const chunks = Object.keys(t.assets).filter((n) => n.startsWith(field + "-"));
      assert.equal(chunks.length, Math.ceil(t.escapes.length / 64));
    }
    assert.equal(t.events.length, 1078);
    assert.equal(t.escapes.length, 2156);
    assert.equal(t.wires.length, 112);
    for (const asset of Object.values(t.assets)) {
      assert.equal(asset.take, t.id);
      assert.equal(sha(await read(asset.file)), asset.sha);
    }
  }
});
for (const engine of ["chromium", "webkit"]) {
  test("G3. " + engine + " offline score, player, probes and rejected swap", { skip: !dir }, async () => {
    const driver = (await import(library))[engine];
    const browser = await driver.launch(
      engine === "chromium" ? { channel: "chromium", args: ["--mute-audio", "--enable-unsafe-webgpu"] } : {},
    );
    const server = await preview({
      configFile: false,
      root: dirname(dir),
      build: { outDir: dir },
      preview: { host: "127.0.0.1", port: 0, open: false },
    });
    try {
      const [a, b, c, d] = JSON.parse(gunzipSync(await read("index.json.gz")));
      const page = await browser.newPage({ viewport: { width: 1360, height: 860 } });
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      await page.addInitScript(() => {
        // Observe the actual player source before any device resampling.
        const start = AudioBufferSourceNode.prototype.start;
        AudioBufferSourceNode.prototype.start = function (...args) {
          window.lastBuffer = this.buffer;
          return start.apply(this, args);
        };
      });
      const requests = [];
      page.on("request", (r) => requests.push(new URL(r.url()).pathname.split("/").at(-1)));
      await page.goto(server.resolvedUrls.local[0] + "harpsichord.html");
      page.setDefaultTimeout(45000);
      const onFrame = (id, view) =>
        page.waitForFunction(
          ([id, v]) => {
            const model = document.querySelector("#model");
            return (
              model.dataset.take === id &&
              model.style.visibility !== "hidden" &&
              model.dataset.view === v &&
              !document.querySelector("#play").disabled
            );
          },
          [id, view],
        );
      await onFrame(a.id, "case");
      const opening = await page.evaluate(() =>
        performance
          .getEntriesByType("resource")
          .concat(performance.getEntriesByType("navigation"))
          .reduce((s, r) => s + r.transferSize, 0),
      );
      console.log(
        engine,
        "ready in",
        Math.round(await page.evaluate(() => performance.now())),
        "ms,",
        opening,
        "transfer bytes",
      );
      assert.ok(!requests.some((n) => n.endsWith(".flac")));
      assert.equal(
        requests.filter((n) => n.includes("-cycle-") || n.includes("-board-") || n.includes("-motion-"))
          .length,
        0,
      );
      assert.deepEqual(
        requests.filter((n) => n.endsWith(".gz")).sort(),
        ["index.json.gz", a.assets.keys.file, a.assets.force.file, a.assets.breath.file].sort(),
      );
      assert.equal(await page.locator("#bar option").count(), 50);
      const renderer = await page.locator("#renderer").innerText();
      console.log(engine, renderer);
      assert.match(renderer, /WebGPU.*Cinematic/i);
      assert.equal(await page.locator("#model").getAttribute("data-preset"), "cinematic");
      const player = page.locator("#play");
      await player.click();
      await page.waitForFunction(() => Number(document.querySelector("#seek").value) > 0.2);
      await player.click();
      const pcm = await page.evaluate(async () => {
        const data = window.lastBuffer;
        const out = new Int16Array(data.length * data.numberOfChannels);
        for (let ch = 0; ch < data.numberOfChannels; ch++) {
          const track = data.getChannelData(ch);
          for (let i = 0; i < track.length; i++)
            out[i * data.numberOfChannels + ch] = Math.round(track[i] * 32768);
        }
        return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", out)), (v) =>
          v.toString(16).padStart(2, "0"),
        ).join("");
      });
      assert.equal(pcm, a.assets[await page.locator("#mic").inputValue()].pcm);
      const click = (s) => page.locator(s).click();
      const choose = (v) => click('button[data-view="' + v + '"]');
      const waitChart = async (t) =>
        page.waitForFunction((id) => document.querySelector("#chart").dataset.take === id, t.id);
      await click("#experiment");
      await waitChart(a);
      assert.match(await page.locator("#pairName").innerText(), /^A3 /);
      await click("#pairPlay");
      await click("#pairSwap");
      await waitChart(c);
      assert.equal(await player.getAttribute("aria-label"), "Pause");
      await player.click();
      await page.locator("#wood").selectOption("1");
      await waitChart(d);
      await page.locator("#mic").selectOption("seat");
      await page.waitForFunction(() => document.body.dataset.mic === "seat");
      await choose("cycle");
      await page.locator("#micro").evaluate((e) => {
        e.value = "24";
        e.dispatchEvent(new Event("input"));
      });
      await click("#tickAhead");
      const sample = (k) =>
        page.waitForFunction((v) => +document.querySelector("#detail").dataset.sample === v, k);
      await sample(25);
      await click("#tickBack");
      await sample(24);
      await choose("modes");
      await page.locator("#mode").selectOption("5");
      await page.waitForFunction(() => document.querySelector("#chart").dataset.mode === "5");
      await choose("bridge");
      await onFrame(d.id, "bridge");
      await page.locator("#watch").selectOption("57");
      await page.waitForFunction(() => document.querySelector("#hint0").textContent.includes("A3"));
      await choose("air");
      await onFrame(d.id, "air");
      await click("[data-layer=signed]");
      await click("#openCase");
      await page.waitForFunction(() => document.querySelector("#scale").textContent.includes("±12"));
      await page.locator("#voicing").selectOption("0");
      await onFrame(b.id, "air");
      await page.locator("#wood").selectOption("0");
      await onFrame(a.id, "air");
      await page.locator("#bar").selectOption("12");
      await click("#loop");
      await page.locator("#speed").selectOption(".5");
      await page.locator("#readTwo").scrollIntoViewIfNeeded();
      await page.waitForFunction(() => document.querySelector("#phrasing").dataset.bar === "13");
      await click("#readTwo");
      await page.waitForFunction(() => document.querySelector("#bar").value === "26");
      await player.click();
      await click("#loop");
      await page.locator("#speed").selectOption("1");
      for (const v of ["wire", "spectrum", "touch"]) await choose(v);
      await page.locator('button[data-view="keys"]').click();
      await onFrame(a.id, "keys");
      await page.locator("#jumps button").last().click();
      await page.waitForFunction(() => Number(document.querySelector("#seek").value) > 200);
      await page.locator('button[data-view="field"]').click();
      await onFrame(a.id, "field");
      await player.click();
      const t0 = performance.now();
      await page.locator("#wood").selectOption("1");
      await onFrame(b.id, "field");
      console.log(engine, "switch ms", Math.round(performance.now() - t0));
      assert.equal(await player.getAttribute("aria-label"), "Pause");
      await player.click();
      await page.locator("#mic").selectOption("direct");
      await page.waitForFunction(() => document.body.dataset.mic === "direct");
      await page.setViewportSize({ width: 390, height: 844 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
      await page.locator('button[data-view="jack"]').click();
      await page.waitForFunction(() => Number(document.querySelector("#detail").dataset.event) > 0);
      const selected = Number(await page.locator("#detail").getAttribute("data-event"));
      await page.locator("#previous").click();
      await page.waitForFunction(
        (id) => Number(document.querySelector("#detail").dataset.event) === id - 2,
        selected,
      );
      await page.locator("#next").click();
      await click("#space");
      await onFrame(b.id, "jack");
      await page.locator("#replay").click();
      await page.waitForFunction(() => +document.querySelector("#detail").dataset.sample === 320);
      await page.waitForFunction(() =>
        document.querySelector("#model").dataset.action.endsWith("/false/320"),
      );
      await click("#space");
      await page.locator("#return").click();
      await page.locator("#rank").selectOption("1");
      await page.waitForFunction(() => +document.querySelector("#detail").dataset.event % 2 === 1);
      assert.equal(await page.locator("#detail").getAttribute("data-take"), b.id);
      assert.deepEqual(errors, []);
      // Cross the material boundary with a real, wrong probe strip.
      await page.route("**/" + a.id.slice(0, 12) + "-jack-*.gz", async (route) => {
        const name = new URL(route.request().url()).pathname.split("/").at(-1);
        const key = Object.keys(a.assets).find((k) => a.assets[k].file === name);
        await route.fulfill({
          body: await read(b.assets[key].file),
          contentType: "application/octet-stream",
        });
      });
      await page.locator("#wood").selectOption("0");
      await page.waitForFunction(() =>
        document.querySelector("#message").textContent.includes("Mismatched jack"),
      );
      assert.equal(await player.isDisabled(), true);
    } finally {
      await browser.close();
      await server.close();
    }
  });
  if (dir && existsSync(join(dir, "Scarlatti K208.html")))
    test("G3. " + engine + " portable concert plays without the library", async () => {
      const browser = await (
        await import(library)
      )[engine].launch(
        engine === "chromium"
          ? { channel: "chromium", args: ["--mute-audio", "--enable-unsafe-webgpu"] }
          : {},
      );
      try {
        const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
        const errors = [],
          remote = [];
        page.on("pageerror", (e) => errors.push(e.message));
        page.on("request", (r) => {
          if (/^https?:/.test(r.url())) remote.push(r.url());
        });
        await page.goto(pathToFileURL(join(dir, "Scarlatti K208.html")).href);
        await page.locator("#play").click();
        await page.waitForFunction(() => +document.querySelector("#seek").value > 0.2);
        await page.locator("#play").click();
        assert.equal(await page.locator("#views button:visible").count(), 6);
        await page.locator("#bar").selectOption("49");
        await page.locator("[data-view=jack]").click();
        await page.waitForFunction(() => +document.querySelector("#detail").dataset.event > 2000);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
        assert.deepEqual(remote, []);
        assert.deepEqual(errors, []);
      } finally {
        await browser.close();
      }
    });
}
