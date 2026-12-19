// Playwright is a development oracle. K208_SITE is a k208_build.mjs output.
import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { createHash } from "node:crypto";

const dir = process.env.K208_SITE;
const sha = (b) => createHash("sha256").update(b).digest("hex");
const library = process.env.PLAYWRIGHT_MODULE ?? "playwright";
const read = (name) => readFile(join(dir, "data", "k208", name));
test("G5. Both soundboards bind every audio and motion asset", { skip: !dir }, async () => {
  const [a, b] = JSON.parse(await read("index.json"));
  assert.deepEqual(a.events, b.events);
  assert.notEqual(a.assets.room.pcm, b.assets.room.pcm);
  for (const t of [a, b]) {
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
    try {
      const [a, b] = JSON.parse(await read("index.json"));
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
      await page.goto(pathToFileURL(join(dir, "Scarlatti K208.html")).href);
      const onFrame = (id, view) =>
        page.waitForFunction(
          ([id, v]) => {
            const model = document.querySelector("#model");
            return (
              model.dataset.take === id &&
              model.dataset.view === v &&
              !document.querySelector("#play").disabled
            );
          },
          [id, view],
        );
      await onFrame(a.id, "case");
      const renderer = await page.locator("#renderer").innerText();
      console.log(engine, renderer);
      assert.match(renderer, /WebGPU.*Cinematic/i);
      assert.equal(await page.locator("#model").getAttribute("data-preset"), "cinematic");
      const player = page.locator("#play");
      await player.click();
      await page.waitForFunction(() => Number(document.querySelector("#seek").value) > 0.2);
      await player.click();
      const pcm = await page.evaluate(async () => {
        const channel = window.lastBuffer.getChannelData(0),
          out = new Int16Array(channel.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.round(channel[i] * 32768);
        return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", out)), (v) =>
          v.toString(16).padStart(2, "0"),
        ).join("");
      });
      assert.equal(pcm, a.assets.room.pcm);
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
      await page.locator("#replay").click();
      await page.waitForFunction(() => +document.querySelector("#detail").dataset.sample === 320);
      await page.locator("#return").click();
      await page.locator("#rank").selectOption("1");
      await page.waitForFunction(() => +document.querySelector("#detail").dataset.event % 2 === 1);
      assert.equal(await page.locator("#detail").getAttribute("data-take"), b.id);
      assert.deepEqual(errors, []);
      // Cross the material boundary with a real, wrong probe strip.
      await page.evaluate(
        ([dest, src]) => {
          document.getElementById("k208-" + dest).textContent = document.getElementById(
            "k208-" + src,
          ).textContent;
        },
        [a.assets.jack.file, b.assets.jack.file],
      );
      await page.locator("#wood").selectOption("0");
      await page.waitForFunction(() =>
        document.querySelector("#message").textContent.includes("Mismatched jack"),
      );
      assert.equal(await player.isDisabled(), true);
    } finally {
      await browser.close();
    }
  });
}
