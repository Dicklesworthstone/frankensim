// G3 · node tests/phone-opening.mjs <staged studio URL> [more URLs...]
// Serve the guitar's text and Wasm compressed, as on its public route.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { silenceSpeakers } from "./silent-speakers.mjs";

const studios = process.argv.slice(2);
assert.ok(studios.length, "Supply at least one studio URL, including its trailing slash.");
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const args = ["--mute-audio", "--renderer-process-limit=1"];
if (process.platform === "darwin") args.push("--use-angle=metal");
const browser = await chromium.launch({ args });
try {
  for (const url of studios) {
    const page = await browser.newPage({
      viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true,
      userAgent: "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)",
    });
    await page.addInitScript(silenceSpeakers);
    const sizes = [], media = [], errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const measure = request => {
      if (/^https?:/.test(request.url())) sizes.push(request.sizes());
    };
    page.on("requestfinished", measure);
    // A slow or cancelled take still counts as an attempt, even before any bytes arrive.
    page.on("request", request => {
      if (/\.(flac|mp3|bin|wav)$/i.test(new URL(request.url()).pathname)) media.push(request.url());
    });
    await page.goto(url);
    await page.waitForTimeout(15_000);
    page.off("requestfinished", measure);
    const bytes = (await Promise.all(sizes)).reduce((sum, s) => sum + s.responseHeadersSize + s.responseBodySize, 0);
    console.log(url, bytes, "bytes in 15 seconds");
    assert.ok(bytes > 0 && bytes <= 5 * 1024 ** 2, "Exceeded the 5 MiB phone budget");
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    if (new URL(url).pathname.endsWith("/classical-guitar/")) {
      // The opening pose is solved from the first group. Jump straight
      // to the last second without reading the checkpoints in between.
      const seek = page.locator("#seek");
      await page.waitForSelector("#play:enabled", { timeout: 90_000 });
      assert.equal(media.length, 1);
      assert.match(media[0], /\.8\.0\.bin$/);
      const last = Number(await seek.getAttribute("max"));
      const group = 8 * Math.floor(last / (48_000 * 8));
      assert.ok(group > 8);
      const target = media[0].replace(/\.0\.bin$/, `.${group}.bin`);
      const requested = page.waitForResponse(target);
      await seek.press("End");
      const response = await requested;
      assert.ok(response.ok());
      assert.equal(await response.finished(), null);
      assert.equal(Number(await seek.inputValue()), last);
      assert.deepEqual(media, [media[0], target]);
    } else {
      assert.deepEqual(media, []);
      await page.getByRole("button", { name: /Load performance .* MB/ }).click();
      await page.waitForSelector("#play:enabled", { timeout: 90_000 });
      assert.ok(media.length, "Opening the performance should fetch the take");
    }
    assert.deepEqual(errors, []);
    await page.close();
  }
} finally {
  await browser.close();
}
