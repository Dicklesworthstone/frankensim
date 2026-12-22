// G3 · node tests/phone-opening.mjs <staged studio URL> [more URLs...]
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
    assert.deepEqual(media, []);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.getByRole("button", { name: /Load performance .* MB/ }).click();
    await page.waitForSelector("#play:enabled", { timeout: 90_000 });
    assert.ok(media.length, "Opening the performance should fetch the take");
    assert.deepEqual(errors, []);
    await page.close();
  }
} finally {
  await browser.close();
}
