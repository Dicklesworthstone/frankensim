// Use the same k208_build.mjs output as harpsichord.test.mjs.
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { preview } from "vite";

const dir = process.env.K208_SITE;
for (const engine of ["chromium", "webkit"]) {
  test(
    "G3. " + engine + " live audio, keyboard, glissando, touch and return to score",
    { skip: !dir },
    async () => {
      const driver = (await import(process.env.PLAYWRIGHT_MODULE ?? "playwright"))[engine];
      const server = await preview({
        configFile: false,
        root: dirname(dir),
        build: { outDir: dir },
        preview: { host: "127.0.0.1", port: 0, open: false },
      });
      const browser = await driver.launch(
        engine === "chromium"
          ? { channel: "chromium", args: ["--mute-audio", "--enable-unsafe-webgpu"] }
          : {},
      );
      try {
        const page = await browser.newPage({ viewport: { width: 1280, height: 850 }, hasTouch: true });
        const errors = [],
          files = [];
        page.on("pageerror", (e) => errors.push(e.message));
        page.on("request", (r) => files.push(new URL(r.url()).pathname));
        await page.addInitScript(() => {
          // Tap the real stereo node before the device mixer. Silence the test speaker.
          const connect = AudioWorkletNode.prototype.connect;
          AudioWorkletNode.prototype.connect = function (dest, ...args) {
            if (dest !== this.context.destination) return connect.call(this, dest, ...args);
            const analyser = this.context.createAnalyser();
            const silent = this.context.createGain();
            silent.gain.value = 0;
            analyser.fftSize = 8192;
            window.energy = () => {
              const pcm = new Float32Array(analyser.fftSize);
              analyser.getFloatTimeDomainData(pcm);
              return pcm.reduce((s, x) => s + x * x, 0);
            };
            connect.call(this, analyser);
            analyser.connect(silent).connect(dest);
            return dest;
          };
        });
        const url =
          process.env.K208_LIVE_URL ??
          server.resolvedUrls.local[0] + (existsSync(join(dir, "index.html")) ? "" : "harpsichord.html");
        await page.goto(url + "?live=1");
        await page.waitForSelector("#manualKeys button");
        const notes = page.locator("#liveNotes");
        await page.keyboard.down("a");
        await page.keyboard.down("d");
        await page.keyboard.down("g");
        await page.waitForFunction(() => window.energy?.() > 0.01);
        await page.waitForSelector('#model[data-view="keys"]', { state: "visible" });
        assert.equal((await notes.textContent()).replace(/\s+/g, " "), "C4 E4 G4");
        await page.keyboard.up("a");
        await page.keyboard.up("d");
        await page.keyboard.up("g");
        await page.waitForFunction(
          () => window.energy() < 1e-7 && document.querySelector("#liveEnergy").textContent === "0 µJ",
        );
        // The lower manual remains depressed while the upper range moves.
        await page.keyboard.down("c");
        await page.keyboard.down("d");
        assert.equal(await notes.textContent(), "C3  E4");
        await page.keyboard.press("x");
        await page.keyboard.down("a");
        assert.equal(await notes.textContent(), "C3  E4  C5");
        await page.keyboard.up("c");
        await page.keyboard.up("a");
        await page.keyboard.up("d");
        assert.equal(await notes.textContent(), "Ready to play");
        await page.keyboard.press("z");
        await page.keyboard.press("z");
        await page.keyboard.press("z");
        assert.equal(await page.locator("#bassKeys").isVisible(), false);
        await page.keyboard.press("x");
        await page.click('[data-ranks="2"]');
        const key = (n) => page.locator('#manualKeys [data-key="' + n + '"]');
        await page.keyboard.down("a");
        await key(48).hover();
        await page.mouse.down();
        await page.keyboard.up("a");
        assert.equal(await notes.textContent(), "C3");
        await key(49).hover();
        assert.equal(await notes.textContent(), "C♯3");
        await page.mouse.up();
        assert.equal(await notes.textContent(), "Ready to play");
        await page.setViewportSize({ width: 390, height: 844 });
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
        await page.locator("#strike").selectOption("1");
        await page.locator('#bassKeys [data-key="36"]').tap();
        await page.waitForFunction(() => window.energy() > 1e-4);
        await key(52).tap();
        await page.waitForFunction(() => window.energy() > 1e-4);
        await page.keyboard.down("s");
        await page.keyboard.press("Escape");
        await page.keyboard.up("s");
        assert.equal(await notes.textContent(), "Ready to play");
        assert.ok(files.some((f) => f.endsWith(".wasm")));
        assert.deepEqual(
          files.filter((f) => /\.(flac|wav|mp3|ogg)$/.test(f)),
          [],
        );
        assert.deepEqual(files.filter((f) => f.endsWith(".gz") && !f.endsWith("-score.json.gz")), []);
        await page.click("#liveSwitch");
        await page.waitForSelector("#play:enabled");
        await page.waitForFunction(() => !document.querySelector("#message").textContent);
        assert.ok(files.some((f) => f.includes("-keys-")));
        assert.equal(await page.locator("#manual").isVisible(), false);
        await page.click("#liveSwitch");
        await page.keyboard.down("a");
        await page.waitForFunction(() => window.energy() > 0.01);
        await page.keyboard.up("a");
        assert.deepEqual(errors, []);
      } finally {
        await browser.close();
        await server.close();
      }
    },
  );
}
