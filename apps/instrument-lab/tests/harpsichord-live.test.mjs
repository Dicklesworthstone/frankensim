// Use the same k208_build.mjs output as harpsichord.test.mjs or a deployed K208_LIVE_URL.
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { join, dirname, basename } from "node:path";
import { readFile } from "node:fs/promises";
import { gunzipSync } from "node:zlib";
import { preview } from "vite";
import { silenceSpeakers } from "./silent-speakers.mjs";

const dir = process.env.K208_SITE;
const liveUrl = process.env.K208_LIVE_URL?.trim();
for (const engine of ["chromium", "webkit"]) {
  test(
    "G3. " + engine + " live audio, keyboard, glissando, touch and return to score",
    { skip: !dir && !liveUrl },
    async () => {
      const driver = (await import(process.env.PLAYWRIGHT_MODULE ?? "playwright"))[engine];
      const server = liveUrl ? null : await preview({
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
        const page = await browser.newPage({
          viewport: { width: 1280, height: 850 },
          hasTouch: true,
          userAgent: liveUrl ? "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)" : undefined,
        });
        const errors = [],
          files = [];
        page.on("pageerror", (e) => errors.push(e.message));
        page.on("console", (m) => {
          if (m.type() === "error" && m.text().includes("GPU_TARGET_BUDGET")) errors.push(m.text());
        });
        page.on("request", (r) => files.push(new URL(r.url()).pathname));
        // WebKit has no --mute-audio. The recital is not a worklet, so the tap below misses it.
        await page.addInitScript(silenceSpeakers);
        await page.addInitScript(() => {
          // Only the ports are virtual. Keep the browser's real worklet and synth.
          const inputs = new Map(["keys", "keys/2"].map((id) => [
            id, Object.assign(new EventTarget(), {
              id, name: "Keyboard", state: "connected", connection: "open",
              async open() { return this; },
            }),
          ]));
          const access = Object.assign(new EventTarget(), { inputs });
          window.midiPermission = "prompt";
          Object.defineProperty(navigator, "permissions", { value: {
            query: async () => ({ state: window.midiPermission }),
          } });
          Object.defineProperty(navigator, "requestMIDIAccess", { configurable: true, value: async () => access });
          window.midi = (id, ...bytes) => inputs.get(id).dispatchEvent(
            Object.assign(new Event("midimessage"), { data: Uint8Array.from(bytes) }),
          );
          window.plug = (id, state) => {
            inputs.get(id).state = state;
            access.dispatchEvent(new Event("statechange"));
          };
          // Tap the real stereo node before the device mixer. Silence the test speaker.
          const connect = AudioWorkletNode.prototype.connect;
          AudioWorkletNode.prototype.connect = function (dest, ...args) {
            if (dest !== this.context.destination) return connect.call(this, dest, ...args);
            window.manualPort = this.port;
            window.manualContext = this.context;
            window.strokes = [];
            window.releases = [];
            window.fingers = undefined;
            this.port.addEventListener("message", ({ data }) => {
              if (data.contact) window.fingers = data.contact;
            });
            const post = this.port.postMessage.bind(this.port);
            this.port.postMessage = (message) => {
              if (message?.velocity > 0) window.strokes.push(message);
              if (message?.velocity === 0) window.releases.push(message);
              post(message);
            };
            // Record the first moving keys on the audio clock. A stale tap
            // can finish before the next animation frame.
            window.firstKeys = undefined;
            const firstMotion = ({ data }) => {
              if (!data.field) return;
              const moving = [];
              for (let i = 0; i < 112; i += 2)
                if (data.field[i] || data.field[i + 1]) moving.push(36 + i / 2);
              if (!moving.length) return;
              window.firstKeys = moving;
              this.port.removeEventListener("message", firstMotion);
            };
            this.port.addEventListener("message", firstMotion);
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
        const url = new URL(liveUrl ||
          server.resolvedUrls.local[0] + (existsSync(join(dir, "index.html")) ? "" : "harpsichord.html"));
        url.searchParams.set("live", "1");
        await page.goto(url.href);
        await page.waitForSelector("#manualKeys button");
        const notes = page.locator("#liveNotes");
        await page.keyboard.down("a");
        await page.keyboard.down("d");
        await page.keyboard.down("g");
        await page.waitForFunction(() => window.energy?.() > 0.01);
        await page.waitForSelector('#model[data-view="keys"]', { state: "visible" });
        assert.equal((await notes.textContent()).replace(/\s+/g, " "), "C4 E4 G4");
        // Interrupt the real audio clock mid-chord. Key-up still belongs
        // to the sounding strings, but the last energy reading is stale.
        await page.evaluate(() => window.manualContext.suspend());
        await page.waitForFunction(() => document.querySelector("#liveEnergy").textContent === "—");
        assert.match(await page.locator("#liveStatus").textContent(), /paused/i);
        await page.keyboard.up("a");
        await page.keyboard.up("d");
        await page.keyboard.up("g");
        assert.equal(await notes.textContent(), "Audio paused");
        await page.evaluate(() => window.manualContext.resume());
        await page.waitForFunction(() => document.querySelector("#liveNotes").textContent === "Ready to play");
        if (engine === "chromium") {
          // Move the live canvas between screens without resizing its CSS box.
          const session = await page.context().newCDPSession(page);
          await session.send("Emulation.setDeviceMetricsOverride", {
            ...page.viewportSize(), deviceScaleFactor: 2, mobile: false,
          });
          await page.waitForFunction(() => {
            const c = document.querySelector("#model");
            return devicePixelRatio === 2 && c.width === c.clientWidth * 2 && c.height === c.clientHeight * 2;
          });
          await session.detach();
        }
        const waitForQuiet = () =>
          page.waitForFunction(
            () => window.energy() < 1e-7 && document.querySelector("#liveEnergy").textContent === "0 µJ",
          );
        await waitForQuiet();
        // G3. Change keyboards mid-chord and keep a shared typing note.
        await page.click("#liveMidi");
        await page.waitForFunction(() => document.querySelector("#midiDevice").options.length === 3);
        const device = page.getByRole("combobox", { name: "MIDI input" });
        assert.equal(new Set(await device.locator("option").allTextContents()).size, 3);
        assert.equal(await device.inputValue(), "");
        const played = await page.locator("#liveTouch").isVisible();
        const arms = await page.locator("#manual p[data-arms]").evaluate(el => !el.hidden);
        assert.equal(await page.locator("#releaseSpeed").isVisible(), played);
        assert.equal(await page.locator("#liveWeight").isVisible(), played);
        if (played) {
          // Lower-zone manager and member, followed by key pressure.
          // Read the solved load after the arrival transient, not merely
          // the UI echo of the bytes. Both inputs address middle C.
          await page.evaluate(() => {
            window.midi("keys", 0xb0, 68, 127);
            window.midi("keys", 0xd1, 32);
            window.midi("keys", 0x91, 60, 91);
            window.midi("keys", 0xb0, 68, 0);
          });
          const note = await page.evaluate(() => window.strokes.at(-1));
          assert.equal(note.pressure, 32 / 127);
          assert.equal(note.pose.length, arms ? 10 : 8);
          await page.waitForFunction(() => window.fingers?.[24 * 12 + 11] &&
            window.manualContext.currentTime > window.strokes.at(-1).frame / 48000 + .19);
          const initial = await page.evaluate(() => window.fingers[24 * 12 + 7]);
          if (arms) {
            assert.ok(note.pose[8] > 0 && note.pose[9] > 0);
            const side = note.pose[0] < 5 ? 0 : 1;
            await page.waitForFunction(i => {
              const trace = window.fingers;
              const wrists = 56 * 12;
              return trace.length === wrists + 4 && trace[wrists + 1 + 2*i] > 0 &&
                trace[wrists + 1 + 2*i] === trace[24 * 12 + 7] && trace[wrists + 3 - 2*i] === 0;
            }, side);
            assert.match(await page.textContent("#liveTouch"), /Wrist rise/);
          }
          await page.evaluate(() => {
            window.midi("keys", 0xa1, 60, 68);
            window.midi("keys", 0xd0, 59);
          });
          await page.waitForFunction(v => window.fingers[24 * 12 + 7] > v + .42, initial);
          await page.evaluate(() => {
            window.midi("keys", 0xb0, 121, 0);
            window.midi("keys", 0xb1, 121, 0);
          });
          await page.waitForFunction(() => window.fingers[24 * 12 + 7] < .65);
          await page.evaluate(() => window.midi("keys", 0x81, 60, 127));
          assert.equal(await page.evaluate(() => window.releases.at(-1).lift), .35);
          await page.waitForFunction(() => window.fingers[24 * 12 + 11] === 0);
          // An independent CC 68 switch links the release on the other
          // input. CC 74 stays local, with a member overriding its zone.
          await page.evaluate(() => {
            window.midi("keys/2", 0xb0, 68, 127);
            window.midi("keys/2", 0xb0, 74, 64);
            window.midi("keys", 0xb0, 74, 127);
            window.midi("keys", 0xb1, 74, 0);
            window.midi("keys", 0x91, 60, 80);
            window.midi("keys/2", 0xb0, 68, 0);
            window.midi("keys", 0xb1, 121, 0);
          });
          assert.equal(await page.evaluate(() => window.strokes.at(-1).pose[6]), 1);
          await page.waitForFunction(() => window.fingers[24 * 12 + 7] > 0);
          await page.evaluate(() => window.midi("keys", 0x81, 60, 127));
          assert.equal(await page.evaluate(() => window.releases.at(-1).lift), .35);
          await page.waitForFunction(() => window.fingers[24 * 12 + 11] === 0);
          for (const stiffness of [2.2, 1.6]) {
            await page.evaluate(() => window.midi("keys", 0x91, 60, 80));
            assert.equal(await page.evaluate(() => window.strokes.at(-1).pose[6]), stiffness);
            await page.waitForFunction(() => window.fingers[24 * 12 + 7] > 0);
            await page.evaluate(() => {
              window.midi("keys", 0x81, 60, 127);
              window.midi("keys", 0xb0, 121, 0);
            });
            assert.equal(await page.evaluate(() => window.releases.at(-1).lift), 1);
            await page.waitForFunction(() => window.fingers[24 * 12 + 11] === 0);
          }
          // Change load *during* a stroke without rebuilding the finger.
          // The extra load leaves when the slider returns to zero.
          await page.locator("#liveStiffness").selectOption("1");
          await page.keyboard.down("a");
          assert.equal(await page.evaluate(() => window.strokes.at(-1).pose[6]), 1);
          await page.waitForFunction(() => window.fingers[24 * 12 + 7] > 0 &&
            window.manualContext.currentTime > window.strokes.at(-1).frame / 48000 + .19);
          const relaxed = await page.evaluate(() => window.fingers[24 * 12 + 7]);
          await page.locator("#liveWeight").fill("100");
          await page.waitForFunction(v => window.fingers[24 * 12 + 7] > v + .4, relaxed);
          await page.locator("#liveWeight").fill("0");
          await page.waitForFunction(v => window.fingers[24 * 12 + 7] < v + .1, relaxed);
          await page.keyboard.up("a");
          await page.waitForFunction(() => window.fingers[24 * 12 + 11] === 0);
          await page.locator("#liveStiffness").selectOption("1.6");
          // The same typing note can have three different releases.
          // MIDI note-off above supplies its own velocity.
          for (const value of ["0", "1", "0.55"]) {
            await page.locator("#releaseSpeed").selectOption(value);
            await page.keyboard.down("a");
            await page.waitForFunction(() => window.fingers[24 * 12 + 7] > 0);
            await page.keyboard.up("a");
            assert.equal(await page.evaluate(() => window.releases.at(-1).lift), Number(value));
            await page.waitForFunction(() => window.fingers[24 * 12 + 11] === 0);
          }
          await waitForQuiet();
        }
        // Same key, channel and display name on two devices. The wheel
        // moves the stops and a manager's expression lightens only its zone.
        await page.evaluate(() => {
          window.midi("keys", 0xb0, 1, 127);
          window.midi("keys", 0xb0, 11, 63);
          window.midi("keys", 0xb0, 43, 127);
          window.midi("keys", 0x9f, 60, 100);
        });
        assert.match(await page.locator("#midiState").textContent(), /1 · Keyboard · Ch 16 · C4 · touch 50/);
        const stroke = await page.evaluate(() => window.strokes.at(-1));
        assert.equal(stroke.key, 60);
        assert.equal(stroke.ranks, 2);
        assert.ok(Math.abs(stroke.velocity - (100 / 127) * (8191 / 16383)) < 1e-12);
        assert.equal(await page.getAttribute('[data-ranks="2"]', "aria-pressed"), "true");
        await page.waitForFunction(() => window.energy() > 0.001);
        await page.evaluate(() => {
          window.midi("keys/2", 0x9f, 60, 100);
          window.midi("keys", 0x90, 64, 110);
          window.midi("keys", 0xbf, 123, 0);
        });
        assert.equal(await notes.textContent(), "C4  E4");
        await page.evaluate(() => {
          window.plug("keys", "disconnected");
          window.midi("keys", 0x90, 65, 91);
        });
        assert.equal(await notes.textContent(), "C4");
        await page.evaluate(() => {
          window.midi("keys/2", 0xbf, 120, 0);
          window.midi("keys/2", 0x90, 92, 127);
        });
        assert.equal(await notes.textContent(), "Ready to play");
        assert.match(await page.locator("#midiState").textContent(), /Outside C2–G6/);
        await page.evaluate(() => window.plug("keys", "connected"));
        await page.waitForFunction(() => document.querySelector("#midiDevice").options.length === 3);
        await page.evaluate(() => {
          window.midi("keys", 0xb0, 1, 64);
          window.midi("keys", 0x9f, 60, 100);
          window.midi("keys", 0x9f, 60, 0);
        });
        assert.match(await page.locator("#midiState").textContent(), /touch 100/);
        assert.equal(await notes.textContent(), "Ready to play");
        assert.equal(await page.getAttribute('[data-ranks="3"]', "aria-pressed"), "true");
        await waitForQuiet();
        await page.keyboard.down("a");
        await page.evaluate(() => {
          window.midi("keys", 0x90, 60, 92);
          window.midi("keys", 0x91, 64, 95);
          window.midi("keys", 0xa1, 64, 105);
          window.midi("keys", 0xb0, 11, 1);
        });
        assert.equal(await notes.textContent(), "C4  E4");
        await device.selectOption("keys/2");
        assert.equal(await notes.textContent(), "C4");
        await page.keyboard.up("a");
        await waitForQuiet();
        await page.evaluate(() => {
          window.midi("keys", 0x81, 64, 40);
          window.midi("keys", 0xb0, 11, 127);
          window.midi("keys", 0x90, 60, 100);
          window.midi("keys/2", 0x91, 67, 100);
        });
        assert.equal(await notes.textContent(), "G4");
        await page.waitForFunction(() => window.energy() > 0.01);
        await page.evaluate(() => window.plug("keys/2", "disconnected"));
        assert.equal(await notes.textContent(), "Ready to play");
        assert.equal(await device.inputValue(), "keys/2");
        assert.ok(await device.locator("option:checked").isDisabled());
        await device.selectOption("keys");
        await page.evaluate(() => {
          window.plug("keys/2", "connected");
          window.midi("keys/2", 0x91, 67, 100);
          window.midi("keys", 0x91, 64, 100);
        });
        assert.equal(await notes.textContent(), "E4");
        if (played) assert.equal(await page.evaluate(() => window.strokes.at(-1).pressure), 0);
        assert.match(await page.locator("#midiState").textContent(), /touch 100/);
        await page.keyboard.down("a");
        await page.click("#liveMidi");
        assert.equal(await notes.textContent(), "C4");
        await page.keyboard.up("a");
        assert.equal(await notes.textContent(), "Ready to play");
        assert.ok(await device.isHidden());
        await waitForQuiet();
        // Two accessible activations before the first tap's release timer.
        // On a shared rocker the bar must come back before the second
        // stroke. The earlier cam moved the ranks independently.
        await page.evaluate(() => {
          const c4 = document.querySelector('#manualKeys [data-key="60"]');
          const strike = document.querySelector("#strike");
          // Capture the overlap on the audio clock, even if the display misses it.
          const port = window.manualPort;
          let row;
          const capture = ({ data: { field, contact } }) => {
            if (!field) return;
            if (contact) {
              if (field[48] && field[49] && contact[24 * 12 + 7] > 0) row = field[224 + 24];
              const dip = contact[24 * 12];
              if (dip > .016 && !window.dipped) {
                window.dipped = true;
                window.attacks++;
              }
              if (dip < .008) window.dipped = false;
            } else if (field[48] > field[49] && field[49] > 0) row = field[224 + 24];
          };
          window.attacks = 0;
          port.addEventListener("message", capture);
          window.finishRepeat = () => {
            port.removeEventListener("message", capture);
            return row;
          };
          document.querySelector('[data-ranks="1"]').click();
          strike.value = "1";
          c4.click();
          document.querySelector('[data-ranks="2"]').click();
          strike.value = "0.24";
          c4.click();
          document.querySelector('[data-ranks="3"]').click();
          strike.value = "0.71";
        });
        await page.waitForFunction(() => document.querySelector("#liveNotes").textContent === "Ready to play");
        if (played) await page.waitForFunction(() => window.attacks === 2);
        assert.equal(await page.evaluate(() => window.finishRepeat()), 1);
        await waitForQuiet();
        const key = (n) => page.locator('#manualKeys [data-key="' + n + '"]');
        // Holding a focused button is one stroke, even across auto-repeat
        // and the release deadline used for assistive clicks.
        for (const code of ["Enter", "NumpadEnter", "Space"]) {
          await key(60).focus();
          await page.keyboard.down(code);
          assert.equal(await notes.textContent(), "C4");
          await page.keyboard.down(code);
          await page.locator("#octUp").focus();
          await page.keyboard.down(code);
          await page.waitForTimeout(450);
          assert.equal(await notes.textContent(), "C4");
          await page.keyboard.up(code);
          assert.equal(await notes.textContent(), "Ready to play");
          assert.equal(await page.locator("#octave").textContent(), "C4");
          // Escape ends the sound, but the physical key is still down.
          await key(60).focus();
          await page.keyboard.down(code);
          await page.keyboard.press("Escape");
          await page.locator("#octUp").focus();
          await page.keyboard.down(code);
          await page.keyboard.up(code);
          assert.equal(await page.locator("#octave").textContent(), "C4");
        }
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
        await page.keyboard.down("a");
        await key(48).hover();
        await page.mouse.down();
        await page.keyboard.up("a");
        assert.equal(await notes.textContent(), "C3");
        await key(49).hover();
        assert.equal(await notes.textContent(), "C♯3");
        await page.keyboard.press("Escape");
        await key(50).hover();
        assert.equal(await notes.textContent(), "Ready to play");
        await page.mouse.up();
        await page.mouse.down();
        assert.equal(await notes.textContent(), "D3");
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
        // A board for the wrong bridge still plays. Check the coefficients
        // actually requested by the manual against the recorded construction.
        if (!liveUrl) {
          const score = files.find((f) => f.endsWith("-score.json.gz"));
          const data = await readFile(join(dir, "data/k208-cantabile", basename(score)));
          const { card, arm } = JSON.parse(gunzipSync(data));
          assert.equal(arms, !!arm);
          // A played arm needs both sets of modes, including the stop rail.
          const expected = arm ? "harpsichordCoupled.bin" :
            card.section_m ? "harpsichordPlaned.bin" :
            card.bridge_height_m === 0.01825 ? "harpsichordTall.bin" : "harpsichordLive.bin";
          const tables = files.filter((f) => f.endsWith(".bin"));
          assert.equal(tables.length, 1);
          const served = await readFile(join(dir, "assets", basename(tables[0])));
          const original = await readFile(new URL("../src/" + expected, import.meta.url));
          assert.ok(served.equals(original), "wrong board for the recorded bridge");
        }
        assert.deepEqual(
          files.filter((f) => /\.(flac|wav|mp3|ogg)$/.test(f)),
          [],
        );
        assert.deepEqual(files.filter((f) => f.endsWith(".gz") && !f.endsWith("-score.json.gz")), []);
        // The recorded motion is optional for live play. A missing or
        // stalled score must leave the independent keyboard accessible.
        // The page asks for a lost score again until the keyboard is back.
        const motion = "**/*-keys-*.gz";
        await page.route(motion, (route) => route.abort(), { times: 1 });
        await page.click("#liveSwitch");
        await page.waitForFunction(() => document.querySelector("#message").textContent.includes("connection was lost"));
        await page.evaluate(() => { window.midiPermission = "granted"; });
        await page.click("#liveSwitch");
        assert.ok(await page.locator("#manual").isVisible());
        await page.waitForFunction(() => document.querySelector("#midiDevice").options.length === 3 &&
          document.querySelector("#liveMidi").getAttribute("aria-pressed") === "true");
        const stalled = Promise.withResolvers();
        const requested = page.waitForRequest(motion);
        await page.route(motion, (route) => stalled.promise.then(() => route.abort()), { times: 1 });
        await page.click("#liveSwitch");
        await requested;
        // A pin made before the first frame must still identify a real key.
        await page.click('#views [data-view="release"]');
        await page.click("#tickAhead");
        const stepped = Number(await page.locator("#micro").inputValue());
        await page.click("#touching");
        assert.equal(Number(await page.locator("#micro").inputValue()), stepped - 1);
        await page.click("#escaped");
        assert.equal(Number(await page.locator("#micro").inputValue()), stepped);
        await page.click('#views [data-view="bridge"]');
        assert.equal(await page.locator("#watch").inputValue(), "57"); // Opening A3
        await page.evaluate(() => Object.defineProperty(navigator, "requestMIDIAccess", { value: undefined }));
        await page.click("#liveSwitch");
        assert.ok(await page.locator("#manual").isVisible());
        assert.ok(await page.locator("#liveMidi").isHidden());
        assert.match(await page.locator("#midiState").textContent(), /Web MIDI unavailable/);
        const abandoned = page.waitForEvent("requestfailed", (r) => r.url().includes("-keys-"));
        stalled.resolve();
        await abandoned;
        await page.keyboard.down("a");
        await page.waitForFunction(() => window.firstKeys && window.energy?.() > 0.01);
        await page.keyboard.up("a");
        assert.equal(await page.locator("#message").textContent(), "");
        await page.click("#liveSwitch");
        await page.waitForSelector("#play:enabled");
        await page.waitForFunction(() => !document.querySelector("#message").textContent);
        assert.ok(files.some((f) => f.includes("-keys-")));
        assert.equal(await page.locator("#manual").isVisible(), false);
        // The previous analyser may still contain audio from the last tap.
        await page.evaluate(() => { window.energy = undefined; });
        // A held Enter should switch modes once, even across initialization.
        await page.focus("#liveSwitch");
        await page.keyboard.down("Enter");
        await page.keyboard.down("Enter");
        await page.keyboard.up("Enter");
        assert.ok(await page.locator("#manual").isVisible());
        await page.keyboard.down("a");
        await page.waitForFunction(() => window.energy?.() > 0.01);
        await page.keyboard.up("a");
        // A stalled construction fetch must not follow us back into live play.
        const cancelled = page.waitForEvent("requestfailed", (r) => r.url().endsWith(".bin"));
        const blocked = Promise.withResolvers();
        const download = Promise.withResolvers();
        const opening = page.waitForRequest("**/*.bin");
        let attempts = 0;
        await page.route("**/*.bin", async (route) => {
          if (++attempts === 1) {
            await cancelled;
          } else if (attempts === 2) {
            await blocked.promise;
            await route.abort();
          } else {
            await download.promise;
            await route.continue();
          }
        });
        await page.setViewportSize({ width: 844, height: 390 });
        await page.reload();
        await opening;
        await page.click("#liveSwitch");
        await cancelled;
        // Fail the new request with a key already down. The retry must
        // discard this stroke and any input while audio was unavailable.
        const reopened = page.waitForRequest("**/*.bin");
        await page.click("#liveSwitch");
        await reopened;
        await key(60).waitFor();
        await page.keyboard.down("a");
        blocked.resolve();
        const retry = page.getByRole("button", { name: "Retry audio" });
        await retry.waitFor();
        await page.keyboard.down("d");
        assert.equal(await notes.textContent(), "Audio unavailable");
        assert.equal(await page.locator('#manual [data-key][aria-pressed="true"]').count(), 0);
        await retry.click();
        // A tap released during loading must not turn into a chord with G.
        await page.keyboard.press("s");
        await page.keyboard.down("g");
        assert.equal(await notes.textContent(), "G4");
        download.resolve();
        await page.waitForFunction(() => document.querySelector("#liveStatus").textContent.includes("48 kHz"));
        assert.equal(await page.locator("#liveHeading").isVisible(), false);
        await page.waitForFunction(() => window.firstKeys && window.energy() > 0.01);
        assert.deepEqual(await page.evaluate(() => window.firstKeys), [67]);
        await page.keyboard.up("g");
        await page.keyboard.up("a");
        await page.keyboard.up("d");
        assert.equal(await notes.textContent(), "Ready to play");
        // The return stroke has a longer range than the attack. Check the
        // rendered sample as well as the control after visiting the keyboard.
        await page.click("#liveSwitch");
        await page.waitForSelector("#play:enabled");
        await page.click('#views [data-view="jack"]');
        await page.waitForSelector("#detail[data-sample]");
        await page.click("#return");
        await page.locator("#micro").evaluate((slider) => {
          slider.value = "359";
          slider.dispatchEvent(new Event("input"));
        });
        await page.waitForSelector('#detail[data-sample="359"]');
        await page.click("#liveSwitch");
        await page.click("#liveSwitch");
        await page.waitForSelector("#detail[data-sample]");
        assert.equal(await page.locator("#return").getAttribute("aria-pressed"), "true");
        assert.equal(await page.locator("#detail").getAttribute("data-sample"), "359");
        assert.deepEqual(errors, []);
      } finally {
        await browser.close();
        await server?.close();
      }
    },
  );
}
