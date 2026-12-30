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
import { silenceSpeakers } from "./silent-speakers.mjs";
import { jointPose, liveGrip, manualKeys } from "../src/anatomy/manual.js";

const dir = process.env.K208_SITE;
const publicPage = dir && existsSync(join(dir, "index.html"));
const sha = (b) => createHash("sha256").update(b).digest("hex");
const library = process.env.PLAYWRIGHT_MODULE ?? "playwright";
const read = (name) => readFile(join(dir, "data", "k208-cantabile", name));
test("G3. Chord extensions leave held fingertips on their own keys", () => {
  const keys = manualKeys(36, 56, 42.5, 738.5, 9.82);
  for (const chord of [[60, 61, 62], [36, 43, 48, 60, 64, 67, 72], [84, 86, 88, 89, 91]]) {
    const palms = [[261.75, -18, 52], [506.75, -18, 52]], held = [];
    for (const n of chord) {
      // The wrist can shift above the held keys as in the live player.
      const tips = held.map(h => [...h.land]);
      const g = liveGrip(keys[n - 36], 411.75, held, palms);
      assert.ok(!g.isolated && !held.some(h => h.id === g.id));
      assert.deepEqual(held.map(h => h.land), tips);
      palms[g.side < 0 ? 0 : 1] = g.palm;
      for (const h of held) if (h.side === g.side) h.palm = g.palm;
      held.push(g);
      for (const h of held) {
        const palm = palms[h.side < 0 ? 0 : 1];
        const key = keys[h.key - 36];
        assert.ok(Math.abs(h.land[0] - key.x) <= 4.001 && h.land[2] === key.z);
        assert.ok(jointPose(palm, h.land, h.d, h.side).error < 0.001);
      }
    }
  }
});
const study = dir && join(dir, "hands", "data", "k208-cantabile");
test("G5. Voicing changes quill escapes under the same two hands", { skip: !study || !existsSync(study) }, async () => {
  const catalog = JSON.parse(await readFile(join(study, "catalog.json")));
  assert.equal(catalog.length, 2);
  const decode = async a => {
    const data = await readFile(join(study, a.file));
    assert.equal(sha(data), a.sha);
    const raw = gunzipSync(data);
    assert.equal(sha(raw), a.decoded);
    return raw;
  };
  const [a, b] = await Promise.all(catalog.map(async entry => {
    const t = JSON.parse(await decode(entry));
    assert.equal(t.id, entry.id);
    assert.equal(t.events.length, 1043);
    assert.equal(t.escapes.length, 2 * t.events.length);
    assert.equal(t.levers.length, 56);
    assert.equal(t.edgeRows, 1024);
    assert.deepEqual([t.attackRows, t.returnRows], [513, 512]);
    assert.equal((await decode(t.assets.pivot)).length, 56 * Math.floor(t.rate * t.seconds / 800));
    for (let i = 0; i < t.events.length; i += 32) {
      const strip = await decode(t.assets["finger-" + i / 32]);
      const stride = 24 * t.gripRows;
      assert.equal(strip.length, stride * Math.min(32, t.events.length - i));
      for (let offset = 0; offset < strip.length; offset += stride) {
        let load = 0, lifting = false;
        for (let j = offset; j < offset + stride; j += 24) {
          load = Math.max(load, strip.readInt16LE(j + 16));
          lifting ||= strip.readInt16LE(j) < 0;
        }
        assert.ok(load > 0 && lifting, "Missing finger pressure or release on " + (i + offset / stride));
      }
    }
    return t;
  }));
  assert.deepEqual(a.events, b.events);
  assert.deepEqual(a.levers, b.levers);
  assert.notEqual(a.assets.room.pcm, b.assets.room.pcm);
  assert.notEqual(a.assets["finger-0"].decoded, b.assets["finger-0"].decoded);
  assert.notDeepEqual(a.escapes.map(q => q[0]), b.escapes.map(q => q[0]));
});
async function performances() {
  const catalog = JSON.parse(await read("catalog.json"));
  return Promise.all(
    catalog.map(async (entry) => {
      const data = await read(entry.file);
      assert.equal(sha(data), entry.sha);
      const json = gunzipSync(data);
      assert.equal(sha(json), entry.decoded);
      const t = JSON.parse(json);
      assert.equal(t.id, entry.id);
      assert.equal(t.wood, entry.wood);
      return t;
    }),
  );
}
test("G5. Each soundboard binds every audio and motion asset", { skip: !dir }, async () => {
  const [a, b, c, d, metal, lower] = await performances();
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
  const all = [a, b, c, d];
  if (metal) {
    all.push(metal, lower);
    assert.equal(new Set(all.map((t) => t.id)).size, 6);
    assert.deepEqual(metal.frequencies, lower.frequencies);
    assert.notDeepEqual(a.frequencies, metal.frequencies);
    assert.notDeepEqual(metal.escapes, lower.escapes);
    for (const t of [metal, lower]) {
      assert.equal(t.card.rho, 13600);
      assert.equal(t.card.proof_pa, 900e6);
      assert.equal(t.card.concert_hz, 440);
      assert.equal(t.card.bridge_modulus_pa, t.card.el);
      assert.equal(t.card.leaf_e, t.card.el);
      assert.notEqual(t.assets.room.pcm, a.assets.room.pcm);
      for (const [i, w] of t.wires.entries()) {
        assert.ok(Math.abs(w.length * 1.5 - a.wires[i].length) < 1e-9);
        const area = (Math.PI * w.diameter ** 2) / 4;
        const f = Math.sqrt((w.tension + w.ei * (Math.PI / w.length) ** 2) / w.mu) / (2 * w.length);
        assert.ok(Math.abs(f - 440 * 2 ** ((w.key - 69) / 12)) < 1e-8);
        assert.ok(w.tension / area < t.card.proof_pa);
      }
    }
  }
  for (const t of all) {
    assert.deepEqual(t.events, a.events);
    assert.deepEqual(t.arm, a.arm);
    assert.equal(t.edition, a.edition);
    assert.equal(t.volumes, t.card.scale_ratio ? 97 : 134);
    assert.equal(t.frequencies.length, 24);
    assert.equal(t.assets.room.channels, 2);
    assert.equal(t.assets.seat.channels, 1);
    assert.equal(t.assets.direct.channels, 1);
    assert.ok(t.assets.modes && t.assets["cycle-0"] && t.assets["wave-0"]);
    for (const field of ["cycle", "wave", "jack", "edge", "flight"]) {
      const chunks = Object.keys(t.assets).filter((n) => n.startsWith(field + "-"));
      assert.equal(chunks.length, Math.ceil(t.escapes.length / 64));
    }
    assert.equal(t.events.length, t.edition === "articulated" ? 1045 : 1043);
    assert.equal(t.escapes.length, 2 * t.events.length);
    const width = t.edgeRows ?? 512;
    assert.equal(width, t.levers ? 1024 : 512);
    if (t.levers) {
      assert.equal(t.levers.length, 56);
      assert.equal(t.articulation.length, t.events.length);
      for (const [i, [press, lift, back, front, b, f]] of t.articulation.entries()) {
        const event = t.events[i];
        assert.ok(press >= Math.round(t.rate * event.on) && press < lift);
        assert.ok(lift <= Math.round(t.rate * (event.off + event.lift)));
        assert.ok(back <= t.escapes[2*i][0] && t.escapes[2*i][0] < b);
        assert.ok(front <= t.escapes[2*i+1][0] && t.escapes[2*i+1][0] < f);
        assert.ok(Math.max(b, f) > lift, "the jack descends after unloading");
      }
    }
    if (t.arm) {
      const trace = gunzipSync(await read(t.assets.backing.file));
      assert.equal(trace.length, 8 * Math.ceil(t.seconds * 1000));
      for (const hand of [0, 1]) {
        let recoil = 0, load = 0;
        for (let j = hand*4; j < trace.length; j += 8) {
          recoil = Math.max(recoil, Math.abs(trace.readInt16LE(j)));
          load = Math.max(load, trace.readInt16LE(j+2));
        }
        assert.ok(recoil > 0 && load > 0);
      }
    }
    assert.equal(
      Object.keys(t.assets).filter((k) => k.startsWith("rays-")).length,
      Math.ceil(Math.floor((t.rate * t.seconds) / 800) / 480),
    );
    // Both traces start four milliseconds before the FIRST slip.
    // Check both sides of every measured release after quantisation.
    for (let first = 0; first < t.escapes.length; first += 64) {
      const edge = gunzipSync(await read(t.assets["edge-" + first / 64].file));
      const stop = Math.min(first + 64, t.escapes.length);
      assert.equal(edge.length, (stop - first) * width * 8 * 2);
      for (let j = first; j < stop; j++) {
        const [release, , , , work, energy] = t.escapes[j];
        const e = t.events[Math.floor(j / 2)];
        assert.ok(release > Math.round(e.on * t.rate) && release < Math.round(e.off * t.rate));
        assert.ok(work > 0 && energy > 0, `${t.id} quill ${j} at ${e.on} s`);
        const k = 192 + release - Math.min(release, t.escapes[j ^ 1][0]);
        assert.ok(k >= 192 && k < width);
        const offset = ((j - first) * width + k) * 16;
        assert.ok(edge.readInt16LE(offset - 16 + 10) > 0);
        assert.equal(edge.readInt16LE(offset + 10), 0);
        assert.equal(edge.readInt16LE(offset + 12), 0);
      }
    }
    assert.equal(t.wires.length, 112);
    for (const asset of Object.values(t.assets)) {
      assert.equal(asset.take, t.id);
      assert.equal(sha(await read(asset.file)), asset.sha);
    }
  }
});
test("G3. The two statements preserve the reading with different pacing", { skip: !dir }, async () => {
  const [t] = await performances();
  const right = (bar) => t.events.filter((e) => e.playBar === bar && !e.hand);
  const left = (bar) => t.events.filter((e) => e.playBar === bar && e.hand);
  const keys = (notes) => notes.map((e) => e.key);
  const fingers = t.edition === "articulated";
  const soundOverlap = (a, b) => {
    const i = t.events.indexOf(a), j = 2 * t.events.indexOf(b);
    return Math.max(...t.articulation[i].slice(4)) - Math.min(t.escapes[j][0], t.escapes[j+1][0]);
  };
  for (const bar of [1, 15]) {
    const [, , lean, resolution, pickup, last] = right(bar);
    assert.deepEqual(keys([lean, resolution, pickup, last]), [78, 76, 74, 73]);
    assert.ok(lean.off > resolution.on + 0.1 && lean.off < resolution.off);
    if (fingers) {
      assert.ok(soundOverlap(resolution, pickup) > 0);
      assert.ok(soundOverlap(last, left(bar + 1)[0]) > 0);
    } else assert.ok(resolution.off < pickup.on && last.off < left(bar + 1)[0].on);
  }
  assert.deepEqual(keys(right(2).slice(0, 2)), [71, 78]);
  assert.deepEqual(keys(right(16).slice(0, 4)), [71, 74, 76, 78]);
  // Carry B into the leap, but make room for the D–E on the return.
  if (fingers) assert.ok(soundOverlap(right(2)[0], right(2)[1]) > t.rate * 0.2);
  else assert.ok(right(2)[0].off > right(2)[1].on + 0.2);
  assert.ok(right(16)[0].off < right(16)[2].on);
  for (const bar of [4, 18]) {
    assert.deepEqual(keys(left(bar).slice(0, 4)), [50, 57, 50, 57]);
    assert.deepEqual(keys(right(bar).slice(0, 8)), [66, 68, 69, 68, 71, 73, 74, 73]);
    const line = right(bar);
    assert.ok(line[7].off < line[8].on - 0.1);
    assert.ok(line[12].off > line[14].on);
  }
  for (const bar of [9, 23]) {
    const bass = left(bar);
    // Thumb leads by a few milliseconds on the second G octave.
    assert.deepEqual(keys(bass), [43, 55, 55, 43, 45, 52, 57, 45, 52, 57]);
    assert.ok(bass[3].on - bass[2].on < 0.01);
    if (fingers) assert.ok(soundOverlap(bass[3], bass[4]) < 0);
    else assert.ok(bass[3].off > bass[4].on);
    // Roll the first A chord. Set the second down in one gesture.
    assert.ok(bass[6].on - bass[4].on > 0.09);
    assert.ok(bass[9].on - bass[7].on < 0.02);
  }
  for (const [bar, pairs] of [[11, 4], [25, 5]]) {
    const turn = right(bar).filter((e) => e.gesture === "turn");
    assert.deepEqual(keys(turn), [...Array(pairs).fill([68, 66]).flat(), 64, 66]);
  }
  for (const bar of [14, 28]) assert.deepEqual(keys(left(bar).filter((e) => e.tick % 1536 === 0)), [52]);
  for (const bar of [30, 41]) {
    const ending = right(bar).slice(-3);
    assert.deepEqual(keys(ending), [73, 73, 71]);
    const [first, second, answer] = ending;
    if (fingers) assert.ok(soundOverlap(first, second) < 0);
    else assert.ok(second.on - first.off >= 0.09);
    assert.ok(answer.on - second.on > second.on - first.on);
  }
  for (const bar of [32, 43]) {
    assert.deepEqual(keys(right(bar).filter((e) => Math.floor((e.tick % 1536) / 384) === 2)), [74, 65, 69, 74]);
    assert.deepEqual(keys(right(bar + 1).slice(0, 4)), [74, 65, 71, 74]);
    const [d, lowF, b, nextD] = right(bar + 1);
    assert.ok(d.off > lowF.on && d.off > b.on && d.off < nextD.on);
  }
  assert.deepEqual(keys(right(43).slice(4, 9)), [79, 77, 79, 77, 76]);
  assert.deepEqual(keys(right(44).slice(4, 9)), [77, 76, 77, 76, 74]);
  for (const bar of [34, 45]) {
    assert.deepEqual(keys(right(bar).slice(-7)), [80, 81, 71, 72, 75, 76, 69]);
    assert.deepEqual(keys(right(bar + 2).slice(0, 7)), [73, 74, 76, 76, 77, 77, 78]);
    assert.deepEqual(keys(right(bar + 2).slice(-4)), [78, 83, 80, 74]);
  }
  for (const bar of [13, 27]) {
    const turn = right(bar).filter((e) => e.gesture === "turn");
    assert.equal(turn[0].key, 63);
    assert.equal(turn.filter((e) => e.key === 63).length, 1);
    assert.equal(turn.at(-3).key, 66);
    assert.ok(turn[0].off > turn[7].on);
    // The D sharp stays down. The new shake joins the first G sharp
    // more closely on the first statement than on its return.
    assert.deepEqual(keys(turn.slice(1, 4)), [66, 68, 66]);
    if (fingers) assert.equal(turn[2].off > turn[3].on, bar === 13);
    else assert.ok(turn[2].off < turn[3].on);
    if (bar === 27) assert.ok(turn[3].on - turn[2].on > 0.19);
    assert.deepEqual(keys(turn.slice(-2)), [64, 66]);
  }
  for (const [bar, pairs] of [[37, 5], [48, fingers ? 6 : 5], [39, 6], [50, 8]]) {
    const turn = right(bar).filter((e) => e.gesture === "turn");
    const finalBar = bar === 39 || bar === 50;
    assert.deepEqual(keys(turn), [69, 71, ...Array(pairs).fill([73, 71]).flat(), 69, finalBar ? 71 : 68]);
    // Check finger lift on the solver clock. The B before the exit
    // leads into a pause in bar 23 and overlaps the A in bar 25.
    const gap = (i) => Math.round(turn[i + 1].on * t.rate) - Math.round(turn[i].off * t.rate);
    if (fingers) {
      const middle = turn.slice(2, -3);
      assert.ok(new Set(middle.map((_, i) => gap(i+2))).size >= 5);
      assert.ok(new Set(middle.map(e => e.lift)).size > 1);
      assert.ok(soundOverlap(turn[0], turn[1]) < 0);
      assert.ok(turn[1].on - turn[0].on > 2 * (turn[9].on - turn[8].on));
      if (!finalBar) assert.ok(turn.at(-2).on - turn.at(-3).on > turn[1].on - turn[0].on);
      continue;
    }
    assert.equal(gap(0), ((finalBar ? 64 : 54) * t.rate) / 1000);
    for (let i = 2; i < turn.length - 3; i++) {
      assert.equal(gap(i), ((turn[i].key === 71 ? 9 : 4) * t.rate) / 1000, `bar ${bar}, stroke ${i}`);
    }
    assert.equal(gap(turn.length - 3), ((finalBar ? -9 : 24) * t.rate) / 1000);
    if (!finalBar) {
      assert.ok(turn[1].on - turn[0].on > 2 * (turn[9].on - turn[8].on));
      assert.ok(turn.at(-2).on - turn.at(-3).on > 0.5);
    }
  }
  const cadence = (bar) => t.events.filter((e) => e.playBar === bar).slice(-5);
  assert.equal(right(39)[0].key, 69);
  assert.deepEqual(keys(right(50).slice(0, 2)), [81, 69]);
  assert.ok(right(50)[0].on - right(49).at(-1).off >= 0.05);
  for (const bar of [39, 50]) {
    const ending = cadence(bar);
    assert.deepEqual(keys(ending), [69, 71, 45, 57, 69]);
    const [, b, bass, , tonic] = ending;
    assert.ok(b.off > bass.on && b.off < tonic.on);
  }
  const wait = (bar) => cadence(bar)[2].on - cadence(bar)[1].on;
  assert.ok(wait(50) > wait(39) + 0.5);
});
test("G3. Carry the octave but clear the descending answers in bars 17–19", { skip: !dir }, async () => {
  const takes = await performances();
  const [t] = takes;
  const repeats = [];
  for (const start of [31, 42]) {
    const notes = t.events.filter((e) => !e.hand && e.playBar >= start && e.playBar <= start + 2);
    let octaves = 0, joined = 0;
    let answers = 0;
    for (let i = 1; i < notes.length; i++) {
      const a = notes[i - 1], b = notes[i];
      if (a.key === 79 && b.key === 67) {
        const answer = notes[i + 1];
        assert.equal(answer.key, 73);
        assert.ok(a.off > b.on + 0.4 && a.off > answer.on);
        assert.ok(b.off < answer.on - 0.05);
        octaves++;
      }
      if ((a.key === 79 && b.key === 77) || (a.key === 77 && b.key === 76)) {
        if (t.edition === "articulated") {
          if (a.off > b.on) joined++;
          assert.ok(a.off < b.off && a.finger !== b.finger);
        } else assert.ok(a.off < b.on, `bar ${a.playBar}, ${a.key} still held at ${b.on}`);
        answers++;
      }
      if (a.key === b.key && (a.key === 77 || a.key === 76)) {
        assert.ok(b.on - a.off >= 0.09);
        repeats.push([a, b]);
      }
    }
    assert.equal(octaves, 4);
    assert.equal(answers, start === 31 ? 6 : 10);
    if (t.edition === "articulated") assert.equal(joined, start === 31 ? 2 : 3);
  }
  assert.equal(repeats.length, 4);
  for (const take of takes) {
    // Bar 17 opens out on the repeat. Time the five moved attacks
    // from the first high G, using the earlier slip of each pair.
    const times = (bar) => {
      const slips = take.events.flatMap((e, i) =>
        e.playBar === bar && !e.hand ? [Math.min(take.escapes[2 * i][0], take.escapes[2 * i + 1][0])] : [],
      );
      return slips.map((s) => (s - slips[3]) / take.rate);
    };
    const first = times(31),
      again = times(42);
    for (const i of [4, 5, 6, 10, 12]) {
      assert.ok(again[i] - first[i] > 0.02, `${take.id} bar 17, attack ${i}`);
    }
    // Both strings must actually quiet down before the next stroke.
    // The second half of each 800-sample frame stores sqrt(energy).
    const strip = gunzipSync(await read(take.assets.keys.file));
    const n = take.wires.length;
    for (const [a, b] of repeats) {
      const energy = (frame) => {
        const i = (2 * frame + 1) * n + 2 * (a.key - take.card.first_key);
        return strip[i] ** 2 + strip[i + 1] ** 2;
      };
      const last = Math.floor((b.on * take.rate) / 800) - 1;
      let peak = 0;
      for (let f = Math.ceil((a.on * take.rate) / 800); f <= last; f++) peak = Math.max(peak, energy(f));
      assert.ok(energy(last) < 0.05 * peak, `${take.id} still ringing before ${b.on}`);
    }
  }
});
if (publicPage)
  test("G5. The public K.208 page serves its own Open Graph and X cards", async () => {
    const root = "https://frankensim.org/harpsichord/";
    // Social crawlers see the original response, before the studio runs.
    const html = await readFile(join(dir, "index.html"), "utf8");
    assert.ok(html.includes(`<link rel="canonical" href="${root}"`));
    assert.ok(html.includes(`property="og:url" content="${root}"`));
    assert.ok(html.includes('name="twitter:card" content="summary_large_image"'));
    for (const [key, height] of [
      ["og", 630],
      ["twitter", 600],
    ]) {
      const tags = [...html.matchAll(new RegExp(`"${key}:image" content="([^"]+)"`, "g"))];
      assert.equal(tags.length, 1);
      const url = tags[0][1];
      assert.ok(url.startsWith(root));
      const png = await readFile(join(dir, url.slice(root.length)));
      assert.equal(png.readUInt32BE(16), 1200);
      assert.equal(png.readUInt32BE(20), height);
      assert.ok(url.endsWith("-" + sha(png).slice(0, 12) + ".png"));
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
      const [a, b, c, d, gold, low] = await performances();
      const page = await browser.newPage({
        viewport: { width: 1360, height: 860 },
        deviceScaleFactor: engine === "chromium" ? 3 : 1,
      });
      // WebKit has no --mute-audio: gate the speakers before the page or the taps below connect.
      await page.addInitScript(silenceSpeakers);
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      await page.addInitScript(() => {
        // Measure the real scene texture before the display resolve.
        if (window.GPUCanvasContext) {
          const acquire = GPUCanvasContext.prototype.getCurrentTexture;
          GPUCanvasContext.prototype.getCurrentTexture = function () {
            const texture = acquire.call(this);
            if (!this.canvas.isConnected && !this.canvas.classList?.contains("recital-film")) {
              window.sceneSize = [texture.width, texture.height];
              window.sceneContext = this;
            }
            return texture;
          };
        }
        // Observe the actual player source before any device resampling.
        const start = AudioBufferSourceNode.prototype.start;
        window.playerStarts = 0;
        AudioBufferSourceNode.prototype.start = function (...args) {
          window.playerStarts++;
          window.lastSource = this;
          window.lastOffset = args[1];
          window.lastBuffer = this.buffer;
          return start.apply(this, args);
        };
      });
      const requests = [];
      page.on("request", (r) => requests.push(new URL(r.url()).pathname.split("/").at(-1)));
      await page.goto(server.resolvedUrls.local[0] + (publicPage ? "" : "harpsichord.html"));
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
        [
          a.id.slice(0, 12) + "-score.json.gz",
          a.assets.keys.file,
          a.assets.force.file,
          a.assets.breath.file,
          ...(a.levers ? [a.assets.pivot.file] : []),
          ...(a.arm ? [a.assets.backing.file] : []),
        ].sort(),
      );
      assert.equal(await page.locator("#bar option").count(), 50);
      // Exercise both renderers on one take. The visible WebGL surface
      // remains the pointer target when Cinematic presents its own film.
      assert.match(await page.locator("#renderer").innerText(), /WebGL 2.*Fast/);
      assert.equal(await page.locator(".recital-film").count(), 0);
      const paused = await page.locator("#seek").inputValue();
      await page.locator("#renderer").press("Enter");
      await page.waitForSelector(".recital-film");
      await onFrame(a.id, "case");
      assert.equal(await page.locator("#seek").inputValue(), paused);
      const renderer = await page.locator("#renderer").innerText();
      console.log(engine, renderer);
      assert.match(renderer, /WebGPU.*Cinematic/i);
      assert.equal(await page.locator("#model").getAttribute("data-preset"), "cinematic");
      const checkDensity = async () => {
        const sizes = await page.evaluate(() => {
          const canvases = [document.querySelector(".recital-film"), document.getElementById("score")];
          const output = (context) => {
            const c = context.getConfiguration?.();
            return c && [c.format, c.colorSpace, c.toneMapping?.mode];
          };
          return {
            source: output(window.sceneContext),
            display: output(canvases[0].getContext("webgpu")),
            dpr: devicePixelRatio,
            actual: canvases.map((c) => [c.width, c.height]),
            native: canvases.map((c) => [
              c.clientWidth * devicePixelRatio,
              c.clientHeight * devicePixelRatio,
            ]),
            scene: window.sceneSize,
          };
        });
        assert.deepEqual(sizes.actual, sizes.native);
        // Preserve Cinematic's chosen gamut and HDR range through the
        // display resolve. Exercise both moving and paused frames.
        assert.deepEqual(sizes.display, sizes.source);
        if (sizes.dpr === 1) assert.ok(sizes.scene[0] >= Math.floor(3.5 * sizes.native[0][0]));
        assert.ok(sizes.scene[0] > sizes.native[0][0] && sizes.scene[1] > sizes.native[0][1]);
        return sizes.scene;
      };
      const openingSize = await checkDensity();
      const player = page.locator("#play");
      // Abandon a slow jack page. Its eventual failure must not disable
      // the unrelated view. The bad *current* page below must still stop.
      const pattern = "**/" + a.assets["jack-0"].file;
      const deferred = Promise.withResolvers();
      const requested = page.waitForRequest(pattern);
      await page.route(pattern, (route) => deferred.promise.then(() => route.abort()), { times: 1 });
      await page.locator("[data-view=jack]").click();
      await requested;
      await page.locator("[data-view=keys]").click();
      await onFrame(a.id, "keys");
      deferred.resolve();
      await page.locator("#loop").click();
      await player.click();
      await page.waitForFunction(() => Number(document.querySelector("#seek").value) > 4);
      assert.equal(await page.locator("#model").getAttribute("data-resolution"), "1");
      assert.deepEqual(await checkDensity(), openingSize);
      await page.waitForFunction(() => Number(document.querySelector("#seek").value) < 1);
      await page.locator("#loop").click();
      await page.waitForFunction(() => Number(document.querySelector("#seek").value) > 0.2);
      await page.evaluate(() => document.activeElement.blur());
      await page.keyboard.down("Space");
      await page.keyboard.down("Space");
      await page.keyboard.up("Space");
      assert.equal(await player.getAttribute("aria-label"), "Play");
      assert.equal(await page.locator("#bar").inputValue(), "0");
      const pcm = () =>
        page.evaluate(async () => {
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
      assert.equal(await pcm(), a.assets[await page.locator("#mic").inputValue()].pcm);
      const click = (s) => page.locator(s).click();
      const heldEnter = async (selector) => {
        await page.focus(selector);
        await page.keyboard.down("Enter");
        await page.keyboard.down("Enter");
        await page.keyboard.up("Enter");
      };
      const choose = (v) => click('button[data-view="' + v + '"]');
      const waitChart = async (t) =>
        page.waitForFunction((id) => document.querySelector("#chart").dataset.take === id, t.id);
      // Space on a disclosure belongs to the study notes.
      const study = page.locator("#lessons details:visible").first();
      await study.locator("summary").press("Space");
      assert.ok(await study.evaluate((d) => d.open));
      assert.equal(await player.getAttribute("aria-label"), "Play");
      await study.locator("summary").press("Space");
      // Switch views and step before the next animation frame. The first
      // step from last contact must land on this jack's first free sample.
      await heldEnter("#play");
      assert.equal(await player.getAttribute("aria-label"), "Pause");
      await page.evaluate(() => {
        document.querySelector('button[data-view="release"]').click();
        document.getElementById("tickAhead").click();
      });
      await page.waitForSelector("#detail[data-clock]");
      const stepped = await page.locator("#detail").evaluate((c) => [+c.dataset.event, +c.dataset.clock]);
      assert.equal(stepped[1], a.escapes[stepped[0]][0]);
      assert.equal(await page.getAttribute("#forward", "aria-label"), "Step forward one sample");
      // An immediate Next follows the new playhead, even before its page arrives.
      await page.evaluate(() => {
        const seek = document.getElementById("seek");
        seek.value = "75";
        seek.dispatchEvent(new Event("input", { bubbles: true }));
        document.getElementById("next").click();
      });
      await page.waitForSelector('#detail[data-event="' + 2 * a.events.findIndex((e) => e.on > 75) + '"]');
      // A bar jump cues the recording ahead of the key. Audition it in
      // the same turn, before the next frame or the new probes arrive.
      const bar17 = a.events.findIndex((e) => e.playBar === 31);
      await page.evaluate(() => {
        const bar = document.getElementById("bar");
        bar.value = "30";
        bar.dispatchEvent(new Event("change"));
        document.getElementById("audition").click();
        document.getElementById("audition").click();
      });
      assert.equal(await page.evaluate(() => window.lastOffset), a.events[bar17].on - 0.095);
      await page.waitForSelector('#detail[data-event="' + 2 * bar17 + '"]');
      // Pin a late ornament, crossing both the stroke and time page rings.
      const turn = a.events.findIndex((e) => e.playBar === 29 && e.key === 70);
      assert.ok(turn > 96);
      assert.equal(await page.locator("#passage option").count(), 12);
      await page.locator("#passage").selectOption(String(turn));
      const clock = async (n) =>
        page.waitForFunction((t) => +document.querySelector("#detail").dataset.clock === t, n);
      const load = async () => Number(await page.locator("#detail").getAttribute("data-load"));
      const back = a.escapes[turn * 2][0],
        front = a.escapes[turn * 2 + 1][0];
      await clock(back - 1);
      assert.ok((await load()) > 0);
      await click("#escaped");
      await clock(back);
      assert.equal(await load(), 0);
      await page.locator("#rank").selectOption("1");
      await page.waitForFunction(
        (id) => +document.querySelector("#detail").dataset.event === id,
        turn * 2 + 1,
      );
      assert.equal(+(await page.locator("#detail").getAttribute("data-clock")), back);
      await click("#touching");
      await clock(front - 1);
      assert.ok((await load()) > 0);
      await click("#pathNext");
      await page.waitForSelector('[data-view="wire"][aria-pressed="true"]');
      assert.equal(await page.getAttribute("#forward", "aria-label"), "Step forward one probe frame");
      // Leave the later register selected. Neither navigation nor audition
      // should shift the listener's clock to that register.
      await page.locator("#rank").selectOption(back > front ? "0" : "1");
      await choose("sound");
      await click("#reflection");
      await page.waitForSelector("#stage:not([aria-busy]) #detail[data-sample]");
      await click("#next");
      await clock(Math.min(a.escapes[turn * 2 + 2][0], a.escapes[turn * 2 + 3][0]));
      await click("#previous");
      await clock(Math.min(back, front));
      await page.locator("#micro").evaluate((e) => {
        e.value = "400";
        e.dispatchEvent(new Event("input"));
      });
      await clock(Math.min(back, front) + 400);
      await click("#audition");
      await page.waitForSelector('#play[aria-label="Pause"]');
      // Exercise a change at the actual audio boundary, before WebKit
      // calls onended. An expired preview must never restart the sonata.
      await page.evaluate(() => {
        window.lastSource.addEventListener("ended", () => {
          const speed = document.getElementById("speed");
          speed.value = ".5";
          speed.dispatchEvent(new Event("change"));
        }, { capture: true, once: true });
      });
      await page.waitForSelector('#play[aria-label="Play"]');
      await clock(Math.min(back, front));
      assert.equal(await page.inputValue("#speed"), ".5");
      await page.selectOption("#speed", "1");
      assert.equal(await page.locator("#holdKey").getAttribute("aria-pressed"), "true");
      await click("#resumeScore");
      await choose("release");
      await page.locator("#rank").selectOption("0");
      await click("#experiment");
      await waitChart(a);
      assert.match(await page.locator("#pairName").innerText(), /^A3 /);
      const startsBefore = await page.evaluate(() => window.playerStarts);
      await heldEnter("#pairPlay");
      assert.equal(await page.evaluate(() => window.playerStarts), startsBefore + 1);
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
      await heldEnter("#tickAhead");
      await sample(26);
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
      await click("#raw");
      await click("#relief");
      await page.waitForFunction(() =>
        document.querySelector("#explain").textContent.includes("colour shows"),
      );
      await click("#relief");
      if (gold) {
        const where = await page.locator("#seek").inputValue();
        await click("#alloy");
        await onFrame(low.id, "air");
        assert.equal(await page.locator("#seek").inputValue(), where);
        assert.equal(await page.locator("#wood").inputValue(), "gold");
        assert.equal(await page.locator("#alloy").getAttribute("aria-pressed"), "true");
        assert.match(await page.locator("#specimen").innerText(), /14K.*dB/);
        assert.equal(await page.locator("#mic").inputValue(), "seat");
        await click("#whyGold");
        await page.waitForFunction(() => document.querySelector("#stretch").textContent.includes("900 MPa"));
        await page.locator("#goldKey").selectOption("36");
        assert.match(await page.locator("#stretch").textContent(), /C2/);
        await page.keyboard.press("Escape");
        await click("#alloy");
        await onFrame(d.id, "air");
        assert.equal(await page.locator("#wood").inputValue(), "1");
      }
      await page.locator("#voicing").selectOption("0");
      await onFrame(b.id, "air");
      await page.locator("#wood").selectOption("0");
      await onFrame(a.id, "air");
      // The comparison rolls draw only when the section comes into view.
      // Check the rearticulated D at the start of bar 19 on both passes.
      await page.locator("#bar").selectOption("32");
      await page.locator("#firstRoll").scrollIntoViewIfNeeded();
      await page.waitForFunction(() => document.querySelector("#phrasing").dataset.bar === "19");
      const roll = page.locator("#firstRoll");
      const { width, height } = await roll.boundingBox();
      const contactLabel = (pitch, bars, key, last) => {
        const spans = bars.map(bar => {
          const match = e => e.playBar === bar && !e.hand && e.key === key;
          const i = last ? a.events.findLastIndex(match) : a.events.findIndex(match);
          const [from, to] = a.articulation[i];
          return Math.round((to - from) * 1000 / a.rate);
        });
        return new RegExp("^" + pitch + " .*finger contact.*" + spans[0] + " ms\\s+↔.*" + spans[1] + " ms$");
      };
      await roll.click({ position: { x: width * 0.05, y: height - 7 - ((height - 33) * 32) / 46 } });
      assert.match(await page.locator("#attackInfo").innerText(), a.articulation ?
        contactLabel("D5", [33,44], 74, false) : /^D5 .*528 ms\s+↔.*624 ms$/);
      await page.locator("#bar").selectOption("12");
      await click("#loop");
      await page.locator("#speed").selectOption(".5");
      await page.locator("#readTwo").scrollIntoViewIfNeeded();
      await page.waitForFunction(() => document.querySelector("#phrasing").dataset.bar === "13");
      assert.match(await page.locator("#rossFirst").getAttribute("href"), /4sKVbZTb6oI&t=61s$/);
      assert.match(await page.locator("#rossRepeat").getAttribute("href"), /4sKVbZTb6oI&t=132s$/);
      // The shake count differs between editions. Compare the two exits.
      await roll.click({ position: { x: width * 0.95, y: height * 0.58 } });
      assert.match(await page.locator("#attackInfo").innerText(), a.articulation ?
        contactLabel("F♯4", [13,27], 66, true) : /^F♯4 .*388 ms\s+↔.*388 ms$/);
      await click("#readTwo");
      await page.waitForFunction(() => document.querySelector("#bar").value === "26");
      await player.click();
      await click("#loop");
      await page.locator("#speed").selectOption("1");
      for (const v of ["wire", "spectrum", "touch"]) await choose(v);
      await page.locator('button[data-view="keys"]').click();
      await onFrame(a.id, "keys");
      if (a.articulation) {
        await page.locator("#bar").selectOption("0");
        await page.waitForFunction(() => document.querySelector("#joinPair").textContent.startsWith("A3 →"));
        const [press, lift, , , back, front] = a.articulation[0];
        const tick = (n) => page.waitForFunction(t => document.querySelector("#frameNumber").textContent === t,
          (n / a.rate).toFixed(3) + " s · 1 ms");
        await click("#joinPress");
        await tick(press);
        if (a.arm) assert.match(await page.textContent("#support"), /mm .* N across the hand/);
        await click("#joinLift");
        await tick(lift);
        await click("#forward");
        await tick(lift + 48);
        await click("#joinDamp");
        await tick(Math.max(back, front));
        await click("#digitNext");
        const again = a.events.findIndex((e,i) =>
          i && e.finger === a.events[0].finger && e.hand === a.events[0].hand);
        await page.waitForFunction(n => document.querySelector("#holdKey").textContent.endsWith(" · " + n), again+1);
        // Look across the keyboard as the excerpt starts. No new source.
        const starts = await page.evaluate(() => window.playerStarts);
        await page.evaluate(() => {
          document.querySelector("#joinPlay").click();
          const hand = document.querySelector("#handView");
          hand.value = "1";
          hand.dispatchEvent(new Event("change"));
        });
        assert.equal(await player.getAttribute("aria-label"), "Pause");
        assert.equal(await page.evaluate(() => window.playerStarts), starts+1);
        await click("#joinPlay");
        await page.selectOption("#handView", "-1");
      }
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
      if (gold) {
        const before = Number(await page.locator("#seek").inputValue());
        await click("#alloy");
        await onFrame(gold.id, "field");
        assert.equal(await player.getAttribute("aria-label"), "Pause");
        assert.ok(+(await page.locator("#seek").inputValue()) >= before);
        assert.equal(await pcm(), gold.assets.seat.pcm);
        await choose("pair");
        await waitChart(gold);
        await click("#alloy");
        await waitChart(b);
        assert.equal(await page.locator("#wood").inputValue(), "1");
      }
      await player.click();
      await page.locator("#mic").selectOption("direct");
      await page.waitForFunction(() => document.body.dataset.mic === "direct");
      await page.setViewportSize({ width: 390, height: 844 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
      await choose("case");
      await onFrame(b.id, "case");
      const plaque = page.locator('[data-shot="plaque"]');
      await plaque.click();
      assert.equal(await plaque.getAttribute("aria-pressed"), "true");
      const camera = await plaque.boundingBox();
      assert.ok(camera && camera.x >= 0 && camera.x + camera.width <= 390);
      await page.locator('[data-shot="desk"]').click();
      assert.equal(await plaque.getAttribute("aria-pressed"), "false");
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
      await checkDensity();
      await page.locator("#replay").click();
      const end = (b.attackRows ?? 321) - 1;
      await sample(end);
      await page.waitForFunction(n => document.querySelector("#model").dataset.action.endsWith("/false/" + n), end);
      await click("#space");
      await heldEnter("#return");
      assert.equal(await page.getAttribute("#return", "aria-pressed"), "true");
      await page.locator("#rank").selectOption("1");
      await page.waitForFunction(() => +document.querySelector("#detail").dataset.event % 2 === 1);
      assert.equal(await page.locator("#detail").getAttribute("data-take"), b.id);
      assert.deepEqual(errors, []);
      // A broken line costs neither the music nor the controls.
      const says = (words) =>
        page.waitForFunction((words) => document.querySelector("#message").textContent.includes(words), words);
      const quiet = () => page.waitForFunction(() => document.querySelector("#message").textContent === "");
      await page.route("**/*.flac", (route) => route.abort());
      await player.click();
      await page.locator("#wood").selectOption("0");
      await says("The other version did not arrive");
      assert.equal(await page.locator("#wood").inputValue(), "1");
      assert.equal(await page.locator("body").getAttribute("data-take"), b.id);
      assert.equal(await player.getAttribute("aria-label"), "Pause");
      await page.unroute("**/*.flac");
      const pages = "**/" + b.id.slice(0, 12) + "-*-*.gz";
      await page.route(pages, (route) => route.abort());
      await choose("field");
      await page.locator("#seek").evaluate((e) => {
        e.value = "100";
        for (const type of ["input", "change"]) e.dispatchEvent(new Event(type, { bubbles: true }));
      });
      await says("Some measurements did not arrive");
      assert.equal(await player.getAttribute("aria-label"), "Pause");
      await page.unroute(pages);
      await quiet();
      await onFrame(b.id, "field");
      // A call takes the sound away. Play goes on from the same place.
      await page.evaluate(() => window.lastSource.context.suspend());
      await says("The sound was interrupted");
      assert.equal(await player.getAttribute("aria-label"), "Play");
      const rest = Number(await page.locator("#seek").inputValue());
      await player.click();
      await quiet();
      await page.waitForFunction((t) => +document.querySelector("#seek").value > t + 0.2, rest);
      assert.ok(Number(await page.locator("#seek").inputValue()) < rest + 5);
      await player.click();
      await choose("jack");
      await page.waitForFunction((id) => {
        const { style, dataset } = document.querySelector("#detail");
        return style.visibility === "visible" && dataset.take === id;
      }, b.id);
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
      if (publicPage) {
        await page.unrouteAll();
        await page.goto(server.resolvedUrls.local[0] + "?bar=2&pass=2");
        await onFrame(a.id, "case");
        await page.waitForFunction(() => document.querySelector("#bar").value === "15");
        assert.equal(await player.getAttribute("aria-label"), "Play");
        // D3 is cued, but C sharp is still the last key played.
        await page.waitForFunction(() => document.querySelector("#observed").textContent.startsWith("Last pair"));
        assert.equal(await page.textContent("#observed"), "Last pair · C♯5");
        assert.equal(await page.textContent("#holdKey"), "Trace D3 →");
        await click("#holdKey");
        const repeat = a.events.findIndex((e) => e.playBar === 16);
        await page.waitForSelector('#detail[data-event="' + 2 * repeat + '"]');
      }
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
        await page.addInitScript(silenceSpeakers);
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
        if ((await performances()).length === 6) {
          await page.locator("#alloy").click();
          await page.waitForFunction(
            () =>
              document.documentElement.dataset.material === "gold" &&
              document.querySelector("#detail").dataset.take === document.body.dataset.take,
          );
          assert.equal(await page.locator("#bar").inputValue(), "49");
          await page.locator("#whyGold").click();
          await page.waitForFunction(() => document.querySelector("#stretch").textContent.includes("A4"));
          const box = await page.locator("#notes form button").boundingBox();
          assert.ok(box && box.y >= 0 && box.y + box.height < 844);
          await page.locator("#notes form button").click();
          await page.locator("#bar").selectOption("0");
          await page.waitForFunction(() => document.querySelector("#detail").dataset.event === "0");
          await page.locator("#return").click();
          // A3 lifts at step 70,992, exactly 9,328 six-sample intervals
          // after step 15,024. Return sample 240 lands on the 30 ms mark.
          await page.waitForFunction(() => document.querySelector("#moment").textContent === "30.000 ms");
          await page.locator("#next").click();
          await page.waitForFunction(() => document.querySelector("#detail").dataset.event === "2");
          assert.equal(await page.locator("#spread").innerText(), "Front first · 0.06 ms apart");
          // The fourth A3 in the opening bar releases both gold jacks at sample 183,708.
          await page.locator("#seek").evaluate((slider) => {
            slider.value = "4.0";
            slider.dispatchEvent(new Event("input"));
          });
          await page.waitForFunction(() => document.querySelector("#detail").dataset.event === "14");
          assert.match(await page.locator("#spread").innerText(), /Together/);
          await page.locator("#play").click();
          await page.waitForFunction(
            () => document.querySelector("#play").getAttribute("aria-label") === "Pause",
          );
          await page.locator("#play").click();
        }
        assert.deepEqual(remote, []);
        assert.deepEqual(errors, []);
      } finally {
        await browser.close();
      }
    });
}
