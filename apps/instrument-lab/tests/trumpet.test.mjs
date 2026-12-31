// node --test tests/trumpet.test.mjs
// TRUMPET_TAKES=DIR (what tools/trumpet-pack.py wrote) also checks the pitch of every held note in the solved takes.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Worker as Thread } from "node:worker_threads";
import { gunzipSync } from "node:zlib";
import * as T from "three";
import worker from "../cloudflare/trumpet.mjs";
import { quickNormals, softNormals } from "../src/anatomy/softNormals.ts";
import { RingReader, RingWriter, closeRing, ringMemory } from "../src/live/ring.ts";
import { harmonic, size, splitWaves } from "../src/ductWaves.ts";
import { DRIVES, hz, LIMBS, LivePlayer, NOTES, PAST, PICTURE, PROBES, RATE, ROW, SNAP, STILL } from "../src/trumpet/livePlayer.ts";
import { KEPT, LiveTake, placesOf } from "../src/trumpet/liveTake.ts";
import { radiusAt, readBore } from "../src/trumpet/model.ts";
import { budget, route } from "../src/trumpet/plots.ts";
import { BODY, nameOf, Outdated, Pages, PHRASES, TIP, written } from "../src/trumpet/take.ts";

test("G0 · the sound thread plays every frame that an engine wrote into shared memory, once and in order", () => {
  const memory = ringMemory(), head = new Int32Array(memory, 0, 8), out = new Float32Array(128);
  // The counts pass 2^31 on the way, as they do after half a day.
  head[1] = head[4] = 2 ** 31 - 700;
  const ring = new RingWriter(memory), sink = new RingReader(memory);
  let wrote = 0, heard = 0, frame = 5000;
  const write = n => ring.write(Float32Array.from({ length: n }, () => ++wrote));
  const pull = n => {
    const o = out.subarray(0, n), waiting = Math.min(n, wrote - heard);
    assert.equal(sink.pull(o, frame), true); frame += n;
    for (let i = 0; i < n; i++) assert.equal(o[i], i < waiting ? ++heard : 0);
  };
  ring.hold(); write(384);
  assert.ok(sink.pull(out, frame) && out.every(x => x === 0) && ring.look().played === 0, "nothing sounds before play"); frame += 128;
  ring.play();
  for (let i = 0; i < 400; i++) { write([128, 83, 1, 172][i % 4]); pull([128, 128, 83, 45][i % 4]); }
  assert.deepEqual(ring.look(), { waiting: wrote - heard, played: heard, at: frame, late: 0 });
  assert.ok(head[1] < 0);
  while (heard < wrote) pull(128);
  const { late } = ring.look(); pull(128); pull(128);
  assert.equal(ring.look().late, late + 2, "a block without sound is counted");
  ring.drain(); pull(128); assert.equal(ring.look().late, late + 2, "silence after the end is not");
  ring.hold(); assert.deepEqual([ring.look().played, ring.look().late], [0, 0]);
  closeRing(memory); assert.equal(sink.pull(out, frame), false);
});

test("G4 · an engine slower than its sound still hears of a key let go", async () => {
  const memory = ringMemory(), ring = new RingWriter(memory), sink = new RingReader(memory), out = new Float32Array(128);
  let told = false;
  ring.play(); ring.look();
  // The sound goes on by a block while the engine solves, so there is no block to wait for any more.
  sink.pull(out, 0);
  setImmediate(() => { told = true; });
  await ring.next(30);
  assert.ok(told);
});

test("G4 · two threads: what the engine reads of the sound belongs together, and no frame is lost", async () => {
  const memory = ringMemory(), ring = new RingWriter(memory), blocks = 40_000, name = i => 1 + i % 1e6;
  // While nothing waits the context's frame stands still here, so that frames played and context frames differ by none or by one block.
  const reader = new Thread(`import(process.argv[2]).then(({ RingReader }) => {
    const { parentPort, workerData } = require("node:worker_threads"), sink = new RingReader(workerData.memory), out = new Float32Array(128);
    let heard = 0, wrong = 0, frame = 0;
    while (heard < workerData.frames) {
      sink.pull(out, frame);
      let n = 0;
      while (n < 128 && out[n]) if (out[n++] !== 1 + heard++ % 1e6) wrong++;
      if (n) frame += 128;
    }
    parentPort.postMessage({ wrong, heard });
  })`, { eval: true, argv: [new URL("../src/live/ring.ts", import.meta.url).href], workerData: { memory, frames: blocks * 128 } });
  const done = new Promise((yes, no) => { reader.once("message", yes); reader.once("error", no); });
  ring.play();
  let n = 0, torn = 0;
  for (const end = Date.now() + 20_000; n < blocks && Date.now() < end;) {
    const { waiting, played, at } = ring.look();
    if (played && at - played !== 0 && at - played !== 128 || waiting < 0 || waiting > 4096) torn++;
    if (waiting < 4096) { ring.write(Float32Array.from({ length: 128 }, (_, i) => name(n * 128 + i))); n++; }
  }
  if (n < blocks) await reader.terminate();
  assert.equal(n, blocks, "the threads were too slow to tell");
  assert.deepEqual({ torn, ...await done }, { torn: 0, wrong: 0, heard: blocks * 128 });
});

test("G1 · an engine's tone in an exhaust pipe is told apart into the wave that leaves and the one that returns", () => {
  // Any two waves, built from their own formula, in a pipe of 44 mm at 400 C; then the same pressures rounded to 15 Pa.
  const air = { density: .52, speed: 520 }, hz = 160, k = 2 * Math.PI * hz / air.speed, x = Array.from({ length: 30 }, (_, i) => .05 * i), area = x.map(() => Math.PI * .022 ** 2);
  for (const [a, b] of [[900, 0], [900, 900], [700, 260]]) {
    const p = x.map(q => [a * Math.cos(k * q) + b * Math.cos(k * q + 1), -a * Math.sin(k * q) + b * Math.sin(k * q + 1)]);
    const heard = p.map(([re, im]) => harmonic(Array.from({ length: 24 }, (_, j) => 15 * Math.round((re * Math.cos(2 * Math.PI * j / 24) - im * Math.sin(2 * Math.PI * j / 24)) / 15)), 1));
    for (const [given, close] of [[p, 1e-6], [heard, 6]]) {
      const w = splitWaves(x, area, given, hz, air);
      x.forEach((_, i) => { assert.ok(Math.abs(size(w.out[i]) - a) < close, `out ${i}`); assert.ok(Math.abs(size(w.back[i]) - b) < close, `back ${i}`); });
    }
  }
});

test("G1 · in a loudspeaker's cone the flow is that of a wave spreading from a point", () => {
  // p = exp(-ikr)/r exactly, whose flow is S p (1 + 1/(ikr)) / (rho c).
  const air = { density: 1.2, speed: 343 }, hz = 900, k = 2 * Math.PI * hz / air.speed, r = Array.from({ length: 60 }, (_, i) => .1 + .005 * i), area = r.map(q => .3 * q * q);
  const p = r.map(q => [Math.cos(k * q) / q, -Math.sin(k * q) / q]), { flow } = splitWaves(r, area, p, hz, air);
  r.forEach((q, i) => {
    const s = area[i] / (air.density * air.speed), re = s * (p[i][0] + p[i][1] / (k * q)), im = s * (p[i][1] - p[i][0] / (k * q));
    assert.ok(Math.hypot(flow[i][0] - re, flow[i][1] - im) < .01 * Math.hypot(re, im), `${i}`);
  });
});

test("G2 · the flow at the lips and at the rim follows from the stored pressures alone", { skip: !process.env.TRUMPET_TAKES }, () => {
  const takes = process.env.TRUMPET_TAKES, take = JSON.parse(readFileSync(join(takes, "silver", "index.json"))), { phases, places, reach, step } = take, bore = readBore(readFileSync(join(takes, "device.txt"), "utf8"));
  const chain = places.map(([part, x], i) => ({ part, x, i })).filter(q => q.part === "chain"), fields = take.sample.fields.length + take.bell.modes.length, w = 4 + fields;
  const b = gunzipSync(readFileSync(join(takes, "silver", "m0.gz"))), count = b.readUInt32LE(0), air = 8 + 4 * count * w + 4 * 11 * b.readUInt32LE(4), tip = air + count * phases * places.length;
  const x = chain.map(q => q.x / 1000), area = chain.map(q => Math.PI * (radiusAt(bore.chain, q.x) / 1000) ** 2);
  const [width, , hingeX, hingeY] = readFileSync(join(takes, "device.txt"), "utf8").match(/^flaps (.*)$/m)[1].split(" ").map(Number);
  // 6.6 to 7.5 s: a held B flat 4 with no valve down. The rim's flow is met in size and moment.
  // The film keeps 8 bits. A step of one bit, evenly spread, leaves 1 / sqrt(3 * phases) of a bit in a harmonic; splitWaves carries that to the rim, and the weak fifth harmonic scatters with it.
  // The lips' periods are not all alike, and the wave relation holds for a tone that repeats. A wrong flow stays in the mean over the note, and what differs from period to period does not.
  // The relation is linear, and a loud wave steepens: on its way it hands sound from the first harmonic to the second. In the air that cannot steepen the second misses by 1.6 %, in real air by 6.5 % at 17.5 Pa of breath for each hertz and by 7.1 % at 20.
  // So the mean ratio of the two flows is held to 8 %. A single moment may miss by 10 %, by 2 % more for each harmonic (a shift in time turns the fifth five times as far as the first), and by twice its own rounding. A rim flow 12 % too large must fail.
  const rows = []; for (let row = Math.round(6.6 / step); row <= Math.round(7.5 / step); row++) rows.push(row);
  let caught = 0;
  for (let n = 1; n <= 5; n++) {
    const off = [], jet = [], lips = [], bit = [], mean = [0, 0];
    for (const row of rows) {
      const head = k => b.readFloatLE(8 + 4 * (row * w + k)), series = f => Array.from({ length: phases }, (_, j) => f(row * phases + j)), stored = k => harmonic(series(j => 1e-6 * head(4 + k) * b.readInt8(tip + j * fields + k)), n);
      const split = p => splitWaves(x, area, p, n * 48000 / head(1), { density: 1.17, speed: 347.5 }).flow, flow = split(chain.map(q => harmonic(series(j => head(2) * reach[q.i] * b.readInt8(air + j * places.length + q.i)), n)));
      const rim = stored(5), end = flow.at(-1), s = size(rim) ** 2, ratio = [(end[0] * rim[0] + end[1] * rim[1]) / s, (end[1] * rim[0] - end[0] * rim[1]) / s]; off.push(Math.hypot(ratio[0] - 1, ratio[1])); mean[0] += ratio[0] / rows.length; mean[1] += ratio[1] / rows.length;
      if (n === 1) {
        // flap_valve.rs: a pair of flaps that moves pushes width * (arm x velocity), here from the stored protrusion and half gap (mm).
        const from = (k, hinge) => series(j => 1e-3 * head(4 + k) * b.readInt8(tip + j * fields + k) - hinge), px = from(2, hingeX), py = from(3, hingeY);
        const rate = f => f.map((_, j) => { const at = i => f[(j + i + phases) % phases]; return (8 * (at(1) - at(-1)) - at(2) + at(-2)) / 12 * phases * 48000 / head(1); }), vx = rate(px), vy = rate(py);
        const push = harmonic(px.map((p, j) => width * (p * vy[j] - py[j] * vx[j])), 1), blown = stored(4);
        jet.push(size(flow[0]) / size(blown)); lips.push(size(flow[0]) / size([blown[0] + push[0], blown[1] + push[1]]));
      }
      bit.push(Math.hypot(...chain.map((q, j) => head(2) * reach[q.i] * size(split(chain.map((_, i) => [i === j ? 1 : 0, 0])).at(-1)))) / Math.sqrt(3 * phases) / size(rim));
    }
    const miss = by => Math.hypot(mean[0] / by - 1, mean[1] / by);
    assert.ok(miss(1) < .08, `harmonic ${n}: ${miss(1)}`); off.forEach((v, i) => assert.ok(v < .1 + .02 * n + 2 * bit[i], `harmonic ${n} at ${rows[i] * step} s: ${v}, rounding ${bit[i]}`)); caught += miss(1.12) > .08;
    if (n > 1) continue;
    // Behind the lips flows what the jet carries and what the lips push: met within 2 % over the note and 7 % at any one moment, in the takes of four releases. That flow is 10 to 12 % smaller than the jet alone.
    const over = v => v.reduce((a, q) => a + q / v.length, 0);
    assert.ok(Math.abs(over(lips) - 1) < .04 && lips.every(q => Math.abs(q - 1) < .1), `jet and lips: ${over(lips)}, ${Math.min(...lips)} to ${Math.max(...lips)}`);
    assert.ok(over(jet) < .92, `the jet without what the lips push: ${over(jet)}`);
  }
  assert.ok(caught >= 4, `a rim flow 12 % too large is seen in ${caught} of 5 harmonics`);
});

test("G1 · a pump's piston and a steady stream give the power that forces times speeds give", () => {
  // A flap 12 mm wide hinged 5 mm over its edge, swung along the stream by -a cos and so moving with the pressure P sin behind it: width x arm x a x omega x P / 2.
  const f = 250, a = .8, P = 3000, take = { phases: 24, rate: 48000 }, bore = { flaps: { width: 12, hinge: [.3, 5] } }, lobes = { f: [1, 1e5], angle: [1], lobe: [[1, 1]] };
  const tip = (stream, along, across) => (phase, field) => { const p = 2 * Math.PI * phase; return [6000, P * Math.sin(p) + 500, -along * Math.cos(p), across * Math.cos(p), stream, 0][[TIP.mouth, TIP.cup, TIP.out, TIP.gap, TIP.jet, TIP.bell].indexOf(field)]; };
  const power = (...q) => budget({ period: take.rate / f, tip: tip(...q) }, take, lobes, 7000, bore), near = (x, right) => assert.ok(Math.abs(x / right - 1) < 1e-3, `${x} W for ${right}`);
  near(power(0, a, 0).tube, 12e-3 * 5e-3 * a * 1e-3 * 2 * Math.PI * f * P / 2);
  // A stream of 100 cm³/s against the mean of 500 Pa, by itself: 700 mW from the lungs, 600 at the lips, 50 behind them.
  const still = power(100, 0, 0); near(still.breath, .7); near(still.mouth, .6); near(still.tube, .05);
  near(power(100, a, 0).tube, still.tube + power(0, a, 0).tube);
});

const sha = data => createHash("sha256").update(data).digest("hex");
const get = (path, env = {}, headers = {}) => worker.fetch(new Request("https://frankensim.org" + path, { headers }), env);

test("G3 · the trumpet's address keeps its query, and names that only begin alike belong to the site", async () => {
  const moved = get("/trumpet?from=note%2B1");
  assert.equal(moved.status, 308);
  assert.equal(moved.headers.get("location"), "https://frankensim.org/trumpet/?from=note%2B1");
  const asked = [], env = { SITE: { fetch: r => asked.push(r.url) }, ASSETS: { fetch: r => asked.push("asset " + new URL(r.url).pathname) } };
  get("/trumpets", env); get("/trumpet/index.html", env);
  assert.deepEqual(asked, ["https://frankensim.org/trumpets", "asset /trumpet/index.html"]);
});

test("G3 · a seat is served in ranges, and only when it is the recording that the page names", async () => {
  const sound = Uint8Array.from({ length: 1000 }, (_, i) => i % 251), digest = sha(sound);
  const env = { ASSETS: { fetch: r => new URL(r.url).pathname === "/trumpet/silver/third.mp4" ? new Response(sound) : new Response(null, { status: 404 }) } };
  const path = `/trumpet/listen/${digest}/silver/third.mp4`;
  const part = await get(path, env, { range: "bytes=100-199" });
  assert.equal(part.status, 206);
  assert.equal(part.headers.get("content-range"), "bytes 100-199/1000");
  assert.equal(part.headers.get("content-type"), "audio/mp4");
  assert.deepEqual(new Uint8Array(await part.arrayBuffer()), sound.slice(100, 200));
  const tail = await get(path, env, { range: "bytes=-10" });
  assert.deepEqual(new Uint8Array(await tail.arrayBuffer()), sound.slice(990));
  assert.equal((await get(path, env)).status, 200);
  assert.equal((await get(path, env, { range: "bytes=1000-" })).status, 416);
  assert.equal((await get(path, env, { range: "bytes=0-9", "if-range": '"another take"' })).status, 200);
  assert.equal((await get(path.replace(digest, "0".repeat(64)), env)).status, 409);
  assert.equal((await get(path.replace("third", "first"), env)).status, 404);
});

test("G3 · every seat the page offers is one that its address serves, for the piece and for playing it yourself", async () => {
  const page = readFileSync(new URL("../trumpet.html", import.meta.url), "utf8"), sound = Uint8Array.of(1, 2, 3);
  const env = { ASSETS: { fetch: r => new Response(sound, { status: /^\/trumpet\/\w+\/\w+\.mp4$/.test(new URL(r.url).pathname) ? 200 : 404 }) } };
  const seats = id => [...page.match(new RegExp(`<select id="${id}".*?</select>`, "s"))[0].matchAll(/value="(\w+)"/g)].map(m => m[1]);
  assert.ok(seats("seat").length > 2); assert.deepEqual(seats("liveSeat"), seats("seat"));
  for (const seat of seats("seat")) for (const model of ["silver", "gold", "linear"]) assert.equal((await get(`/trumpet/listen/${sha(sound)}/${model}/${seat}.mp4`, env)).status, 200, `${model}/${seat}`);
  assert.equal((await get(`/trumpet/listen/${sha(sound)}/silver/balcony.mp4`, env)).status, 404);
});

test("G1 · six seconds of a running engine are read back sample for sample, also where the shelf begins again", () => {
  // A valve that opens f times a second between 0 and 1, a duct whose pressure runs through it as a sine of 1000 Pa, and a bell
  // of two shapes, of which the engine solves the first: a sine of 1 µm.
  const f = 233.08, phase = j => 2 * Math.PI * f * j / RATE, opening = j => Math.max(0, Math.sin(phase(j)));
  const take = new LiveTake([["chain", 0], ["chain", 100], ["chain", 200]], { bell: { modes: [{}, {}] } }, 1), shelf = KEPT * RATE;
  const picture = frame => ({
    frame, body: new Float32Array(LIMBS).fill(frame), drive: new Float32Array(DRIVES).fill(-frame),
    probes: Float32Array.from({ length: PICTURE * PROBES }, (_, i) => i % PROBES === 4 ? opening(frame + Math.floor(i / PROBES)) : 0),
    air: Int16Array.from({ length: PICTURE / SNAP * 4 }, (_, i) => 1000 * Math.sin(phase(frame + SNAP * Math.floor(i / 4) + SNAP - 1) - i % 4)),
  });
  // The player at rest, some time after the engine began, is enough for every view.
  for (let at = 9600; at < 9600 + STILL; at += PICTURE) {
    assert.equal(take.vibration(take.end - 1), undefined);
    take.add({ ...picture(at), probes: new Float32Array(PICTURE * PROBES), air: new Int16Array(PICTURE / SNAP * 4) });
  }
  assert.equal(take.end, 9600 + STILL);
  assert.equal(take.vibration(take.end - 1).air(.4, 1), 0);
  assert.equal(take.controls(take.end - 1)[0], -(9600 + 6 * PICTURE));
  let frame = 0;
  for (; frame < 1.5 * shelf; frame += PICTURE) take.add(picture(frame));
  assert.equal(take.end, frame);
  const end = Math.ceil(shelf / PICTURE) * PICTURE + 100;             // the last sample lies past the seam, the first before it
  take.history(TIP.gap, end, 400).forEach((v, i) => assert.ok(Math.abs(v - opening(end - 399 + i)) < 1e-6, `${i}`));
  assert.equal(take.history(TIP.gap, frame, 10), undefined, "nothing is told of what has not sounded yet");
  assert.equal(take.history(TIP.gap, frame - shelf + 5, 10), undefined, "nor of what is gone");
  const v = take.vibration(frame - 1);
  assert.ok(Math.abs(RATE / v.period - f) < .02, `${RATE / v.period} Hz`);
  for (const [k, u] of [[0, .13], [1, .5], [2, .81]]) {
    const right = 1000 * Math.sin(phase(v.start + u * v.period) - k);
    assert.ok(Math.abs(v.air(u, k) - right) < 6, `place ${k}: ${v.air(u, k)} for ${right}`);
  }
  assert.ok(Math.abs(v.bell(.31, 0) - Math.sin(phase(v.start + .31 * v.period) - 3)) < .006, "the solved shape of the bell");
  assert.equal(v.bell(.31, 1), 0, "a shape the engine leaves out stays at rest");
  assert.ok(Math.abs(take.controls(frame - PICTURE / 2 - 1)[0] + frame - 1.5 * PICTURE) < 1e-3, "halfway between two pictures");
  assert.equal(take.body(frame - 1 - PAST * RATE)[0], frame - PICTURE - PAST * RATE, "the body's slow curves reach further back");
  // After a pause nothing from before it may be joined to what comes. The engine's first piston is the third valve, whose finger is the last.
  take.add({ ...picture(frame + 10 * PICTURE), body: Float32Array.from({ length: LIMBS }, (_, i) => i) });
  assert.deepEqual([...take.body(take.end - 1)], [...Array(BODY.finger).keys(), ...[2, 1, 0].flatMap(k => [0, 1, 2, 3, 4, 5].map(j => BODY.finger + 6 * k + j))]);
  assert.equal(take.history(TIP.gap, frame + 10 * PICTURE + 5, 10), undefined);
  assert.equal(take.vibration(frame + 11 * PICTURE - 1), undefined);
  // Held still, it shows what it showed. Let go long after, it shows the newest pictures, also when the engine sends no more.
  for (frame += 11 * PICTURE; take.vibration(take.end - 1) === undefined; frame += PICTURE) take.add(picture(frame));
  const shown = take.end, still = take.history(TIP.gap, shown - 1, 400); take.hold();
  for (let i = 0; i < 2 * shelf / PICTURE; i++, frame += PICTURE) take.add({ ...picture(frame), probes: new Float32Array(PICTURE * PROBES) });
  take.hold(); assert.equal(take.end, shown); assert.deepEqual(take.history(TIP.gap, shown - 1, 400), still);
  take.go(); assert.equal(take.end, frame);
  assert.deepEqual([...take.history(TIP.gap, frame - 1, 400)], Array(400).fill(0), "nothing vibrates any more"); assert.ok(take.vibration(frame - 1));
  take.add(picture(frame)); assert.equal(take.end, frame + PICTURE, "and it runs on");
});

test("G0 · every key has a name that leads back to its pitch", () => {
  for (const key of NOTES) assert.ok(Math.abs(written(nameOf(key)) / hz(key) - 1) < 1e-9, nameOf(key));
  assert.equal(nameOf(61), "D♭4"); assert.equal(written("G♭4").toFixed(2), "369.99");
});

test("G4 · a page that does not come is asked for again after a rest, not with every picture, and is there once it comes", async t => {
  // One page of one vibration at one place, from a server that is away at first. Its first control is 7 Pa.
  const page = new Uint8Array(8 + 4 * 5 + 4 * 11 + 2 + 2), limbs = new Uint8Array(4), sha = b => createHash("sha256").update(b).digest("hex");
  new Uint32Array(page.buffer, 0, 2).set([1, 1]); new Float32Array(page.buffer, 28, 1)[0] = 7;
  let away = true, now = 5000, came = 0; const asked = [], failed = [];
  t.mock.method(performance, "now", () => now);
  t.mock.method(globalThis, "fetch", async url => { asked.push(url); if (away) throw new TypeError("Failed to fetch"); return new Response(url.includes("body") ? limbs : page); });
  const take = right => ({ rate: RATE, places: [["chain", 0]], reach: [1], step: .04, phases: 2, bell: { modes: [] }, sample: { seconds: 1, fields: [["mouth", "Pa"]], scale: [1], pages: [] },
    moving: { seconds: 4, control: .004, pages: [right ? sha(page) : sha(limbs)] }, body: { step: .004, columns: [["left", "l"]], scale: [1], page: sha(limbs) } });
  const pages = new Pages("./silver/", take(true), e => failed.push(e), () => came++);
  const pictures = async count => { for (let i = 0; i < count; i++) { pages.want(0, false); pages.wantBody(); await new Promise(setImmediate); now += 16; } };
  // A page is hashed on another thread, which a busy machine lets wait.
  const until = async there => { for (let i = 0; i < 500 && !there(); i++) await new Promise(done => setTimeout(done, 10)); };
  await pictures(100);
  assert.deepEqual(asked, ["./silver/m0.gz", "./silver/body.gz"]); assert.equal(failed.length, 2);
  await pictures(50);
  assert.equal(asked.length, 4, "after two seconds once more"); assert.equal(pages.controls(0), undefined); assert.equal(came, 0);
  away = false; await pictures(130); await until(() => came === 2);
  assert.equal(asked.length, 6); assert.equal(came, 2); assert.equal(pages.controls(0)[0], 7); assert.equal(pages.body(0)[0], 0); assert.equal(pages.revision, 2);
  // Bytes of another build are refused, and the page can tell that from a lost connection.
  const other = new Pages("./silver/", take(false), e => failed.push(e)); other.want(0, false); const before = failed.length; await until(() => failed.length > before);
  assert.ok(failed.at(-1) instanceof Outdated); assert.ok(!(failed[0] instanceof Outdated)); assert.equal(other.controls(0), undefined);
});

test("G4 · a page asked for before a jump does not push out what is shown after it, and lips that close with a page's first frame are found", async t => {
  // Twelve pages of ten frames. The lips stand open, except for the first three frames of page 1. Pages 0 and 1 are held back once.
  const page = p => { const q = new Int16Array(40), gap = Array.from({ length: 10 }, (_, j) => p === 1 && j < 3 ? 0 : 100); gap.forEach((g, j) => { q[30 + j] = g - (j ? gap[j - 1] : 0); }); return new Uint8Array(q.buffer); };
  const files = Array.from({ length: 12 }, (_, p) => page(p)), sha = b => createHash("sha256").update(b).digest("hex"), held = [];
  let hold = true;
  t.mock.method(globalThis, "fetch", async url => { const p = Number(/s(\d+)/.exec(url)[1]); if (hold && p < 2) await new Promise(go => held.push(go)); return new Response(files[p]); });
  const take = { rate: 10, places: [["chain", 0]], reach: [1], step: .04, phases: 2, bell: { modes: [] }, moving: { seconds: 40, control: .004, pages: [] }, body: { step: .004, columns: [], scale: [], page: "" },
    sample: { seconds: 1, fields: [["mouth", "Pa"], ["cup", "Pa"], ["out", "Pa"], ["gap", "mm"]], scale: [1, 1, 1, 1], pages: files.map(sha) } };
  let came = 0; const pages = new Pages("./silver/", take, assert.fail, () => came++);
  const until = async there => { for (let i = 0; i < 500 && !there(); i++) await new Promise(done => setTimeout(done, 10)); assert.ok(there()); };
  pages.want(5, true); pages.want(105, true); pages.want(85, true);     // pages 0 and 1, then 9 to 11, then 7 to 9
  await until(() => came === 5); hold = false; held.forEach(go => go()); await until(() => came === 7);
  for (const p of [7, 8, 9, 10, 11]) assert.ok(pages.history(TIP.gap, 10 * p + 9, 10), `page ${p} is still there`);
  assert.equal(await pages.edge(2, true), 10); assert.equal(await pages.edge(10, false), 13); assert.equal(await pages.edge(9, true), 10); assert.equal(await pages.edge(10, true), undefined);
});

test("G3 · however close two keys fall, the newer one is blown, and no tap is lost", () => {
  // The body's orders alone: 48 frames to a row, breath in Pa, tongue 0 open to 1 shut, then the pistons 3, 2, 1.
  const at = t => 9600 + Math.round(48 * t), press = (note, tongued) => ({ press: { note, strength: .6, tongued } });
  const play = (events, ms) => {
    const player = new LivePlayer(); player.rows(9600);
    for (const [t, e] of events) player.tell({ at: at(t), ...e });
    const flat = player.rows(48 * ms), rows = []; for (let i = 0; i < flat.length; i += ROW) rows.push(flat.slice(i, i + ROW));
    return { rows, player, blown: rows.reduce((s, [n, breath, tongue]) => s + (breath > 1000 && tongue < .5 ? n / 48 : 0), 0) };
  };
  for (const tongued of [false, true]) for (const before of [[], [[-150, press(67, true)]]]) for (let gap = 0; gap <= 80; gap += 1) {
    const { rows, blown } = play([...before.map(([t, e]) => [t + 150, e]), [150, press(70, tongued)], [150 + gap, press(76, tongued)]], 700), last = rows.at(-1);
    assert.ok(last[1] > 4000 && last[2] < .01, `a key ${gap} ms later, ${tongued ? "tongued" : "slurred"}: breath ${last[1]}, tongue ${last[2]}`);
    assert.deepEqual(last.slice(9, 12), [0, 1, 0], "the newer key's valves"); assert.ok(blown > 350, `${blown} ms`);
  }
  for (let tap = 0; tap <= 40; tap += 1) assert.ok(play([[5, press(70, true)], [5 + tap, { release: true }]], 300).blown > 15, `a tap of ${tap} ms is silent`);
  // With empty lungs the player is awake until they are full again.
  const { player } = play([[5, press(70, true)], [400, { release: true }]], 500); player.filled(.6);
  player.rows(48000); assert.equal(player.idle, false); player.filled(.99); player.rows(4800); assert.equal(player.idle, true);
});

test("G3 · the wheel and the vibrato share the room a note leaves the lips, and a closed pedal lets no breath through", () => {
  // The lips' own pitch follows from the orders for their mass and their spring. The wheel goes 85 % of the way to where the note would be lost, and leaves 15 % of the vibrato.
  const at = t => 9600 + Math.round(48 * t), last = (note, events) => {
    const player = new LivePlayer(); player.rows(9600);
    for (const [t, e] of [[0, { press: { note, strength: .6, tongued: true } }], ...events]) player.tell({ at: at(t), ...e });
    const flat = player.rows(48 * 2000), rows = []; for (let i = 0; i < flat.length; i += ROW) rows.push(flat.slice(i, i + ROW));
    return rows.slice(-1000);
  };
  // The lips are uneven in the same way each time, and that is taken out moment by moment.
  const pitch = rows => rows.map(r => 6 * Math.log2(r[6] / r[5]));
  for (const note of NOTES) {
    const still = pitch(last(note, [])), moved = events => pitch(last(note, events)).map((x, i) => x - still[i]), alone = moved([[1, { vibrato: 1 }]]);
    assert.ok(Math.max(...alone) > .3 && Math.min(...alone) < -.3, `${nameOf(note)}: the vibrato moves the lips from ${Math.min(...alone)} to ${Math.max(...alone)} semitones`);
    for (const way of [-1, 1]) {
      const bent = moved([[1, { bend: way }]]).map(x => way * x), both = moved([[1, { bend: way }], [1, { vibrato: 1 }]]).map(x => way * x), turned = Math.max(...bent);
      assert.ok(turned > .3 && turned - Math.min(...bent) < 1e-6, `${nameOf(note)}: the wheel turns the lips by ${turned}`);
      const width = Math.max(...both.map(x => x - turned)), whole = Math.max(...alone.map(Math.abs));
      assert.ok(width > .1 * whole && width < .2 * whole, `${nameOf(note)}: a vibrato of ${width} semitones on the bent note and of ${whole} on the straight one`);
    }
    assert.ok(last(note, [[1, { air: 0 }]]).every(r => Math.abs(r[1]) < 1), nameOf(note));
  }
});

test("G3 · a phrase that repeats cuts none of the notes the trumpet plays, and every note belongs to one", () => {
  const list = readFileSync(new URL("../../../data/instruments/phrases/trumpet-voluntary.tsv", import.meta.url), "utf8");
  const notes = list.split("\n").filter((l) => /^\d/.test(l)).map((l) => l.split("\t")).map((c) => [Number(c[0]), Number(c[3]), c[1]]);
  assert.equal(notes.length, 174);
  for (const [on, stop, name] of notes) assert.equal(PHRASES.filter((p) => p.at < on && stop < p.end).length, 1, `${name} at ${on} s`);
  for (const [i, p] of PHRASES.entries()) assert.ok(p.at < p.end && (i === 0 || PHRASES[i - 1].end <= p.at), p.name);
});

test("G1 · the places shown reach both ends of every duct", () => {
  const line = (from, to) => [[from, 5], [to, 5]], parts = [line(0, 689), line(691, 722), line(724, 755), line(757, 1378)], loops = [line(0, 172), line(0, 82), line(0, 266)], tract = line(-170, 0);
  // The engine builds every loop with the passages of its piston behind it: three in the trumpet, none in a plain valve.
  for (const passages of [[7, 7, 7], []]) {
    const cells = [1, 70, 1, 289, 7, 7, 262, ...[107, 28, 67].flatMap((n) => [n, ...passages])], ranges = [], each = 1 + passages.length; let at = 0;
    for (const n of cells) { ranges.push(at, at + n); at += n; }
    const { nodes, places } = placesOf({ parts, loops, tract }, ranges), drawn = [[1, tract, "tract"], ...parts.map((s, i) => [3 + i, s, "chain"]), ...[2, 1, 0].map((v, i) => [7 + each * i, loops[v], "loop" + (v + 1)])];
    assert.ok(nodes.length === places.length && nodes.length <= 150, `${nodes.length} places`);
    for (const [i, ends, name] of drawn) {
      const own = [...nodes].map((n, k) => [n, places[k]]).filter(([n]) => n >= ranges[2 * i] && n < ranges[2 * i + 1]);
      assert.ok(own.length > 1, `${name} is not looked at`);
      assert.deepEqual([own[0][0], own.at(-1)[0]], [ranges[2 * i], ranges[2 * i + 1] - 1]);
      assert.deepEqual([own[0][1], own.at(-1)[1]], [[name, ends[0][0]], [name, ends.at(-1)[0]]]);
      for (let k = 1; k < own.length; k++) assert.ok(own[k][0] > own[k - 1][0] && own[k][1][1] > own[k - 1][1][1]);
    }
  }
});

test("G0 · the place shown after the valves lies behind every loop, and equally far from the rim whichever valves are down", () => {
  const bore = readBore(readFileSync(new URL("../../../data/instruments/descriptions/trumpet/recital.txt", import.meta.url), "utf8"));
  const places = [...bore.parts.flat().map(([x]) => ["chain", x]), ...bore.loops.flatMap((loop, i) => loop.map(([x]) => ["loop" + (i + 1), x]))], rims = [];
  for (let press = 0; press < 8; press++) {
    const down = [press & 1, press >> 1 & 1, press >> 2], { path, length, behind, loops } = route({ places }, bore, down);
    assert.deepEqual(loops.map((l) => l.valve), [3, 2, 1].filter((v) => down[v - 1]));
    for (const l of loops) assert.ok(l.from < l.to && l.to < behind, `valve ${l.valve} of ${down} ends at ${l.to} mm, the place is at ${behind} mm`);
    assert.ok(path.every((p, i) => i === 0 || p.x >= path[i - 1].x) && path.at(-1).x === length);
    rims.push(length - behind);
  }
  for (const d of rims) assert.ok(Math.abs(d - rims[0]) < 1e-9 && d > 300, `${rims}`);
});

test("G1 · soft normals follow a round wall and keep the edge of its cut", () => {
  // A cylinder of 24 flat strips with its lid, every face with corners of its own.
  const g = new T.CylinderGeometry(3, 3, 4, 24, 1).toNonIndexed(), p = g.getAttribute("position");
  softNormals(g);
  const n = g.getAttribute("normal");
  let wall = 0, lid = 0;
  for (let i = 0; i < p.count; i++) {
    if (Math.abs(n.getY(i)) > .5) { assert.ok(Math.abs(Math.abs(n.getY(i)) - 1) < 1e-6); lid++; continue; }
    // The exact normal of a cylinder points straight out. Two strips of unequal weight may tilt it by a part of half a strip.
    const out = (n.getX(i) * p.getX(i) + n.getZ(i) * p.getZ(i)) / Math.hypot(p.getX(i), p.getZ(i));
    assert.ok(out > Math.cos(Math.PI / 24 / 2), `${out}`); wall++;
  }
  assert.equal(wall, 24 * 6); assert.equal(lid, 24 * 6);
});

test("G1 · the quick normals of a moving surface are three.js's own", () => {
  const g = new T.SphereGeometry(3, 40, 30), p = g.getAttribute("position"), slow = g.clone();
  const same = () => {
    slow.getAttribute("position").copy(p); slow.computeVertexNormals(); g.computeVertexNormals();
    const a = g.getAttribute("normal").array, b = slow.getAttribute("normal").array;
    return a.reduce((most, x, i) => Math.max(most, Math.abs(x - b[i])), 0);
  };
  quickNormals(g);
  assert.notEqual(g.computeVertexNormals, slow.computeVertexNormals);
  assert.ok(same() < 1e-6);
  for (let i = 0; i < p.count; i++) p.setX(i, p.getX(i) * (1 + .4 * Math.sin(2 * p.getY(i))));
  const before = Float32Array.from(g.getAttribute("normal").array);
  assert.ok(same() < 1e-6);
  assert.ok(before.some((x, i) => Math.abs(x - g.getAttribute("normal").array[i]) > .1), "the surface did not move");
});

const takes = process.env.TRUMPET_TAKES;
/** A card's records, without remarks and without the three that only one of its two solvers knows. */
const records = text => text.split("\n").map(line => line.split("#")[0].trim()).filter(line => line && !/^(boundary|flapstep|turbulence) /.test(line));
const card = metal => records(readFileSync(new URL(`../../../data/instruments/descriptions/trumpet/recital${metal}.txt`, import.meta.url), "utf8"));

test("G3 · gold changes the bell's shapes and the pistons, and nothing else of the trumpet", () => {
  const metal = line => /^(wall|button) /.test(line), rest = lines => lines.filter(line => !metal(line)), brass = card(""), gold = card("-gold");
  assert.deepEqual(rest(gold), rest(brass)); assert.ok(rest(brass).length > 100);
  // One shape after the other, the heavier and softer metal rings lower, by the root of stiffness over density as far as it moves alike.
  const rings = lines => lines.filter(line => line.startsWith("wall ")).map(line => +line.split(" ")[1]), root = Math.sqrt(80 / 13600 / (110 / 8525));
  rings(brass).forEach((hz, i) => assert.ok(Math.abs(rings(gold)[i] / hz / root - 1) < .005, `${hz} Hz in brass, ${rings(gold)[i]} Hz in gold`));
});

test("G3 · the page shows and plays the trumpet that the repository describes", { skip: !takes }, () => {
  for (const [name, metal] of [["device", ""], ["gold", "-gold"]]) assert.deepEqual(records(readFileSync(join(takes, `${name}.txt`), "utf8")), card(metal));
});

for (const id of ["silver", "gold", "linear"]) test(`G2 · every held note of the ${id} take sounds on its written pitch`, { skip: !takes }, () => {
  // The player sets the lips' own frequency up to 5 % off the note. The tube decides what sounds.
  const take = JSON.parse(readFileSync(join(takes, id, "index.json"))), { seconds, pages, fields, scale } = take.sample, size = seconds * take.rate;
  const cup = new Float32Array(pages.length * size), k = fields.findIndex(([name]) => name === "cup");
  pages.forEach((digest, i) => {
    const packed = readFileSync(join(takes, id, `s${i}.gz`)); assert.equal(sha(packed), digest);
    const b = gunzipSync(packed), len = b.byteLength / 2 / fields.length;
    for (let j = 0, x = 0; j < len; j++) { x = (x + b.readInt16LE(2 * (k * len + j))) << 16 >> 16; cup[i * size + j] = x * scale[k]; }
  });
  const step = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  let held = 0; const off = [];
  for (const [on, stop, name] of take.score) {
    if (stop - on < .2) continue;
    held++;
    const [, letter, flat, octave] = /^([A-G])(b?)(\d)/.exec(name), hz = 440 * 2 ** ((12 * (Number(octave) + 1) + step[letter] - (flat ? 1 : 0) - 69) / 12);
    // A held note swings with the jaw, so one place in it may be a crest: five places, each over twelve vibrations.
    const heard = [.3, .4, .5, .6, .7].map(part => {
      const from = Math.round((on + part * (stop - on)) * take.rate), n = Math.round(12 / hz * take.rate), like = lag => {
        let s = 0; for (let j = 0; j < n; j++) s += cup[from + j] * cup[from + j + lag]; return s;
      };
      // The best period between a fourth below and a fourth above the note, to a part of a sample.
      let best = 0, top = -Infinity;
      for (let lag = Math.floor(take.rate / hz / 1.33); lag <= take.rate / hz * 1.33; lag++) { const s = like(lag); if (s > top) { top = s; best = lag; } }
      const a = like(best - 1), c = like(best + 1), period = best + .5 * (a - c) / (a - 2 * top + c);
      return 1200 * Math.log2(take.rate / period / hz);
    }).sort((a, b) => a - b);
    if (Math.abs(heard[2]) > 45 || Math.max(-heard[0], heard[4]) > 90) off.push(`${on} s ${name} ${heard.map(c => c.toFixed(0)).join(" ")} cents`);
  }
  assert.ok(held > 60, `${held}`); assert.deepEqual(off, []);
});

/** A packed take and its film: one stored vibration every `step` seconds, `per` of them on a page, `w` numbers at the head of each. */
function film(id) {
  const take = JSON.parse(readFileSync(join(takes, id, "index.json"))), { moving, phases, places, step, bell } = take;
  const lips = take.sample.fields.length, fields = lips + bell.modes.length, w = 4 + fields, per = Math.round(moving.seconds / step);
  const pages = moving.pages.map((digest, i) => {
    const packed = readFileSync(join(takes, id, `m${i}.gz`)); assert.equal(sha(packed), digest);
    const b = gunzipSync(packed), count = b.readUInt32LE(0), tip = 8 + 4 * count * w + 4 * 11 * b.readUInt32LE(4) + count * phases * places.length;
    assert.equal(tip + count * phases * fields, b.byteLength); return { b, tip };
  });
  return { ...take, lips, fields, w, per, pages };
}
const pitch = name => { const [, l, flat, o] = /^([A-G])(b?)(\d)/.exec(name); return 440 * 2 ** ((12 * (Number(o) + 1) + { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[l] - (flat ? 1 : 0) - 69) / 12); };

test("G2 · each metal shakes most on the note nearest to the pitch at which its bell rings by itself", { skip: !takes }, () => {
  // Nobody set how far a rim moves on a note. The ring comes from the weight and stiffness of the metal, the motion from the solve.
  const most = {};
  for (const id of ["silver", "gold"]) {
    const { phases, step, bell, score, lips, fields, w, per, pages } = film(id), sums = {};
    for (const [on, stop, name] of score) if (stop - on > .2) for (let c = Math.ceil((on + .1) / step); c * step < stop - .04; c++) {
      const { b, tip } = pages[Math.floor(c / per)], row = c % per; let power = 0;
      for (let j = 0; j < phases; j++) {
        let rim = 0;
        for (let m = lips; m < fields; m++) rim += b.readFloatLE(8 + 4 * (row * w + 4 + m)) * b.readInt8(tip + (row * phases + j) * fields + m);
        power += rim * rim / phases;
      }
      (sums[name.replace("'", "")] ??= []).push(Math.sqrt(power));
    }
    const mean = Object.entries(sums).map(([name, a]) => [name, a.reduce((x, y) => x + y) / a.length]), away = name => Math.abs(Math.log(pitch(name) / bell.modes[0].hz));
    most[id] = mean.reduce((a, b) => b[1] > a[1] ? b : a)[0];
    assert.equal(most[id], mean.map(([name]) => name).reduce((a, b) => away(b) < away(a) ? b : a), JSON.stringify(mean));
  }
  assert.notEqual(most.silver, most.gold);
});

test("G2 · in front of the bell a held note of the tune is about as near a real trumpet's as that trumpet's notes three semitones apart, and only in air that steepens", { skip: !takes }, () => {
  // The recorded trumpet stood in an anechoic chamber with the microphone on its axis. The solve never saw these levels.
  const real = JSON.parse(readFileSync(new URL("../../../data/instruments/measured-tones/trumpet-bach37-iowa.json", import.meta.url))).notes;
  const lobes = JSON.parse(readFileSync(join(takes, "lobes.json"))), middle = a => a.sort((x, y) => x - y)[a.length >> 1];
  // The bell's beam straight ahead, for a unit of flow that changes at a unit rate.
  const beam = f => { let i = 1; while (i < lobes.f.length - 1 && lobes.f[i] < f) i++; const u = (f - lobes.f[i - 1]) / (lobes.f[i] - lobes.f[i - 1]); return lobes.lobe[0][i - 1] * (1 - u) + lobes.lobe[0][i] * u; };
  // dB (rms) between a tone and a recorded note, the loudness of the blow left free. A harmonic more than 45 dB under the strongest counts a fifth.
  const apart = (tone, { mf, ff }) => {
    const top = Math.max(...tone), weight = tone.map(d => d > top - 45 ? 1 : .2), all = weight.reduce((a, b) => a + b); let best = Infinity;
    for (let u = -1.5; u <= 2.5; u += .05) {
      const off = tone.map((d, k) => d - mf[k] - u * (ff[k] - mf[k])), mean = off.reduce((a, d, k) => a + d * weight[k], 0) / all;
      best = Math.min(best, Math.sqrt(off.reduce((a, d, k) => a + weight[k] * (d - mean) ** 2, 0) / all));
    }
    return best;
  };
  const midi = name => Math.round(69 + 12 * Math.log2(pitch(name) / 440)), far = {};
  for (const id of ["silver", "gold", "linear"]) {
    const { rate, phases, step, score, fields, w, per, pages } = film(id), off = [];
    for (const [on, stop, name, how] of score) if (on > 6.3 && how !== "R" && stop - on >= .25) {
      const power = Array(phases / 2 - 1).fill(0);
      for (let c = Math.ceil((on + .07) / step); c * step < stop - .03; c++) {
        const { b, tip } = pages[Math.floor(c / per)], row = c % per, f0 = rate / b.readFloatLE(8 + 4 * (row * w + 1)), size = b.readFloatLE(8 + 4 * (row * w + 4 + TIP.bell));
        power.forEach((_, i) => {
          const k = i + 1; let re = 0, im = 0;
          for (let j = 0; j < phases; j++) { const q = b.readInt8(tip + (row * phases + j) * fields + TIP.bell); re += q * Math.cos(2 * Math.PI * k * j / phases); im += q * Math.sin(2 * Math.PI * k * j / phases); }
          power[i] += (re * re + im * im) * (size * k * f0 * beam(k * f0)) ** 2;
        });
      }
      off.push(apart(power.map(p => 10 * Math.log10(p + 1e-30)), real[midi(name)]));
    }
    assert.ok(off.length > 50, `${off.length} held notes`); far[id] = middle(off);
  }
  const own = []; for (let m = 65; m <= 76; m++) for (const blow of ["mf", "ff"]) own.push(apart(real[m][blow].slice(0, 11), real[m + 3]), apart(real[m + 3][blow].slice(0, 11), real[m]));
  const said = JSON.stringify({ ...far, "three semitones": middle(own) });
  for (const id of ["silver", "gold"]) assert.ok(far[id] < 1.25 * middle(own), said);
  assert.ok(far.linear > 2 * far.silver, said);
});
