// node --test tests/trumpet.test.mjs
// TRUMPET_TAKES=DIR (what tools/trumpet-pack.py wrote) also checks the pitch of every held note in the solved takes.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import * as T from "three";
import worker from "../cloudflare/trumpet.mjs";
import { quickNormals, softNormals } from "../src/anatomy/softNormals.ts";
import { harmonic, size, splitWaves } from "../src/ductWaves.ts";
import { radiusAt, readBore } from "../src/trumpet/model.ts";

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
  const x = chain.map(q => q.x / 1000), area = chain.map(q => Math.PI * (radiusAt(bore.chain, q.x) / 1000) ** 2), row = Math.round(7.2 / step), head = k => b.readFloatLE(8 + 4 * (row * w + k));
  const series = f => Array.from({ length: phases }, (_, j) => f(row * phases + j)), stored = (k, n) => harmonic(series(j => 1e-6 * head(4 + k) * b.readInt8(tip + j * fields + k)), n);
  // 7.2 s: a held B flat 4 with no valve down. The rim's flow is met in size and moment. The jet leaves out what the lips push themselves.
  for (let n = 1; n <= 5; n++) {
    const p = chain.map(q => harmonic(series(j => head(2) * reach[q.i] * b.readInt8(air + j * places.length + q.i)), n)), { flow } = splitWaves(x, area, p, n * 48000 / head(1), { density: 1.17, speed: 347.5 });
    const rim = stored(5, n), end = flow.at(-1); assert.ok(Math.hypot(end[0] - rim[0], end[1] - rim[1]) < .08 * size(rim), `harmonic ${n}`);
    if (n === 1) assert.ok(Math.abs(size(flow[0]) / size(stored(4, 1)) - 1) < .15);
  }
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
  const env = { ASSETS: { fetch: r => new URL(r.url).pathname === "/trumpet/silver/third.flac" ? new Response(sound) : new Response(null, { status: 404 }) } };
  const path = `/trumpet/listen/${digest}/silver/third.flac`;
  const part = await get(path, env, { range: "bytes=100-199" });
  assert.equal(part.status, 206);
  assert.equal(part.headers.get("content-range"), "bytes 100-199/1000");
  assert.deepEqual(new Uint8Array(await part.arrayBuffer()), sound.slice(100, 200));
  const tail = await get(path, env, { range: "bytes=-10" });
  assert.deepEqual(new Uint8Array(await tail.arrayBuffer()), sound.slice(990));
  assert.equal((await get(path, env)).status, 200);
  assert.equal((await get(path, env, { range: "bytes=1000-" })).status, 416);
  assert.equal((await get(path, env, { range: "bytes=0-9", "if-range": '"another take"' })).status, 200);
  assert.equal((await get(path.replace(digest, "0".repeat(64)), env)).status, 409);
  assert.equal((await get(path.replace("third", "nave"), env)).status, 404);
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
    const from = Math.round((on + .4 * (stop - on)) * take.rate), n = Math.round(12 / hz * take.rate), like = lag => {
      let s = 0; for (let j = 0; j < n; j++) s += cup[from + j] * cup[from + j + lag]; return s;
    };
    // The best period between a fourth below and a fourth above the note, to a part of a sample.
    let best = 0, top = -Infinity;
    for (let lag = Math.floor(take.rate / hz / 1.33); lag <= take.rate / hz * 1.33; lag++) { const s = like(lag); if (s > top) { top = s; best = lag; } }
    const a = like(best - 1), c = like(best + 1), period = best + .5 * (a - c) / (a - 2 * top + c), cents = 1200 * Math.log2(take.rate / period / hz);
    if (Math.abs(cents) > 45) off.push(`${on} s ${name} ${cents.toFixed(0)} cents`);
  }
  assert.ok(held > 60, `${held}`); assert.deepEqual(off, []);
});

test("G2 · each metal shakes most on the note nearest to the pitch at which its bell rings by itself", { skip: !takes }, () => {
  // Nobody set how far a rim moves on a note. The ring comes from the weight and stiffness of the metal, the motion from the solve.
  const most = {};
  for (const id of ["silver", "gold"]) {
    const take = JSON.parse(readFileSync(join(takes, id, "index.json"))), { moving, phases, places, step, bell, score } = take;
    const lips = take.sample.fields.length, fields = lips + bell.modes.length, w = 4 + fields, per = Math.round(moving.seconds / step), sums = {};
    const pages = moving.pages.map((digest, i) => {
      const packed = readFileSync(join(takes, id, `m${i}.gz`)); assert.equal(sha(packed), digest);
      const b = gunzipSync(packed), count = b.readUInt32LE(0), tip = 8 + 4 * count * w + 4 * 11 * b.readUInt32LE(4) + count * phases * places.length;
      assert.equal(tip + count * phases * fields, b.byteLength); return { b, tip };
    });
    for (const [on, stop, name] of score) if (stop - on > .2) for (let c = Math.ceil((on + .1) / step); c * step < stop - .04; c++) {
      const { b, tip } = pages[Math.floor(c / per)], row = c % per; let power = 0;
      for (let j = 0; j < phases; j++) {
        let rim = 0;
        for (let m = lips; m < fields; m++) rim += b.readFloatLE(8 + 4 * (row * w + 4 + m)) * b.readInt8(tip + (row * phases + j) * fields + m);
        power += rim * rim / phases;
      }
      (sums[name.replace("'", "")] ??= []).push(Math.sqrt(power));
    }
    const pitch = name => { const [, l, flat, o] = /^([A-G])(b?)(\d)/.exec(name); return 440 * 2 ** ((12 * (Number(o) + 1) + { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[l] - (flat ? 1 : 0) - 69) / 12); };
    const mean = Object.entries(sums).map(([name, a]) => [name, a.reduce((x, y) => x + y) / a.length]), away = name => Math.abs(Math.log(pitch(name) / bell.modes[0].hz));
    most[id] = mean.reduce((a, b) => b[1] > a[1] ? b : a)[0];
    assert.equal(most[id], mean.map(([name]) => name).reduce((a, b) => away(b) < away(a) ? b : a), JSON.stringify(mean));
  }
  assert.notEqual(most.silver, most.gold);
});
