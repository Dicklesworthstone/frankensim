// The recital on a bad line: what is asked for again, what is given up, and
// what the listener is told. The clock, the line and the sound card are
// simulated here; the page's own loader and transport run unchanged.
import test, { mock } from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { build } from "vite";
import { header, packet, splitModel } from "../tools/steinway-packets.mjs";

const source = name => fileURLToPath(new URL("../src/" + name + ".ts", import.meta.url));
const [{ output: [chunk] }] = await build({
  configFile: false, logLevel: "error", define: { __STEINWAY__: "{}" },
  build: { write: false, minify: false, lib: { entry: source("steinwayAudio"), formats: ["es"] } },
});
const RATE = 48000, PAGE = 4 * RATE;
globalThis.window = globalThis;
Object.defineProperty(navigator, "audioSession", { value: { type: "auto" }, configurable: true });

const card = { currentTime: 0, state: "running", started: [] };
let wall = 0;
performance.now = () => wall * 1000;
globalThis.AudioContext = class {
  get currentTime() { return card.currentTime; }
  get state() { return card.state; }
  resume() { return Promise.resolve(); }
  createGain() {
    card.gain = { value: 1, setTargetAtTime(value) { this.value = value; } };
    return { gain: card.gain, connect() {}, disconnect() {} };
  }
  createBufferSource() {
    return { connect() {}, disconnect() {}, stop() {}, start: (at, from, length) => card.started.push({ at, from, length }) };
  }
  async decodeAudioData() { return { sampleRate: RATE, length: PAGE, numberOfChannels: 1 }; }
};
const { Recital } = await import("data:text/javascript;base64," + Buffer.from(chunk.code).toString("base64"));

// line(url, attempt) answers: "ok", "lost", "stall" or an HTTP status.
let asked;
function connect(line) {
  asked = [];
  globalThis.fetch = (url, { signal, priority }) => {
    const answer = line(url, asked.filter(a => a.url === url).length);
    const request = { url, priority, stopped: false };
    asked.push(request);
    signal.addEventListener("abort", () => { request.stopped = true; });
    if (answer === "lost") return Promise.reject(new TypeError("Failed to fetch"));
    if (typeof answer === "number") return Promise.resolve(new Response("", { status: answer }));
    return new Promise((yes, no) => {
      signal.addEventListener("abort", () => no(signal.reason));
      if (answer === "ok") yes(new Response(new Uint8Array(8)));
    });
  };
}
const turn = () => new Promise(next => setImmediate(next));
async function pass(seconds, each = () => {}) {
  for (let i = 0; i < seconds * 20; i++) {
    if (card.state === "running") card.currentTime += .05;
    wall += .05;
    mock.timers.tick(50);
    each();
    for (let k = 0; k < 6; k++) await turn();
  }
}
function recital(pages = 6) {
  mock.timers.reset();
  mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
  Object.assign(card, { currentTime: 0, state: "running", started: [] });
  const name = kind => Array.from({ length: pages }, (_, i) => kind + i);
  const said = [];
  const model = { meta: { page: PAGE, samples: pages * PAGE, pa: 32, kind: "grand" }, files: { pages: name("motion"), direct: name("sound") } };
  const rec = new Recital(model, "direct", () => {}, e => said.push(e.message));
  return { rec, said };
}

test("a pascal is as loud on both pianos and at every place, and the loudest one fits", () => {
  connect(() => "ok");
  for (const kind of ["grand", "gold"]) for (const mic of ["direct", "bench"]) {
    const { rec: { model } } = recital();
    model.meta.kind = kind;
    model.files[mic] = model.files.direct;
    const rec = new Recital(model, mic, () => {}, () => {});
    rec.play();
    assert.ok(Math.abs(card.gain.value / rec.volume - 32 / 9) < 1e-12, kind + " " + mic);
    rec.volume = 1;
    // The recital's loudest sample is 8.143 Pa. A file holds pressure over 32 Pa.
    const peak = card.gain.value * 8.143 / 32;
    assert.ok(peak > .8 && peak < 1, `the loudest sample reaches ${peak} of full scale`);
    rec.dispose();
  }
});

test("a short drop is asked for again and the music does not stop", async () => {
  connect((url, attempt) => url === "sound2" && attempt < 3 ? "lost" : "ok");
  const { rec, said } = recital();
  rec.play();
  for (let t = 0; t < 14; t++) { await pass(1); assert.ok(rec.playing && !rec.dry, "second " + t); }
  assert.deepEqual(said, []);
  assert.equal(asked.filter(a => a.url === "sound2").length, 4);
  // Every page starts at the sample where the one before it ends.
  for (let i = 1; i < card.started.length; i++) {
    const a = card.started[i - 1];
    assert.ok(Math.abs(card.started[i].at - a.at - a.length) < 1e-9);
  }
  rec.dispose();
});

test("a request that hangs is replaced before the music needs it", async () => {
  connect((url, attempt) => url === "sound2" && !attempt ? "stall" : "ok");
  const { rec, said } = recital();
  rec.play();
  for (let t = 0; t < 14; t++) { await pass(1); assert.ok(rec.playing && !rec.dry, "second " + t); }
  assert.deepEqual(asked.filter(a => a.url === "sound2").map(a => a.stopped), [true, false]);
  assert.deepEqual(said, []);
  rec.dispose();
});

test("when it hangs again, the wait is shown and the music goes on from the same sample", async () => {
  connect((url, attempt) => url === "sound2" && attempt < 2 ? "stall" : "ok");
  const { rec, said } = recital();
  rec.play();
  await pass(10);
  assert.ok(rec.playing && rec.dry, "the scheduled sound has run out");
  assert.equal(rec.position(), 2 * PAGE - 1);
  await pass(6);
  assert.ok(rec.playing && !rec.dry);
  const again = asked.filter(a => a.url === "sound2");
  assert.deepEqual(again.map(a => a.stopped), [true, true, false]);
  assert.equal(card.started[2].from, 0);
  assert.ok(rec.position() > 2 * PAGE);
  assert.deepEqual(said, []);
  rec.dispose();
});

test("a line that stays away pauses the recital with a sentence, and Play asks again", async () => {
  let away = true;
  connect(url => url === "sound1" && away ? "lost" : "ok");
  const { rec, said } = recital();
  rec.play();
  await pass(9);
  assert.equal(rec.playing, false);
  assert.deepEqual(said, ["The sound did not arrive. Check the connection and try again."]);
  away = false;
  rec.play();
  await pass(3);
  assert.ok(rec.playing && rec.position() > PAGE);
  rec.dispose();
});

test("a file that does not exist is not asked for again", async () => {
  connect(url => url === "sound0" ? 404 : "ok");
  const { rec, said } = recital();
  rec.play();
  await pass(2);
  assert.equal(asked.length, 1);
  assert.deepEqual(said, ["Missing recital data (404)"]);
  rec.dispose();
});

test("sound goes before motion, and motion that the music has passed is given up", async () => {
  connect(url => url.startsWith("motion") ? "stall" : "ok");
  const { rec } = recital();
  rec.play();
  for (const i of [0, 1, 2]) rec.pages.request(i).catch(() => {});
  await pass(1);
  rec.pages.overtaken(2);
  await pass(.1);
  const motion = asked.filter(a => a.url.startsWith("motion"));
  assert.deepEqual(motion.map(a => [a.url, a.priority, a.stopped]),
    [["motion0", "low", true], ["motion1", "low", true], ["motion2", "low", false]]);
  assert.ok(asked.filter(a => a.url.startsWith("sound")).every(a => a.priority === "high"));
  await pass(1);
  assert.equal(asked.filter(a => a.url === "motion0").length, 1);
  rec.dispose();
});

test("a phone call halts the recital and it goes on afterwards; the ring switch does not silence it", async () => {
  assert.equal(navigator.audioSession.type, "playback");
  connect(() => "ok");
  const { rec } = recital();
  rec.play();
  await pass(2);
  card.state = "interrupted";
  await pass(1);
  const at = rec.position();
  assert.ok(rec.playing && rec.halted);
  await pass(1);
  assert.equal(rec.position(), at);
  card.state = "running";
  await pass(1);
  assert.ok(!rec.halted && rec.position() > at);
  rec.dispose();
});

// Plays with pictures that each need `seconds` of the whole line. Returns
// the share of the time in which the picture of the moment was there.
async function watch(seconds, length, faulty = () => false, from = 0) {
  connect(() => "ok");
  const { rec } = recital(20), line = new Set();
  let most = 0, shown = 0, moments = 0;
  const wanted = [];
  rec.pages.load = (index, signal) => new Promise((yes, no) => {
    wanted.push(index);
    if (faulty(index)) return no(new Error("Missing recital data (404)"));
    const item = { left: seconds, yes: () => yes({ index }) };
    line.add(item);
    signal.addEventListener("abort", () => { line.delete(item); no(signal.reason); });
  });
  rec.seek(from, true);
  await pass(length, () => {
    const share = .05 / line.size;
    most = Math.max(most, line.size);
    for (const item of line) if ((item.left -= share) <= 0) { line.delete(item); item.yes(); }
    const s = rec.position(), next = rec.ahead(s);
    if (next >= 0) rec.pages.request(next).catch(() => {});
    moments++;
    if (rec.pages.get(rec.index(s))) shown++;
  });
  assert.ok(rec.playing);
  rec.dispose();
  return { shown: shown / moments, most, wanted };
}

test("pictures come one after the other, and on a slow line only those that will be in time", async () => {
  const fast = await watch(.3, 60);
  assert.ok(fast.shown > .97, "fast line " + fast.shown);
  assert.deepEqual(fast.wanted, Array.from(fast.wanted, (_, i) => i));
  // 5.3 s for the picture of 4 s: three of four could be here in time at best.
  const slow = await watch(5.3, 72);
  assert.equal(slow.most, 1);
  assert.ok(slow.shown > .6, "slow line " + slow.shown);
  // After a jump into the middle of a page a fast line still brings that page.
  assert.ok((await watch(.3, 2, undefined, 2.5 * PAGE)).shown > .75);
  const crawl = await watch(9, 72);
  assert.ok(crawl.shown > .3, "very slow line " + crawl.shown);
});

test("a picture that is missing is asked for once on each page, not on every frame", async () => {
  const { wanted, shown } = await watch(.3, 30, index => index === 3);
  assert.equal(wanted.filter(i => i === 3).length, 2);
  assert.ok(shown > .8, String(shown));
});

test("a loop over the seam of two pages keeps both pictures", async () => {
  connect(url => url.startsWith("motion") ? "stall" : "ok");
  const { rec } = recital();
  rec.loop = { from: PAGE - RATE, to: PAGE + RATE };
  rec.seek(PAGE - RATE, true);
  for (const i of [0, 1]) rec.pages.request(i).catch(() => {});
  await pass(3, () => assert.equal(rec.ahead(rec.position()), undefined));
  assert.deepEqual(asked.filter(a => a.url.startsWith("motion")).map(a => a.stopped), [false, false]);
  rec.dispose();
});

test("after a jump back, a picture far ahead does not hold up the one that is needed", async () => {
  connect(() => "ok");
  const { rec } = recital(20), wanted = [], given = [], look = () => {
    const next = rec.ahead(rec.position());
    if (next >= 0) rec.pages.request(next).catch(() => {});
  };
  rec.pages.load = (index, signal) => {
    wanted.push(index);
    return index !== 15 ? Promise.resolve({ index }) : new Promise((_, no) =>
      signal.addEventListener("abort", () => { given.push(index); no(signal.reason); }));
  };
  rec.seek(14.5 * PAGE, true);
  await pass(1, look);
  assert.deepEqual([wanted, given], [[14, 15], []]);
  rec.seek(2.25 * PAGE, true);
  await pass(1, look);
  assert.deepEqual(given, [15]);
  assert.ok(rec.pages.get(2) && rec.pages.get(3));
  rec.dispose();
});

test("while the scene is still on its way, the playing music asks for no further pictures", async () => {
  connect(() => "ok");
  const { rec } = recital();
  rec.play();
  await pass(9, () => assert.equal(rec.ahead(rec.position(), true), -1));
  assert.ok(rec.playing && !rec.dry);
  assert.ok(asked.every(a => a.url.startsWith("sound")));
  assert.equal(rec.ahead(rec.position()), rec.index(rec.position()));
  rec.dispose();
});

// One stroke on a board of three points with two shapes.
function instrument() {
  const f4 = a => [Buffer.from(Float32Array.from(a).buffer), a.length, "<f4"], none = n => new Array(n).fill(0);
  const parts = {
    nodes: f4([0, 0, 1, 0, 0, 1]), thickness: f4([.008, .007, .006]),
    triangles: [Buffer.from(Uint16Array.of(0, 1, 2).buffer), 3, "<u2"], beams: f4([1, 2, 3]),
    normal: f4([.5, 2]), modes: f4([50, .02, 90, .03]),
    shape: [Buffer.from(Int8Array.of(127, 0, -127, 127, 0, -127).buffer), 6, "|i1"],
    courses: f4(none(88 * 13)), sections: f4(none(176)),
    ticks: [Buffer.from(Uint32Array.of(10, 20, 30, 40, 50).buffer), 5, "<u4"],
    notes: f4([60, 1, 1, 0, 0, 2, 0, 0, 0, 0]), envelope: f4([1, 2]),
  };
  const meta = { kind: "grand", hz: RATE, page: PAGE, samples: PAGE, rank: 2 };
  return packet(meta, Object.entries(parts).map(([name, part]) => [name, ...part]));
}

test("the score opens without the shapes of the soundboard, which are asked for again after a lost line", async () => {
  const whole = instrument(), { score, board } = splitModel(whole);
  const names = bytes => Object.keys(header(bytes).fields).sort();
  assert.deepEqual([...names(score), ...names(board)].sort(), names(whole));
  assert.ok(!names(score).includes("shape"));
  assert.throws(() => splitModel(whole.subarray(0, whole.length - 8)), /Incomplete field/);
  const files = { whole: { model: "whole", pages: ["p0"] }, parts: { model: "score", board: "board", pages: ["p0"] } };
  const open = {};
  let away = true, seen = [];
  mock.timers.reset();
  globalThis.fetch = async url => {
    seen.push(url);
    if (url === "board" && away) throw new TypeError("Failed to fetch");
    return new Response(gzipSync({ whole, score, board }[url]));
  };
  for (const k of ["whole", "parts"]) {
    const [{ output: [part] }] = await build({
      configFile: false, logLevel: "error", define: { __STEINWAY__: JSON.stringify({ grand: files[k] }) },
      build: { write: false, minify: false, lib: { entry: source("steinwayTrace"), formats: ["es"] } },
    });
    const { readModel } = await import("data:text/javascript;base64," + Buffer.from(part.code).toString("base64"));
    open[k] = await readModel("grand");
  }
  const { whole: a, parts: b } = open;
  assert.deepEqual(seen, ["whole", "score"]);
  for (const k of ["notes", "ordered", "bars", "course", "sections", "modes", "envelope"]) assert.deepEqual(b[k], a[k]);
  await a.form();
  assert.deepEqual(a.shape, Float32Array.of(.5, 0, -.5, 2, 0, -2));
  mock.timers.enable({ apis: ["setTimeout"] });
  const lost = assert.rejects(b.form(), /The picture did not arrive/);
  for (let i = 0; i < 200; i++) { mock.timers.tick(50); await turn(); }
  await lost;
  mock.timers.reset();
  assert.equal(b.shape.length, 0);
  away = false;
  await Promise.all([b.form(), b.form()]);
  assert.equal(seen.filter(url => url === "board").length, 6);
  for (const k of ["shape", "nodes", "triangles", "beams", "thickness"]) assert.deepEqual(b[k], a[k]);
});
