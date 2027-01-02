// node tools/trombone-solve.mjs ENGINE.wasm DEVICE_DIR METAL NEW_TAKE [from=0] [to=293.895] [study]
// A fresh instance only at the start. The two metals use identical orders.
// "study" keeps raw pressures and body traces but skips high-rate spatial probes.
import { closeSync, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Solver, RATE, ORDER, PROBES, DRIVE, BODY } from "../src/trombone/solver.ts";
import { readScore, DURATION } from "../src/trombone/score.ts";
import { CONCERT_A } from "../src/trombone/positions.ts";
import { performance as play } from "../src/trombone/player.ts";

const [engine, device, metal, directory, ...options] = process.argv.slice(2);
if (!directory || !["brass", "gold"].includes(metal)) throw Error("Expected engine.wasm device brass|gold new-directory");
const value = (key, fallback) => Number(options.find(s => s.startsWith(key + "="))?.split("=")[1] ?? fallback);
const start = Math.round(value("from", 0) * RATE), end = Math.round(value("to", DURATION) * RATE);
const study = options.includes("study");
if (!(0 <= start && start < end && end <= Math.round(DURATION * RATE))) throw Error("Bad time window");

const piece = fileURLToPath(new URL("../../../data/instruments/phrases/", import.meta.url));
const read = path => readFileSync(path, "utf8");
const json = (name, data) => writeFileSync(join(directory, name), JSON.stringify(data) + "\n", { flag: "wx" });
const score = readScore(read(join(piece, "marcello-sonata.tsv")), read(join(piece, "marcello-reading.tsv")));
const horn = JSON.parse(read(join(device, "horn.json")));
const sim = new Solver(new WebAssembly.Module(readFileSync(engine)), read(join(device, metal + ".txt")));
const music = play(score, horn.metals.brass.load);
const { row } = music;
const ms = RATE / 1000;
music.write(start / RATE, 1, row);
sim.run(row);
const [lo, hi] = sim.range("horn"), [a, b] = sim.range("tract");
const sites = (i, j, count) => Array.from({ length: count }, (_, k) => i + Math.round(k * (j - i - 1) / (count - 1)));
const bore = sites(lo, hi, 81), tract = sites(a, b, 9);
sim.reset();
if (!study) sim.watch([...bore, ...tract], 4);
mkdirSync(directory);
json("layout.json", { metal, start, end, rate: RATE, probes: PROBES, body: BODY, drive: DRIVE, order: ORDER,
  bore: bore.map(j => (j - lo) / (hi - lo - 1)), tract: tract.map(j => (j - a) / (b - a - 1)),
  cells: hi - lo - 1, walls: sim.bands, stride: sim.every, grasp: sim.grasp });
json("score.json", { notes: score.notes.map(({ phrase, ...n }, i) => ({ ...n, phrase: phrase.key, ...music.chosen[i] })),
  concertA: CONCERT_A, phrases: score.phrases });
// One millisecond of probes is scattered over five files. Copy each
// borrowed WASM view before the next call, then write in runs of up
// to 1 MiB. The integration and sampling boundaries stay unchanged.
function file(name) {
  const fd = openSync(join(directory, name), "wx"), block = new Float32Array(1 << 18);
  let used = 0;
  function flush() {
    const bytes = used * block.BYTES_PER_ELEMENT;
    let done = 0;
    while (done < bytes) {
      const written = writeSync(fd, block, done, bytes - done);
      if (!written) throw Error("Could not write " + name);
      done += written;
    }
    used = 0;
  }
  return {
    store(data) {
      if (used + data.length > block.length) flush();
      block.set(data, used);
      used += data.length;
    },
    close() {
      try { flush(); } finally { closeSync(fd); }
    },
  };
}
const raw = file("frames.f32"), body = file("gesture.f32"), seen = study ? null : file("seen.f32");
const inlet = sim.x.intake ? file("intake.f32") : null;
const gestures = new Float32Array(BODY + DRIVE + ORDER);
const grasp = sim.grasp ? file("grasp.f32") : null;
const began = performance.now();
try {
  for (let i = start; i < end; i += ms) {
    const n = Math.min(end - i, ms);
    music.write((i + n) / RATE, n, row);
    const frames = sim.run(row);
    if (frames.length !== n * PROBES) throw Error("Missing frames at " + i / RATE);
    raw.store(frames);
    inlet?.store(sim.intake);
    seen?.store(sim.seen);
    const posture = sim.body;
    grasp?.store(posture.subarray(BODY));
    gestures.set(posture.subarray(0, BODY));
    gestures.set(sim.drive, BODY);
    gestures.set(row, BODY + DRIVE);
    body.store(gestures);
    if ((i - start + n) % (20 * RATE) === 0) console.log(metal, (i + n) / RATE, "s");
  }
} finally {
  for (const out of [raw, inlet, grasp, body, seen]) out?.close();
}
console.log(metal, (end - start) / RATE, "s in", ((performance.now() - began) / 1000).toFixed(2), "s");
