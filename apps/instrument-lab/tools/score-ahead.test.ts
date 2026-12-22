// The same score on a fast and on a slow computer (run with `bun test`).
//
// Everything a page uses is real: the page's mixer client and score planner, the mixer worklet, the lane
// scheduler, both Workers' sources and the built WebAssembly engines. Only time is simulated. The page,
// the audio thread and every Worker have a clock of their own, and computing one second of music costs a
// Worker 1 / speed seconds of its clock. No sound is played.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { test } from "bun:test";
import { AHEAD, CUSHION, needed, ScoreAhead, type AheadLane, type Wait } from "../src/live/ahead";
import { createLiveMix, KitLane, PianoLane, type LaneStats, type LaneWorkerStats } from "../src/live/mix";
import { parsePianoSnapshot } from "../src/live/pianoClient";

const SR = 48_000;
const LIVE = new URL("../public/live/", import.meta.url);
const text = (path: string): string => readFileSync(new URL(path, LIVE), "utf8");
const built = ["piano/engine_bg.wasm", "kit/engine_bg.wasm"].every((p) => existsSync(new URL(p, LIVE)));

/** A thread: its clock [ms] runs ahead of the others while it computes. */
interface Thread { now: number }

class Sim {
  private readonly events: { t: number; seq: number; thread: Thread; run: () => void }[] = [];
  private seq = 0;
  /** Run `run` on `thread` once its clock has reached `t`. */
  at(t: number, thread: Thread, run: () => void): void {
    const e = { t, seq: this.seq++, thread, run };
    let lo = 0, hi = this.events.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (this.events[m]!.t <= t) lo = m + 1; else hi = m; }
    this.events.splice(lo, 0, e);
  }
  /** Run events in the order of their times until `done`. */
  async until(done: () => boolean, limitMs: number): Promise<void> {
    for (let n = 0; !done(); n++) {
      const e = this.events.shift();
      if (!e) throw new Error("the simulation ran out of events");
      if (e.t > limitMs) throw new Error(`not done after ${limitMs} simulated ms`);
      e.thread.now = Math.max(e.thread.now, e.t);
      e.run();
      // promises of the page and of the Workers' start-up settle between events
      if (n % 64 === 0) await new Promise((r) => setImmediate(r)); else await null;
    }
  }
}

/** A message port of a simulated thread. A message arrives 0.05 ms after it was posted. */
class Port {
  onmessage: ((e: { data: unknown }) => void) | null = null;
  peer!: Port;
  open = true;
  constructor(private readonly sim: Sim, public thread: Thread) {}
  postMessage(data: unknown, transfer: unknown[] = []): void {
    const to = this.peer;
    for (const t of transfer) if (t instanceof Port) t.thread = to.thread;
    this.sim.at(this.thread.now + 0.05, to.thread, () => { if (to.open) to.onmessage?.({ data }); });
  }
  close(): void { this.open = false; }
}
const channel = (sim: Sim, a: Thread, b: Thread): { port1: Port; port2: Port } => {
  const port1 = new Port(sim, a), port2 = new Port(sim, b);
  port1.peer = port2;
  port2.peer = port1;
  return { port1, port2 };
};

const noImports = (source: string): string => source.replace(/^import .*;$/gm, "").replaceAll("import.meta.url", "BASE");
const laneSource = text("lane.js").replace("export function createLane", "function createLane");

interface Computer {
  /** Seconds of music computed per second, by Worker; may change with the music's frame. */
  speed: (worker: string, frame: number) => number;
  /** The page pauses the music here and goes on 0.7 s later [frames after the start]. */
  pauseAt?: number;
}
interface Result {
  /** What each lane computed, and what the mixer played, from the score's start on. */
  lanes: Record<string, Float32Array>;
  played: Float32Array;
  /** Frames of `played` that are part of a ramp at a stop. */
  ramped: Set<number>;
  waitMs: number;
  firstEstimateS: number | null;
  stops: number;
  lost: number;
  skipped: number;
  late: number;
  stats: Record<string, LaneWorkerStats>;
  /** Strings and partials of every sounding key at every snapshot: "midi strike#" -> the distinct values. */
  detail: Map<string, Set<string>>;
}

interface Score { frames: number; piano: { frame: number; on?: number; off?: number; speed?: number; sustain?: number }[]; kick: { frame: number; x: number; y: number; speed: number }[] }

async function play(score: Score, computer: Computer): Promise<Result> {
  const sim = new Sim();
  const page: Thread = { now: 0 }, audio: Thread = { now: 0 };
  const saved = { Worker: globalThis.Worker, MessageChannel: globalThis.MessageChannel, AudioWorkletNode: globalThis.AudioWorkletNode };
  const engines = {
    piano: await import(new URL("piano/engine.js", LIVE).href),
    kit: await import(new URL("kit/engine.js", LIVE).href),
  };
  await engines.piano.default({ module_or_path: readFileSync(new URL("piano/engine_bg.wasm", LIVE)) });
  await engines.kit.default({ module_or_path: readFileSync(new URL("kit/engine_bg.wasm", LIVE)) });
  const factory = await import(new URL("piano/engine-factory.js", LIVE).href);
  const levels = await import(new URL("kit/levels.js", LIVE).href);
  const gas = await import(new URL("gas-sources.js", LIVE).href);
  const lanes: Record<string, { frame: number; samples: Float32Array; epoch: number }[]> = {};

  class SimWorker {
    onmessage: ((e: { data: unknown }) => void) | null = null;
    onerror: ((e: unknown) => void) | null = null;
    private readonly port: Port;
    constructor(url: string) {
      const thread: Thread = { now: page.now };
      const { port1, port2 } = channel(sim, page, thread);
      this.port = port1;
      port1.onmessage = (e) => this.onmessage?.(e);
      const isPiano = url.includes("piano");
      let id = "piano";
      const clock = { now: () => thread.now };
      const date = { now: () => Math.floor(thread.now) };
      const every = (run: () => void, ms: number): void => sim.at(thread.now + ms, thread, () => { run(); every(run, ms); });
      const wake = class { port1: Port; port2: Port; constructor() { Object.assign(this, channel(sim, thread, thread)); } };
      const createLane = new Function("MessageChannel", "performance", "Date", "setInterval", `${laneSource}\nreturn createLane;`)(wake, clock, date, every);
      const costly = (port: Port, engine: { render: (n: number) => Float32Array }, options: object): unknown => {
        const lane = createLane({
          set onmessage(f: Port["onmessage"]) { port.onmessage = f; },
          postMessage(m: { type: string; frame: number; epoch: number; channels: Float32Array[] }, t: unknown[]) {
            if (m.type === "audio") (lanes[id] ??= []).push({ frame: m.frame, samples: m.channels[0]!.slice(), epoch: m.epoch });
            port.postMessage(m, t);
          },
        }, { ...engine, render(n: number) {
          const samples = engine.render(n);
          thread.now += (n * 1000) / SR / computer.speed(id, lane.frame);
          return samples;
        } }, options);
        return lane;
      };
      const self = { onmessage: null as ((e: { data: unknown }) => unknown) | null, postMessage: (m: unknown, t?: unknown[]) => port2.postMessage(m, t) };
      const fetchFile = async (u: URL): Promise<Response> => new Response(readFileSync(u));
      const common = { self, performance: clock, createLane: costly, fetch: fetchFile, init: async () => {} };
      const names: Record<string, unknown> = isPiano
        ? { ...common, BASE: new URL("piano/lane-worker.js", LIVE).href, PianoEngine: engines.piano.PianoEngine, createPianoEngine: factory.createPianoEngine, suppliedBoard: factory.suppliedBoard, SCORE_BOARD: 96,
          fetchBoard: async (n: number) => new Uint8Array(readFileSync(new URL(`piano/boards/model-d-board-2400-r${n}.bin`, LIVE))) }
        : { ...common, BASE: new URL("kit/worker.js", LIVE).href, KitPiece: engines.kit.KitPiece, ...levels, gasSourcePacket: gas.gasSourcePacket };
      new Function(...Object.keys(names), noImports(text(isPiano ? "piano/lane-worker.js" : "kit/worker.js")))(...Object.values(names));
      port2.onmessage = (e) => {
        const m = e.data as { type: string; piece?: string };
        if (m.type === "init" && m.piece) id = m.piece;
        void self.onmessage!({ data: m });
      };
    }
    postMessage(m: unknown, t?: unknown[]): void { this.port.postMessage(m, t); }
    terminate(): void { this.port.peer.close(); }
  }

  // the audio thread: one quantum every 128 frames, on time whatever the Workers do
  let processor: { port: Port; frame: number; held?: number; process(i: unknown[], o: Float32Array[][]): boolean };
  const scope = {
    AudioWorkletProcessor: class { port = nodePorts.port2; },
    registerProcessor(_n: string, P: new () => typeof processor) { processor = new P(); },
    currentFrame: 0, sampleRate: SR, Date: { now: () => Math.floor(audio.now) },
    Number, Math, Map, Array, Boolean, Infinity,
  };
  const nodePorts = channel(sim, page, audio);
  const out: { frame: number; at: number; samples: Float32Array }[] = [];
  const quantum = (k: number): void => sim.at((k * 128 * 1000) / SR, audio, () => {
    scope.currentFrame = k * 128;
    const o = [new Float32Array(128)];
    processor.process([], [o]);
    scope.currentFrame = (k + 1) * 128; // messages are read between quanta, when the next one is current
    // what a quantum played, and the music's frame at its start; nothing while the music stands
    if (processor.held === undefined) out.push({ frame: processor.frame - 128, at: k, samples: o[0]! });
    quantum(k + 1);
  });
  const context = {
    sampleRate: SR, destination: {}, audioWorklet: { addModule: async () => {} },
    get currentTime() { return scope.currentFrame / SR; },
  };
  Object.assign(globalThis, {
    Worker: SimWorker,
    MessageChannel: class { port1: Port; port2: Port; constructor() { Object.assign(this, channel(sim, page, page)); } },
    AudioWorkletNode: class {
      port = nodePorts.port1;
      constructor() { runInNewContext(text("mix-worklet.js"), scope); quantum(1); }
      connect(): void {}
      disconnect(): void {}
    },
  });
  try {
    const mix = await createLiveMix(context as unknown as AudioContext, {} as AudioNode, 1);
    let laneStats: Record<string, LaneStats> = {};
    mix.onStats((_f, s) => { laneStats = s; });
    const piano = new PianoLane(mix, { chunk: 512, handOver: SR, snapshotHz: 60, options: { boardCoordinates: 8 } });
    const kick = new KitLane(mix, "kick", { chunk: 512, handOver: SR, scales: [8], fieldFrames: 1200, bursts: false });
    const stats: Record<string, LaneWorkerStats> = {};
    piano.onStats = (s) => { stats.piano = s; };
    kick.onStats = (s) => { stats.kick = s; };
    let failed: Error | null = null;
    piano.onFailure = kick.onFailure = (e) => { failed = e; };
    let ready = 0;
    for (const l of [piano, kick]) l.ready.then(() => ready++, (e: Error) => { failed = e; });
    await sim.until(() => ready === 2 || failed !== null, 1e9);
    if (failed) throw failed;

    const waits: Wait[] = [];
    let start = 0, cuedAt = 0, wentAt = -1, estimateAt = -1;
    const ahead = new ScoreAhead(mix, (w) => {
      if (!w) return;
      waits.push(w);
      if (estimateAt < 0 && w.seconds !== null) estimateAt = page.now;
    }, () => { if (wentAt < 0) wentAt = page.now; });
    const detail = new Map<string, Set<string>>();
    const strikes = score.piano.filter((e) => e.on !== undefined);
    piano.onSnapshot = (frame, data, epoch) => {
      if (epoch !== ahead.epoch) return;
      for (const k of parsePianoSnapshot(data).keys) {
        const n = strikes.filter((e) => e.on === k.midi && start + e.frame < frame).length;
        const key = `${k.midi} #${n}`;
        detail.set(key, (detail.get(key) ?? new Set()).add(`${k.strings} strings, ${k.partials} partials`));
      }
    };
    const parts: [string, AheadLane][] = [["piano", piano], ["kick", kick]];
    cuedAt = page.now;
    void ahead.start(parts, (frame) => {
      start = frame + SR / 4;
      const events = (id: string) => (id === "piano" ? score.piano : score.kick).map((e) => ({ ...e, frame: start + e.frame }));
      return { end: start + score.frames, play: (id) => ({ events: events(id) }) };
    });
    const limit = page.now + 120_000;
    if (computer.pauseAt !== undefined) {
      await sim.until(() => start > 0 && mix.frame() >= start + computer.pauseAt!, limit);
      ahead.pause();
      const at = audio.now + 700;
      await sim.until(() => audio.now >= at, limit);
      ahead.resume();
    }
    await sim.until(() => failed !== null || (start > 0 && mix.frame() >= start + score.frames), limit);
    if (failed) throw failed;
    const last = audio.now + 150; // one more report of the mixer
    await sim.until(() => audio.now >= last, limit);

    const joined = (blocks: { frame: number; samples: Float32Array }[]): Float32Array => {
      const all = new Float32Array(score.frames);
      for (const b of blocks) for (let i = 0; i < b.samples.length; i++) {
        const f = b.frame + i - start;
        if (f >= 0 && f < all.length) all[f] = b.samples[i]!;
      }
      return all;
    };
    const ramped = new Set<number>();
    out.forEach((q, i) => { if (i && q.at !== out[i - 1]!.at + 1) for (let f = 0; f < 256; f++) ramped.add(q.frame + f - start); });
    const result: Result = {
      lanes: Object.fromEntries(Object.entries(lanes).map(([id, blocks]) => [id, joined(blocks.filter((b) => b.epoch === ahead.epoch))])),
      played: joined(out),
      ramped, detail, stats,
      waitMs: wentAt - cuedAt,
      firstEstimateS: waits.find((w) => w.seconds !== null)?.seconds ?? null,
      stops: ahead.log.again,
      lost: Object.values(laneStats).reduce((sum, s) => sum + s.lateFrames + s.gapFrames, 0),
      skipped: Object.values(stats).reduce((sum, s) => sum + s.skippedFrames, 0),
      late: Object.values(stats).reduce((sum, s) => sum + s.lateEvents, 0),
    };
    ahead.dispose();
    piano.dispose();
    kick.dispose();
    mix.dispose();
    return result;
  } finally {
    Object.assign(globalThis, saved);
  }
}

const at = (s: number): number => Math.round(s * SR);
const SCORE: Score = {
  frames: at(2),
  piano: [
    { frame: 0, sustain: 1 }, { frame: at(0.01), on: 45, speed: 2.2 }, { frame: at(0.013), on: 57, speed: 1.4 },
    { frame: at(0.3), off: 45 }, { frame: at(0.4), on: 64, speed: 3.1 }, { frame: at(0.7), on: 45, speed: 2.8 },
    { frame: at(0.9), sustain: 0 }, { frame: at(0.91), sustain: 1 }, { frame: at(1.1), on: 69, speed: 3.6 },
    { frame: at(1.3), off: 57 }, { frame: at(1.5), on: 38, speed: 2.0 }, { frame: at(1.8), sustain: 0 },
  ],
  kick: [0, 0.5, 1, 1.5].map((s, i) => ({ frame: at(s), x: 0.01 * i, y: 0, speed: 3 - 0.3 * i })),
};
const same = (a: Float32Array, b: Float32Array): boolean => a.length === b.length && Buffer.compare(Buffer.from(a.buffer), Buffer.from(b.buffer)) === 0;
const report = (name: string, r: Result): void => {
  console.log(`${name.padEnd(30)} wait ${(r.waitMs / 1000).toFixed(2)} s (first estimate ${r.firstEstimateS?.toFixed(1) ?? "none"} s), stops ${r.stops}, `
    + `skipped ${r.skipped}, late events ${r.late}, lost ${r.lost}, keys ended early ${r.stats.piano?.forcedRetirements ?? 0}, `
    + `modes ${[...r.detail].map(([k, v]) => `${k}: ${[...v].join(" / ")}`).slice(0, 2).join("; ")}`);
};

// one run on a computer that keeps up, for every test to compare with
let kept: Promise<Result> | null = null;
const reference = (): Promise<Result> => (kept ??= play(SCORE, { speed: () => 1.6 }));

test.skipIf(!built)("a computer four times slower plays the same samples, after a wait it announces", async () => {
  const fast = await reference();
  report("1.6x real time", fast);
  assert.ok(fast.lanes.piano!.some((v) => Math.abs(v) > 1e-3) && fast.lanes.kick!.some((v) => Math.abs(v) > 1e-3), "both parts sound");
  assert.ok(fast.waitMs < 1000, `a computer that keeps up starts within a second, not after ${fast.waitMs} ms`);
  const mixed = fast.lanes.piano!.map((v, i) => v + fast.lanes.kick![i]!);
  assert.ok(same(fast.played, mixed), "the mixer plays the sum of what the lanes computed, unchanged");

  const slow = await play(SCORE, { speed: () => 0.4 });
  report("0.4x, four times slower", slow);
  for (const id of ["piano", "kick"]) assert.ok(same(slow.lanes[id]!, fast.lanes[id]!), `${id}: every sample of the slow computer equals the fast one's`);
  assert.ok(same(slow.played, fast.played), "and so does what is heard");
  // 2 s at 0.4x take 5 s: 3 s of them have to pass before the first note
  assert.ok(slow.waitMs >= 3000 && slow.waitMs < 6000, `waited ${slow.waitMs} ms`);
  assert.ok(slow.firstEstimateS !== null && Math.abs(slow.firstEstimateS * 1000 - slow.waitMs) < 0.35 * slow.waitMs, `the wait announced first (${slow.firstEstimateS} s) is about the one that came`);
  for (const [name, r] of Object.entries({ fast, slow })) {
    assert.deepEqual([r.stops, r.skipped, r.late, r.lost], [0, 0, 0, 0], `${name}: no stop, nothing skipped, late or lost`);
    for (const [key, seen] of r.detail) assert.equal(seen.size, 1, `${name}, key ${key} keeps its strings and partials: ${[...seen]}`);
    assert.ok(r.detail.size >= 6, `${name}: ${r.detail.size} strikes were watched`);
  }
}, 120_000);

test.skipIf(!built)("a computer that slows down in the middle stops the music and goes on from the same sample", async () => {
  const fast = await reference();
  let origin = -1;
  // three times slower than it plays from the first second on: nothing at the start can show it
  const r = await play(SCORE, { speed: (_id, frame) => { if (origin < 0 && frame > 0) origin = frame; return frame > 0 && frame - origin > SR ? 0.33 : 4; } });
  report("4x, then 0.33x", r);
  for (const id of ["piano", "kick"]) assert.ok(same(r.lanes[id]!, fast.lanes[id]!), `${id}: the samples are the same`);
  assert.deepEqual([r.skipped, r.late, r.lost], [0, 0, 0]);
  const wrong = r.played.findIndex((v, i) => v !== fast.played[i] && !r.ramped.has(i));
  assert.equal(wrong, -1, `outside the 5 ms ramps the music is unchanged (frame ${wrong})`);
}, 120_000);

test.skipIf(!built)("a pause stands still and goes on at the very sample it stopped at", async () => {
  const fast = await reference();
  const r = await play(SCORE, { speed: () => 2, pauseAt: at(1.0) });
  report("2x, paused at 1 s", r);
  assert.deepEqual([r.stops, r.skipped, r.late, r.lost], [0, 0, 0, 0]);
  for (const id of ["piano", "kick"]) assert.ok(same(r.lanes[id]!, fast.lanes[id]!), `${id}: a pause leaves no trace in the samples`);
  assert.ok(r.ramped.size >= 256, "it did stop");
  const wrong = r.played.findIndex((v, i) => v !== fast.played[i] && !r.ramped.has(i));
  assert.equal(wrong, -1, `outside the ramp every frame is played once, unchanged (frame ${wrong})`);
}, 120_000);

test("the head start is what a lane needs to finish in time", () => {
  for (const speed of [0.1, 0.25, 0.5, 0.9]) for (const s of [5, 60, 200]) {
    const rest = s * SR;
    const h = needed(speed, rest);
    // the lane has `h`, the music starts; the lane is done after (rest - h) / speed, the music after rest
    if (h < 240 * SR) assert.ok((rest - h) / speed <= rest, `${speed}x, ${s} s: ${h / SR} s is not enough`);
    assert.ok(h <= rest);
  }
  assert.equal(needed(2, 60 * SR), CUSHION, "a lane that keeps up needs only the cushion");
  assert.equal(needed(null, 60 * SR), AHEAD / 2 + CUSHION);
  assert.equal(needed(0.5, 0), 0);
  assert.equal(needed(0.5, -100), 0);
});
