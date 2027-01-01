import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { test } from "node:test";
import { pressureGain, settleSnare } from "../public/live/kit/levels.js";
import { bongoStriker, bongoStrikers } from "../src/drums/technique.ts";
import { LiveSet } from "../src/drums/live";

// Run the production worker and audio-frame scheduler. Only WASM physics and
// browser ports are substituted; native rod/contact trajectories have Rust tests.
async function kit(options: Record<string, unknown> = {}, prepare = true,
  features: { settings?: boolean; solid?: boolean; strikers?: boolean; filmCurve?: boolean; copy?: boolean; expectReady?: boolean; curveError?: string; preloadFrames?: number; lower?: boolean; restless?: string } = {}) {
  let wall = 0, benchmarking = true, corrections = 0;
  let source: unknown;
  const tasks: (() => void)[] = [], messages: any[] = [], audio: any[] = [];
  const instances: Piece[] = [];
  class Piece {
    pedal = 0;
    hits = 0;
    active = false;
    preload = features.preloadFrames ?? 0;
    freed = false;
    copiedFrom?: Piece;
    inputs: unknown[] = [];
    factory = "legacy";
    filmCurve = false;
    changes: number[][] = [];
    name: string;
    scale: number;
    constructor(name: string, scale: number) { this.name = name; this.scale = scale; instances.push(this); }
    static withGas(...args: [string, number, ...unknown[]]) {
      const p = new Piece(args[0], args[1]); p.inputs = args.slice(2); return p;
    }
    static fromCards = Piece.withGas;
    static fromSettings = Piece.withGas;
    static fromDescription = Piece.withGas;
    extra = new Map<number, number>();
    masses: number[] = [];
    contacts: number[][] = [];
    addStriker(data: Float64Array) {
      assert.ok(data instanceof Float64Array);
      const handle = this.extra.size + 10 * instances.indexOf(this);
      this.extra.set(handle, data[0]!);
      return handle;
    }
    strikeBy(id: number, x: number, y: number, speed: number) {
      assert.ok(this.extra.has(id));
      this.masses.push(this.extra.get(id)!);
      this.contacts.push([x, y, speed]);
      this.strike();
    }
    static withMaterials = Piece.withGas;
    static withGasSources = Piece.withGas;
    static withMaterialsStatedUnknownFilmLoss = Piece.withGas;
    static withMaterialsStatedUnknownFilmLossAndGasSources = Piece.withGas;
    static withMaterialFilmLossCurve(...args: [string, number, ...unknown[]]) {
      if (features.curveError) throw new Error(features.curveError);
      const p = Piece.withGas(...args); p.factory = "film-curve"; p.filmCurve = true; return p;
    }
    static withMaterialFilmLossCurveAndGasSources(...args: [string, number, ...unknown[]]) {
      const p = Piece.withMaterialFilmLossCurve(...args); p.factory = "film-curve+gas"; return p;
    }
    prepareHiHatPedal(force: number) {
      if (features.restless) throw Error(features.restless);
      this.pedal = force;
    }
    copy() {
      const p = new Piece(this.name, this.scale);
      p.copiedFrom = this;
      p.extra = new Map(this.extra);
      p.preload = this.preload;
      p.pedal = this.pedal; p.inputs = this.inputs; p.factory = this.factory; p.filmCurve = this.filmCurve; return p;
    }
    setPedalForce(force: number, seconds: number) {
      this.changes.push([force, seconds]); this.pedal = force; this.active = true;
    }
    strike() { this.hits++; this.active = true; }
    render(n: number, gain: number) {
      if (benchmarking) wall++;
      if (this.preload > 0 && !this.hits) {
        this.preload -= n;
        return new Float32Array(n).fill(gain);
      }
      return new Float32Array(n).fill((this.pedal + this.hits * 100) * gain);
    }
    asleep() { return !this.active && this.preload <= 0; }
    free() { this.freed = true; }
    radius() { return 0.2; }
    surfaceXY() { return [2, 4].includes(this.scale) ? Float32Array.of(0, 0, .01, 0) : Float32Array.of(0, 0); }
    surfaceH() { return 0.01; }
    info() { return JSON.stringify({ piece: this.name, rate: [2, 4].includes(this.scale) ? 96000 : Number(this.inputs[2] ?? /^clock\t(\d+)$/m.exec(String(this.inputs[0]))?.[1]) || 48000,
      bodies: [{ name: this.name }, { name: "striker" },
        { name: this.name === "hihat" ? "hi-hat bottom 14" : "snare 14x6 resonant", nodes: 2, h: .02, facing: this.name === "hihat" ? 1 : -1 },
        ...(this.name === "snare" ? [{ name: "wire -1" }, { name: "wire 0" }] : [])],
      ...(this.filmCurve ? { materials: { filmLossCurve: FILM_RECEIPT }, headLoss: FILM_RECEIPT.edgeLoss } : {}) }); }
    force() { return 0; }
    kinetic() { return 0; }
    velocity() { return new Float32Array(1); }
    displacement() { return Float32Array.of(-this.pedal / 20000); }
    bodyXY(i: number) { assert.equal(i, 2); return Float32Array.of(0, 0, .02, 0); }
    bodyVelocity(i: number) { return Float32Array.of(0, (i-1)*this.hits); }
    bodyDisplacement(i: number) { return Float32Array.of(0, i===2 ? -this.pedal / 40000 : i*.0001); }
  }
  if (!features.strikers) for (const method of ["addStriker", "strikeBy"]) Object.defineProperty(Piece.prototype, method, { value: undefined });
  // An engine before the settings has only the cards, and those of the oldest take neither tensions nor a solid.
  if (!features.settings) Object.defineProperty(Piece, "fromSettings", { value: undefined });
  if (features.solid) Object.defineProperty(Piece.fromCards, "length", { value: 8 });
  if (!features.lower) Object.defineProperty(Piece.prototype, "bodyXY", { value: undefined });
  if (!prepare) Object.defineProperty(Piece.prototype, "prepareHiHatPedal", { value: undefined });
  if (features.copy === false) Object.defineProperty(Piece.prototype, "copy", { value: undefined });
  if (features.filmCurve === false) {
    Object.defineProperty(Piece, "withMaterialFilmLossCurve", { value: undefined });
    Object.defineProperty(Piece, "withMaterialFilmLossCurveAndGasSources", { value: undefined });
  }
  const port = { onmessage: null as any, postMessage(m: any) { audio.push(m); } };
  const self = { onmessage: null as any, postMessage(m: any) { messages.push(m); } };
  class Channel {
    port1 = { onmessage: null as any };
    port2 = { postMessage: () => tasks.push(() => this.port1.onmessage({ data: 0 })) };
  }
  const lane = readFileSync(new URL("../public/live/lane.js", import.meta.url), "utf8")
    .replace("export function createLane", "function createLane");
  const worker = readFileSync(new URL("../public/live/kit/worker.js", import.meta.url), "utf8")
    .replace(/^import .*;\n/gm, "")
    .replaceAll("import.meta.url", '"https://example.invalid/live/kit/worker.js"');
  runInNewContext(`${lane}\n${worker}`, {
    self, KitPiece: Piece, init: async ({ module_or_path }: { module_or_path: unknown }) => { source = module_or_path; },
    MessageChannel: Channel, setInterval: () => 0, settleSnare, pressureGain,
    performance: { now: () => wall }, URL, Float32Array, Float64Array, Uint8Array,
    fetch: async () => ({ ok: true, clone() { return this; },
      arrayBuffer: async () => new ArrayBuffer(0), json: async () => ({ measured: true }) }),
    gasSourcePacket: (_record: unknown, sources: unknown) => sources,
    levelFix: () => { corrections++; return 7; },
  });
  const send = (m: Record<string, unknown>) => self.onmessage({ data: m });
  await send({ type: "init", piece: "hihat", port, gain: 1, scales: [7],
    benchMs: 40, bursts: false, fieldHz: 0,
    hihatPedal: { initialForceN: 80 }, ...options });
  if (features.expectReady ?? prepare) assert.ok(messages.some(m => m.type === "ready"), JSON.stringify(messages));
  benchmarking = false;
  const live = instances.find(p => !p.freed);
  return { send, messages, instances, live, corrections, source,
    clock() {
      port.onmessage({ data: { type: "clock", frame: 0, sampleRate: 48000 } });
      let turns = 0;
      while (tasks.length) { assert.ok(turns++ < 30, "scheduler must yield at its horizon"); tasks.shift()!(); }
    },
    sample(frame: number) {
      const block = audio.find(m => m.frame <= frame && m.frame + m.channels[0].length > frame);
      assert.ok(block, `no audio at frame ${frame}`);
      return block.channels[0][frame - block.frame];
    },
  };
}

test("the plate pair retains the new solid through pedal preparation, a fresh grid and joint replay", async () => {
  const solid = [8e10, .35, 13600, .001];
  const plate = { piece: "hihat", scale: 5, cards: { solid }, hihatPedal: { initialForceN: 60 } };
  const old = await kit(plate, true, { expectReady: false });
  assert.match(old.messages.at(-1).message, /cannot change the solid/);
  assert.equal(old.instances.length, 0);
  const k = await kit(plate, true, { solid: true });
  assert.equal(k.messages.find(m => m.type === "ready").canCast, true);
  await k.send({ type: "compare", ...plate, finer: 2, x: .12, y: 0, v: 2 });
  await k.send({ type: "phrase", frames: 128, tracks: [{ ...plate, events: [{ frame: 0, x: .12, y: 0, speed: 2 }] }] });
  assert.equal(k.messages.at(-1).type, "phrase");
  for (const p of [k.live!, ...k.instances.slice(-3)]) {
    assert.equal(p.pedal, 60);
    assert.equal(p.inputs[4], undefined);
    assert.deepEqual(p.inputs[5], Float64Array.from(solid));
  }
});

test("a pair whose hastened settling finds no rest is pressed and rings down by itself, and other faults still stop it", async () => {
  const slow = await kit({}, true, { restless: "hi-hat initial load did not become quiescent within 8.5 s" });
  assert.deepEqual(slow.live!.changes, [[80, .12]]);
  assert.equal(slow.live!.pedal, 80);
  const bad = await kit({}, true, { restless: "hi-hat initial load produced nonfinite state during preparation", expectReady: false });
  assert.ok(!bad.messages.some(m => m.type === "ready"));
  assert.match(bad.messages.at(-1).message, /nonfinite/);
});

/** The rows an engine was given, by name; none twice. */
const settings = (p: { inputs: unknown[] }) => {
  const rows = String(p.inputs[0]).split("\n").map(row => row.split("\t") as [string, string]);
  assert.equal(new Map(rows).size, rows.length);
  return new Map(rows);
};

test("a player's settings reach the live drum, its comparison and its replay, less what a coarse grid leaves out", async () => {
  const cards = { settings: "heads\t3820,3700\nstretch\tlocal\nstrand-tension\t5" };
  const drum = { piece: "snare", scale: 8, hihatPedal: undefined, cards,
    reduction: { slowestClockHz: 16000, airReach: 9, shortWaves: [2, 9000], without: ["stretch"], contactAccuracy: 1e-6, heldClockHz: 48000 } };
  const old = await kit(drum, true, { expectReady: false, solid: true });
  assert.match(old.messages.at(-1).message, /cannot read a player's settings/);
  assert.equal(old.instances.length, 0);
  const k = await kit(drum, true, { settings: true });
  const ready = k.messages.find(m => m.type === "ready");
  assert.deepEqual([ready.canTune, ready.canCast], [true, true]);
  await k.send({ type: "compare", ...drum, finer: 4, x: .01, y: 0, v: 1 });
  const [coarse, full] = k.instances.slice(-2).map(settings);
  await k.send({ type: "phrase", frames: 128, tracks: [{ ...drum, events: [{ frame: 0, x: .01, y: 0, speed: 1 }] }] });
  const heard = { heads: "3820,3700", "strand-tension": "5", clock: "16000", "air-reach": "9", "short-waves": "2,9000", "contact-accuracy": "0.000001", "clock-held": "48000" };
  for (const rows of [settings(k.live!), coarse!, settings(k.instances.at(-1)!)]) assert.deepEqual(Object.fromEntries(rows), heard);
  assert.deepEqual(Object.fromEntries(full!), { heads: "3820,3700", stretch: "local", "strand-tension": "5" });
});

test("both snare tensions reach each grid and joint replay alongside the strainer", async () => {
  const cards = { headTensions: [1450, 2112], strandLoadPerM: .16 };
  const drum = { piece: "snare", scale: 8, hihatPedal: undefined, cards };
  const old = await kit(drum, true, { expectReady: false });
  assert.match(old.messages.at(-1).message, /cannot tune/);
  assert.equal(old.instances.length, 0);
  const k = await kit(drum, true, { solid: true });
  assert.equal(k.messages.find(m => m.type === "ready").canTune, true);
  await k.send({ type: "compare", ...drum, finer: 4, x: .01, y: 0, v: 1 });
  await k.send({ type: "phrase", frames: 128, tracks: [{ ...drum, events: [{ frame: 0, x: .01, y: 0, speed: 1 }] }] });
  assert.equal(k.messages.at(-1).type, "phrase");
  for (const p of [k.live!, ...k.instances.slice(-3)]) {
    assert.equal(p.inputs[0], .16);
    assert.deepEqual(p.inputs[4], Float64Array.from(cards.headTensions));
    assert.equal(p.inputs[5], undefined);
  }
});

test("kit replay keeps the first stroke ringing under the next and sums on the shared clock", async () => {
  const k = await kit();
  const hit = (frame: number) => ({ frame, x: .02, y: .01, speed: 2 });
  await k.send({ type: "phrase", frames: 666, tracks: [
    { piece: "snare", scale: 8, cards: { strandLoadPerM: .15 }, events: [hit(0), hit(191)] },
    { piece: "hihat", scale: 5, cards: {}, hihatPedal: { initialForceN: 40 },
      events: [hit(60), { frame: 191, pedalForceN: 0, transitionSeconds: .03 }] },
  ] });
  const result = k.messages.at(-1);
  assert.equal(result.type, "phrase");
  assert.equal(result.samples.length, 666);
  for (const [i, x] of result.samples.entries()) assert.equal(x, i < 60 ? .5 : i < 191 ? Math.fround(.5 + Math.fround(.7)) : 1.5);
  const [snare, hat] = k.instances.slice(-2);
  assert.equal(snare!.inputs[0], .15);
  assert.deepEqual(hat!.changes, [[0, .03]]);
  assert.ok(snare!.freed && hat!.freed && !k.live!.freed);
});

test("the same hand bears on a described film for replay and both comparison grids", async () => {
  const k = await kit({}, true, { strikers: true });
  const setup = { piece: "bongo-macho", description: "film", scale: 2.2, strikers: bongoStrikers,
    gasRecord: "293.15 50662.5 0", reduction: { slowestClockHz: 24000 } };
  const press = { frame: -233, pedalForceN: 7, transitionSeconds: .004 };
  const hit = { frame: 0, x: 0, y: 0, speed: 2, striker: "tip" };
  await k.send({ type: "phrase", frames: 500, tracks: [{ ...setup, events: [
    press, hit, { ...hit, frame: 96, x: .018 }, { frame: 197, pedalForceN: 0, transitionSeconds: .015 },
  ] }] });
  const result = k.messages.at(-1);
  assert.equal(result.type, "phrase");
  assert.deepEqual(k.instances.at(-1)!.inputs, [setup.gasRecord, 24000, undefined]);
  assert.deepEqual(k.instances.at(-1)!.masses, [bongoStrikers.tip[0], bongoStrikers.tip[0]]);
  for (const [i, x] of result.samples.entries()) assert.equal(x, Math.fround((i < 96 ? 107 : i < 197 ? 207 : 200) * .005));
  await k.send({ type: "compare", ...setup, finer: 1.2, hand: [press], ...hit, v: 2 });
  const trial = k.messages.at(-1);
  assert.equal(trial.type, "trial");
  for (const { samples } of trial.results) assert.equal(samples[0], result.samples[0]);
  assert.ok(k.instances.slice(-3).every(p => p.freed));
});

test("grid comparison starts both solves at rest with the same two contacts and receiver", async () => {
  const k = await kit();
  await k.send({ type: "compare", piece: "snare", cards: { strandLoadPerM: .09 }, scale: 8, finer: 4,
    reduction: { slowestClockHz: 16000, airReach: 9 }, x: .04, y: 0, v: 2, pair: { at: 96, x: .06, y: 0, v: 2 } });
  const [live, fine] = k.instances.slice(-2);
  assert.deepEqual(live!.inputs, [.09, undefined, 16000, 9]);
  assert.deepEqual(fine!.inputs, [.09, undefined, undefined, undefined]);
  assert.deepEqual([live!.scale, fine!.scale], [8, 4]);
  assert.ok(live!.freed && fine!.freed && !k.live!.freed);
  const result = k.messages.at(-1);
  assert.equal(result.type, "trial");
  assert.equal(result.results.length, 2);
  for (const { samples } of result.results) {
    assert.equal(samples.length, 24000);
    assert.equal(samples[95], .5);
    assert.equal(samples[96], 1);
    assert.equal(samples[23999], 1);
  }
});

test("a finer cymbal holds its own short waves, and the finer hi-hat keeps the live meeting places", async () => {
  const noop = () => {}, set = new LiveSet("kit", noop, noop, noop);
  const k = await kit({}, true, { settings: true });
  const run = async (piece: "crash" | "ride" | "splash" | "hihat", mode: string, name: string) => {
    const t = set.trials(piece).find(o => o.mode === mode)!;
    await k.send({ type: "compare", ...t.first, mode, alternate: t.alternate, finer: 2, x: .04, y: 0, v: 2 });
    const result = k.messages.at(-1);
    assert.equal(result.type, "trial", result.message);
    // The grid comparison builds the finer piece first.
    const [a, b] = k.instances.slice(-2).map(p => [p.scale, settings(p).get(name)]);
    return mode === "grid" ? { finer: a, live: b } : { finer: b, live: a };
  };
  assert.deepEqual(await run("crash", "grid", "short-waves"), { finer: [2, undefined], live: [8, "2,9000"] });
  // The ride's reach further than its finer grid does, so both grids hold them beside.
  assert.deepEqual(await run("ride", "grid", "short-waves"), { finer: [2, "1.3,19000"], live: [8, "1.3,19000"] });
  assert.equal(set.trials("ride").some(o => o.mode === "full" || o.mode === "clock"), false);
  set.fastCymbals = true;
  assert.deepEqual(await run("ride", "grid", "short-waves"), { finer: [2, undefined], live: [8, "2,9000"] });
  assert.equal(set.trials("ride").some(o => o.mode === "full" || o.mode === "clock"), false, "both rides run at 48 kHz");
  set.fastCymbals = false;
  // The live splash is held at one clock; a comparison of grids alone lets both step alike.
  assert.deepEqual(await run("splash", "full", "clock-held"), { finer: [2, undefined], live: [2.7, "48000"] });
  assert.deepEqual(await run("splash", "grid", "clock-held"), { finer: [2, undefined], live: [2.7, undefined] });
  assert.deepEqual(await run("splash", "full", "wave-speed"), { finer: [2, "sheet"], live: [2.7, "sheet"] });
  assert.deepEqual(await run("hihat", "full", "rim-places"), { finer: [2, undefined], live: [5, undefined] });
});

test("one variable per isolated snare comparison, even when the finer grid needs a shorter step", async () => {
  const noop = () => {}, set = new LiveSet("kit", noop, noop, noop, 1, true);
  set.tuneHeads("snare", 120, 95);
  set.wirePull = 4;
  const k = await kit({}, true, { settings: true });
  const run = async (mode: string) => {
    const t = set.trials("snare").find(o => o.mode === mode)!;
    await k.send({ type: "compare", ...t.first, mode, alternate: t.alternate, x: .04, y: 0, v: 2 });
    const result = k.messages.at(-1);
    assert.equal(result.type, "trial", result.message);
    const pair = k.instances.slice(-2);
    for (const p of pair) {
      assert.equal(p.hits, 1);
      assert.ok(p.freed);
      const rows = settings(p);
      assert.equal(rows.get("heads"), set.tensions("snare")!.join());
      assert.equal(rows.get("solid"), "8e10,0.35,13600,0.001");
    }
    return pair.map(p => [p.name, p.scale, ...["strand-tension", "clock", "air-reach"].map(name => settings(p).get(name))]);
  };
  assert.deepEqual(await run("grid"), [["snare", 4, "4", "48000", "9"], ["snare", 8, "4", "96000", "9"]]);
  const [coarse, fine] = k.messages.at(-1).results;
  assert.deepEqual([coarse.points, fine.points, coarse.rate, fine.rate], [1, 2, 96000, 96000]);
  const live = ["snare", 8, "4", "16000", "9"], fast = ["snare", 8, "4", "48000", "9"];
  assert.deepEqual(await run("clock"), [live, fast]);
  assert.deepEqual(await run("air"), [fast, ["snare", 8, "4", "48000", undefined]]);
  const off = ["snare-off", 8, undefined, "16000", "9"];
  assert.deepEqual(await run("wires"), [live, off]);
  assert.equal(set.wirePull, 4);
  set.wires(false);
  assert.deepEqual(await run("wires"), [off, live]);
  assert.equal(set.wirePull, 0);
  assert.equal(k.live!.hits, 0);
});

test("both comparison grids settle under the captured pedal load without touching the live pair", async () => {
  const k = await kit();
  for (const initialForceN of [36, 0]) {
    await k.send({ type: "compare", piece: "hihat", cards: {}, scale: 5, finer: 2,
      hihatPedal: { initialForceN }, reduction: { slowestClockHz: 24000 }, x: .16, y: 0, v: 2 });
    const result = k.messages.at(-1);
    assert.equal(result.type, "trial");
    for (const { samples } of result.results) assert.equal(samples[0], Math.fround((100 + initialForceN) * .005));
    assert.equal(k.live!.pedal, 80);
    assert.equal(k.live!.hits, 0);
  }
});

test("the index, thumb and delayed fingertip pair use the chosen bodies on every grid", async () => {
  // Three masses that differ: the page's own index finger and fingertip weigh the same.
  const of = (kg: number, [, ...rest]: number[]) => [kg, ...rest];
  const strikers = { index: of(.0074, bongoStrikers.index), tip: of(.0061, bongoStrikers.tip), thumb: of(.022, bongoStrikers.thumb) };
  const setup = { piece: "bongo-macho", description: "film", hihatPedal: undefined, strikers };
  for (const copy of [true, false]) {
    const k = await kit({ ...setup, waitForInput: true, aheadFrames: 8000 }, true, { strikers: true, copy });
    assert.deepEqual([...k.messages.find(m => m.type === "ready").strikers], ["index", "tip", "thumb"]);
    const base = { x: 0, y: 0, speed: 2 };
    await k.send({ type: "strike", ...base, frame: 512, striker: bongoStriker("finger") });
    await k.send({ type: "score", events: [
      { ...base, frame: 1200, striker: bongoStriker("thumb") },
      { ...base, frame: 2400, striker: bongoStriker("pair"), second: { x: .018, y: 0, offset: 96 } },
    ] });
    k.clock();
    assert.deepEqual(k.live!.masses, [.0074, .022, .0061, .0061]);
    await k.send({ type: "compare", ...setup, scale: 3, finer: 1.2, x: 0, y: 0, v: 2,
      striker: "tip", pair: { x: .018, y: 0, at: 96, v: 2 } });
    assert.equal(k.messages.at(-1).type, "trial");
    for (const p of k.instances.slice(-2)) assert.deepEqual(p.masses, [.0061, .0061]);
  }
  const old = await kit(setup);
  assert.equal(old.messages.find(m => m.type === "ready").strikers, undefined);
  await old.send({ type: "compare", ...setup, scale: 3, finer: 1.2, x: 0, y: 0, v: 2, striker: "thumb" });
  assert.match(old.messages.at(-1).message, /No striker named thumb/);
  assert.ok(old.instances.at(-1)!.freed);
});

test("a late bongo sweep keeps all three speeds and offsets on the live and comparison clocks", async () => {
  const setup = { piece: "bongo-hembra", description: "film", hihatPedal: undefined, strikers: bongoStrikers };
  const main = { x: 0, y: .01, speed: 2, striker: bongoStriker("triple"), others: [
    { x: -.018, y: .01, speed: 2.1, offset: 14 }, { x: .018, y: .01, speed: 1.9, offset: 29 },
  ] };
  const k = await kit({ ...setup, aheadFrames: 30000, waitForInput: true, gain: undefined }, true, { strikers: true });
  await k.send({ type: "score", events: [{ ...main, frame: 300, takeId: 300 }] });
  await k.send({ type: "score", events: [], fromFrame: 300 });
  await k.send({ type: "strike", ...main, frame: 1, takeId: 1 });
  k.clock();
  const takes = k.messages.filter(m => m.type === "take");
  assert.deepEqual(takes.map(m => m.id), [1]);
  await k.send({ type: "compare", ...setup, ...main, v: main.speed, scale: 2.2, finer: 1.2 });
  assert.equal(k.messages.at(-1).type, "trial");
  for (const { samples } of [...takes, ...k.messages.at(-1).results]) {
    assert.deepEqual([0, 13, 14, 28, 29].map(i => samples[i]), [.5, .5, 1, 1, 1.5]);
  }
  for (const p of [k.live!, ...k.instances.slice(-2)]) {
    assert.deepEqual(p.masses, Array(3).fill(bongoStrikers.tip[0]));
    assert.deepEqual(p.contacts, [[0, .01, 2], [-.018, .01, 2.1], [.018, .01, 1.9]]);
  }
});

test("a running worker receives both pads before it can step past the second one", async () => {
  for (const frame of [512, 1]) {
    const k = await kit({ aheadFrames: 30000, waitForInput: true, gain: undefined, hihatPedal: undefined });
    if (frame === 512) k.clock(); // live clock, enough horizon to render immediately
    await k.send({ type: "strike", frame, takeId: frame, x: 0, y: 0, speed: 2, second: { x: .018, y: 0, offset: 96 } });
    k.clock(); // frame 1 was already late when the clock opened
    const take = k.messages.find(m => m.type === "take");
    assert.equal(take.id, frame);
    assert.equal(take.samples[95], .5);
    assert.equal(take.samples[96], 1);
  }
});

test("a two-finger take includes the first 96 frames and both physical landings", async () => {
  const k = await kit({ aheadFrames: 25000, waitForInput: true });
  for (const frame of [512, 608]) {
    await k.send({ type: "strike", frame, takeId: 512, x: 0, y: 0, speed: 2 });
  }
  k.clock();
  const takes = k.messages.filter(m => m.type === "take");
  assert.equal(takes.length, 1);
  assert.equal(takes[0].id, 512);
  assert.equal(takes[0].steadyForceN, 80);
  assert.equal(takes[0].samples.length, 24000);
  assert.notEqual(k.sample(607), k.sample(608));
  for (const i of [0, 95, 96, 23999]) assert.equal(takes[0].samples[i], k.sample(512+i));
});

test("only pressure changes overlapping the captured samples rule out a steady comparison", async () => {
  for (const [start, release, expected] of [[703, 24704, undefined], [704, 24703, undefined], [704, 24704, 9]] as const) {
    const k = await kit({ aheadFrames: 26000, waitForInput: true });
    await k.send({ type: "pedal", frame: 512, forceN: 9, transitionSeconds: .004 });
    await k.send({ type: "strike", frame: start, takeId: start, x: 0, y: 0, speed: 2 });
    await k.send({ type: "pedal", frame: release, forceN: 0, transitionSeconds: .015 });
    k.clock();
    const take = k.messages.find(m => m.type === "take");
    assert.equal(take.steadyForceN, expected);
    assert.equal(k.live!.pedal, 0);
  }
});

test("the impact keeps both fingers and the peak across a split quarter millisecond", async () => {
  const k = await kit({ aheadFrames: 25000, waitForInput: true, fieldFrames: 1024, bursts: true });
  const p = k.live!;
  p.velocity = () => Float32Array.of(p.hits);
  // The pedal splits the first 12-frame window after just four frames.
  p.force = () => p.pedal === 80 ? 20 : 3;
  p.kinetic = () => p.pedal * p.hits / 8;
  for (const frame of [512, 608]) {
    await k.send({ type: "strike", frame, takeId: 512, x: 0, y: 0, speed: 2 });
  }
  await k.send({ type: "pedal", frame: 516, forceN: 5, transitionSeconds: .004 });
  k.clock();
  const bursts = k.messages.filter(m => m.type === "burst");
  assert.equal(bursts.length, 1);
  const [b] = bursts;
  assert.equal(b.takeId, 512);
  assert.equal(b.count * b.stepMs, 8);
  assert.equal(b.v[7], 1);
  assert.equal(b.v[8], 2);
  assert.equal(b.forceN[0], 20);
  assert.equal(b.forceN[1], 3);
  // Force keeps the early maximum. Energy follows the final state in
  // each window, including the second fingertip at 2 ms.
  assert.deepEqual(b.kineticJ, Float64Array.from({ length: 32 }, (_, i) => i < 8 ? 5/8 : 10/8));
  assert.equal(k.messages.find(m => m.type === "field" && m.frame > 512).force, 20);
});

test("only common-pressure lanes use shared code, monitoring still receives engine bytes", async () => {
  const options = { piece: "kick", hihatPedal: undefined, compiled: {} };
  const common = await kit({ ...options, gain: undefined });
  assert.equal(common.source, options.compiled);
  const monitor = await kit(options);
  assert.notEqual(monitor.source, options.compiled);
  assert.equal(typeof (monitor.source as Response).arrayBuffer, "function");
});

test("the snare settles before joining the mix and wakes on its first scheduled hit", async () => {
  const options = { piece: "snare", hihatPedal: undefined };
  for (const copy of [true, false]) {
    const k = await kit(options, true, { copy, preloadFrames: 512 });
    assert.equal(k.live!.preload, 0);
    assert.equal(k.live!.hits, 0);
    await k.send({ type: "strike", frame: 512, x: 0.05, y: 0, speed: 0.65 });
    k.clock();
    assert.equal(k.live!.hits, 1);
    assert.equal(k.corrections, 0, "old levels were measured before wire settlement");
    assert.equal(k.sample(512), 100);
  }
  const failed = await kit(options, true, { preloadFrames: Infinity, expectReady: false });
  assert.equal(failed.live, undefined);
  assert.deepEqual(failed.messages.map(m => m.type), ["error"]);
  assert.match(failed.messages[0].message, /preload did not settle/);
});

test("a loaded hi-hat settles once; a copy is timed and the settled piece plays unstruck", async () => {
  for (const piece of ["hihat", "hihat-closed"]) {
    const hihatPedal = piece === "hihat" ? { initialForceN: 80 } : undefined;
    const k = await kit({ piece, hihatPedal });
    const [built, timed] = k.instances;
    assert.equal(k.instances.length, 2);
    assert.ok(built && timed);
    assert.equal(timed.copiedFrom, built);
    assert.equal(timed.pedal, hihatPedal?.initialForceN ?? 0);
    assert.equal(timed.hits, 1);
    assert.ok(timed.freed);
    assert.equal(k.live, built);
    assert.equal(built.hits, 0);
  }
});

test("without copies the first build is timed and a second one from the same source plays", async () => {
  const gasRecord = "293.15 101325 0";
  for (const initialForceN of [0, 80]) {
    const k = await kit({ hihatPedal: { initialForceN }, gasRecord }, true, { copy: false });
    const [timed, built] = k.instances;
    assert.equal(k.instances.length, 2);
    assert.ok(timed && built);
    assert.equal(timed.hits, 1);
    assert.ok(timed.freed);
    assert.equal(k.live, built);
    assert.equal(built.hits, 0);
    assert.deepEqual(built.inputs, [gasRecord]);
    assert.equal(built.pedal, initialForceN);
  }
});

for (const mode of ["direct", "score", "sequence"]) {
  test(`${mode}: pedal moves the ringing instrument at its audio frame without a stick strike`, async () => {
    const k = await kit();
    const events = [
      { frame: 512, x: 0.05, y: 0, speed: 2 },
      { frame: 641, pedalForceN: 0, transitionSeconds: 0.12 },
      { frame: 700, pedalForceN: 80, transitionSeconds: 0.12 },
      { frame: 700, x: 0.05, y: 0, speed: 2 },
    ];
    if (mode === "score") await k.send({ type: "score", events });
    else if (mode === "sequence") await k.send({ type: "sequence", startFrame: 512,
      loopFrames: 2048, events: events.map(({ frame, ...e }) => ({ offset: frame - 512, ...e })) });
    else for (const e of events) await k.send("pedalForceN" in e
      ? { type: "pedal", frame: e.frame, forceN: e.pedalForceN, transitionSeconds: e.transitionSeconds }
      : { type: "strike", ...e });
    assert.equal(k.live!.hits, 0, "events wait for the audio clock");
    k.clock();
    assert.equal(k.live!.hits, 2, "foot movement cannot manufacture a stick impact");
    assert.deepEqual(k.live!.changes, [[0, 0.12], [80, 0.12]]);
    assert.equal(k.sample(512), 180);
    assert.equal(k.sample(640), 180, "already rendered ringing survives until the pedal frame");
    assert.equal(k.sample(641), 100);
    assert.equal(k.sample(699), 100);
    assert.equal(k.sample(700), 280, "same-frame pedal target precedes the next stroke");
  });
}

test("the live picture starts on the loaded rod before any clock tick or strike", async () => {
  const k = await kit({ cards: {}, waitForInput: true, displacement: true });
  const [ready, field] = k.messages;
  assert.equal(ready.lower, undefined);
  assert.equal(field.lower, undefined);
  assert.equal(ready.type, "ready");
  assert.equal(field.type, "field");
  assert.equal(field.frame, 0);
  assert.equal(field.displacement[0], Math.fround(-.004));
  assert.equal(field.force, 0);
  assert.equal(k.live!.hits, 0);
  assert.equal(k.live!.asleep(), true);
});

test("the lower plate keeps its own grid, preload and velocity at the upper plate's frame", async () => {
  const options = { cards: {}, waitForInput: true, displacement: true, fieldFrames: 128 };
  const k = await kit(options, true, { lower: true });
  const [ready, rest] = k.messages;
  assert.deepEqual(ready.lower.xy, Float32Array.of(0, 0, .02, 0));
  assert.equal(ready.lower.h, .02);
  assert.equal(ready.lower.facing, 1);
  assert.equal(rest.wires, undefined);
  assert.equal(rest.frame, 0);
  assert.deepEqual(rest.lower.displacement, Float32Array.of(0, -.002));
  await k.send({ type: "strike", frame: 512, x: 0, y: 0, speed: 2 });
  k.clock();
  const moving = k.messages.find(m => m.type === "field" && m.frame > 512);
  assert.deepEqual(moving.lower.v, Float32Array.of(0, 1));
  const snare = await kit({ ...options, piece: "snare", hihatPedal: undefined }, true, { lower: true });
  assert.equal(snare.messages[0].lower.facing, -1);
  assert.equal(snare.messages[0].wireRows, 2);
  assert.deepEqual(snare.messages[1].wires[-1].displacement, Float32Array.of(0, .0003));
  await snare.send({ type:"strike", frame:512, x:0, y:0, speed:2 });
  snare.clock();
  const struck = snare.messages.find(m => m.type === "field" && m.frame > 512);
  assert.deepEqual(struck.wires[0].v, Float32Array.of(0, 3));
  assert.deepEqual(struck.wires[-1].v, Float32Array.of(0, 2));
  assert.deepEqual(struck.lower.v, Float32Array.of(0, 1));
});

test("initial pedal settlement preserves custom sources and precedes the benchmark clone", async () => {
  const gas = "mixture 300 80000 mole 2 N2 0.8 CO2 0.2";
  const k = await kit({ gasRecord: gas, gasSources: ["species", "thermo", "transport"] });
  assert.equal(k.live!.pedal, 80);
  assert.equal(k.live!.hits, 0, "the trial stroke belongs only to the discarded benchmark piece");
  assert.deepEqual(k.live!.inputs, [gas, "species", "thermo", "transport"]);
  const ready = k.messages.find(m => m.type === "ready");
  assert.equal(ready.hihatPedal.initialForceN, 80);
  assert.equal(ready.levelFix, 1);
  assert.equal(ready.levels, "none", "fixed open/closed calibration cannot normalize a moving pedal");
  assert.equal(k.corrections, 0);
});

test("old WASM fails explicitly and releases trials instead of dropping initial pedal force", async () => {
  const k = await kit({}, false);
  assert.ok(k.messages.some(m => m.type === "error" && /initial hi-hat pedal preparation/.test(m.message)));
  assert.ok(!k.messages.some(m => m.type === "ready"));
  assert.ok(k.instances.length > 0 && k.instances.every(p => p.freed));
});

// This is the receipt returned by the WASM boundary, not a simulated source fit.
const FILM_RECEIPT = { property: "loss_tangent_tensile", temperatureK: 293.15,
  bandHz: [[20, 20000], [80, 15000]], edgeLoss: "native edge-loss receipt" };
const FILM_MATERIALS = { surfacePack: new Uint8Array([1, 2]), secondaryPack: new Uint8Array([3]),
  strikerPack: new Uint8Array([4, 5, 6]), temperatureAxis: "T", temperatureK: 293.15,
  strikerVolumeM3: 9e-6, strikerTipRadiusM: 0.005, impactLossSM: 0.05,
  filmLoss: { model: "generalized-maxwell", frequencyAxis: "frequency" } };
const filmInputs = (gasRecord: string) => [gasRecord, FILM_MATERIALS.surfacePack, FILM_MATERIALS.secondaryPack,
  FILM_MATERIALS.strikerPack, "T", 293.15, 9e-6, 0.005, 0.05, "frequency"];

test("film source selection reaches the piece and its copy, with native receipts unchanged", async () => {
  const gasRecord = "293.15 98000 0.4";
  const k = await kit({ piece: "tom-12", hihatPedal: undefined, gasRecord,
    materials: FILM_MATERIALS, scales: [6, 7] });
  assert.equal(k.instances.length, 2, "the piece that plays and the copy that is timed");
  for (const p of k.instances) {
    assert.equal(p.scale, 6, "the finest grid asked for is played");
    assert.equal(p.factory, "film-curve");
    assert.deepEqual(p.inputs, filmInputs(gasRecord));
  }
  const ready = k.messages.find(m => m.type === "ready");
  assert.deepEqual(structuredClone(ready.info.materials.filmLossCurve), FILM_RECEIPT);
  assert.equal(ready.info.headLoss, FILM_RECEIPT.edgeLoss);
  assert.equal(ready.levelFix, 1);
  assert.equal(ready.levels, "none", "preset level calibration does not apply to imported source loss");
  assert.equal(k.corrections, 0);
});

test("film curves retain the full gas packet on the rebuild without clone support", async () => {
  const gasRecord = "thermochemical 293.15 80000 mole 1 carbon-dioxide 1";
  const gasSources = [new Uint8Array([7, 8, 9]), new Uint32Array([1, 1, 1]), "water-source", "liquid-water"];
  // disabling copies forces a second native construction for play
  const k = await kit({ piece: "snare", hihatPedal: undefined, gasRecord,
    gasSources, materials: FILM_MATERIALS }, true, { copy: false });
  assert.equal(k.instances.length, 2, "the timed piece and the played one both construct from the same sources");
  for (const p of k.instances) {
    assert.equal(p.factory, "film-curve+gas");
    assert.deepEqual(p.inputs, [...filmInputs(gasRecord), ...gasSources]);
  }
  assert.equal(k.live!.hits, 0, "benchmark strokes do not enter the rebuilt playback trajectory");
});

for (const gasSources of [undefined, [new Uint8Array([7, 8, 9]), new Uint32Array([1, 1, 1]), "", "frozen"]]) {
  test(`old WASM refuses film curves without falling back to preset loss (${gasSources ? "source gas" : "gas record"})`, async () => {
    const k = await kit({ piece: "tom-14", hihatPedal: undefined,
      materials: FILM_MATERIALS, gasRecord: "293.15 101325 0", gasSources }, true,
      { filmCurve: false, expectReady: false });
    assert.ok(k.messages.some(m => m.type === "error" && /source film-loss curve support/.test(m.message)));
    assert.ok(!k.messages.some(m => m.type === "ready"));
    assert.equal(k.instances.length, 0, "no older material factory may substitute a different loss law");
  });
}

test("malformed or competing film-loss selections refuse before native construction", async () => {
  for (const filmLoss of [null, "curve", {}, { model: "guessed", frequencyAxis: "frequency" },
    { model: "generalized-maxwell", frequencyAxis: " " }, { model: "generalized-maxwell", frequencyAxis: 1 }]) {
    const k = await kit({ piece: "tom-12", hihatPedal: undefined,
      materials: { ...FILM_MATERIALS, filmLoss } }, true, { expectReady: false });
    assert.ok(k.messages.some(m => m.type === "error" && /film loss/.test(m.message)));
    assert.equal(k.instances.length, 0);
  }
  const k = await kit({ piece: "tom-12", hihatPedal: undefined,
    materials: { ...FILM_MATERIALS, bendingLoss: { model: "kelvin-voigt-plane-stress",
      frequencyAxis: "f", frequencyHz: 1000, primaryAngleRad: 0, secondaryAngleRad: 0 } } },
    true, { expectReady: false });
  assert.ok(k.messages.some(m => m.type === "error" && /exclusive/.test(m.message)));
  assert.equal(k.instances.length, 0);
});

test("native film-source refusal is preserved instead of retrying with another law", async () => {
  const reason = "film loss curve: source temperature is outside the admitted band";
  const k = await kit({ piece: "tom-12", hihatPedal: undefined, materials: FILM_MATERIALS }, true,
    { curveError: reason, expectReady: false });
  assert.ok(k.messages.some(m => m.type === "error" && m.message === reason));
  assert.ok(!k.messages.some(m => m.type === "ready"));
  assert.equal(k.instances.length, 0);
});

test("the existing stated-unknown film declaration still uses its explicit native route", async () => {
  const materials = { ...FILM_MATERIALS, filmLoss: "stated-unknown" };
  const k = await kit({ piece: "tom-12", hihatPedal: undefined, materials }, true, { filmCurve: false });
  assert.ok(k.messages.some(m => m.type === "ready"));
  assert.ok(k.instances.every(p => !p.filmCurve));
  assert.deepEqual(k.live!.inputs, filmInputs("293.15 101325 0").slice(0, -1));
});
