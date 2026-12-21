// bun test tools/audio.test.ts
// Lifecycle tests of the real GroupPlayer with controlled Web Audio/network
// boundaries. These test cancellation and source ownership, not acoustic output.
import { afterEach, test } from "bun:test";
import assert from "node:assert/strict";

const globals = {
  window: globalThis.window, fetch: globalThis.fetch,
  document: globalThis.document, ResizeObserver: globalThis.ResizeObserver,
  requestAnimationFrame: globalThis.requestAnimationFrame,
  cancelAnimationFrame: globalThis.cancelAnimationFrame,
};
afterEach(() => { Object.assign(globalThis, globals); });

function deferred() {
  let resolve!: () => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<void>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

let serial = 0;
type Gate = { started: ReturnType<typeof deferred>; done: ReturnType<typeof deferred> };
async function fixture(state = "running") {
  const resume = deferred();
  const sources: { stopped: boolean; disconnected: boolean; at: number }[] = [];
  const gains: { disconnected: boolean }[] = [];
  const gates = new Map<string, Gate>();
  function hold(url: string): Gate {
    const gate = { started: deferred(), done: deferred() };
    gates.set(url, gate);
    return gate;
  }
  const ctx = {
    state, currentTime: 0, destination: {},
    async resume() { await resume.promise; this.state = "running"; },
    async decodeAudioData() { return { duration: 20 }; },
    createGain() {
      const gain = {
        disconnected: false, gain: { value: 1, setTargetAtTime() {} },
        connect() {}, disconnect() { this.disconnected = true; },
      };
      gains.push(gain);
      return gain;
    },
    createBufferSource() {
      const source = {
        stopped: false, disconnected: false, at: -1, buffer: null, loop: false, onended: null,
        connect(node: unknown) { return node; },
        start(_when: number, at: number) { this.at = at; },
        stop() { this.stopped = true; }, disconnect() { this.disconnected = true; },
      };
      sources.push(source);
      return source;
    },
  };
  Object.assign(globalThis, {
    window: { AudioContext: class { constructor() { return ctx; } } },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    fetch: async (url: string) => {
      const gate = gates.get(url);
      if (gate) { gate.started.resolve(); await gate.done.promise; }
      return { ok: true, async arrayBuffer() { return new ArrayBuffer(0); } };
    },
  });
  // Separate module instances isolate its real context, buffer cache and claims.
  const { GroupPlayer } = await import(`../src/audio.ts?case=${++serial}`);
  return { Player: GroupPlayer, ctx, sources, gains, resume, hold };
}

const turn = () => new Promise<void>((resolve) => setImmediate(resolve));

test("comparison buttons switch once and a second click cancels a pending clip", async () => {
  const f = await fixture();
  const p = new f.Player({ a: "a", b: "b" }, "a");
  const gate = f.hold("b");
  p.toggleClip("a");
  await turn();
  f.ctx.currentTime = 3;
  p.toggleClip("b");
  await gate.started.promise;
  p.toggleClip("b");
  gate.done.resolve();
  await turn();
  assert.equal(p.time, 3);
  assert.equal(p.state, "paused");
  assert.equal(f.sources.length, 1);
  assert.ok(f.sources[0]!.stopped);
  p.toggleClip("b");
  await turn();
  assert.equal(f.sources.length, 2);
  assert.equal(f.sources[1]!.at, 0);
  p.dispose();
});

test("pause cancels a play waiting for AudioContext.resume", async () => {
  const f = await fixture("suspended");
  const p = new f.Player({ a: "a" }, "a");
  const pending = p.play();
  p.pause();
  f.resume.resolve();
  await pending;
  assert.equal(f.sources.length, 0);
  assert.equal(p.state, "idle");
});

test("pause during A/B loading stops prior audio and keeps the playhead", async () => {
  const f = await fixture();
  const p = new f.Player({ a: "a", b: "b" }, "a");
  await p.play();
  f.ctx.currentTime = 4;
  const gate = f.hold("b");
  p.select("b");
  await gate.started.promise;
  f.ctx.currentTime = 5;
  p.pause();
  gate.done.resolve();
  await turn();
  assert.equal(f.sources[0]!.stopped, true);
  assert.equal(f.sources.length, 1);
  assert.equal(p.time, 4);
  assert.equal(p.state, "paused");
  await p.play();
  assert.equal(f.sources[1]!.at, 4);
});

test("a failed replacement load leaves no old source playing", async () => {
  const f = await fixture();
  const p = new f.Player({ a: "a", b: "b" }, "a");
  await p.play();
  f.ctx.currentTime = 3;
  p.current = "b";
  const gate = f.hold("b");
  const pending = p.play(3);
  await gate.started.promise;
  gate.done.reject(new Error("network unavailable"));
  await assert.rejects(pending, /network unavailable/);
  assert.equal(f.sources[0]!.stopped, true);
  assert.equal(p.state, "paused");
  assert.equal(p.time, 3);
});

test("a seek while the next clip loads wins over the earlier playhead", async () => {
  const f = await fixture();
  const p = new f.Player({ a: "a", b: "b" }, "a");
  await p.play();
  f.ctx.currentTime = 4;
  const gate = f.hold("b");
  p.select("b");
  await gate.started.promise;
  p.seek(7);
  gate.done.resolve();
  await turn();
  assert.equal(f.sources[0]!.stopped, true);
  assert.equal(f.sources[1]!.at, 7);
  assert.equal(p.state, "playing");
});

test("normal A/B switching retains the playhead and stops the first source", async () => {
  const f = await fixture();
  const p = new f.Player({ a: "a", b: "b" }, "a");
  await p.play();
  f.ctx.currentTime = 4;
  p.select("b");
  await turn();
  assert.equal(p.state, "playing");
  assert.equal(f.sources[0]!.stopped, true);
  assert.equal(f.sources[1]!.at, 4);
});

test("disabling loop preserves the current cycle for the clock and A/B switch", async () => {
  const f = await fixture();
  const p = new f.Player({ a: "a", b: "b" }, "a");
  p.setLoop(true);
  await p.play(4);
  f.ctx.currentTime = 50;
  assert.equal(p.time, 14);
  p.setLoop(false);
  assert.equal(p.time, 14, "loop-off must not jump to the clip's end");
  f.ctx.currentTime = 53;
  assert.equal(p.time, 17);
  p.select("b");
  await turn();
  assert.equal(f.sources[1]!.at, 17, "A/B resumes at the actual cycle position");
  p.setLoop(true);
  f.ctx.currentTime = 61;
  assert.equal(p.time, 5);
  p.setLoop(false);
  f.ctx.currentTime = 62;
  assert.equal(p.time, 6);
  p.pause();
  assert.equal(p.time, 6);
});

for (const failure of ["gain", "connect", "start"] as const) {
  test(`failed source ${failure} cleans partial playback and permits retry`, async () => {
    const f = await fixture();
    const p = new f.Player({ a: "a" }, "a");
    const createSource = f.ctx.createBufferSource.bind(f.ctx);
    const createGain = f.ctx.createGain.bind(f.ctx);
    f.ctx.createBufferSource = () => {
      const source = createSource();
      if (failure === "connect") source.connect = () => { throw new Error("audio node unavailable"); };
      if (failure === "start") source.start = () => { throw new Error("audio node unavailable"); };
      return source;
    };
    if (failure === "gain") f.ctx.createGain = () => { throw new Error("audio node unavailable"); };
    await assert.rejects(p.play(3), /audio node unavailable/);
    assert.equal(p.state, "paused", "failure must clear loading");
    assert.equal(p.time, 3);
    assert.equal(f.sources.length, 1);
    assert.ok(f.sources.every(s => s.stopped && s.disconnected));
    assert.ok(f.gains.every(g => g.disconnected));
    f.ctx.createBufferSource = createSource;
    f.ctx.createGain = createGain;
    await p.play();
    assert.equal(p.state, "playing");
    assert.equal(f.sources[1]!.at, 3);
    p.pause();
    assert.ok(f.sources.every(s => s.stopped && s.disconnected));
    assert.ok(f.gains.every(g => g.disconnected));
  });
}

test("disposing a comparison cancels pending loads and releases its playback claim", async () => {
  const f = await fixture();
  const old = new f.Player({ a: "a" }, "a");
  const gate = f.hold("a");
  const pending = old.play();
  await gate.started.promise;
  old.dispose();
  gate.done.resolve();
  await pending;
  await old.play();
  assert.equal(f.sources.length, 0, "a discarded player must never resume");
  let staleStops = 0;
  old.pause = () => { staleStops++; };
  const next = new f.Player({ b: "b" }, "b");
  await next.play();
  assert.equal(staleStops, 0, "discarded comparisons must leave the global registry");
  assert.equal(next.state, "playing");
  next.dispose();
  next.dispose();
  assert.ok(f.sources.every(s => s.stopped && s.disconnected));
  assert.ok(f.gains.every(g => g.disconnected));
  const preload = new f.Player({ a: "a", c: "c" }, "a");
  const preloadGate = f.hold("c");
  let staleTimeUpdates = 0;
  preload.onTime = () => { staleTimeUpdates++; };
  preload.select("c");
  await preloadGate.started.promise;
  preload.dispose();
  preloadGate.done.resolve();
  await turn();
  assert.equal(staleTimeUpdates, 0, "idle prefetch cannot update a replaced panel");
  assert.equal(preload.duration, 0);
});

for (const olderFirst of [true, false]) {
  test(`latest panel owns playback when the ${olderFirst ? "older" : "newer"} load finishes first`, async () => {
    const f = await fixture();
    const a = new f.Player({ a: "a" }, "a");
    const b = new f.Player({ b: "b" }, "b");
    const ga = f.hold("a"), gb = f.hold("b");
    const pa = a.play();
    await ga.started.promise;
    const pb = b.play();
    await gb.started.promise;
    if (olderFirst) {
      ga.done.resolve();
      await pa;
      assert.equal(b.state, "loading");
      assert.equal(f.sources.length, 0);
    }
    gb.done.resolve();
    await pb;
    if (!olderFirst) {
      ga.done.resolve();
      await pa;
    }
    assert.equal(a.state, "idle");
    assert.equal(b.state, "playing");
    assert.equal(f.sources.length, 1);
    assert.equal(f.sources[0]!.stopped, false);
  });
}

test("context resume failure clears loading and can be retried", async () => {
  const f = await fixture("suspended");
  const p = new f.Player({ a: "a" }, "a");
  const pending = p.play();
  f.resume.reject(new Error("device unavailable"));
  await assert.rejects(pending, /device unavailable/);
  assert.equal(p.state, "idle");
  assert.equal(f.sources.length, 0);
  f.ctx.state = "running";
  await p.play();
  assert.equal(p.state, "playing");
  assert.equal(f.sources.length, 1);
});

test("mixer startup can be cancelled, superseded, and retried after an HTTP failure", async () => {
  const f = await fixture("suspended");
  const buttons: ReturnType<typeof element>[] = [];
  const paragraphs: ReturnType<typeof element>[] = [];
  // Minimal DOM boundary for the real constructor and click handlers. Canvas
  // drawing is outside this lifecycle test; browser checks cover the real UI.
  function element(tag: string) {
    const events = new Map<string, () => void>();
    const e = {
      textContent: "", style: {}, clientWidth: 600, width: 900, height: 150,
      setAttribute() {}, append() {}, replaceChildren() {},
      querySelectorAll() { return []; }, getContext() { return null; },
      addEventListener(type: string, callback: () => void) { events.set(type, callback); },
      click() { events.get("click")?.(); },
    };
    if (tag === "button") buttons.push(e);
    if (tag === "p") paragraphs.push(e);
    return e;
  }
  Object.assign(globalThis, {
    document: { createElement: element },
    ResizeObserver: class { observe() {} },
  });
  Object.assign(f.ctx, { createBuffer: () => ({ copyToChannel() {} }) });
  let gate = deferred();
  let status = 200;
  const metadata = {
    sample_rate: 48_000, frames: 8, channels: 2,
    scales_pa: [1, 1], frequency_hz: [100, null], mode_index: [0, 1],
    energy_share: [0.6, 0.4], total_modes: 2, reconstruction_max_rel_error: 0, note: "",
  };
  Object.assign(globalThis, { fetch: async (url: string) => {
    if (url.endsWith("soundboard-modes.json")) {
      await gate.promise;
      return Response.json(metadata, { status });
    }
    return new Response(new Int16Array(16).fill(1000).buffer);
  } });
  const { SoundboardMixer } = await import("../src/mixer.ts");
  // Mixer and this player use the same real, unqueried audio module and claims.
  const { GroupPlayer } = await import("../src/audio.ts");
  const host = () => element("div") as unknown as HTMLElement;
  new SoundboardMixer(host());
  const play = buttons[0]!;
  play.click();
  play.click();
  f.resume.resolve();
  gate.resolve();
  await turn();
  assert.equal(f.sources.length, 0, "second click cancels pending startup");
  assert.equal(play.textContent, "▶ Play the mix");

  gate = deferred();
  new SoundboardMixer(host());
  const pendingMix = buttons[5]!;
  pendingMix.click();
  await turn(); // context resumed, but mode data still pending
  const other = new GroupPlayer({ a: "a" }, "a");
  await other.play();
  gate.resolve();
  await turn();
  assert.equal(other.state, "playing", "late mixer load cannot reclaim playback");
  assert.equal(f.sources.length, 1);
  assert.equal(pendingMix.textContent, "▶ Play the mix");
  other.pause();

  status = 503;
  new SoundboardMixer(host());
  const retry = buttons[10]!;
  await turn();
  assert.match(paragraphs[2]!.textContent, /503/);
  status = 200;
  retry.click();
  await turn();
  assert.equal(retry.textContent, "Stop");
  assert.equal(f.sources.length, 3, "one source per mode after retry");
  assert.ok(f.sources.slice(1).every(s => !s.stopped));
  assert.doesNotMatch(paragraphs[2]!.textContent, /503/);
  retry.click();
  assert.ok(f.sources.every(s => s.stopped));

  const createSource = f.ctx.createBufferSource.bind(f.ctx);
  let created = 0;
  f.ctx.createBufferSource = () => {
    const source = createSource();
    if (++created === 2) source.start = () => { throw new Error("device disconnected"); };
    return source;
  };
  retry.click();
  await turn();
  assert.equal(retry.textContent, "▶ Play the mix");
  assert.match(paragraphs[2]!.textContent, /device disconnected/);
  assert.ok(f.sources.every(s => s.stopped), "partial startup leaves no looping sources");
  f.ctx.createBufferSource = createSource;
  retry.click();
  await turn();
  assert.equal(retry.textContent, "Stop");
  assert.equal(f.sources.filter(s => !s.stopped).length, 2);
  assert.doesNotMatch(paragraphs[2]!.textContent, /Playback failed/);
  retry.click();
  assert.ok(f.sources.every(s => s.stopped));

  metadata.frames = 9; // response contains only eight samples per channel
  new SoundboardMixer(host());
  const truncated = buttons[15]!;
  await turn();
  assert.match(paragraphs[3]!.textContent, /sample count/);
  metadata.frames = 8;
  truncated.click();
  await turn();
  assert.equal(f.sources.filter(s => !s.stopped).length, 2);
  truncated.click();
  assert.ok(f.sources.every(s => s.stopped));
});
