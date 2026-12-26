import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// Exercise the real frame scheduler. This records event/audio timing only;
// no substitute acoustic model is used as evidence about piano or drum physics.
const source = readFileSync(new URL('../public/live/lane.js', import.meta.url), 'utf8');

function fixture(options = {}, renderMs = 0) {
  let monotonicMs = 0, wallMs = 60000, key = null;
  const tasks = [], audio = [], events = [];
  class Channel {
    constructor() {
      this.port1 = { onmessage: null };
      this.port2 = { postMessage: () => tasks.push(() => this.port1.onmessage({ data: 0 })) };
    }
  }
  const make = new Function('MessageChannel', 'performance', 'Date', 'setInterval',
    source.replace('export function createLane', 'function createLane') + '\nreturn createLane;');
  const createLane = make(Channel, { now: () => monotonicMs }, { now: () => wallMs }, () => 0);
  const port = { onmessage: null, postMessage: (message) => audio.push(message) };
  const engine = {
    idle: () => key === null,
    apply(event) {
      if (event.on !== undefined) { key = event.on; events.push(['on', key]); }
      else if (event.off !== undefined) { key = null; events.push(['off', event.off]); }
    },
    render: (n) => { monotonicMs += renderMs; wallMs += renderMs; return new Float32Array(n).fill(key ?? 0); },
  };
  const lane = createLane(port, engine, { aheadFrames: 2048, ...options });
  return {
    lane, audio, events,
    setTime(mono, wall) { monotonicMs = mono; wallMs = wall; },
    clock(frame, sentAt = wallMs, more = {}) {
      port.onmessage({ data: { type: 'clock', frame, sampleRate: 48000, wallMs: sentAt, ...more } });
    },
    rest() { key = null; },
    awake() { key = 0; }, // a new instrument, silent but not yet known to be
    drain(most = 100) {
      let turns = 0;
      while (tasks.length) {
        assert.ok(turns++ < most, 'the scheduler must stop at its render horizon');
        tasks.shift()();
      }
    },
    sample(frame) {
      const block = audio.find((m) => m.frame <= frame && frame < m.frame + m.channels[0].length);
      assert.ok(block, 'missing audio at frame ' + frame);
      return block.channels[0][frame - block.frame];
    },
  };
}

test('a stale first tick cannot strand a live note ahead of the resumed audio clock', () => {
  const f = fixture();
  f.clock(0, 0); // sent before the device spent a minute suspended during startup
  f.lane.event({ on: 60, speed: 2.5 });
  f.drain();
  assert.deepEqual(f.events, [], 'do not advance the instrument on an unanchored clock');
  assert.equal(f.audio.length, 0);
  assert.equal(f.lane.frame, -1);

  f.setTime(60, 60060);
  f.clock(128);
  f.drain();
  assert.deepEqual(f.events, [['on', 60]], 'the queued key is delivered once after resumption');
  assert.equal(f.audio[0].frame, 128 + 1024, 'ordinary live look-ahead replaces the minute of silence');
  assert.equal(f.sample(128 + 1024), 60);
  assert.equal(f.lane.stats.lateEvents, 0);
});

test('a fixed score retains its exact event frames after a stale startup tick', () => {
  const f = fixture();
  f.clock(0, 0);
  f.lane.score([{ frame: 512, on: 60, speed: 2.5 }, { frame: 641, off: 60 },
    { frame: 700, on: 67, speed: 2.5 }]);
  f.drain();
  assert.deepEqual(f.events, []);
  assert.equal(f.audio.length, 0);

  f.setTime(60, 60060);
  f.clock(0);
  f.drain();
  assert.deepEqual(f.events, [['on', 60], ['off', 60], ['on', 67]]);
  for (const [frame, expected] of [[512, 60], [640, 60], [641, 0], [699, 0], [700, 67]]) {
    assert.equal(f.sample(frame), expected, 'event boundary at frame ' + frame);
  }
  assert.equal(f.lane.stats.lateEvents, 0);
});

test('a live score refresh keeps the in-flight strokes and replaces the one on its boundary', () => {
  const f = fixture();
  f.clock(0);
  // 2100 is already queued, 2200 is still in the score. Neither has
  // sounded when a control change arrives for frame 2048 + 256.
  f.lane.score([{ frame: 2100, on: 60 }, { frame: 2200, on: 61 }, { frame: 2304, on: 62 }]);
  f.drain();
  assert.deepEqual(f.events, []);
  for (const on of [63, 64]) f.lane.score([{ frame: 2304, on }], 2304);
  f.clock(512);
  f.drain();
  assert.deepEqual(f.events, [['on', 60], ['on', 61], ['on', 64]]);
  for (const [frame, value] of [[2100, 60], [2199, 60], [2200, 61], [2303, 61], [2304, 64]]) {
    assert.equal(f.sample(frame), value);
  }
  assert.equal(f.lane.stats.lateEvents, 0);
});

test('bounded first-tick age and later authoritative clock updates still pace normal playback', () => {
  const f = fixture();
  f.clock(256, 59974); // 25 ms of queue age after Date.now() rounding allowance
  f.lane.event({ on: 60, speed: 2.5 });
  f.drain();
  assert.equal(f.lane.now(), 256 + 1200);
  assert.equal(f.audio[0].frame, 256 + 1200 + 1024);
  assert.deepEqual(f.events, [['on', 60]]);
  const end = f.audio.at(-1).frame + f.audio.at(-1).channels[0].length;

  f.setTime(2, 60002);
  f.clock(1472);
  f.drain();
  assert.equal(f.lane.now(), 1472);
  assert.equal(f.lane.stats.skippedFrames, 0);
  assert.ok(f.lane.frame >= end);
  assert.deepEqual(f.events, [['on', 60]]);
});

test('an established clock retains its existing wall-clock-jump protection', () => {
  const f = fixture();
  f.clock(0);
  f.lane.event({ on: 60, speed: 2.5 });
  f.drain();
  f.setTime(100, 600100); // wall time jumps while monotonic/audio time advance only 100 ms
  f.clock(4800, 60100);
  f.drain();
  assert.equal(f.lane.now(), 4800, 'the authoritative audio frame beats the jumped wall clock');
  assert.ok(f.lane.frame < 4800 + 2048 + 128);
  assert.deepEqual(f.events, [['on', 60]]);
});

const SCORE = [{ frame: 300, on: 60 }, { frame: 5000, on: 64 }, { frame: 9001, off: 64 }, { frame: 12000, on: 67 }, { frame: 20000, off: 67 }];
const heard = (f, epoch) => f.audio.filter((m) => m.type === 'audio' && m.epoch === epoch);

test('a score lane gives the same samples however slow its engine is, and skips nothing', () => {
  const runs = [0, 10].map((ms) => { // 128 frames last 2.7 ms: the second engine is almost four times too slow
    const f = fixture({ aheadFrames: 24000, handOver: 24000 }, ms);
    f.clock(0, undefined, { held: true });
    f.lane.resync(1, 0, { events: SCORE });
    f.drain(2000);
    const all = new Float32Array(20000);
    for (const m of heard(f, 1)) m.channels[0].forEach((v, i) => { if (m.frame + i < all.length) all[m.frame + i] = v; });
    assert.deepEqual([f.lane.stats.skippedFrames, f.lane.stats.lateEvents], [0, 0]);
    return all;
  });
  assert.deepEqual(runs[1], runs[0]);
  for (const [frame, key] of [[299, 0], [300, 60], [4999, 60], [5000, 64], [9000, 64], [9001, 0], [12000, 67], [19999, 67]]) {
    assert.equal(runs[0][frame], key, 'frame ' + frame);
  }
});

test('a score lane keeps what it computed and hands it over close to its time', () => {
  const f = fixture({ aheadFrames: 19000, handOver: 6000 });
  f.clock(0, undefined, { held: true });
  f.lane.resync(1, 0, { events: SCORE });
  f.drain(2000);
  assert.ok(f.lane.frame >= 19000, 'computed ahead');
  assert.ok(heard(f, 1).every((m) => m.frame < 6000), 'nothing is handed over earlier than asked');
  f.clock(8000, undefined, { held: true });
  f.drain(2000);
  const last = Math.max(...heard(f, 1).map((m) => m.frame));
  assert.ok(last > 13500 && last < 14000, `the next audio followed the clock, up to frame ${last}`);
});

test('a restart takes its next score in the same step: a first note at the very frame of the cut is on time', () => {
  const f = fixture({ aheadFrames: 4096, handOver: 4096 });
  f.clock(0, undefined, { held: true });
  f.lane.resync(1, 0, { events: SCORE });
  f.drain(2000);
  f.rest(); // the Worker puts its engine back to rest before it calls resync
  f.events.length = 0;
  f.lane.resync(2, 1000, { events: [{ frame: 1000, on: 72 }, { frame: 1500, off: 72 }] });
  f.clock(3000, undefined, { held: true, cut: 1 }); // a tick from before the cut must not move the lane
  f.drain(2000);
  assert.deepEqual(f.events, [['on', 72], ['off', 72]], 'nothing of the old score is left');
  assert.equal(heard(f, 2)[0].frame, 1000);
  assert.equal(heard(f, 2)[0].channels[0][0], 72);
  assert.equal(f.lane.stats.lateEvents, 0);
});

test('a score lane computes nothing before its first score, however long its new instrument takes to be at rest', () => {
  const f = fixture({ aheadFrames: 4096, handOver: 4096 }, 10);
  f.awake();
  for (let frame = 0; frame < 40960; frame += 256) { f.clock(frame); f.drain(); } // the mixer runs, nothing is played yet
  assert.deepEqual([f.audio.length, f.lane.stats.renderedFrames], [0, 0], 'audio sent now would come too late and count as lost');
  f.clock(40960, undefined, { held: true });
  f.lane.resync(1, 40960, { events: [{ frame: 41000, on: 60 }] });
  f.drain(2000);
  assert.equal(heard(f, 1)[0].frame, 40960);
  assert.equal(f.sample(41000), 60);
});

// The real lane beside the real mixer. Their messages pass through `page`, which can stand still, as WebKit's do.
const mixerSource = readFileSync(new URL('../public/live/mix-worklet.js', import.meta.url), 'utf8');
const quietly = () => new Promise((done) => setTimeout(done));
const loudest = (sound) => sound.reduce((a, b) => Math.max(a, b), 0);

async function duet(isolated, options = {}) {
  const page = { busy: false, waiting: [], passed: 0 };
  const deliver = () => { while (!page.busy && page.waiting.length) page.waiting.shift()(); };
  const link = () => {
    const [a, b] = [{ onmessage: null, close() {} }, { onmessage: null, close() {} }];
    for (const [from, to] of [[a, b], [b, a]]) from.postMessage = (data) => {
      page.passed++;
      page.waiting.push(() => to.onmessage?.({ data }));
      setTimeout(deliver);
    };
    return [a, b];
  };
  class Channel { constructor() { [this.port1, this.port2] = link(); } }
  const scope = { currentFrame: 0, sampleRate: 48000 };
  let Mixer;
  new Function('AudioWorkletProcessor', 'registerProcessor', 'scope',
    `with(scope){${mixerSource}}`)(class { port = link()[0]; }, (_, C) => { Mixer = C; }, scope);
  const mixer = new Mixer(), [mine, its] = link(), engine = { on: false, at: 0 };
  // sample number n of the instrument is n + 1, so that silence and every slip can be told apart
  const makeLane = new Function('MessageChannel', 'setInterval', 'globalThis', source.replace('export function createLane', 'function createLane') + '\nreturn createLane;');
  const lane = makeLane(Channel, () => 0, { crossOriginIsolated: isolated })(mine, {
    idle: () => !engine.on,
    apply(e) { engine.on = Boolean(e.on); },
    render: (n) => Float32Array.from({ length: n }, () => ++engine.at),
  }, { aheadFrames: 1024, ...options });
  mixer.control({ type: 'lane', id: 'x', port: its });
  let stats;
  mixer.port.postMessage = (m) => { if (m.type === 'stats') stats = m.lanes.x; };
  const sound = [];
  return {
    lane, page, sound, mixer, stats: () => stats,
    step() { scope.currentFrame += 128; },
    free() { page.busy = false; deliver(); },
    async play(quanta) {
      for (let i = 0; i < quanta; i++) {
        const out = new Float32Array(128);
        mixer.process([], [[out]]);
        scope.currentFrame += 128;
        sound.push(...out);
        await quietly(); await quietly();
      }
    },
  };
}

test('on a page that shares memory, no sample is lost while the page stands still', async () => {
  const d = await duet(true);
  await d.play(40);
  d.lane.event({ on: 1 });
  await d.play(20);
  const passed = d.page.passed;
  d.page.busy = true;
  await d.play(300); // 0.8 s of music
  d.free();
  await d.play(40);
  assert.equal(d.page.passed, passed, 'neither sound, clock nor wake-up is a message');
  const start = d.sound.indexOf(1);
  assert.ok(start >= 0 && start < (40 + 12) * 128, 'the stroke sounds within the look-ahead');
  assert.ok(d.sound.slice(0, start).every((v) => v === 0));
  assert.ok(d.sound.slice(start).every((v, i) => v === i + 1), 'every sample once, in its place, twice round the memory');
  assert.deepEqual([d.stats().lateFrames, d.stats().gapFrames, d.lane.stats.skippedFrames], [0, 0, 0]);
});

test('without shared memory the messages still carry the sound, and a page that stands still loses it', async () => {
  const d = await duet(false);
  await d.play(40);
  d.lane.event({ on: 1 });
  await d.play(60);
  assert.ok(d.sound.some((v) => v > 0)); // how much of it arrives in time depends on this computer
  d.page.busy = true;
  await d.play(100);
  assert.ok(d.sound.slice(-4096).every((v) => v === 0));
});

test('a rest leaves silence in the shared memory and is not counted as a loss', async () => {
  const d = await duet(true);
  await d.play(10);
  for (let turn = 0; turn < 3; turn++) {
    d.lane.event({ on: 1 });
    await d.play(150 + turn);
    const last = loudest(d.sound);
    d.lane.event({ on: 0 });
    await d.play(330); // longer than the memory holds: an old lap must not come back
    assert.ok(loudest(d.sound) < last + 1300, 'only what was already computed still sounds');
    assert.ok(d.sound.slice(-128 * 300).every((v) => v === 0));
  }
  assert.deepEqual([d.stats().lateFrames, d.stats().gapFrames], [0, 0]);
  const heard = d.sound.filter((v) => v > 0);
  assert.ok(heard.every((v, i) => v === i + 1), 'nothing twice, nothing missing');
});

test('an engine that falls behind counts exactly the frames that were not heard', async () => {
  const d = await duet(true);
  await d.play(10);
  d.lane.event({ on: 1 });
  await d.play(30);
  // the audio device goes on for 30 quanta while the Worker is stuck in one long call
  const out = new Float32Array(128);
  for (let i = 0; i < 30; i++) { d.mixer.process([], [[out]]); d.sound.push(...out); out.fill(0); d.step(); }
  await d.play(60);
  const start = d.sound.indexOf(1), silent = d.sound.slice(start).filter((v) => v === 0).length;
  const { lateFrames, gapFrames } = d.stats();
  assert.ok(silent > 0);
  assert.equal(lateFrames + gapFrames, silent);
});
