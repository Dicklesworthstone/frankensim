import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// Exercise the real frame scheduler. This records event/audio timing only;
// no substitute acoustic model is used as evidence about piano or drum physics.
const source = readFileSync(new URL('../public/live/lane.js', import.meta.url), 'utf8');

function fixture() {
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
    render: (n) => new Float32Array(n).fill(key ?? 0),
  };
  const lane = createLane(port, engine, { aheadFrames: 2048 });
  return {
    lane, audio, events,
    setTime(mono, wall) { monotonicMs = mono; wallMs = wall; },
    clock(frame, sentAt = wallMs) {
      port.onmessage({ data: { type: 'clock', frame, sampleRate: 48000, wallMs: sentAt } });
    },
    drain() {
      let turns = 0;
      while (tasks.length) {
        assert.ok(turns++ < 100, 'the scheduler must stop at its render horizon');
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
