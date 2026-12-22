import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import test from 'node:test';

const source = readFileSync(new URL('../public/live/mix-worklet.js', import.meta.url), 'utf8');

function boot() {
  const said = [];
  const port = () => ({ onmessage: null, postMessage() {}, close() {} });
  let Processor;
  const scope = {
    AudioWorkletProcessor: class { constructor() { this.port = port(); } },
    registerProcessor(_name, ctor) { Processor = ctor; },
    currentFrame: 0,
    sampleRate: 48000,
  };
  runInNewContext(source, scope);
  const mix = new Processor();
  mix.port.postMessage = (m) => { if (m.type === 'clock') said.push({ ...m }); };
  function attach(id = 'piano') {
    const producer = port();
    mix.control({ type: 'lane', id, port: producer });
    return (frame, len, epoch = 0, value = 1) => {
      producer.onmessage({ data: {
        type: 'audio', frame, epoch, rest: true,
        channels: [new Float32Array(len).fill(value), new Float32Array(len).fill(-value)],
      } });
    };
  }
  return {
    mix, scope, attach, said,
    render(frame = 0, frames = 128) {
      scope.currentFrame = frame;
      const out = [new Float32Array(frames), new Float32Array(frames)];
      assert.equal(mix.process([], [out]), true);
      scope.currentFrame = frame + frames; // messages are read between quanta, when the next one is current
      return out.map((channel) => Array.from(channel));
    },
  };
}

const values = (n, value) => Array(n).fill(value);

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-3, `${a} is not ${b}`);
// audio whose every sample names its own frame
const ramp = (frame, len) => Float32Array.from({ length: len }, (_, i) => frame + i + 1);

test('a hold ramps out over the next samples, and those samples are played again in full after it', () => {
  const h = boot();
  const producer = { onmessage: null, postMessage() {}, close() {} };
  h.mix.control({ type: 'lane', id: 'piano', port: producer });
  producer.onmessage({ data: { type: 'audio', frame: 0, epoch: 0, rest: true, channels: [ramp(0, 2048)] } });
  const played = [];
  let at = 0;
  const step = () => { const [left] = h.render(at); at += 128; return left; };
  played.push(...step(), ...step());
  h.mix.control({ type: 'hold' });
  const down = [...step(), ...step()];
  for (let i = 0; i < 256; i++) near(down[i], (256 + i + 1) * (1 - i / 256));
  for (let q = 0; q < 5; q++) assert.deepEqual(step(), values(128, 0), 'silence while the music stands');
  h.mix.control({ type: 'go', at: at + 128 });
  assert.deepEqual(step(), values(128, 0), 'not before the context frame it was told');
  const up = [...step(), ...step()];
  for (let i = 0; i < 256; i++) near(up[i], (256 + i + 1) * (i / 256));
  played.push(...up);
  for (let q = 0; q < 4; q++) played.push(...step());
  played.forEach((v, i) => { if (i < 256 || i >= 512) assert.equal(v, i + 1, `music frame ${i} is played once, unchanged`); });
  assert.deepEqual(h.said.map((m) => [m.held, m.frame, m.at, m.short]), [[true, 256, 256, undefined], [false, 256, 1280, undefined]]);
  const lane = h.mix.lanes.get('piano');
  assert.deepEqual([lane.lateFrames, lane.gapFrames], [0, 0]);
});

test('a cut discards the old score, queued or in flight, and never mixes the next one into its ramp', () => {
  const h = boot();
  const audio = h.attach();
  audio(0, 4096);
  assert.deepEqual(h.render(0), [values(128, 1), values(128, -1)]);
  h.mix.control({ type: 'cut', epoch: 1 });
  audio(4096, 512, 0); // still in flight from before the cut
  audio(128, 512, 1, 7); // the next score is already arriving
  const [down] = h.render(128);
  for (let i = 0; i < 128; i++) near(down[i], 1 - i / 256);
  near(h.render(256)[0][0], 0.5);
  assert.deepEqual(h.render(384), [values(128, 0), values(128, 0)]);
  const lane = h.mix.lanes.get('piano');
  assert.equal(lane.queued, 512, 'only the next score is left');
  h.mix.control({ type: 'go' });
  h.render(512); h.render(640);
  assert.deepEqual(h.render(768), [values(128, 7), values(128, -7)], 'it starts at the frame the cut stood at');
  assert.deepEqual([lane.lateFrames, lane.gapFrames], [0, 0], 'a cut is no lost audio');
  assert.deepEqual(h.said.map((m) => [m.held, m.frame, m.cut]), [[true, 128, 1], [false, 128, undefined]]);
});

test('a guarded mixer stands still before a lane runs dry, names it, and loses nothing', () => {
  const h = boot();
  const piano = h.attach(), drum = h.attach('drum');
  piano(0, 8192);
  drum(0, 1280, 0, 2);
  h.mix.control({ type: 'guard', on: true });
  assert.deepEqual(h.render(0), [values(128, 3), values(128, -3)]);
  assert.deepEqual(h.render(128), [values(128, 3), values(128, -3)]);
  h.render(256); // 1024 frames of the drum are left: less than a quantum and what the guard keeps
  assert.deepEqual(h.said.at(-1), { type: 'clock', held: true, frame: 256, at: 256, short: 'drum' });
  h.render(384);
  assert.deepEqual(h.render(512), [values(128, 0), values(128, 0)]);
  // a silent engine says how far it is silent instead of sending samples
  h.mix.lanes.get('drum').port.onmessage({ data: { type: 'rest', frame: 8192, epoch: 0 } });
  h.mix.control({ type: 'go' });
  h.render(640); h.render(768);
  assert.deepEqual(h.render(896), [values(128, 3), values(128, -3)], 'music frame 512, 384 frames of standing later');
  assert.equal(h.mix.lanes.get('drum').lateFrames + h.mix.lanes.get('piano').lateFrames, 0);
});

test('a hold waits for its frame, and going on first forgets it', () => {
  const h = boot();
  const audio = h.attach();
  audio(0, 2048);
  h.mix.control({ type: 'hold', at: 300 });
  assert.deepEqual(h.render(0), [values(128, 1), values(128, -1)]);
  h.mix.control({ type: 'go' });
  for (const f of [128, 256, 384]) assert.deepEqual(h.render(f), [values(128, 1), values(128, -1)]);
  h.mix.control({ type: 'hold', at: 700 });
  assert.deepEqual(h.render(512), [values(128, 1), values(128, -1)]);
  h.render(640);
  assert.deepEqual(h.said.map((m) => [m.held, m.frame]), [[true, 640]], 'the quantum that holds frame 700');
});

test('without a hold every lane passes unchanged, and late or missing frames are counted once', () => {
  const h = boot();
  const piano = h.attach(), drum = h.attach('drum');
  piano(0, 256);
  drum(0, 128, 0, 4);
  assert.deepEqual(h.render(0), [values(128, 5), values(128, -5)]);
  drum(64, 128, 0, 4); // half of it has played
  assert.deepEqual(h.render(128), [
    [...values(64, 5), ...values(64, 1)],
    [...values(64, -5), ...values(64, -1)],
  ]);
  assert.equal(h.mix.lanes.get('drum').lateFrames, 64);
  h.mix.lanes.get('piano').port.onmessage({ data: { type: 'audio', frame: 300, epoch: 0, rest: false, channels: [new Float32Array(84).fill(1)] } });
  assert.equal(h.mix.lanes.get('piano').gapFrames, 44);
});
