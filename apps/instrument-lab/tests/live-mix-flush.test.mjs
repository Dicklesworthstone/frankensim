import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import test from 'node:test';

const source = readFileSync(new URL('../public/live/mix-worklet.js', import.meta.url), 'utf8');

function boot() {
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
    mix, scope, attach,
    render(frame = 0, frames = 128) {
      scope.currentFrame = frame;
      const out = [new Float32Array(frames), new Float32Array(frames)];
      assert.equal(mix.process([], [out]), true);
      return out.map((channel) => Array.from(channel));
    },
  };
}

const values = (n, value) => Array(n).fill(value);

test('scheduled flush preserves the same stereo tail for either port delivery order', () => {
  for (const flushFirst of [false, true]) {
    const h = boot();
    const audio = h.attach();
    const flush = () => h.mix.control({ type: 'flush', id: 'piano', from: 192, epoch: 1 });
    if (flushFirst) flush();
    audio(0, 256);
    if (!flushFirst) flush();
    assert.deepEqual(h.render(), [values(128, 1), values(128, -1)]);
    assert.deepEqual(h.render(128), [
      [...values(64, 1), ...values(64, 0)],
      [...values(64, -1), ...values(64, 0)],
    ]);
    assert.deepEqual(h.render(256), [values(128, 0), values(128, 0)]);
  }
});

test('in-flight blocks before a cutoff survive, a crossing block is trimmed, and its suffix is refused', () => {
  const h = boot();
  const audio = h.attach();
  h.mix.control({ type: 'flush', from: 96, epoch: 1 });
  audio(0, 64);
  audio(64, 64);
  audio(128, 64);
  assert.deepEqual(h.render(), [
    [...values(96, 1), ...values(32, 0)],
    [...values(96, -1), ...values(32, 0)],
  ]);
  const lane = h.mix.lanes.get('piano');
  assert.equal(lane.lateFrames, 0);
  assert.equal(lane.gapFrames, 0);
});

test('a per-lane flush leaves another instrument and the new epoch playing', () => {
  const h = boot();
  const piano = h.attach();
  const drum = h.attach('drum');
  h.mix.control({ type: 'flush', id: 'piano', from: 64, epoch: 1 });
  piano(0, 128);
  piano(64, 64, 1, 2);
  drum(0, 128, 0, 4);
  assert.deepEqual(h.render(), [
    [...values(64, 5), ...values(64, 6)],
    [...values(64, -5), ...values(64, -6)],
  ]);
});

test('rapid future flushes retain the cutoff belonging to each epoch', () => {
  const h = boot();
  const audio = h.attach();
  h.mix.control({ type: 'flush', from: 192, epoch: 1 });
  h.mix.control({ type: 'flush', from: 256, epoch: 2 });
  audio(0, 384, 0, 1);
  audio(192, 192, 1, 2);
  audio(256, 128, 2, 3);
  assert.deepEqual(h.render(), [values(128, 1), values(128, -1)]);
  assert.deepEqual(h.render(128), [
    [...values(64, 1), ...values(64, 2)],
    [...values(64, -1), ...values(64, -2)],
  ]);
  assert.deepEqual(h.render(256), [values(128, 3), values(128, -3)]);
  assert.equal(h.mix.lanes.get('piano').flushes.length, 0);
});

test('passed cutoffs refuse stale audio and an older flush cannot reopen an old epoch', () => {
  const h = boot();
  const audio = h.attach();
  h.mix.control({ type: 'flush', from: 64, epoch: 2 });
  h.scope.currentFrame = 128;
  audio(256, 128, 1, 10);
  h.mix.control({ type: 'flush', from: 128, epoch: 1 });
  audio(256, 128, 1, 20);
  audio(256, 128, 2, 3);
  assert.deepEqual(h.render(256), [values(128, 3), values(128, -3)]);
  assert.equal(h.mix.lanes.get('piano').epoch, 2);
  assert.equal(h.mix.lanes.get('piano').flushes.length, 0);
});
