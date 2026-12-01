import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { MessageChannel, receiveMessageOnPort } from "node:worker_threads";

// Drive the shipped AudioWorkletProcessor one render quantum at a time. The
// real ports detach transferred buffers and let the test delay level reports.
export async function checkMicrophonePlayback(t, audio, sim, workletUrl, pump) {
  const { port1: producer, port2: sink } = new MessageChannel();
  t.after(() => { producer.close(); sink.close(); sim.free(); });
  let processor;
  class AudioContext {
    state = "running";
    audioWorklet = {
      addModule() {
        runInNewContext(readFileSync(workletUrl, "utf8"), {
          AudioWorkletProcessor: class { port = sink; },
          registerProcessor(_name, Processor) { processor = new Processor(); },
        });
      },
    };
  }
  const previousWindow = globalThis.window;
  const previousNode = globalThis.AudioWorkletNode;
  globalThis.window = { AudioContext };
  globalThis.AudioWorkletNode = class { port = producer; connect() {} };
  t.after(() => {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
    if (previousNode === undefined) delete globalThis.AudioWorkletNode;
    else globalThis.AudioWorkletNode = previousNode;
  });

  const deliver = (port) => {
    const packet = receiveMessageOnPort(port);
    assert.ok(packet, "expected a message");
    port.onmessage({ data: packet.message });
    return packet.message;
  };
  const left = new Float32Array(128);
  const right = new Float32Array(128);
  const render = () => processor.process([], [[left, right]]);
  await audio.start(sim);
  assert.equal(deliver(sink).type, "flush");
  pump();
  const initial = deliver(sink);
  assert.equal(initial.samples.length, 3072);
  for (let i = 0; i < 8; ++i) pump();
  assert.equal(receiveMessageOnPort(sink), undefined, "no extra blocks while the sink is full");

  for (let i = 0; i < 8; ++i) {
    render();
    assert.deepEqual(left, initial.samples.subarray(i * 128, (i + 1) * 128));
    assert.deepEqual(right, left);
  }
  deliver(producer); // The first 512 frames have played.
  pump();
  assert.equal(deliver(sink).samples.length, 512);
  deliver(producer); // This report predates that refill.
  pump();
  assert.equal(deliver(sink).samples.length, 512);

  for (let i = 0; i < 4; ++i) render();
  audio.stop();
  await audio.start(sim);
  deliver(sink);
  deliver(sink);
  deliver(producer); // A delayed level from before the restart.
  render();
  assert.ok(left.every((value) => value === 0), "the previous stream was flushed");
  pump();
  assert.equal(deliver(sink).samples.length, 3072);
}
