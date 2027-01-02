import { clock, fetchBytes, hall, rate, solver, versions, type Body } from "./data";
import { keyboard } from "./keyboard";
import { Stream, type Received } from "./stream";
import receiver from "./receiver.worklet.js?worker&url";

const element = (id: string) => document.getElementById(id)!;
const button = (id: string) => element(id) as HTMLButtonElement;
const status = element("connection");
const record = button("record"), retry = button("retry");
const wav = element("wav") as HTMLAnchorElement;

// Preserve the exact output sample words, including pauses. No microphone
// or secondary volume path between the worklet and the saved performance.
function save(data: Float32Array<ArrayBuffer>, count: number, channels: number) {
  if (!count) return;
  const header = new DataView(new ArrayBuffer(56));
  const tag = (at: number, s: string) => {
    for (let k = 0; k < s.length; k++) header.setUint8(at + k, s.charCodeAt(k));
  };
  const word = (at: number, x: number) => header.setUint32(at, x, true);
  tag(0, "RIFF"); word(4, 48 + count * 4); tag(8, "WAVEfmt "); word(16, 16);
  header.setUint16(20, 3, true); header.setUint16(22, channels, true);
  word(24, rate); word(28, rate * 4 * channels);
  header.setUint16(32, 4 * channels, true); header.setUint16(34, 32, true);
  tag(36, "fact"); word(40, 4); word(44, count / channels); tag(48, "data"); word(52, count * 4);
  if (wav.href) URL.revokeObjectURL(wav.href);
  wav.href = URL.createObjectURL(new Blob([header, data.subarray(0, count)], { type: "audio/wav" }));
  wav.title = (count / channels / rate).toFixed(2) + " seconds · 48 kHz float";
  wav.hidden = false;
}

export function playable(paint: () => void, warn: (text: string) => void) {
  let audio: AudioContext | undefined, worklet: AudioWorkletNode | undefined, worker: Worker | undefined;
  let stream: Stream | undefined, available = false, saving = false;
  let ticket = 0, alarm = 0, capture = 0, missed = 0;
  const keys = keyboard(g => {
    if (!available) return;
    if (worker) worker.postMessage(g);
    else worklet?.port.postMessage({ input: g });
  }, warn);

  function capturing(on: boolean) {
    saving = on;
    record.setAttribute("aria-pressed", String(on));
    record.textContent = on ? "Stop" : "Record";
    for (const b of document.querySelectorAll<HTMLButtonElement>("[data-body]")) b.disabled = on;
  }
  record.onclick = () => {
    if (!worklet || !available) return;
    if (saving) worklet.port.postMessage({ finish: true });
    else {
      const samples = new Float32Array(90 * rate * (stream?.stereo ? 2 : 1));
      capture = ticket;
      worklet.port.postMessage({ capture: samples }, [samples.buffer]);
      capturing(true);
    }
  };

  function detach() {
    available = false;
    clearTimeout(alarm);
    record.disabled = true;
    worker?.terminate();
    worker = undefined;
    const old = worklet, context = audio;
    audio = worklet = undefined;
    if (old) {
      old.port.postMessage({ close: true });
      old.disconnect();
    }
    if (context) {
      context.onstatechange = null;
      // Let an in-flight recorder return its final buffer before close.
      if (saving) window.setTimeout(() => { void context.close(); }, 250);
      else void context.close();
    }
    capturing(false);
  }

  function close() {
    ticket++;
    keys.disable();
    detach();
    stream = undefined;
  }
  function fail(id: number, error: unknown, suspended = false) {
    if (id !== ticket || !stream) return;
    ++ticket;
    detach();
    keys.disable();
    stream = new Stream(stream.body);
    status.textContent = suspended ? "Audio paused" : "Live audio unavailable";
    status.title = error instanceof Error ? error.message : String(error);
    retry.hidden = false;
    retry.textContent = suspended ? "Resume" : "Retry";
    paint();
  }

  async function open(body: Body) {
    const id = ++ticket;
    detach();
    stream = new Stream(body);
    keys.enable();
    retry.hidden = true;
    status.textContent = "Preparing the column…";
    status.title = "";
    missed = 0;
    paint();
    alarm = window.setTimeout(() => fail(id, "Audio startup timed out"), 30000);
    try {
      const ctx = audio = new AudioContext({ sampleRate: rate, latencyHint: "interactive" });
      ctx.onstatechange = () => {
        if (available && ctx.state !== "running") fail(id, ctx.state, true);
      };
      // A slow connection to the room bank mustn't disable instrument play.
      const [, bytes, paths] = await Promise.all([ctx.resume(), fetchBytes(solver),
        fetchBytes(hall, 5500).catch(() => undefined), ctx.audioWorklet.addModule(receiver)]);
      if (ticket !== id) return;
      if (ctx.sampleRate !== rate || ctx.state !== "running") throw Error("Choose a 48 kHz audio output.");
      const column = worker = new Worker(new URL("./column.worker.ts", import.meta.url), { type: "module" });
      const { port1, port2 } = new MessageChannel();
      column.onerror = e => fail(id, e.message || "Could not load the wind solver worker. Reload the studio or retry.");
      column.onmessage = ({ data }) => {
        if (ticket !== id) return;
        if (data.error) { fail(id, data.error); return; }
        if (!data.ready) return;
        try {
          const direct = data.module !== undefined;
          const channels = data.stereo ? 2 : 1;
          const node = worklet = new AudioWorkletNode(ctx, "folded-receiver", {
            numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [channels],
            processorOptions: { chart: clock.keys, body, module: data.module,
              stereo: data.stereo, paths: data.paths, pascals: versions[body].pascals },
          });
          node.onprocessorerror = () => fail(id, "Could not run the receiver.");
          node.port.onmessage = ({ data: message }) => {
            if (message.saved && id === capture) {
              save(message.saved, message.count, channels);
              if (id === ticket) capturing(false);
              return;
            }
            if (ticket !== id || !stream) return;
            if (message.ready) {
              if (ctx.state !== "running") { fail(id, ctx.state, true); return; }
              clearTimeout(alarm);
              stream.prepare(data.idle, data.stereo);
              available = true;
              record.disabled = false;
              status.textContent = "Play a key · F2–G4";
              status.title = (direct ? "Audio thread" : "Buffered worker") + " · " + data.ms.toFixed(2) + " ms per 128 frames in warm-up";
              keys.resume();
              paint();
              return;
            }
            const block = message as Received;
            stream.append(block);
            if (block.misses !== missed) {
              missed = block.misses;
              status.textContent = "Audio caught up · " + missed + (missed === 1 ? " gap" : " gaps");
            }
            node.port.postMessage({ back: block.data }, [block.data.buffer]);
            paint();
          };
          if (direct) { port1.close(); column.terminate(); worker = undefined; }
          else node.port.postMessage({ link: port1 }, [port1]);
          node.connect(ctx.destination);
        } catch (e) { fail(id, e); }
      };
      column.postMessage({ bytes, paths, chart: clock.keys, body, link: port2 }, paths ? [bytes, paths, port2] : [bytes, port2]);
    } catch (e) { fail(id, e); }
  }

  retry.onclick = () => { if (stream) void open(stream.body); };
  return { open, close, get stream() { return stream; } };
}
