import { createLiveAudioContext, createLiveSink, loadWorkletModule } from "../live/liveAudio.ts";
import { createRingSink, mayShare } from "../live/ringSink.ts";
import { RATE } from "./solver.ts";
import { LIVE_SCALE_PA, liveCard } from "./perform.ts";
import { Memory } from "./monitor.ts";
import { bytes, read, type Metal, type Program, type Seat } from "./take.ts";
import type { Clock, Input, Reply } from "./airWorker.ts";
import type { Command } from "./improvise.ts";
import receivers from "./ears.worklet.js?worker&url";
import workerURL from "./airWorker.ts?worker&url";

// A revalidated worker script can arrive as a bare 304 in WebKit,
// without the page's isolation headers. Give each launch its own URL.
let instance = 0;
function startWorker() {
  const source = new URL(workerURL, document.baseURI);
  source.searchParams.set("voice", String(++instance));
  return new Worker(source, { type: "module" });
}

type Hooks = { changed(): void; ready(): void; fail(message: string): void };
type Room = { response: ConvolverNode; out: GainNode };

export class Session {
  readonly context = createLiveAudioContext();
  readonly inlet = this.context.createGain();
  readonly worker = startWorker();
  readonly program: Program;
  readonly metal: Metal;
  readonly actions: Hooks;
  readonly shared = mayShare();
  ready = false;
  memory?: Memory;
  clock?: Clock;
  awake = false;
  private stopped = false;
  private room?: Room;
  private generation = 0;
  private receivers?: AudioWorkletNode;
  private sink?: { dispose(): void };

  constructor(program: Program, metal: Metal, seat: Seat, actions: Hooks) {
    this.program = program; this.metal = metal; this.actions = actions;
    this.worker.onerror = event => this.fail(event.message || "The solver could not start");
    this.worker.onmessageerror = () => this.fail("Lost contact with the solver");
    this.worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (this.stopped) return;
      if ("error" in data) { this.fail(data.error); return; }
      if ("ready" in data) {
        this.memory = new Memory(metal, data.ready);
        return;
      }
      const memory = this.memory!;
      if ("packet" in data) {
        memory.receive(data.packet);
        return;
      }
      if ("clock" in data) {
        this.clock = data.clock;
        memory.offset = data.clock.frame - data.clock.sample;
        if (!this.awake) this.receivers?.port.postMessage(true);
        this.awake = true;
      }
      if ("rest" in data) {
        this.awake = false;
        this.receivers?.port.postMessage(false);
        if (!this.ready) {
          this.ready = true;
          actions.ready();
        }
      }
      actions.changed();
    };
    this.context.onstatechange = () => {
      if (this.ready && this.context.state !== "running") this.fail("Audio was interrupted");
    };
    void this.open(seat).catch(e => this.fail(e));
  }

  private send(input: Input, ports: Transferable[] = []) {
    if (!this.stopped) this.worker.postMessage(input, ports);
  }
  private fail(e: unknown) {
    if (this.stopped) return;
    this.close();
    this.actions.fail(e instanceof Error ? e.message : String(e));
  }
  private async open(seat: Seat) {
    const { context: ctx, inlet, program: { book, horn } } = this;
    if (ctx.sampleRate !== RATE || !ctx.audioWorklet) throw Error("Live playing needs Web Audio at 48 kHz on a secure page");
    const output = loadWorkletModule(ctx, receivers).then(() => {
      if (this.stopped) return;
      const node = this.receivers = new AudioWorkletNode(ctx, "fs-receivers", {
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2],
        processorOptions: { pa: LIVE_SCALE_PA },
      });
      node.onprocessorerror = () => this.fail("Live audio output failed");
      node.port.onmessage = e => this.memory?.listen(e.data.start, e.data.ears);
      node.connect(ctx.destination);
    });
    const sink = (this.shared ? createRingSink(ctx, inlet, 2) : createLiveSink(ctx, { channels: 2, destination: inlet }))
      .then(s => {
        if (this.stopped) s.dispose(); else this.sink = s;
        return s;
      });
    const [module, card, audio, response] = await Promise.all([
      bytes(book.engine).then(data => WebAssembly.compile(data)), read(book.takes[this.metal].card),
      sink, bytes(book.responses[seat]), ctx.resume(), output,
    ]);
    if (this.stopped) return;
    if (ctx.state !== "running") throw Error("Tap to enable sound");
    this.connect(response);
    const port = "memory" in audio ? audio.memory : audio.createProducerPort();
    const setup = { module, card: liveCard(card, 1), load: horn.metals.brass.load, scale: LIVE_SCALE_PA, sink: port };
    this.send({ setup }, port instanceof MessagePort ? [port] : []);
  }

  private connect(data: ArrayBuffer) {
    // True stereo convolution. Inputs are the two sources, never a
    // stereo recording. Planes are bell L, bell R, intake L, intake R.
    const ctx = this.context, samples = new Float32Array(data), size = samples.length / 4;
    const buffer = ctx.createBuffer(4, size, RATE);
    for (let path = 0; path < 4; path++) buffer.copyToChannel(samples.subarray(path * size, (path + 1) * size), path);
    const response = new ConvolverNode(ctx, { buffer, disableNormalization: true });
    const out = ctx.createGain(), previous = this.room;
    if (previous) {
      const t = ctx.currentTime;
      out.gain.setValueAtTime(0, t).linearRampToValueAtTime(1, t + .035);
      previous.out.gain.cancelScheduledValues(t);
      previous.out.gain.setValueAtTime(previous.out.gain.value, t).linearRampToValueAtTime(0, t + .035);
      window.setTimeout(() => {
        previous.out.disconnect(); previous.response.disconnect();
        if (!this.stopped) this.inlet.disconnect(previous.response);
      }, 140);
    }
    this.inlet.connect(response).connect(out).connect(this.receivers!);
    this.room = { response, out };
  }
  async listen(seat: Seat) {
    const id = ++this.generation;
    let data;
    try { data = await bytes(this.program.book.responses[seat]); }
    catch (e) {
      if (id !== this.generation || this.stopped) return false;
      throw e;
    }
    if (id !== this.generation || this.stopped) return false;
    this.connect(data);
    return true;
  }
  command(cmd: Command, stamp?: number) {
    if (!this.ready || this.stopped) return;
    const delta = stamp ? Math.min(.04, Math.max(0, (performance.now() - stamp) * .001)) : 0;
    const time = this.context.currentTime - delta;
    this.send({ command: cmd, time });
  }
  get sample() {
    if (!this.memory) return 0;
    if (!this.clock || !this.awake) return this.memory.last;
    const ctx = this.context;
    const latency = (ctx.baseLatency || 0) + (ctx.outputLatency || 0);
    const now = Math.round((ctx.currentTime - latency) * RATE) - this.memory.offset;
    return Math.min(this.memory.last, Math.max(this.memory.first, now));
  }
  close() {
    this.ready = false;
    this.stopped = true;
    this.context.onstatechange = null;
    this.worker.terminate();
    this.sink?.dispose();
    this.receivers?.port.close(); this.receivers?.disconnect();
    this.inlet.disconnect();
    if (this.context.state !== "closed") void this.context.close().catch(() => {});
  }
}
