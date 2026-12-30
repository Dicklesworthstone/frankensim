import Decoder from "./flacWorker.ts?worker&inline";
import type { Heard } from "./flacWorker.ts";

// Play a recording while it is still arriving.
//
// decodeAudioData wants the complete file, so a four-minute FLAC kept a phone
// silent for twenty seconds after the visitor pressed play. FLAC decodes frame
// by frame. arrivingFlac() returns an AudioBuffer of the full length once its
// first seconds are known and goes on filling it. voice() plays such a buffer.
// Every sample is the file's own: no crossfade and no resampling.

type Arrival = { known: number; done: boolean; whole: Promise<void>; more: Set<() => void> };
const arrivals = new WeakMap<AudioBuffer, Arrival>();

/** Resolves once the first `lead` seconds can be played. A recording that is
 * damaged, cut short or not the expected one rejects here or in whole(). */
export function arrivingFlac(file: Response, sha256: string, lead = 3): Promise<AudioBuffer> {
  return new Promise((ready, unready) => {
    const decoder = new Decoder();
    let buffer: AudioBuffer | undefined;
    const arrival: Arrival = { known: 0, done: false, more: new Set(), whole: Promise.resolve() };
    const tell = () => { for (const check of [...arrival.more]) check(); };
    arrival.whole = new Promise<void>((resolve, reject) => {
      decoder.onerror = () => reject(Error("The recording could not be decoded"));
      decoder.onmessage = ({ data }: MessageEvent<Heard>) => {
        if (data.error) return reject(Error(data.error));
        if (data.digest) {
          if (data.digest !== sha256) return reject(Error("Mismatched recording"));
          arrival.done = true;
          ready(buffer!);
          tell();
          return resolve();
        }
        if (!buffer) {
          buffer = new AudioBuffer({
            length: data.length, numberOfChannels: data.blocks[0]!.length, sampleRate: data.rate,
          });
          arrivals.set(buffer, arrival);
        }
        for (const block of data.blocks) {
          block.forEach((plane, channel) => buffer!.copyToChannel(plane, channel, arrival.known));
          arrival.known += block[0]!.length;
        }
        if (arrival.known >= Math.min(data.length, lead * data.rate)) ready(buffer);
        tell();
      };
      void (async () => {
        const stream = file.body!.getReader();
        for (;;) {
          const { value, done } = await stream.read();
          decoder.postMessage(done ? null : value);
          if (done) return;
        }
      })().catch(reject);
    });
    arrival.whole.catch(unready).finally(() => decoder.terminate());
  });
}

/** Settles when the last sample is there and the file's digest was right.
 * Undefined for a buffer that did not come from arrivingFlac(). */
export const whole = (buffer: AudioBuffer) => arrivals.get(buffer)?.whole;

/** How many samples per channel have arrived. */
export const known = (buffer: AudioBuffer) => arrivals.get(buffer)?.known ?? buffer.length;
/** Whether everything before this second has arrived. */
export function here(buffer: AudioBuffer, seconds: number) {
  const arrival = arrivals.get(buffer);
  return !arrival || arrival.done || arrival.known >= seconds * buffer.sampleRate;
}
/** Undefined if here(), else a promise of it. Infinity asks for the whole
 * recording. */
export function arrived(buffer: AudioBuffer, seconds: number): Promise<void> | undefined {
  if (here(buffer, seconds)) return;
  const arrival = arrivals.get(buffer)!;
  return new Promise((resolve, reject) => {
    const check = () => {
      if (!here(buffer, seconds)) return;
      arrival.more.delete(check);
      resolve();
    };
    arrival.more.add(check);
    arrival.whole.catch(reject);
  });
}

/** What the studios use of an AudioBufferSourceNode. */
export type Voice = Pick<AudioBufferSourceNode, "loop" | "loopStart" | "loopEnd" | "onended"> & {
  playbackRate: { value: number };
  connect(to: AudioNode): unknown;
  disconnect(): void;
  start(when?: number, offset?: number, duration?: number): void;
  stop(when?: number): void;
};
/** A one-shot source. A complete recording gets the browser's own node. One
 * that is still arriving can be started anywhere, looped or slowed. Until it
 * has what it needs, the context waits: its clock stands still, and so does
 * every picture that follows the clock. */
export function voice(context: AudioContext, buffer: AudioBuffer): Voice {
  const arrival = arrivals.get(buffer);
  if (arrival && !arrival.done) return new ArrivingVoice(context, buffer, arrival);
  const node = context.createBufferSource();
  node.buffer = buffer;
  return node;
}

// A 1/128 s tick is exactly representable and spans 375 samples at 48 kHz.
// WebKit can interpolate even a whole-frame start that is not.
const tick = 1 / 128, piece = 5, reserve = 3;
/** The next moment for which any source can still be scheduled exactly. Stop
 * one source and start another there to join them without a gap. */
export const soon = (context: AudioContext) => Math.ceil((context.currentTime + .02) / tick) * tick;

// How many voices keep a context's clock standing still, or are just starting
// it again.
const holds = new WeakMap<AudioContext, number>();
const hold = (context: AudioContext, more: number) => holds.set(context, (holds.get(context) ?? 0) + more);
/** Whether a voice stopped the clock itself to wait for its recording. A
 * context that is not running and not held was interrupted, by a call say. */
export const held = (context: AudioContext) => !!holds.get(context);

/** Joins the pieces that have arrived on one audio clock, then hands the rest
 * to the browser's own node. A loop needs all its bars before it starts, any
 * other speed the whole recording. */
class ArrivingVoice implements Voice {
  loop = false;
  loopStart = 0;
  loopEnd = 0;
  playbackRate = { value: 1 };
  onended: AudioBufferSourceNode["onended"] = null;
  private readonly context: AudioContext;
  private readonly buffer: AudioBuffer;
  private readonly arrival: Arrival;
  private readonly nodes = new Set<AudioBufferSourceNode>();
  private to: AudioNode | undefined;
  /** The next piece begins with this frame at this time. */
  private frame = 0;
  private when = 0;
  private end = 0;
  private timer = 0;
  private waiting = false;
  private over = false;
  constructor(context: AudioContext, buffer: AudioBuffer, arrival: Arrival) {
    this.context = context;
    this.buffer = buffer;
    this.arrival = arrival;
  }
  connect(to: AudioNode) { this.to = to; }
  disconnect() {
    this.finish();
    for (const node of this.nodes) node.disconnect();
  }
  start(when = 0, offset = 0, duration = Infinity) {
    const { buffer, context } = this, rate = buffer.sampleRate;
    this.when = when > context.currentTime ? Math.ceil(when / tick) * tick : soon(context);
    this.frame = Math.min(buffer.length, Math.round(offset * rate));
    this.end = Math.min(this.buffer.length, this.frame + Math.round(duration * rate));
    this.arrival.more.add(this.pump);
    this.timer = window.setInterval(this.pump, 250);
    this.pump();
  }
  stop(when = 0) {
    this.finish();
    for (const node of this.nodes) node.stop(when);
    if (!this.nodes.size) queueMicrotask(() => this.ended());
  }
  private ended() { this.onended?.call(this as unknown as AudioBufferSourceNode, new Event("ended")); }
  /** A copy of `count` frames from `base` on. A native node can keep the
   * samples it was given, so it never sees a recording with a gap. */
  private cut(base: number, count: number) {
    const { buffer } = this, part = this.context.createBuffer(buffer.numberOfChannels, count, buffer.sampleRate);
    for (let c = 0; c < buffer.numberOfChannels; c++) buffer.copyFromChannel(part.getChannelData(c), c, base);
    return part;
  }
  /** Schedules the next `count` frames. The buffer begins with frame `base`. */
  private play(buffer: AudioBuffer, base: number, count: number) {
    const node = this.context.createBufferSource(), offset = (this.frame - base) / buffer.sampleRate;
    node.buffer = buffer;
    node.connect(this.to!);
    this.nodes.add(node);
    node.onended = () => {
      node.disconnect();
      this.nodes.delete(node);
      if (this.over && !this.nodes.size) this.ended();
    };
    node.playbackRate.value = this.playbackRate.value;
    if (this.loop) {
      const lead = base / buffer.sampleRate;
      Object.assign(node, { loop: true, loopStart: this.loopStart - lead, loopEnd: this.loopEnd - lead });
      node.start(this.when, offset);
    } else node.start(this.when, offset, count / buffer.sampleRate);
    this.frame += count;
    this.when += count / buffer.sampleRate;
  }
  private pump = () => {
    const { context, buffer, arrival } = this, rate = buffer.sampleRate, now = context.currentTime;
    const known = Math.min(this.end, arrival.known), speed = this.playbackRate.value;
    const joins = !this.loop && speed === 1, bars = Math.ceil(this.loopEnd * rate) + 1;
    const needs = this.loop ? Math.max(this.frame, bars) : joins ? this.frame + reserve * rate : Infinity;
    const lacks = !arrival.done && known < Math.min(this.end, needs);
    if (lacks && !joins && !this.waiting) this.wait();
    if (lacks && this.waiting) return;
    if (this.when < now) {
      // The clock can run on for a moment before it stands still. Stay with it.
      const late = soon(context) - this.when;
      this.frame = Math.min(this.end, this.frame + Math.round(late * rate * speed));
      this.when += late;
    }
    if (arrival.done && this.frame < this.end) this.play(buffer, 0, this.end - this.frame);
    else if (this.loop && this.frame < this.end) {
      const base = Math.min(this.frame, Math.floor(this.loopStart * rate));
      this.play(this.cut(base, Math.min(this.end, needs) - base), base, this.end - this.frame);
    }
    // Two pieces ahead cover a timer that a hidden page slows to one second.
    while (this.frame < this.end && this.when < now + 2 * piece) {
      const left = known - this.frame, tail = known === this.end && left <= piece * rate;
      const count = tail ? left : Math.min(piece * rate, Math.floor(left * 128 / rate) * rate / 128);
      if (!count || (!tail && count < rate / 2)) break;
      this.play(this.cut(this.frame, count), this.frame, count);
    }
    if (this.frame === this.end) {
      this.finish();
      if (!this.nodes.size) queueMicrotask(() => this.ended());
    } else if (this.waiting) this.go();
    else if (this.when < now + .4) this.wait();
  };
  private wait() {
    this.waiting = true;
    hold(this.context, 1);
    void this.context.suspend();
  }
  private go() {
    this.waiting = false;
    // The clock stands still until resume() has settled.
    const free = () => { hold(this.context, -1); };
    this.context.resume().then(free, free);
  }
  /** Nothing more to schedule. What is on the clock plays on. */
  private finish() {
    this.over = true;
    clearInterval(this.timer);
    this.arrival.more.delete(this.pump);
    if (this.waiting) this.go();
  }
}
