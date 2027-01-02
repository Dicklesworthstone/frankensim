// One sample clock. Drawing a new view, compiling a shader and requesting
// better probe resolution never break the scheduled chain of sound.
import { bytes, type Book, type Metal, type Seat, type Trace } from "./take.ts";
import { RATE } from "./solver.ts";
import { clamp } from "./positions.ts";

type Span = { start: number; end: number };
type Playing = { node: AudioBufferSourceNode; when: number; until: number; first: number; last: number };
const RAMP = .006;

export class Transport {
  readonly book: Book;
  readonly length: number;
  readonly step: number;
  metal: Metal = "brass";
  seat: Seat = "stalls";
  speed = 1;
  playing = false;
  loop?: Span;
  private cursor = 0;
  private origin = 0;
  private next = 0;
  private until = 0;
  private run = 0;
  private switchID = 0;
  private scheduling = false;
  private timer = 0;
  private speaker?: AudioContext;
  private bus?: GainNode;
  private chain: Playing[] = [];
  private readonly decoder = new OfflineAudioContext(2, 128, RATE);
  private readonly buffers = new Map<string, AudioBuffer>();
  private readonly waiting = new Map<string, Promise<AudioBuffer>>();
  private readonly update: () => void;
  private readonly problem: (m: string) => void;

  constructor(book: Book, update: () => void, problem: (m: string) => void) {
    this.book = book;
    this.length = book.samples / RATE;
    this.step = book.block;
    this.update = update;
    this.problem = problem;
  }

  private file(i: number, metal = this.metal, seat = this.seat) {
    return this.book.takes[metal].audio[seat].files[i];
  }

  private async fetch(i: number, metal = this.metal, seat = this.seat) {
    const file = this.file(i, metal, seat);
    if (!file) throw Error("Recording outside the performance");
    const known = this.buffers.get(file);
    if (known) {
      this.buffers.delete(file);
      this.buffers.set(file, known);
      return known;
    }
    let request = this.waiting.get(file);
    if (!request) {
      request = bytes(file).then(b => this.decoder.decodeAudioData(b)).then(sample => {
        const count = Math.min(this.step * RATE, this.book.samples - i * this.step * RATE);
        if (sample.length !== count || sample.numberOfChannels !== 2 || sample.sampleRate !== RATE) {
          throw Error("Browser decoded the wrong number of samples");
        }
        this.buffers.set(file, sample);
        if (this.buffers.size > 18) this.buffers.delete(this.buffers.keys().next().value!);
        this.update();
        return sample;
      }).finally(() => { this.waiting.delete(file); });
      this.waiting.set(file, request);
    }
    return request;
  }

  private index(time: number) {
    return Math.floor(clamp(Math.round(time * RATE), 0, this.book.samples - 1) / (this.step * RATE));
  }

  // Only prefetch music immediately around the cursor. A visitor who
  // looks at the bell need not download five minutes at eight microphones.
  prepare(time = this.time) {
    const i = this.index(time);
    void this.fetch(i).catch(e => this.problem(e.message));
    if (this.file(i + 1)) void this.fetch(i + 1).catch(() => {});
    if (i && time - i * this.step < .2) void this.fetch(i - 1).catch(() => {});
  }

  // Use the original stereo PCM even when the playback device runs at
  // another rate. Changing the speed of transport cannot change a plot.
  trailing(time: number, seconds: number, ear: number) {
    const end = Math.round(time * RATE), start = end - Math.round(seconds * RATE) + 1;
    for (let i = this.index(start / RATE); i <= this.index(end / RATE); i++) {
      if (!this.buffers.has(this.file(i)!)) {
        void this.fetch(i).catch(e => this.problem(e.message));
        return;
      }
    }
    return this.microphone((start + Math.floor((end - start + 1) / 2)) / RATE, seconds, ear);
  }

  microphone(time: number, seconds: number, ear = 0): Trace | undefined {
    const n = Math.round(RATE * seconds), start = Math.round(time * RATE) - (n >> 1);
    const values = new Float32Array(n);
    let found = false;
    for (let i = this.index(start / RATE); i <= this.index((start + n) / RATE); i++) {
      const audio = this.buffers.get(this.file(i) ?? "");
      if (!audio) continue;
      const a = i * this.step * RATE;
      const x = audio.getChannelData(ear);
      for (let j = Math.max(0, a - start); j < Math.min(n, a + x.length - start); j++) {
        values[j] = x[start + j - a]! * this.book.pascals * (32768 / 32767);
        found = true;
      }
    }
    return found ? { start: start / RATE, rate: RATE, values } : undefined;
  }

  get time() {
    if (this.playing && this.silent) {
      const t = this.cursor + this.speed * (performance.now() - this.origin) * .001;
      const loop = this.loop;
      if (loop && t >= loop.end) return loop.start + (t - loop.start) % (loop.end - loop.start);
      return Math.min(this.length, t);
    }
    const ctx = this.speaker;
    if (!ctx || !this.playing || !this.chain.length) return this.cursor;
    const now = ctx.currentTime;
    let index = 0;
    while (index + 1 < this.chain.length && this.chain[index + 1]!.when <= now) index++;
    const part = this.chain[index]!;
    return clamp(part.first + (now - part.when) * this.speed, part.first, part.last);
  }

  get buffering() {
    return this.playing && !this.silent && (!this.chain.length || (this.speaker?.currentTime ?? 0) > this.until);
  }

  get silent() { return this.speed < .25; }

  private clear() {
    window.clearInterval(this.timer);
    this.run++;
    this.scheduling = false;
    const now = this.speaker?.currentTime ?? 0;
    if (this.bus) {
      this.bus.gain.cancelScheduledValues(now);
      this.bus.gain.setValueAtTime(this.bus.gain.value, now);
      this.bus.gain.linearRampToValueAtTime(0, now + RAMP);
      const old = this.bus;
      window.setTimeout(() => old.disconnect(), 100);
      this.bus = undefined;
    }
    for (const { node } of this.chain) node.stop(now + RAMP);
    this.until = 0;
    this.chain = [];
  }

  private async fill() {
    if (this.scheduling || !this.playing || !this.speaker || !this.bus) return;
    const generation = this.run, ctx = this.speaker, bus = this.bus;
    this.scheduling = true;
    try {
      const end = this.loop?.end ?? this.length;
      while (this.chain.length > 1 && this.chain[1]!.when <= ctx.currentTime) this.chain.shift();
      // Even at high playback rates this leaves several seconds of sound
      // queued while a device is busy. A very short loop is bounded too.
      while (this.until < ctx.currentTime + 5 && this.chain.length < 24) {
        if (this.next >= end - .5 / RATE) {
          if (this.loop) this.next = this.loop.start;
          else {
            if (ctx.currentTime >= this.until) {
              this.pause();
              this.cursor = this.length;
              this.update();
            }
            break;
          }
        }
        const i = this.index(this.next);
        const buffer = await this.fetch(i);
        if (generation !== this.run) return;
        const node = ctx.createBufferSource();
        node.buffer = buffer;
        node.playbackRate.value = this.speed;
        node.connect(bus);
        const first = this.next, last = Math.min(end, (i + 1) * this.step);
        const when = this.until > ctx.currentTime ? this.until : ctx.currentTime + .015;
        const until = when + (last - first) / this.speed;
        node.start(when, first - i * this.step);
        node.stop(until);
        node.onended = () => node.disconnect();
        this.chain.push({ node, first, last, when, until });
        this.until = until;
        this.next = last;
      }
    } catch (e) {
      if (generation === this.run) {
        this.pause();
        this.problem("Could not play this passage. " + String(e));
      }
    } finally {
      if (generation === this.run) this.scheduling = false;
    }
  }

  private start(at: number) {
    this.clear();
    this.cursor = this.next = at;
    this.playing = true;
    if (this.silent) {
      this.origin = performance.now();
      this.timer = window.setInterval(() => { if (this.time >= this.length) this.pause(); }, 60);
      this.update();
      return;
    }
    const ctx = this.speaker!;
    const bus = this.bus = ctx.createGain();
    bus.connect(ctx.destination);
    bus.gain.setValueAtTime(0, ctx.currentTime);
    bus.gain.linearRampToValueAtTime(1, ctx.currentTime + .015 + RAMP);
    void this.fill();
    this.timer = window.setInterval(() => void this.fill(), 120);
    this.update();
  }

  play() {
    if (this.playing) return;
    try {
      const ctx = this.speaker ??= new AudioContext({ latencyHint: "interactive" });
      void ctx.resume().catch(e => { this.pause(); this.problem(String(e)); });
      const end = this.loop?.end ?? this.length;
      this.start(this.cursor >= end - .5 / RATE ? this.loop?.start ?? 0 : this.cursor);
    } catch (e) { this.problem(String(e)); }
  }

  pause() {
    this.cursor = this.time;
    this.playing = false;
    this.clear();
    this.update();
  }

  seek(time: number, respectLoop = false) {
    if (this.loop && !respectLoop && (time < this.loop.start || time >= this.loop.end)) this.loop = undefined;
    const t = clamp(Math.round(time * RATE) / RATE, this.loop?.start ?? 0, this.loop?.end ?? this.length);
    if (this.playing) this.start(t);
    else { this.cursor = t; this.update(); }
  }

  repeat(span?: Span) {
    const t = this.time;
    this.loop = span;
    this.seek(span && (t < span.start || t >= span.end) ? span.start : t, true);
  }

  pace(speed: number) {
    const t = this.time;
    this.speed = speed;
    this.seek(t, true);
  }

  cancelChoice() { this.switchID++; }

  async choose(metal: Metal, seat: Seat) {
    const serial = ++this.switchID;
    if (this.metal === metal && this.seat === seat) return;
    try {
      // Keep the old take playing until the replacement at this point
      // has decoded. Re-read the cursor: a bar may have passed meanwhile.
      const at = this.index(this.time);
      await this.fetch(at, metal, seat);
      if (serial !== this.switchID) return;
      const now = this.index(this.time);
      if (now !== at) await this.fetch(now, metal, seat);
      if (serial !== this.switchID) return;
      const t = this.time;
      this.metal = metal;
      this.seat = seat;
      this.seek(t, true);
      this.prepare(t);
    } catch (e) {
      if (serial === this.switchID) this.problem("Seat or instrument unavailable. " + String(e));
    }
  }
}
