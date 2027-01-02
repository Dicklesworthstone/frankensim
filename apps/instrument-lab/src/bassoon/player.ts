import { clamp, duration, Packets, rate, type Body, type Room, versions } from "./data";

export type Selection = { version: Body; room: Room };
type Loop = [number, number];

// Sources follow one audio clock. Page edges, a repeat and the start
// of the next passage are scheduled in audio time, never in a paint.
// Loading a comparison first leaves the current performance running.
export class Player {
  selection: Selection = { version: "maple", room: "seat" };
  speed = 1;
  loop?: Loop;
  waiting = false;
  running = false;
  private context?: AudioContext;
  private decoder?: OfflineAudioContext;
  private audio = new Packets(10, async bytes => {
    this.decoder ??= new OfflineAudioContext(2, 1, rate);
    const b = await this.decoder.decodeAudioData(bytes);
    if (b.length !== versions.maple.page * rate || b.numberOfChannels !== 2)
      throw new Error("Incomplete room recording");
    return b;
  });
  private nodes = new Set<AudioBufferSourceNode>();
  private origin = 0;
  private began = 0;
  private next = 0;
  private until = 0;
  private change = 0;
  private run = 0;
  private timer?: number;
  constructor(private update: () => void, private warn: (message: string) => void) {}
  get take() { return versions[this.selection.version]; }
  private get now() { return this.context?.currentTime ?? 0; }
  get playing() { return this.running || this.waiting; }
  get time() {
    if (!this.running) return this.origin;
    const offset = Math.min(this.until, this.now) - this.began;
    const t = this.origin + Math.max(0, offset) * this.speed;
    if (!this.loop || t < this.loop[1]) return Math.min(t, duration);
    return this.loop[0] + (t - this.loop[1]) % (this.loop[1] - this.loop[0]);
  }
  private page(t: number, s = this.selection) {
    const take = versions[s.version];
    return take.listen[s.room].blocks[Math.floor(t / take.page)];
  }
  // Actual pressure history at the selected pair of ears, in Pa.
  ear(sample: number, channel: number) {
    if (sample < 0 || sample >= duration * rate) return 0;
    const b = this.audio.peek(this.page(sample / rate));
    if (!b) return NaN;
    return b.getChannelData(channel)[sample % b.length]! * this.take.pascals;
  }
  async prepare(t: number, s = this.selection) {
    const key = this.page(Math.min(duration - 1 / rate, t), s);
    if (key) await this.audio.get(key);
  }
  // One centred Hann window plus the three-second history. Seeking to
  // a page boundary must populate the previous ear block too.
  async spectrum(t: number) {
    const selection = this.selection;
    await Promise.all([Math.max(0, t - 3.1), t, t + 2048 / rate]
      .map(at => this.prepare(at, selection)));
  }
  private stopClock(t: number) {
    this.run++;
    clearTimeout(this.timer);
    this.origin = clamp(t, 0, duration);
    this.running = this.waiting = false;
    for (const node of this.nodes) {
      node.stop();
      node.disconnect();
    }
    this.nodes.clear();
    this.update();
  }
  pause() {
    this.change++;
    this.stopClock(this.time);
  }
  async play() {
    if (this.playing) return;
    const token = ++this.run;
    if (this.origin >= duration) this.origin = 0;
    if (this.loop && (this.origin >= this.loop[1] || this.origin < this.loop[0])) this.origin = this.loop[0];
    this.waiting = true;
    this.update();
    try {
      this.context ??= new AudioContext({ sampleRate: rate, latencyHint: "playback" });
      await Promise.all([this.context.resume(), this.prepare(this.origin)]);
      if (this.run !== token) return;
      this.running = true;
      this.waiting = false;
      this.began = this.until = this.now + 0.025;
      this.next = this.origin;
      this.update();
      await this.schedule(token);
    } catch (error) {
      if (token !== this.run) return;
      console.error(error);
      this.pause();
      this.warn("Couldn’t play that passage. Press Play to retry.");
    }
  }
  // At most three packet lengths ahead. The node set also bounds
  // memory when closely looping an individual key stroke.
  private async schedule(token: number) {
    while (token === this.run && this.nodes.size < 12 && this.until - this.now < 10 / this.speed) {
      if (this.next >= duration) {
        if (this.now >= this.until) {
          this.stopClock(duration);
          return;
        }
        break;
      }
      const slot = this.page(this.next)!;
      const buffer = this.audio.peek(slot) ?? await this.audio.get(slot);
      if (this.run !== token) return;
      if (this.now > this.until + 0.01) {
        // No missing notes on a slow connection. Freeze the time at
        // the last scheduled sample while preparing a new queue.
        this.stopClock(this.next);
        await this.play();
        return;
      }
      const ctx = this.context!, source = ctx.createBufferSource();
      source.buffer = buffer;
      source.playbackRate.value = this.speed;
      source.connect(ctx.destination);
      this.nodes.add(source);
      source.onended = () => {
        this.nodes.delete(source);
        source.disconnect();
      };
      const offset = this.next % this.take.page;
      const end = Math.min(this.loop?.[1] ?? duration, this.next - offset + this.take.page);
      const length = end - this.next;
      source.start(this.until, offset, length);
      this.until += length / this.speed;
      this.next = this.loop && end >= this.loop[1] ? this.loop[0] : end;
    }
    if (token === this.run) this.timer = window.setTimeout(() => {
      this.schedule(token).catch(error => {
        if (token !== this.run) return;
        console.error(error);
        this.pause();
        this.warn("Couldn’t load the next passage. Press Play to retry.");
      });
    }, 50);
  }
  seek(t: number) {
    const keep = this.playing;
    if (this.loop && (t < this.loop[0] || t >= this.loop[1])) this.loop = undefined;
    this.stopClock(t);
    if (keep && t < duration) void this.play();
  }
  tempo(speed: number) {
    const keep = this.playing;
    this.stopClock(this.time);
    this.speed = speed;
    if (keep) void this.play();
    this.update();
  }
  repeat(loop?: Loop) {
    const t = this.time;
    this.loop = loop;
    this.seek(loop && (t < loop[0] || t >= loop[1]) ? loop[0] : t);
  }
  async select(s: Selection) {
    const id = ++this.change;
    if (this.selection.version === s.version && this.selection.room === s.room) return;
    try {
      // A request may cross the page boundary while the file travels.
      for (let i = 0; i < 3; i++) {
        await this.prepare(this.time, s);
        if (id !== this.change) return;
        if (this.audio.peek(this.page(this.time, s))) break;
      }
      const t = this.time, keep = this.playing;
      this.stopClock(t);
      this.selection = s;
      this.update();
      if (keep) void this.play();
    } catch (error) {
      if (id !== this.change) return;
      console.error(error);
      this.warn("Couldn’t load that comparison. Try again.");
    }
  }
  dispose() {
    this.pause();
    void this.context?.close();
  }
}
