import { clamp, duration, fetchBytes, Packets, rate, type Body, type Room, versions } from "./data";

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
  private audio = new Packets(10, bytes => this.decode(bytes));
  private async decode(bytes: ArrayBuffer) {
    this.decoder ??= new OfflineAudioContext(2, 1, rate);
    const b = await this.decoder.decodeAudioData(bytes);
    if (b.length !== versions.maple.page * rate || b.numberOfChannels !== 2)
      throw new Error("Incomplete room recording");
    return b;
  }
  private nodes = new Set<AudioBufferSourceNode>();
  private origin = 0;
  private began = 0;
  private next = 0;
  private until = 0;
  private change = 0;
  private pending?: Selection;
  private run = 0;
  private timer?: number;
  constructor(private update: () => void, private warn: (message: string) => void) {}
  get take() { return versions[this.selection.version]; }
  get requested() { return this.pending ?? this.selection; }
  private get now() { return this.context?.currentTime ?? 0; }
  get playing() { return this.running || this.waiting; }
  get time() { return this.at(this.now); }
  private at(when: number) {
    if (!this.running) return this.origin;
    const offset = Math.min(this.until, when) - this.began;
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
  // Keep the performance at its original speed. Load one page at a
  // time outside the playback queue so an export cannot evict a loop.
  async wav(s: Selection, [from, to]: Loop, signal: AbortSignal, progress: (fraction: number) => void) {
    const first = Math.round(from * rate), end = Math.round(to * rate);
    const header = new DataView(new ArrayBuffer(44));
    const word = (i: number, value: number) => header.setUint32(i, value, true);
    const tag = (i: number, text: string) => {
      for (let j = 0; j < text.length; ++j) header.setUint8(i + j, text.charCodeAt(j));
    };
    const size = (end - first) * 4;
    tag(0, "RIFF"); word(4, 36 + size); tag(8, "WAVEfmt "); word(16, 16);
    header.setUint16(20, 1, true); header.setUint16(22, 2, true);
    word(24, rate); word(28, 4 * rate);
    header.setUint16(32, 4, true); header.setUint16(34, 16, true);
    tag(36, "data"); word(40, size);
    const parts: BlobPart[] = [header];
    for (let i = first; i < end; ) {
      const key = this.page(i / rate, s)!;
      const audio = this.audio.peek(key) ?? await this.decode(await fetchBytes(key));
      signal.throwIfAborted();
      const start = i % audio.length, count = Math.min(end - i, audio.length - start);
      const pcm = new DataView(new ArrayBuffer(4 * count));
      for (const ch of [0, 1]) {
        const samples = audio.getChannelData(ch);
        for (let j = 0; j < count; ++j)
          pcm.setInt16(4 * j + 2 * ch, Math.round(samples[start + j]! * 32768), true);
      }
      parts.push(pcm);
      i += count;
      progress((i - first) / (end - first));
    }
    return new Blob(parts, { type: "audio/wav" });
  }
  // One centred Hann window plus the three-second history. Seeking to
  // a page boundary must populate the previous ear block too.
  async spectrum(t: number) {
    const selection = this.selection;
    await Promise.all([Math.max(0, t - 3.1), t, t + 2048 / rate]
      .map(at => this.prepare(at, selection)));
  }
  private stopClock(t: number, switchAt?: number) {
    this.run++;
    clearTimeout(this.timer);
    this.origin = clamp(t, 0, duration);
    this.running = this.waiting = false;
    for (const node of this.nodes) {
      node.stop(switchAt);
      if (switchAt === undefined) node.disconnect();
    }
    this.nodes.clear();
    this.update();
  }
  pause() {
    this.change++;
    this.pending = undefined;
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
      this.startQueue(this.now + 0.025);
    } catch (error) {
      if (token !== this.run) return;
      console.error(error);
      this.pause();
      this.warn("Couldn’t play that passage. Press Play to retry.");
    }
  }
  private startQueue(when: number) {
    this.running = true;
    this.waiting = false;
    this.began = this.until = when;
    this.next = this.origin;
    this.update();
    this.fill(this.run);
  }
  private fill(token: number) {
    this.schedule(token).catch(() => {
      if (token !== this.run) return;
      // A failure fetching ahead needn't cut short a passage we
      // already have. Try again while the queued notes play.
      const left = this.until - this.now;
      if (left > 0) {
        this.timer = window.setTimeout(() => this.fill(token), Math.min(700, left * 1000));
      } else {
        this.pause();
        this.warn("Couldn’t load the next passage. Press Play to retry.");
      }
    });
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
    if (token === this.run) this.timer = window.setTimeout(() => this.fill(token), 50);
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
    this.pending = undefined;
    if (this.selection.version === s.version && this.selection.room === s.room) return;
    this.pending = s;
    try {
      // The press and the end of the download can fall on opposite
      // sides of a page, a loop boundary or a seek. Project the actual
      // cut in audio time. Never retire the old take for a stale page.
      for (let i = 0; i < 3; i++) {
        await this.prepare(this.at(this.now + 0.025), s);
        if (id !== this.change) return;
        const cut = this.running ? this.now + 0.025 : undefined;
        const t = cut === undefined ? this.time : this.at(cut);
        if (t < duration && !this.audio.peek(this.page(t, s))) continue;
        const keep = this.playing && t < duration;
        this.stopClock(t, cut);
        this.selection = s;
        if (keep && cut !== undefined) this.startQueue(cut);
        else if (keep) void this.play();
        this.update();
        return;
      }
      this.warn("The comparison couldn’t catch up. Pause to try again.");
    } catch {
      if (id !== this.change) return;
      this.warn("Couldn’t load that comparison. Try again.");
    } finally {
      if (id === this.change) this.pending = undefined;
    }
  }
  dispose() {
    this.pause();
    void this.context?.close();
  }
}
