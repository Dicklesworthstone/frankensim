// One AudioContext for the whole page (48 kHz, the rate of every offline render
// and of both live engines), created inside the first user gesture.
import {
  DEFAULT_LOOP_FADE_SAMPLES,
  buildCrossfadedLoopSlice,
  clampLoopRange,
  preservePlayheadOnSwap,
  type LoopRange,
} from "./loop_control.ts";

let context: AudioContext | null = null;

export function getContext(): AudioContext {
  if (!context) {
    const Ctor: typeof AudioContext =
      window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    context = new Ctor({ sampleRate: 48_000, latencyHint: "interactive" });
  }
  return context;
}

export async function resumeContext(): Promise<AudioContext> {
  const ctx = getContext();
  if (ctx.state !== "running") await ctx.resume();
  return ctx;
}

/** Only one offline clip plays at a time; live engines are not interrupted. */
const claims = new Set<() => void>();
export function claimPlayback(stop: () => void): void {
  for (const other of claims) if (other !== stop) other();
}
export function registerPlayer(stop: () => void): () => void {
  claims.add(stop);
  return () => { claims.delete(stop); };
}

const buffers = new Map<string, Promise<AudioBuffer>>();
export function loadBuffer(url: string): Promise<AudioBuffer> {
  let pending = buffers.get(url);
  if (!pending) {
    pending = fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((bytes) => getContext().decodeAudioData(bytes));
    pending.catch(() => buffers.delete(url));
    buffers.set(url, pending);
  }
  return pending;
}

export type PlayerState = "idle" | "loading" | "playing" | "paused";

/**
 * Plays one clip out of a comparison group. Switching clips keeps the playhead,
 * so an A/B is heard at the same instant of the same gesture. Nothing is
 * level-matched here: every clip of a group was encoded with the same gain.
 */
export class GroupPlayer {
  private source: AudioBufferSourceNode | null = null;
  private gain: GainNode | null = null;
  private startedAt = 0;
  private offset = 0;
  private token = 0;
  private raf = 0;
  private disposed = false;
  private readonly unregister: () => void;
  state: PlayerState = "idle";
  loop = false;
  loopRange: LoopRange | null = null;
  extraGainDb = 0;
  current: string;
  duration = 0;
  private activeLoopOffset = 0;
  private activeLoopSpan = 0;
  onState: (state: PlayerState) => void = () => {};
  onTime: (seconds: number, duration: number) => void = () => {};

  constructor(private readonly urls: Record<string, string>, first: string) {
    this.current = first;
    this.unregister = registerPlayer(this.stopHandle);
  }

  private readonly stopHandle = (): void => this.pause();

  /** A replaced comparison must release its playback claim and pending callbacks. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unregister();
    this.onState = () => {};
    this.onTime = () => {};
    this.pause();
  }

  get time(): number {
    if (this.state !== "playing") return this.offset;
    const elapsed = getContext().currentTime - this.startedAt;
    if (this.loop && this.activeLoopSpan > 0) {
      const rel = (this.offset - this.activeLoopOffset) + elapsed;
      const wrapped = ((rel % this.activeLoopSpan) + this.activeLoopSpan) % this.activeLoopSpan;
      return this.activeLoopOffset + wrapped;
    }
    const t = this.offset + elapsed;
    return this.loop && this.duration > 0 ? t % this.duration : Math.min(t, this.duration);
  }

  private setState(state: PlayerState): void {
    this.state = state;
    this.onState(state);
  }

  async play(from?: number): Promise<void> {
    if (this.disposed) return;
    const token = ++this.token;
    const requested = from ?? this.time;
    this.teardown();
    this.offset = Number.isFinite(requested) ? Math.max(0, requested) : 0;
    // A newer click owns the device even if its buffer finishes loading first.
    claimPlayback(this.stopHandle);
    this.setState("loading");
    try {
      const ctx = await resumeContext();
      if (token !== this.token) return;
      const buffer = await loadBuffer(this.urls[this.current]!);
      if (token !== this.token) return;
      this.start(ctx, buffer);
    } catch (error) {
      if (token === this.token) {
        this.teardown();
        this.setState(this.offset > 0 ? "paused" : "idle");
      }
      throw error;
    }
  }

  private start(ctx: AudioContext, buffer: AudioBuffer): void {
    this.duration = buffer.duration;
    // A seek during resume or decoding supersedes the original position.
    const mapped = preservePlayheadOnSwap(this.offset, buffer.duration, {
      enabled: this.loop,
      range: this.loopRange,
    });
    this.loopRange = mapped.loop.range;
    let start = mapped.offsetSec;
    const sub = mapped.loop.enabled ? mapped.loop.range : null;
    const source = ctx.createBufferSource();
    this.source = source;
    const gain = ctx.createGain();
    this.gain = gain;
    gain.gain.value = 10 ** (this.extraGainDb / 20);
    if (sub && buffer.length >= 2 && sub.endSec - sub.startSec < buffer.duration - 1e-3) {
      const s0 = Math.max(0, Math.min(Math.round(sub.startSec * buffer.sampleRate), buffer.length - 2));
      const s1 = Math.max(s0 + 1, Math.min(Math.round(sub.endSec * buffer.sampleRate), buffer.length));
      const sliceBuf = ctx.createBuffer(buffer.numberOfChannels, s1 - s0, buffer.sampleRate);
      for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
        const faded = buildCrossfadedLoopSlice(
          buffer.getChannelData(ch),
          s0,
          s1,
          DEFAULT_LOOP_FADE_SAMPLES,
        );
        sliceBuf.copyToChannel(faded, ch);
      }
      source.buffer = sliceBuf;
      source.loop = true;
      this.activeLoopOffset = s0 / buffer.sampleRate;
      this.activeLoopSpan = (s1 - s0) / buffer.sampleRate;
      if (start < this.activeLoopOffset || start >= this.activeLoopOffset + this.activeLoopSpan) {
        start = this.activeLoopOffset;
      }
      source.connect(gain).connect(ctx.destination);
      source.start(0, start - this.activeLoopOffset);
    } else {
      this.activeLoopOffset = 0;
      this.activeLoopSpan = 0;
      if (start >= buffer.duration - 0.02) start = 0;
      source.buffer = buffer;
      source.loop = this.loop;
      source.connect(gain).connect(ctx.destination);
      source.onended = () => {
        if (this.source !== source) return;
        this.teardown();
        this.offset = 0;
        this.setState("idle");
        this.onTime(0, this.duration);
      };
      source.start(0, start);
    }
    this.offset = start;
    this.startedAt = ctx.currentTime;
    this.setState("playing");
    const tick = (): void => {
      if (this.state !== "playing") return;
      this.onTime(this.time, this.duration);
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  private teardown(): void {
    cancelAnimationFrame(this.raf);
    if (this.source) {
      this.source.onended = null;
      try {
        this.source.stop();
      } catch {
        /* already stopped */
      }
      this.source.disconnect();
      this.gain?.disconnect();
    }
    this.source = null;
    this.gain = null;
  }

  pause(): void {
    if (this.state !== "playing" && this.state !== "loading") return;
    this.token++;
    this.offset = this.time;
    this.teardown();
    this.setState(this.offset > 0 ? "paused" : "idle");
  }

  toggle(): void {
    if (this.state === "playing" || this.state === "loading") this.pause();
    else void this.play().catch(() => undefined);
  }

  /** A second click cancels a pending clip. Switching sides keeps its playhead. */
  toggleClip(id: string): void {
    if (this.disposed) return;
    if (this.state === "playing" || this.state === "loading") {
      if (this.current === id) this.pause();
      else this.select(id);
      return;
    }
    this.current = id;
    void this.play(0).catch(() => undefined);
  }

  seek(seconds: number): void {
    if (this.disposed || !Number.isFinite(seconds)) return;
    this.offset = Math.max(0, this.duration > 0 ? Math.min(seconds, this.duration - 0.01) : seconds);
    if (this.state === "playing") void this.play(this.offset).catch(() => undefined);
    else this.onTime(this.offset, this.duration);
  }

  select(id: string): void {
    if (this.disposed || id === this.current) return;
    const wasPlaying = this.state === "playing" || this.state === "loading";
    const at = this.time;
    this.current = id;
    if (wasPlaying) void this.play(at).catch(() => undefined);
    else void loadBuffer(this.urls[id]!).then((b) => {
      if (!this.disposed && this.current === id) {
        this.duration = b.duration;
        const mapped = preservePlayheadOnSwap(this.offset, b.duration, {
          enabled: this.loop,
          range: this.loopRange,
        });
        this.offset = mapped.offsetSec;
        this.loopRange = mapped.loop.range;
        this.onTime(this.offset, b.duration);
      }
    }).catch(() => undefined);
  }

  setExtraGainDb(db: number): void {
    this.extraGainDb = db;
    if (this.gain) this.gain.gain.setTargetAtTime(10 ** (db / 20), getContext().currentTime, 0.02);
  }

  setLoop(loop: boolean): void {
    if (loop === this.loop) return;
    if (this.state === "playing") {
      // Capture the current cycle before changing the wrapping rule.
      this.offset = this.time;
      this.startedAt = getContext().currentTime;
    }
    this.loop = loop;
    if (this.state === "playing" && this.loopRange) {
      void this.play(this.offset).catch(() => undefined);
    } else if (this.source) {
      this.source.loop = loop;
    }
  }

  /** Set (or clear with `null`) a click-free crossfaded sub-range loop `[startSec, endSec]`. */
  setLoopRange(range: LoopRange | null): void {
    this.loopRange = range && this.duration > 0
      ? clampLoopRange(range.startSec, range.endSec, this.duration)
      : range;
    if (this.state === "playing" && this.loop) {
      void this.play(this.time).catch(() => undefined);
    }
  }
}
