// A score that is computed ahead: how long to wait before it may start, and the clock that waits.
//
// Every lane computes the same samples on every computer. A slow one only takes longer, so the music
// starts once enough of it is ready to play to the end. Should a lane still run short, the mixer holds
// the music by itself (mix-worklet.js, `guard`), and it goes on when enough is ready again. No frame is
// ever skipped and no note is thinned.

const SR = 48_000;
/** Music in hand before a start or a continuation, whatever the speed [frames]. */
export const CUSHION = SR / 2;
/** How far ahead a lane that keeps up computes [frames]. */
export const AHEAD = 4 * SR;
/** The furthest any lane computes ahead [frames]: 4 minutes, 46 MB of samples. */
export const MOST = 240 * SR;
/** What a score without an end is planned for, over and over [frames]. */
const ENDLESS = 60 * SR;
/** The share of the speed measured so far that the rest of a score is planned with. */
const MARGIN = 0.85;

/**
 * Frames that must be ready before the music may go on, so that a lane computing `speed` frames of music
 * per frame of wall time stays ahead of it for the `rest` frames to come. With a head start h, a lane
 * finishes after (rest - h) / speed, and the music gets there after `rest`: h >= rest (1 - speed).
 * `speed` null: not measured yet, so a lane that keeps up shows it by filling half its look-ahead.
 */
export function needed(speed: number | null, rest: number): number {
  const need = speed === null ? AHEAD / 2 : (1 - MARGIN * speed) * rest;
  return Math.max(0, Math.min(rest, MOST, Math.max(0, need) + CUSHION));
}

/** What a lane reports while it computes (public/live/lane.js). */
export interface Progress { frame: number; epoch: number; busyMs: number }
/** A score, or a sequence that repeats every `loopFrames` from `startFrame` on. */
export interface ScorePlay { events: readonly object[]; startFrame?: number; loopFrames?: number }
export interface AheadLane {
  resync(epoch: number, frame: number, play?: ScorePlay): void;
  ahead(frames: number): void;
  onProgress: ((p: Progress) => void) | null;
}
/** The part of the mixer this needs (./mix.ts LiveMix). */
export interface AheadMix {
  cut(epoch: number): Promise<number>;
  hold(): void;
  go(): number;
  guard(on: boolean): void;
  /** The music's frame now. */
  frame(): number;
  onClock(listener: (c: ClockChange) => void): () => void;
}
export interface ClockChange { held: boolean; frame: number; at: number; short?: string; cut?: number }

export interface Wait {
  /** About how long until the music starts or goes on [s]; null until it can be told. */
  seconds: number | null;
  /** The slowest lane, and how fast it computes against real time. */
  lane: string | null;
  speed: number | null;
  /** True when the music had started and ran short, false before its start. */
  again: boolean;
}

/** What to play from the frame the music stands at: the frame it is planned up to, and each lane's part. */
export interface Loaded { end: number; play: (lane: string) => ScorePlay | undefined }

interface Track { lane: AheadLane; p: Progress | null; mark: Progress | null; recent: number | null; ahead: number }

/** Starts a score when enough of it is ready, and holds it again if a lane falls behind. */
export class ScoreAhead {
  /** Raised at every start and stop: audio and pictures of an older epoch belong to a score that was cut. */
  epoch = 0;
  /** How long the music waited each time [ms], and how often it had to stop for one. */
  readonly log: { waits: number[]; again: number } = { waits: [], again: 0 };
  private state: "off" | "waiting" | "running" | "held" = "off";
  private paused = false;
  private readonly tracks = new Map<string, Track>();
  private origin = 0;
  private end = 0;
  private again = false;
  private since = 0;
  private readonly unhear: () => void;
  private readonly mix: AheadMix;
  private readonly onWait: (w: Wait | null) => void;
  private readonly onGo: (frame: number, at: number) => void;

  /**
   * `onWait`: the wait as it is now, or null once the music plays. `onGo`: the music leaves `frame` at
   * context frame `at`; called when that is planned, and again when the mixer has done it.
   */
  constructor(mix: AheadMix, onWait: (w: Wait | null) => void, onGo: (frame: number, at: number) => void = () => {}) {
    this.mix = mix;
    this.onWait = onWait;
    this.onGo = onGo;
    this.unhear = mix.onClock((c) => this.clock(c));
  }

  /** How far a lane has computed past the music [s]. */
  readyBy(id: string): number {
    const p = this.tracks.get(id)?.p;
    return p ? Math.max(0, p.frame - this.mix.frame()) / SR : 0;
  }

  /**
   * Cut whatever plays, put every lane at rest and give it its part of what `load` returns for the frame
   * the music then stands at. The music starts by itself. False when another start or stop came first.
   */
  async start(lanes: readonly (readonly [string, AheadLane])[], load: (frame: number) => Loaded): Promise<boolean> {
    this.paused = false;
    const frame = await this.cut();
    if (frame === null) return false;
    const { end, play } = load(frame);
    this.origin = frame;
    this.end = end;
    for (const [id, lane] of lanes) {
      const track: Track = { lane, p: null, mark: null, recent: null, ahead: AHEAD };
      this.tracks.set(id, track);
      lane.onProgress = (p) => this.progress(track, p);
      lane.ahead(AHEAD);
      lane.resync(this.epoch, frame, play(id));
    }
    this.mix.guard(true);
    if (this.paused) this.state = "held";
    else this.wait(false);
    return true;
  }

  /** The music stands still at the next quantum; the lanes compute on, up to their look-ahead. */
  pause(): void {
    this.paused = true;
    if (this.state === "off") return;
    this.state = "held";
    this.mix.hold();
  }

  /** Go on at the very sample the pause stopped at, at once if enough is ready. */
  resume(): void {
    this.paused = false;
    if (this.state !== "held") return;
    this.wait(this.again);
    this.plan();
  }

  /** A lane that failed has left the mix: the music does not wait for it. */
  leave(id: string): void {
    this.tracks.delete(id);
    if (this.state === "waiting") this.plan();
  }

  /** Cut the score and put every lane at rest. */
  async stop(): Promise<void> {
    const lanes = [...this.tracks.values()].map((t) => t.lane);
    const frame = await this.cut();
    if (frame !== null) for (const lane of lanes) lane.resync(this.epoch, frame);
  }

  dispose(): void {
    this.epoch++;
    this.forget();
    this.unhear();
  }

  private forget(): void {
    this.state = "off";
    for (const t of this.tracks.values()) t.lane.onProgress = null;
    this.tracks.clear();
  }

  private async cut(): Promise<number | null> {
    const epoch = ++this.epoch;
    this.forget();
    this.mix.guard(false);
    const frame = await this.mix.cut(epoch);
    return epoch === this.epoch ? frame : null;
  }

  private wait(again: boolean): void {
    this.state = "waiting";
    this.again = again;
    this.since = performance.now();
  }

  private progress(track: Track, p: Progress): void {
    if (p.epoch !== this.epoch) return;
    // the speed over the last two seconds of computing, beside the speed since the start: a score that
    // grows denser is planned with its denser part
    if (!track.mark) track.mark = p;
    else if (p.busyMs - track.mark.busyMs >= 2000) {
      track.recent = speedOver(p.frame - track.mark.frame, p.busyMs - track.mark.busyMs);
      track.mark = p;
    }
    track.p = p;
    if (this.state === "waiting" || this.state === "running") this.plan();
  }

  private plan(): void {
    const now = this.mix.frame();
    const rest = Number.isFinite(this.end) ? this.end - now : ENDLESS;
    let ready = true;
    const worst: Wait = { seconds: 0, lane: null, speed: null, again: this.again };
    for (const [id, t] of this.tracks) {
      const p = t.p;
      const overall = p && p.busyMs >= 250 ? speedOver(p.frame - this.origin, p.busyMs) : null;
      const speed = overall === null ? null : Math.min(overall, t.recent ?? overall);
      const need = needed(speed, rest);
      // a lane that falls behind also computes further ahead, so that the wait is spent computing
      const ahead = Math.max(AHEAD, need + 2 * SR);
      if (ahead > t.ahead) t.lane.ahead(t.ahead = ahead);
      const missing = need - (p ? p.frame - now : 0);
      if (missing <= 0) continue;
      ready = false;
      const seconds = speed ? missing / SR / speed : null;
      if (worst.lane === null || (worst.seconds !== null && (seconds === null || seconds > worst.seconds))) {
        Object.assign(worst, { seconds, lane: id, speed });
      }
    }
    if (this.state !== "waiting") return;
    if (!ready) { this.onWait(worst); return; }
    this.state = "running";
    this.log.waits.push(performance.now() - this.since);
    this.onWait(null);
    this.onGo(now, this.mix.go());
  }

  private clock(c: ClockChange): void {
    if (this.state !== "running") return;
    if (!c.held) this.onGo(c.frame, c.at);
    else if (c.short !== undefined) {
      // past the end only the last notes still ring; a computer that cannot keep up with them stops there
      if (c.frame >= this.end) { void this.stop(); return; }
      this.log.again++;
      this.wait(true);
      this.plan();
    }
  }
}

/** Frames of music per frame of wall time, or null for no time at all (a lane at rest). */
function speedOver(frames: number, ms: number): number | null {
  return ms > 0 ? frames / ((ms * SR) / 1000) : null;
}

/** A time for a sentence: whole seconds up to 10, then steps of 5 s, then of 10 s. */
export function aboutTime(s: number): string {
  const step = s < 10 ? 1 : s < 60 ? 5 : 10;
  const t = Math.max(1, Math.ceil(s / step) * step);
  return t < 60 ? `${t} s` : `${Math.floor(t / 60)} min${t % 60 ? ` ${t % 60} s` : ""}`;
}
