// fs-live-mix: sums frame-stamped audio from several live engines in lock-step with the
// AudioContext clock, so a piano and a drum kit computed in different Workers stay
// sample-aligned with each other and with anything scheduled on the same context.
//
// Like fs-live-sink it adds no gain, limiter, fade or resampling: a lane's samples are summed
// exactly as its engine produced them. A sample that arrives after its frame has played is
// dropped and counted (late); a lane that sent nothing for a frame contributes silence.
//
// Frames here are frames of the MUSIC. They equal the context's frames until the clock is held:
// then the music stands still, the output is silent, and the lanes go on computing. So a slow
// computer can compute a score ahead, start when enough is ready, and stop again if it must.
// Nothing is skipped and nothing is thinned: after a hold the music goes on at the very sample
// it stopped at. While `guard` is on the mixer holds by itself before it would play past what a
// lane has delivered. The only gain this node ever applies is a 5 ms ramp on each side of a
// hold (the samples under the first ramp are played again in full after it), so that stopping
// and going on do not click. Without a hold every sample passes unchanged.
//
// Protocol
//   main -> node.port   {type:'lane', id, port}   adopt a producer MessagePort as lane `id` (a lane
//                       already under `id` is dropped first)
//   main -> node.port   {type:'drop', id}         forget a lane and close its port
//   main -> node.port   {type:'dispose'}          drop every lane; process() then returns false, so
//                       the disconnected node can be collected
//   main -> node.port   {type:'hold', at?}        stand still before the quantum that holds frame `at`
//                       (default: now); a clock already standing before `at` keeps its own 'go'
//   main -> node.port   {type:'go', at?}          go on at CONTEXT frame `at` (default: now) and
//                       forget a hold that has not begun
//   main -> node.port   {type:'cut', epoch}       stand still now and discard every lane's queued audio
//                       of an older epoch, queued or still in flight: the start of a score, a seek.
//                       Answered by the 'clock' message that carries `cut: epoch`
//   main -> node.port   {type:'guard', on}        hold rather than play past a lane's audio
//   lane -> mix         {type:'audio', frame, channels:[Float32Array, ...], epoch?, rest?}
//                       `frame` = context frame of the first sample (transfer the buffers).
//                       1 channel is copied to every output channel; N channels map 1:1.
//                       `rest`: true when the lane sent nothing on purpose since its previous
//                       message (its engine was silent and not stepped, or it starts here);
//                       false when this message continues that stream, so any frames between the
//                       two are a hole. A lane that never sends `rest` keeps the older gap rule
//                       (see process), so an older lane.js still gets the counts it got before.
//   lane -> mix         {type:'rest', frame, epoch?}   nothing sounds before `frame`: the lane is
//                       ready up to there without audio (its engine is silent)
//   lane -> mix         {type:'memory', memory}   a SharedArrayBuffer laid out as lane.js says: from now on
//                       the lane writes its samples there and reads the clock there, and gets no more
//                       ticks. Answered by one last 'clock' message with `shared: true`
//   mix  -> lane        {type:'clock', frame, sampleRate, wallMs, held}   every 2 render quanta:
//                       the frame at which the NEXT quantum starts, and Date.now() when
//                       the tick was sent (Date is the one clock this scope shares with Workers;
//                       it has no `performance`), so a lane can tell how long a tick queued.
//                       `held`: the clock stands at `frame`. `cut`: the epoch of the last cut.
//   mix  -> node.port   {type:'clock', held, frame, at}   the clock stopped at or left `frame`
//                       at context frame `at`; `short`: the lane whose audio ran out (guard);
//                       `cut`: the epoch of the cut this answers
//   mix  -> node.port   {type:'stats', frame, held, lanes:{id:{queuedFrames, lateFrames, gapFrames}}}
//                       about every 0.1 s.
//                       lateFrames: frames that arrived after their frame had played, so were
//                       dropped: whole messages, and the played-out head of a partly late one.
//                       gapFrames: frames a streaming lane never sent (it fell behind and stepped
//                       ahead), counted when the message after the hole arrives. A lane that
//                       rests and wakes later is not a gap, and after a cut the next message
//                       starts afresh. A frame is never both, so late + gap is the audio lost.

// ramp on each side of a hold [frames], and how much delivered audio the guard keeps in hand: the
// ramp down plays it, and a lane's next message has that long to arrive
const RAMP = 256;
const GUARD = 1024;
// the memory a live lane shares (lane.js)
const BEAT = 0, FRAME = 1, HELD = 2, END = 3, SOUNDING = 4, EPOCH = 5, LATE = 6, GAP = 7, HEAD = 8;
const RING = 32768;

class FsLiveMix extends AudioWorkletProcessor {
  constructor() {
    super();
    // id -> {port, queue:[{frame, channels, len}], lateFrames, gapFrames,
    //        end: frame after the lane's last message, marked: it sends `rest`, streaming: older rule,
    //        head, samples: the memory it shares, if it does}
    this.lanes = new Map();
    this.quantum = 0;
    this.alive = true;
    this.shift = 0;           // context frames the music has stood still so far
    this.held = undefined;    // the frame the music stands at
    this.holdAt = undefined;  // stand still when this frame comes
    this.goAt = undefined;    // the context frame at which a standing clock goes on
    this.guard = false;
    this.cut = undefined;     // the epoch of the last cut: older audio is refused
    this.cutting = false;     // its ramp still plays over the audio it discards
    this.down = RAMP;         // frames of the ramp into the hold already played
    this.up = RAMP;           // frames of the ramp out of it already played
    this.port.onmessage = (event) => this.control(event.data);
  }

  // the music's frame at the start of the next quantum
  get frame() { return this.held ?? currentFrame - this.shift; }

  // the lane that has delivered least past `frame`, if that is less than `frames`
  shortLane(frame, frames) {
    let id, least = frames;
    for (const [name, lane] of this.lanes) {
      const have = lane.head ? (Atomics.load(lane.head, EPOCH) < this.cut ? 0 : this.waiting(lane, frame)) : (lane.ready ?? -Infinity) - frame;
      if (have < least) { least = have; id = name; }
    }
    return id;
  }

  // how many frames from `frame` on lie in the memory a lane shares
  waiting(lane, frame) {
    if (Atomics.load(lane.head, SOUNDING) === 0) return 0;
    const n = (Atomics.load(lane.head, END) - frame) | 0;
    return n > 0 && n <= RING ? n : 0;
  }

  stop(frame, why) {
    this.held = frame;
    this.holdAt = undefined;
    this.down = 0;
    this.port.postMessage({ type: 'clock', held: true, frame, at: currentFrame, ...why });
  }

  // forget lane `id`: its queued audio and its port (a port left open would keep receiving, and its
  // audio would pile up in a queue nothing plays)
  forget(id) {
    const lane = this.lanes.get(id);
    if (!lane) return;
    lane.port.onmessage = null;
    lane.port.close();
    lane.queue = [];
    this.lanes.delete(id);
  }

  control(message) {
    if (!message || typeof message !== 'object') return;
    if (message.type === 'lane' && message.port) {
      this.forget(message.id);
      const lane = { port: message.port, queue: [], queued: 0, lateFrames: 0, gapFrames: 0, end: undefined, ready: undefined, marked: false, streaming: false };
      message.port.onmessage = (event) => this.receive(lane, event.data);
      this.lanes.set(message.id, lane);
      message.port.postMessage({ type: 'clock', frame: this.frame, sampleRate, wallMs: Date.now(), held: this.held !== undefined, cut: this.cut });
    } else if (message.type === 'drop') {
      this.forget(message.id);
    } else if (message.type === 'dispose') {
      for (const id of [...this.lanes.keys()]) this.forget(id);
      this.alive = false;
      this.port.onmessage = null;
    } else if (message.type === 'hold') {
      this.holdAt = Number.isFinite(message.at) ? Math.round(message.at) : this.frame;
    } else if (message.type === 'go') {
      this.holdAt = undefined;
      if (this.held !== undefined) this.goAt = Number.isFinite(message.at) ? message.at : currentFrame;
    } else if (message.type === 'cut') {
      if (this.held === undefined) this.stop(this.frame, { cut: message.epoch });
      else this.port.postMessage({ type: 'clock', held: true, frame: this.held, at: currentFrame, cut: message.epoch });
      this.goAt = undefined;
      this.cut = message.epoch;
      this.cutting = true;
      // what follows a cut is not measured against what came before
      for (const lane of this.lanes.values()) { lane.end = undefined; lane.ready = undefined; lane.streaming = false; }
      if (this.down >= RAMP) this.discard();
    } else if (message.type === 'guard') {
      this.guard = Boolean(message.on);
    }
  }

  receive(lane, message) {
    if (!message) return;
    if (message.type === 'memory') {
      lane.head = new Int32Array(message.memory, 0, HEAD);
      lane.samples = new Float32Array(message.memory, 4 * HEAD);
      lane.marked = true;
      const held = this.held !== undefined;
      Atomics.store(lane.head, HELD, held ? 1 : 0);
      Atomics.store(lane.head, FRAME, this.frame | 0);
      lane.port.postMessage({ type: 'clock', frame: this.frame, sampleRate, wallMs: Date.now(), held, cut: this.cut, shared: true });
      return;
    }
    const epoch = Number.isFinite(message.epoch) ? message.epoch : 0;
    if (epoch < this.cut) return; // of a score that was cut
    if (message.type === 'rest' && Number.isFinite(message.frame)) {
      if (!(message.frame <= lane.ready)) lane.ready = Math.round(message.frame);
      return;
    }
    if (message.type !== 'audio' || !Array.isArray(message.channels) || !message.channels.length) return;
    const channels = message.channels, len = channels[0].length;
    const frame = Math.round(message.frame);
    if (!len || !Number.isFinite(frame)) return;
    if (!(frame + len <= lane.ready)) lane.ready = frame + len;
    if (typeof message.rest === 'boolean') {
      lane.marked = true;
      if (!message.rest && lane.end !== undefined && frame > lane.end) lane.gapFrames += frame - lane.end;
    }
    lane.end = frame + len;
    // this.frame is the first frame of the next quantum, so frames before it have played out
    // without this message: drop and count them, a whole message or its head
    const late = this.frame - frame;
    if (late > 0) {
      lane.lateFrames += late < len ? late : len;
      if (late >= len) return;
    }
    const q = lane.queue;
    // producers send in order; keep the queue sorted even if one does not
    let i = q.length;
    while (i > 0 && q[i - 1].frame > frame) i--;
    q.splice(i, 0, { frame, channels, len, epoch });
    lane.queued += len;
  }

  // the end of a cut's ramp: what it cut goes
  discard() {
    for (const lane of this.lanes.values()) {
      lane.queue = lane.queue.filter((c) => !(c.epoch < this.cut));
      lane.queued = lane.queue.reduce((sum, c) => sum + c.len, 0);
    }
    this.cutting = false;
  }

  // a standing clock: silence, after a short ramp down over the samples that follow. They stay queued
  // and are played in full when the music goes on, so the ramp costs the listener nothing
  still(out, n) {
    if (this.down >= RAMP) return;
    const f0 = this.held + this.down;
    for (const lane of this.lanes.values()) this.sum(lane, out, f0, f0 + n, this.cutting ? this.cut : undefined);
    for (const dst of out) for (let i = 0; i < n; i++) dst[i] *= Math.max(0, 1 - (this.down + i) / RAMP);
    this.down += n;
    if (this.down >= RAMP && this.cutting) this.discard();
  }

  // add a lane's queued samples of [f0, f1) to the output; returns how many it had. `before`: only
  // audio of an older epoch, for the ramp of a cut (the next score may already be arriving)
  sum(lane, out, f0, f1, before) {
    let covered = 0;
    for (const c of lane.queue) {
      if (c.frame >= f1) break;
      if (c.epoch >= before) continue;
      const a = Math.max(f0, c.frame);
      const b = Math.min(f1, c.frame + c.len);
      if (b <= a) continue;
      for (let ch = 0; ch < out.length; ch++) {
        const src = c.channels[c.channels.length === 1 ? 0 : Math.min(ch, c.channels.length - 1)];
        const dst = out[ch];
        for (let i = a; i < b; i++) dst[i - f0] += src[i - c.frame];
      }
      covered += b - a;
    }
    if (lane.head) {
      const epoch = Atomics.load(lane.head, EPOCH);
      if (before === undefined ? epoch < this.cut : epoch >= before) return covered;
      const n = Math.min(f1 - f0, this.waiting(lane, f0)), src = lane.samples;
      for (const dst of out) for (let i = 0; i < n; i++) dst[i] += src[(f0 + i) & (RING - 1)];
      covered += n;
    }
    return covered;
  }

  tick(frame) {
    this.quantum += 1;
    const held = this.held !== undefined, wallMs = Date.now();
    for (const lane of this.lanes.values()) {
      if (lane.head) {
        Atomics.store(lane.head, FRAME, frame | 0);
        Atomics.store(lane.head, HELD, held ? 1 : 0);
      }
      if (this.quantum % 2) continue;
      if (!lane.head) lane.port.postMessage({ type: 'clock', frame, sampleRate, wallMs, held, cut: this.cut });
      else {
        Atomics.add(lane.head, BEAT, 1);
        Atomics.notify(lane.head, BEAT);
      }
    }
    if (this.quantum % 38 === 0) {
      const lanes = {};
      for (const [id, lane] of this.lanes) {
        const { queued, lateFrames, gapFrames, head } = lane;
        lanes[id] = head ? { queuedFrames: queued + this.waiting(lane, frame), lateFrames: lateFrames + Atomics.load(head, LATE), gapFrames: gapFrames + Atomics.load(head, GAP) }
          : { queuedFrames: queued, lateFrames, gapFrames };
      }
      this.port.postMessage({ type: 'stats', frame, held, lanes });
    }
    return true;
  }

  process(_inputs, outputs) {
    if (!this.alive) return false;
    const out = outputs[0];
    const n = out[0].length;
    if (this.held !== undefined) {
      if (this.goAt === undefined || currentFrame < this.goAt || this.cutting) {
        this.still(out, n);
        return this.tick(this.held);
      }
      this.shift = currentFrame - this.held;
      this.port.postMessage({ type: 'clock', held: false, frame: this.held, at: currentFrame });
      this.held = undefined;
      this.goAt = undefined;
      this.up = 0;
    }
    const f0 = this.frame;
    const f1 = f0 + n;
    const short = this.guard ? this.shortLane(f0, n + GUARD) : undefined;
    if (short !== undefined || (this.holdAt !== undefined && this.holdAt < f1)) {
      this.stop(f0, { short });
      this.still(out, n);
      return this.tick(f0);
    }
    for (const lane of this.lanes.values()) {
      const q = lane.queue;
      if (lane.head) Atomics.store(lane.head, FRAME, f1 | 0);
      const covered = this.sum(lane, out, f0, f1);
      if (!lane.marked) {
        // older rule, for a lane that does not say when it rests: frames missing from a quantum
        // while the lane was streaming and still has audio queued after them
        if (covered < n && (covered > 0 || lane.streaming) && q.some((c) => c.frame + c.len > f1)) lane.gapFrames += n - covered;
        lane.streaming = covered === n;
      }
      while (q.length && q[0].frame + q[0].len <= f1) lane.queued -= q.shift().len;
    }
    if (this.up < RAMP) {
      for (const dst of out) for (let i = 0; i < n; i++) dst[i] *= Math.min(1, (this.up + i) / RAMP);
      this.up += n;
    }
    return this.tick(f1);
  }
}

registerProcessor('fs-live-mix', FsLiveMix);
