// Pacing for a live engine Worker that feeds one lane of `fs-live-mix` (mix-worklet.js).
//
// The Worker renders a fixed distance ahead of the AudioContext clock and stamps every block
// with the context frame its first sample plays at, so lanes computed in different Workers
// stay sample-aligned. The clock comes from the mixer's ticks, each advanced by the time it
// waited in this Worker's queue, so a busy Worker still knows when it is late (it then steps
// ahead and counts skippedFrames and lateEvents). Events (a stroke, a key) carry the frame they
// act on. The engine receives the actual landing frame as the second argument to apply,
// so a linked contact can follow it even after a delay. A sequence repeats a list of
// events every `loopFrames`, starting at `startFrame`.
//
// While the engine reports itself idle (a silent drum is not stepped) nothing is rendered and
// the lane jumps ahead with the clock, so the next stroke lands `aheadFrames` after it arrives.
// Each audio message says whether the silence before it was such a rest (`rest`), so the mixer
// counts as gaps only the frames a lane skipped after falling behind (= skippedFrames).
//
// A score is a fixed, non-looping list of events with absolute frames (a whole MIDI file): it is
// sorted once and fed into the queue only as far as the render horizon, so a 10,000-event score
// costs what a short loop does. `resync()` forgets everything rendered and queued and takes the next
// score in the same step: after the mixer cut a score the next samples are rendered for the frame its
// clock stands at, and no event of the new score can come too late because a turn ran in between.
//
// Rendering happens in turns, one task each. A clock tick only moves the clock and asks for a
// turn, so ticks that queued while the Worker was busy are read in microseconds instead of
// costing a render each. A turn renders for at most TURN_MS of wall time and then yields through
// a message the lane posts to itself (no timer clamping), so messages from the page (seek, pause,
// a new score) and fresh ticks are handled between turns even while the lane is behind.
//
// The engine is called for BLOCK frames at a time (fewer up to the next event). `chunk` is the most
// frames one audio message carries: with a larger chunk the blocks are gathered into one message
// before it is sent, which changes nothing but the number of messages. A lane that renders a score
// a second ahead can send 512 frames at a time, a quarter of the tasks for the mixer's realtime
// thread; a partly filled message waits for its next blocks only while its first frame is at least
// a quarter of the look-ahead (and 4 chunks) ahead of the clock, so it never arrives late for it.
//
// A lane with `handOver` plays a score that may be computed minutes ahead on a slow computer. It keeps
// what it has computed and hands it over `handOver` frames before its time, so neither the mixer nor the
// page ever holds more than that; `later` passes the page's pictures through the same queue. Such a lane
// never skips: the mixer's clock stands still rather than play past it (mix-worklet.js guard), so every
// event acts on its own frame and the samples are the same however fast the computer is. It computes
// nothing before its first score: a new instrument takes a while to count as silent, and nobody waits yet.
//
// A lane that plays live asks the mixer to share memory with it where the page may do that (cross-origin
// isolated, with Atomics.waitAsync). WebKit carries every message of a MessagePort through the page's own
// thread, also the one a Worker posts to itself: there a page that draws lost half the sound of engines that
// were fast enough. The memory then holds the clock, the samples and the wake-up. Sample `frame` lies at
// `frame` modulo RING, so writing and reading need no queue; what a lane skipped is written as silence.
// The first words, as in mix-worklet.js (frames are kept as their low 32 bits and compared by difference):
//   BEAT      mixer  goes up every 2 render quanta, and wakes the lane
//   FRAME     mixer  audio before this frame comes too late: the end of the quantum being played
//   HELD      mixer  1 while the music stands still
//   END       lane   the frame after the last sample written
//   SOUNDING  lane   0 while there is nothing left to play
//   EPOCH     lane   of the samples (see resync)
//   LATE, GAP lane   frames written after their time, and frames skipped: the audio lost

const TURN_MS = 16;
const BLOCK = 128;
// The clock is extrapolated from the last tick for at most this long. Ticks arrive every ~5 ms while the
// context renders, and a busy lane reads them between turns, so a longer silence means the context is
// not rendering (suspended, interrupted, its device gone): the lane then stops rendering ahead instead of
// filling the mixer's queue with audio for a clock that is not moving.
const EXTRAPOLATE_MS = 1000;
const BEAT = 0, FRAME = 1, HELD = 2, END = 3, SOUNDING = 4, EPOCH = 5, LATE = 6, GAP = 7, HEAD = 8;
const RING = 32768; // a power of two. A sequence is rendered up to twice the look-ahead ahead of the clock

export function createLane(port, engine, { aheadFrames = 1024, chunk = BLOCK, handOver = 0, onProgress = null } = {}) {
  chunk = Math.max(BLOCK, Math.round(chunk) || BLOCK);
  const keepAhead = Math.max(4 * chunk, aheadFrames / 4);
  let clock = { frame: 0, at: 0, rate: 48000, seen: false, held: false };
  let store = [], stored = 0;    // computed but not handed over yet: [{frame, send}], the first at `stored`
  let marked = -1;               // the frame of the last rest mark
  let progressAt = -Infinity;
  let busyMs = 0;                // wall time spent wanting to compute since the last resync
  let waitingSince = -1;         // the end of the last turn, while there is more to compute
  let next = -1;                 // context frame of the next sample to render
  let given = !handOver;         // a score lane has been given its first score
  const queue = [];              // pending events, sorted by frame (undefined frame = now)
  let seq = null;                // {startFrame, loopFrames, events, loop}
  let score = null;              // {events (sorted by frame), at}
  let epoch = 0;                 // stamped on every block; raised by resync (see mix-worklet cut)
  let pumping = false;
  let open = null;               // the audio message being gathered: {frame, epoch, rest, buf, len}
  let sentEnd = -1;              // context frame after the last block delivered
  let hole = false;              // the next block follows frames this lane skipped (it fell behind)
  const stats = { renderedFrames: 0, skippedFrames: 0, lateEvents: 0, wallMs: 0, audioMs: 0 };
  let offered = null;            // memory the mixer was asked to share: {head, samples}
  let ring = null;               // the same once it has answered

  port.onmessage = (event) => {
    const m = event.data;
    if (m && m.type === 'clock' && m.shared && offered) {
      if (open) send();
      ring = offered;
      offered = null;
      aheadFrames = Math.min(aheadFrames, RING / 4);
      clock = { frame: m.frame, at: performance.now(), rate: m.sampleRate || 48000, seen: true, held: false };
      listen();
      schedulePump();
    } else if (m && m.type === 'clock' && !ring) {
      // A tick that queued while this Worker was busy is stale by the time it is read. A tick
      // stamped with the wall clock (`wallMs`, Date.now() in the mixer) says by how much: advance
      // its frame by that age, less 1 ms for Date.now()'s whole-millisecond steps so the clock is
      // never put ahead, and "now" stays right however far behind the Worker falls (so the
      // fell-behind step below fires and counts). An unstamped tick is taken as current: keep the
      // extrapolated clock unless it is, or the estimate is old enough to need re-anchoring anyway.
      if (m.cut < epoch) return; // sent before the cut this lane already knows of
      const at = performance.now();
      const rate = m.sampleRate || 48000;
      let frame = m.frame;
      if (m.held) {
        // the music stands at this frame: nothing to extrapolate, however old the tick is
        clock = { frame, at, rate, seen: true, held: true };
        schedulePump();
        return;
      }
      if (Number.isFinite(m.wallMs)) {
        const ageMs = Math.max(0, Date.now() - m.wallMs - 1);
        // Before the first clock, a queued tick may predate a suspended device or a
        // wall-clock jump. There is no monotonic estimate to check it against yet.
        // Wait for a fresh tick instead of rendering notes far into the future;
        // pending live events and scores remain queued until the clock is known.
        if (!clock.seen && ageMs > EXTRAPOLATE_MS) return;
        frame += (ageMs * rate) / 1000;
        // Date.now() is wall time: a step of the system clock (NTP, waking from sleep) between the tick's
        // send and its read would date it minutes or hours ahead, and the lane would stop rendering until
        // the real clock got there. The context never runs ahead of this lane's own (monotonic) estimate by
        // more than a burst of quanta, so a tick dated further ahead than that keeps its own frame.
        if (clock.seen && frame > now() + rate / 4) frame = m.frame;
      }
      if (!clock.seen || clock.held || frame > now() - 1024 || at - clock.at > 50) clock = { frame, at, rate, seen: true, held: false };
      schedulePump();
    }
  };

  const now = () => {
    if (ring) {
      clock.frame += (Atomics.load(ring.head, FRAME) - clock.frame) | 0;
      clock.held = Atomics.load(ring.head, HELD) === 1;
      return clock.frame;
    }
    return clock.held ? clock.frame
      : clock.frame + (Math.min(EXTRAPOLATE_MS, performance.now() - clock.at) * clock.rate) / 1000;
  };

  // hand something over when its frame is within `handOver` of the clock; in order, so nothing overtakes
  function later(frame, send) {
    if (!handOver) send();
    else store.push({ frame, send });
  }
  function hand() {
    const until = now() + handOver;
    while (stored < store.length && store[stored].frame < until) {
      store[stored].send();
      store[stored++] = undefined;
    }
    if (stored > 1024 && 2 * stored > store.length) { store = store.slice(stored); stored = 0; }
  }

  function insert(e) {
    let i = queue.length;
    while (i > 0 && (queue[i - 1].frame ?? -Infinity) > (e.frame ?? -Infinity)) i--;
    queue.splice(i, 0, e);
  }

  // queue every sequenced or scored event whose frame falls before `until`
  function extend(until) {
    if (score) {
      const ev = score.events;
      while (score.at < ev.length && ev[score.at].frame < until) insert(ev[score.at++]);
      if (score.at >= ev.length) score = null;
    }
    if (!seq) return;
    while (seq.startFrame + seq.loop * seq.loopFrames < until) {
      const base = seq.startFrame + seq.loop * seq.loopFrames;
      for (const e of seq.events) insert({ ...e, frame: base + e.offset });
      seq.loop += 1;
    }
  }

  const sequenced = ({ startFrame, loopFrames, events }) => ({
    startFrame: Math.round(startFrame), loopFrames: Math.round(loopFrames), loop: 0,
    events: events.map((e) => ({ ...e, seq: true })).sort((a, b) => a.offset - b.offset),
  });
  function scored(events, from = -Infinity) {
    const sorted = [];
    for (const e of events) if (Number.isFinite(e.frame) && Math.round(e.frame) >= from)
      sorted.push({ ...e, frame: Math.round(e.frame), score: true });
    sorted.sort((a, b) => a.frame - b.frame);
    return sorted.length ? { events: sorted, at: 0 } : null;
  }

  // at most one turn pending: queued behind whatever the page and the mixer have already posted
  let scheduled = false;
  const wake = new MessageChannel();
  wake.port1.onmessage = () => {
    scheduled = false;
    pump();
  };
  function schedulePump() {
    if (scheduled) return;
    scheduled = true;
    if (ring) Atomics.notify(ring.head, BEAT);
    else wake.port2.postMessage(0);
  }
  // one turn per beat of the mixer, or as soon as this lane asks for one. The next beat is awaited before the
  // turn runs, so that a turn can ask for another. An engine that fails must reach the page as an error of
  // this Worker, which a rejected promise does not
  function listen() {
    let beat;
    do beat = Atomics.waitAsync(ring.head, BEAT, Atomics.load(ring.head, BEAT), 10); while (!beat.async);
    beat.value.then(() => {
      scheduled = false;
      listen();
      pump();
    }).catch((e) => setTimeout(() => { throw e; }));
  }

  function send() {
    const s = open.len === open.buf.length ? open.buf : open.buf.subarray(0, open.len);
    const message = { type: 'audio', frame: open.frame, channels: [s], epoch: open.epoch, rest: open.rest };
    open = null;
    later(message.frame, () => port.postMessage(message, [s.buffer]));
  }

  // a rendered block into the shared memory. The mixer says which quantum it plays before it looks for its
  // samples, and this lane looks at that after it has shown its own: no frame is lost without being counted
  function write(samples, frame, rest) {
    const { head, samples: kept } = ring;
    for (let at = Math.max(sentEnd, frame - RING); at < frame;) {
      const from = at & (RING - 1), n = Math.min(frame - at, RING - from);
      kept.fill(0, from, from + n);
      at += n;
    }
    for (let i = 0; i < samples.length; i++) kept[(frame + i) & (RING - 1)] = samples[i];
    Atomics.store(head, EPOCH, epoch);
    Atomics.store(head, END, (frame + samples.length) | 0);
    Atomics.store(head, SOUNDING, 1);
    const late = Math.min(samples.length, (Atomics.load(head, FRAME) - frame) | 0);
    if (late > 0) Atomics.add(head, LATE, late);
    if (!rest && frame > sentEnd) Atomics.add(head, GAP, frame - sentEnd);
  }

  // a rendered block, to the mixer at once or gathered into the open message. `rest` tells the
  // mixer that the silence before this block is on purpose (the lane rested, or starts here); a
  // block after a skip is not a rest, so the mixer counts the skipped frames as a gap.
  function deliver(samples, frame) {
    const rest = frame !== sentEnd && !hole;
    hole = false;
    if (ring) write(samples, frame, rest);
    sentEnd = frame + samples.length;
    if (ring) return;
    if (open && (open.frame + open.len !== frame || open.epoch !== epoch)) send();
    if (chunk === BLOCK) {
      const message = { type: 'audio', frame, channels: [samples], epoch, rest };
      later(frame, () => port.postMessage(message, [samples.buffer]));
      return;
    }
    if (!open) open = { frame, epoch, rest, buf: new Float32Array(chunk), len: 0 };
    open.buf.set(samples, open.len);
    open.len += samples.length;
    if (open.len + BLOCK > chunk) send(); // the next block may not fit
  }

  // the engine is silent up to `next`: say so, a mixer that guards its lanes waits for audio otherwise
  function markRest(due) {
    if (!handOver || next <= marked || (next !== due && next <= marked + 2048)) return;
    if (open) send();
    const message = { type: 'rest', frame: next, epoch };
    later(sentEnd, () => port.postMessage(message));
    marked = next;
  }

  function pump() {
    if (pumping || !given || !clock.seen) return;
    pumping = true;
    const began = performance.now();
    if (waitingSince >= 0) busyMs += began - waitingSince;
    waitingSince = -1;
    try {
      const t = now();
      const lead = seq ? Math.min(seq.startFrame, t + aheadFrames) : t;
      const horizon = Math.max(t, lead) + aheadFrames;
      extend(horizon + BLOCK);
      const due = queue.length ? queue[0].frame : undefined;
      if (engine.idle() && (due === undefined || due > horizon) && !queue.some((e) => e.frame === undefined)) {
        // silent and nothing due within reach: keep pace with the clock without stepping
        // (never past a scheduled event, which must still land on its own frame). Nothing has been
        // sent past sentEnd, so this mark also comes back when the clock does (a context that stalled
        // while the estimate ran on): the next stroke still lands `aheadFrames` after it arrives
        next = Math.max(sentEnd, Math.round(due !== undefined ? Math.min(horizon, due) : horizon));
        if (ring && sentEnd < t - 1024) Atomics.store(ring.head, SOUNDING, 0);
        markRest(due);
        return;
      }
      if (next < 0 && handOver) {
        next = Math.round(t); // the clock waits for this lane: no head start is needed
      } else if (next < t + BLOCK && !handOver) {
        if (next < 0 || engine.idle()) {
          // never rendered or woken from idle: start at the next scheduled event or a short lead-in
          next = due !== undefined && due >= t + BLOCK
            ? Math.round(Math.min(due, horizon))
            : Math.round(t + Math.min(aheadFrames / 2, 4096));
        } else {
          // momentarily fell behind while streaming: step ahead by a small ~42 ms cushion (never a half-second dropout)
          const resume = Math.round(t + Math.min(aheadFrames / 4, 2048));
          stats.skippedFrames += Math.max(0, resume - next);
          hole = resume > next;
          while (queue.length && queue[0].frame !== undefined && queue[0].frame < resume) {
            stats.lateEvents += 1;
            engine.apply(queue.shift(), resume);
          }
          next = resume;
        }
      }
      // skip silence up to the event; an idle lane has sent nothing past sentEnd, so it also steps back to an
      // event scheduled closer than the look-ahead it kept pace at (a sequence or score starting soon)
      if (engine.idle() && due !== undefined && due >= Math.max(sentEnd, handOver ? t : t + BLOCK)) {
        next = Math.round(due);
        markRest(due);
      }
      const turnLimit = next + Math.max(BLOCK * 16, 2048);
      const stopAt = Math.min(horizon, turnLimit);
      const yieldAt = performance.now() + TURN_MS;
      while (next < stopAt) {
        // act on everything due at this sample, then render up to the next event or a full chunk
        while (queue.length && (queue[0].frame === undefined || queue[0].frame <= next)) {
          const e = queue.shift();
          if (e.frame !== undefined && e.frame < next) stats.lateEvents += 1;
          engine.apply(e, next);
        }
        let n = BLOCK;
        if (queue.length && queue[0].frame !== undefined) n = Math.max(1, Math.min(n, Math.round(queue[0].frame) - next));
        const t0 = performance.now();
        const samples = engine.render(n);
        const t1 = performance.now();
        stats.wallMs += t1 - t0;
        stats.audioMs += (n * 1000) / clock.rate;
        stats.renderedFrames += n;
        deliver(samples, next);
        next += n;
        // an idle engine of a score is never stepped: whether a turn reached the next event or not must
        // leave no trace in the samples
        if (engine.idle() && (handOver || (!queue.length && !seq))) {
          if (open) send();
          break;
        }
        if (t1 >= yieldAt) break; // the turn has had its time; the rest is rendered after a yield
      }
      const nextDue = queue.length ? queue[0].frame : undefined;
      const ended = performance.now();
      busyMs += ended - began;
      if (next < horizon && (!engine.idle() || (nextDue !== undefined && nextDue <= horizon))) {
        waitingSince = ended;
        schedulePump();
      }
    } finally {
      pumping = false;
      if (open && open.frame < now() + keepAhead) send(); // close to its time: send what there is
      if (handOver) hand();
      if (onProgress && next >= 0 && performance.now() - progressAt >= 100) {
        progressAt = performance.now();
        onProgress(next, epoch, busyMs);
      }
    }
  }

  // the clock arrives every ~5 ms while the context runs; this keeps a lane alive between ticks
  setInterval(schedulePump, 10);

  if (!handOver && globalThis.crossOriginIsolated === true && typeof Atomics.waitAsync === 'function') {
    const memory = new SharedArrayBuffer(4 * (HEAD + RING));
    offered = { head: new Int32Array(memory, 0, HEAD), samples: new Float32Array(memory, 4 * HEAD) };
    port.postMessage({ type: 'memory', memory });
  }

  return {
    stats,
    /** Next frame to be rendered (the context frame the current engine state belongs to). */
    get frame() { return next; },
    /** The epoch stamped on blocks rendered now (see resync). */
    get epoch() { return epoch; },
    now,
    /** Pass on something that belongs to `frame` when the audio of that frame is handed over. */
    later,
    /** Compute up to `frames` ahead of the clock from now on. */
    ahead(frames) { aheadFrames = ring ? Math.min(frames, RING / 4) : frames; schedulePump(); },
    event(e) { insert(e); pump(); },
    sequence(startFrame, loopFrames, events) {
      for (let i = queue.length - 1; i >= 0; i--) if (queue[i].seq) queue.splice(i, 1);
      seq = sequenced({ startFrame, loopFrames, events });
      if (engine.idle() && next < seq.startFrame) next = seq.startFrame;
      pump();
    },
    stopSequence() {
      seq = null;
      for (let i = queue.length - 1; i >= 0; i--) if (queue[i].seq) queue.splice(i, 1);
    },
    /** Replace a score, optionally starting at an absolute frame. A live
     * refill can arrive before the preceding events have been rendered.
     * They may still be in the score or already in the pending queue. */
    score(events, fromFrame) {
      const from = Number.isFinite(fromFrame) ? Math.round(fromFrame) : -Infinity;
      for (let i = queue.length - 1; i >= 0; i--) {
        if (queue[i].score && queue[i].frame >= from) queue.splice(i, 1);
      }
      if (score) {
        const old = score.events;
        while (score.at < old.length && old[score.at].frame < from) insert(old[score.at++]);
      }
      score = scored(events, from);
      pump();
    },
    stopScore() {
      score = null;
      for (let i = queue.length - 1; i >= 0; i--) if (queue[i].score) queue.splice(i, 1);
    },
    /**
     * Forget everything rendered and queued: the mixer cut this lane's audio with the same epoch and its
     * clock stands at `frame`, where the next samples belong. `play`: what comes next, a score {events}
     * or a sequence {startFrame, loopFrames, events}; nothing without it.
     */
    resync(newEpoch, frame, play) {
      epoch = newEpoch;
      given = true;
      queue.length = 0;
      seq = play && play.loopFrames ? sequenced(play) : null;
      score = play && !seq ? scored(play.events) : null;
      clock = { ...clock, frame, at: performance.now(), seen: true, held: true };
      busyMs = 0;
      waitingSince = -1;
      open = null; // rendered for the old epoch: the mixer refuses it
      if (ring) Atomics.store(ring.head, SOUNDING, 0);
      store = [];
      stored = 0;
      marked = -1;
      progressAt = -Infinity;
      next = -1;
      sentEnd = -1;
      hole = false;
      pump();
    },
    pump,
  };
}
