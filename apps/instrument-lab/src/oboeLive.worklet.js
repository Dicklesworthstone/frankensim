// The worker and AudioWorklet load the same module. No sample bank, pitch
// control or note oscillator. The worker warms up Wasm, then either feeds
// the buffered path or hands the compiled module to the direct worklet.
const block = 128,
  probes = 119,
  rate = 48000,
  frames = block + probes;
const phrase = [9, 12, 16, 21, 19, 17, 16, 14, 12, 11, 9, 7, 5, 7, 9];

// Player's fingerings from low C to high C, rehearsed for a wet reed.
// Open keys (bit zero is hole 1), Pa, unloaded µm, lip travel, optional
// shaded key and stroke. Pressure and lip opening move together.
const fingers = [
  [7340032, 5400, 290, 0, 20, 0.64],
  [7864320, 5400, 300, 0, 19, 0.5],
  [7602176, 5500, 311, 0, 18, 0.59],
  [7733248, 5511, 311, 0.03, 17, 0.54],
  [7667712, 6380, 377, 0, 16, 0.6],
  [7634944, 4910, 282, 0],
  [7675904, 5710, 303, 0.18],
  [7688192, 5600, 320, 0, 12, 0.88],
  [7694336, 6050, 325, 0.05],
  [7627776, 6250, 335, 0.07],
  [7697664, 5800, 317, 0],
  [7697536, 5600, 328, 0],
  [7697600, 5500, 316, 0],
  [7699904, 6600, 295, 0.42],
  [7602208, 5790, 330, 0],
  [8126468, 6466, 288, 0],
  [7667716, 7140, 379, 0.06],
  [7405572, 8180, 313, 0.43],
  [7438340, 8970, 330, 0.76],
  [7696388, 8550, 397, 0.43],
  [7698436, 8750, 383, 0.43],
  [7697409, 8930, 383, 0.43],
  [7698441, 10300, 320, 0.51, 3, 0.71],
  [7693441, 9644, 366, 0.76],
  [7699649, 9300, 337, 0.71],
];

export function instrument(api) {
  const ptr = api.oboe_init();
  if (!ptr) throw Error("Cannot initialise the reed");
  const header = new Float32Array(api.memory.buffer, ptr, 5);
  if (header.join() !== "48000,128,304,31,23") throw Error("Unexpected air column");
  let offset = ptr + 20;
  function rows(count, width) {
    return Array.from({ length: count }, () => {
      const row = Array.from(new Float32Array(api.memory.buffer, offset, width));
      offset += width * 4;
      return row;
    });
  }
  const geometry = { bore: rows(31, 2), holes: rows(23, 3) };
  const rest = api.oboe_block(0, 0, 0.00032, 0, 0, 23, 0);
  if (!rest) throw Error("Cannot seat the pads");
  const idle = new Float32Array(api.memory.buffer, rest + 4 * block, probes).slice();
  let key = 0,
    held = false,
    breath = 1,
    vibrato = 0.45,
    attack = 5,
    release = 17,
    travel = 0,
    colour = 0,
    pressure = 0;
  let age = 0,
    touch = 0,
    tail = 0,
    clock = 0,
    remaining = 0,
    nextPressure = 0,
    dirty = true,
    packet = new Float32Array(api.memory.buffer, rest, frames);
  const decay = 84;
  let score = -1,
    left = 0;
  const events = [];
  let epoch;
  // Map DOM timestamps to the sample clock of this breath. The worker
  // may already have computed a block. Preserve the within-block phase
  // of a late event and move subsequent events by the same delay.
  function play(event, frame = clock) {
    if (event.stop) {
      events.length = 0;
      epoch = undefined;
      frame = clock;
    } else if (event.stamp !== undefined) {
      if (epoch === undefined || (!tail && score < 0 && !events.length)) epoch = event.stamp - clock;
      frame = event.stamp - epoch;
      if (frame < clock) frame += block * Math.ceil((clock - frame) / block);
      // Do not replay a long pause in the audio context.
      if (frame > clock + 36 * block) frame = clock;
      frame = Math.max(frame, events.at(-1)?.frame ?? clock);
      epoch = event.stamp - frame;
    }
    if (frame < clock || !Number.isSafeInteger(frame) || (events.length && frame < events.at(-1).frame))
      throw Error("Gestures must be in sample order");
    if (frame === clock && !events.length) apply(event);
    else events.push({ frame, event });
  }
  function apply(event) {
    dirty = true;
    if ("breath" in event) breath = event.breath;
    if ("vibrato" in event) vibrato = event.vibrato;
    if ("attack" in event) attack = event.attack;
    if ("travel" in event) travel = event.travel;
    if ("lip" in event) colour = event.lip;
    if (event.demo) {
      remaining = 0;
      score = 0;
      left = 0;
      return;
    }
    if (!("key" in event)) return;
    score = -1;
    finger(event);
  }
  function finger(event) {
    // Reset the articulation clock on contact, even within a packet.
    // Finish the minimum onset for an ordinary short tap.
    if (remaining && (event.key !== null || event.stop || age >= 34)) {
      pressure += (nextPressure - pressure) * ((block - remaining) / block);
      remaining = 0;
    }
    if (event.key === null) {
      if (event.stop) age = 40;
      release = event.stop ? 8 : (event.release ?? 17);
      held = false;
      return;
    }
    if (!fingers[event.key]) throw Error("Outside playable range");
    // Lift the tongue on a fresh breath. Overlapping keys slur within
    // the register. A light touch separates the two registers.
    const crossing = key < 13 !== event.key < 13;
    touch = !held || event.tongue ? attack : crossing ? Math.max(2, attack - 2) : 0;
    key = event.key;
    held = true;
    tail = decay;
    age = 0;
  }
  function knot() {
    // The phrase and jaw targets have a 128-sample control interval
    // independent of the size or phase of an output packet.
    if (score >= 0 && left-- === 0) {
      if (score === phrase.length) {
        score = -1;
        finger({ key: null });
      } else {
        finger({ key: phrase[score], tongue: score === 0 || score === 8 });
        left = (score === 0 ? 156 : score === phrase.length - 1 ? 354 : 72) - 1;
        score++;
      }
    }
    remaining = block;
    dirty = true;
  }
  function command() {
    let [mask, p, opening, lip, h = 23, lift = 0] = fingers[key];
    if (key === 9) {
      // A4 can start on the next bore mode. Leave holes 9 and 10
      // uncovered for 19 ms, then close 13 and 17 as breath and lip
      // approach the sustained fork. The pads still travel in the solve.
      if (age < 7) mask = 7698176;
      else if (age < 44) mask = 7697408;
      const t = Math.min(1, Math.max(0, (age - 35) / 60));
      const u = t * t * (3 - 2 * t);
      p = 5600 + u * (p - 5600);
      opening = 312 + u * (opening - 312);
      lip = 0.02 + u * (lip - 0.02);
    }
    const blow = held || age < 34;
    // The tongue stops the jet before the player releases the air.
    // A very short tap gets time to speak. A new note always takes over.
    const stopping = decay - tail;
    const tongue = blow ? (age < touch ? 0.68 : 0) : stopping < release + 5 ? 0.68 : 0;
    const depth = vibrato * Math.min(1, Math.max(0, (age - 48) / 100));
    const pulse = depth * Math.sin((2 * Math.PI * 5.3 * clock) / rate);
    const effort = breath + 0.038 * pulse * Math.min(1, 4 * breath);
    const target = p * effort;
    nextPressure = pressure;
    if (blow) nextPressure += (target - pressure) / Math.max(1, 5 - age);
    else if (stopping >= 3) nextPressure *= Math.max(0, 1 - 1 / Math.max(1, release - stopping));
    // On the forked A a moving lip readily excites the next bore mode.
    // Keep support steady and pulse the breath on that fingering.
    const support = key === 9 ? lip : Math.max(0, lip + 0.028 * pulse + 0.03 * colour);
    // Limit jaw travel on the bottom C and forked A. Release the air
    // without closing the rest opening as the breath controller reaches zero.
    const jaw = key === 0 ? 0.006 * (travel - colour) : key === 9 ? 0.004 * (colour - travel)
      : -0.018 * travel - 0.009 * colour;
    // On low C and E-flat, leave the jaw freer as the player leans in.
    // Reusing this wider stroke on a soft C can cost the low register.
    const slope = (key === 0 || key === 3) && effort > 1 ? 1 : 0.85;
    const gap = 1 + slope * (Math.max(0.8, effort) - 1) + jaw;
    if (!api.oboe_begin(mask, nextPressure, opening * 1e-6 * gap, support, tongue, h, lift, remaining))
      throw Error("Air column refused this gesture");
    dirty = false;
  }
  function next(size = block) {
    if (!(size > 0 && size <= block && Number.isInteger(size))) throw Error("Invalid audio span");
    let start = 0;
    while (start < size) {
      while (events.length && events[0].frame === clock) apply(events.shift().event);
      const until = events.length ? events[0].frame - clock : size;
      let count = Math.min(size - start, until);
      if (tail || score >= 0) {
        if (!remaining) knot();
        if (dirty) command();
        count = Math.min(count, remaining);
        const at = api.oboe_span(start, start + count);
        if (!at) throw Error("Cannot advance the air column");
        if (packet.buffer !== api.memory.buffer || packet.byteOffset !== at)
          packet = new Float32Array(api.memory.buffer, at, frames);
        remaining -= count;
        if (!remaining) {
          pressure = nextPressure;
          if (held || age < 34) age++;
          else tail--;
        }
      } else {
        packet.fill(0, start, start + count);
        packet.set(idle, block);
      }
      start += count;
      clock += count;
    }
    return packet;
  }
  return {
    geometry,
    idle,
    play,
    next,
    get active() {
      return tail > 0 || score >= 0 || events.length > 0;
    },
    get demoKey() {
      return score >= 0 ? key : -1;
    },
  };
}

if (typeof registerProcessor === "function") {
  registerProcessor(
    "live-oboe",
    class extends AudioWorkletProcessor {
      constructor({ processorOptions }) {
        super();
        this.queue = [];
        this.running = false;
        this.trace = new Float32Array(8 * block + probes);
        this.cursor = 0;
        if (processorOptions?.module) {
          this.voice = instrument(new WebAssembly.Instance(processorOptions.module).exports);
          this.port.onmessage = ({ data }) => this.voice.play(data);
          return;
        }
        this.port.onmessage = ({ data }) => {
          this.link = data;
          this.link.onmessage = ({ data }) => this.queue.push(data);
        };
      }
      process(_, outputs) {
        if (this.voice) {
          if (this.voice.active) {
            const packet = this.voice.next();
            this.write(outputs[0][0], packet, this.voice.active, this.voice.demoKey);
          }
          return true;
        }
        const q = this.queue;
        // Allow a short final tail to drain after a delivery stall.
        if (!this.running && q.length < 24 && q.at(-1)?.[frames] !== 0) return true;
        if (!q.length) {
          this.running = false;
          this.port.postMessage("underrun");
          return true;
        }
        const packet = q.shift();
        this.write(outputs[0][0], packet, packet[frames] === 1, packet[frames + 1]);
        this.link.postMessage(packet, [packet.buffer]);
        return true;
      }
      write(out, packet, active, demo) {
        this.running = active;
        if (out.length !== block || sampleRate !== rate) throw Error("Unsupported audio clock");
        for (let i = 0; i < block; i++) out[i] = packet[i];
        this.trace.set(out, this.cursor);
        this.cursor += block;
        if (this.cursor === 8 * block || !this.running) {
          this.trace.fill(0, this.cursor, 8 * block);
          for (let i = 0; i < probes; i++) this.trace[8 * block + i] = packet[block + i];
          this.port.postMessage({ trace: this.trace, active, demo });
          this.cursor = 0;
        }
      }
    },
  );
} else if (typeof self !== "undefined") {
  self.onmessage = async ({ data: { url, link, mode } }) => {
    try {
      const response = await fetch(url);
      if (!response.ok) throw Error("Missing oboe module");
      const {
        module,
        instance: { exports: api },
      } = await WebAssembly.instantiate(await response.arrayBuffer());
      const at = api.oboe_stereo();
      if (!at) throw Error("Room unavailable");
      const n = new Float32Array(api.memory.buffer, at, 1)[0];
      const impulse = new Float32Array(api.memory.buffer, at + 8, 2 * n).slice();
      // Warm the compiled loop with a disposable voice. No sound is kept.
      const warm = instrument(api);
      warm.play({ key: 9 });
      for (let i = 0; i < 48; i++) warm.next();
      const start = performance.now();
      for (let i = 0; i < 96; i++) {
        if (i === 48) warm.play({ key: 16 });
        warm.next();
      }
      // Reserve at least a quarter of the callback budget for the stereo
      // convolver and browser mixer. Slower devices keep the worker queue.
      const ms = (performance.now() - start) / 96;
      const direct = mode === "direct" || (mode !== "buffered" && ms < (0.75 * block) / 48);
      const options = {
        geometry: warm.geometry,
        idle: warm.idle,
        impulse,
        ms,
        module: direct ? module : null,
      };
      if (direct) {
        self.postMessage(options, [impulse.buffer]);
        return;
      }
      const voice = instrument(api);
      // A view change in WebKit can suspend port delivery for several
      // callbacks. Prime 64 ms and cap the control backlog at 96 ms.
      const pool = Array.from({ length: 36 }, () => new Float32Array(frames + 2));
      const wake = new MessageChannel();
      let queued = false;
      function schedule() {
        if (!queued && pool.length && voice.active) {
          queued = true;
          wake.port1.postMessage(0);
        }
      }
      // Yield after at most two blocks so incoming fingers take effect even
      // while filling the buffer. Nothing runs while the instrument rests.
      wake.port2.onmessage = () => {
        queued = false;
        for (let i = 0; i < 2 && pool.length && voice.active; i++) {
          const packet = pool.pop();
          packet.set(voice.next());
          packet[frames] = Number(voice.active);
          packet[frames + 1] = voice.demoKey;
          link.postMessage(packet, [packet.buffer]);
        }
        schedule();
      };
      link.onmessage = ({ data }) => {
        pool.push(data);
        schedule();
      };
      self.onmessage = ({ data }) => {
        voice.play(data);
        schedule();
      };
      self.postMessage(options, [impulse.buffer]);
    } catch (error) {
      self.postMessage({ error: String(error) });
    }
  };
}
