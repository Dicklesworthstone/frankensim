// The worker and AudioWorklet load the same module. No sample bank, pitch
// control or note oscillator. The worker warms up Wasm, then either feeds
// the buffered path or hands the compiled module to the direct worklet.
const block = 128,
  probes = 119 + 9 * 5 + 22,
  rate = 48000,
  frames = block + probes;
// One worker turn. Transfer four solved blocks together. There is no
// batching of control times or PCM on the sample clock.
const batch = 4;
// One writer and one reader, as on the flute. The count protects
// samples, the matching pose and the optional end-of-breath recovery.
// Slots are not recycled until the callback has copied all three.
const recoveryWords = 200 * 7, slotWords = frames + 2 + recoveryWords;
function audioBank(memory) {
  const count = new Int32Array(memory, 0, 2);
  const slots = Array.from({ length: (memory.byteLength - 8) / (4 * slotWords) },
    (_, i) => new Float32Array(memory, 8 + 4 * slotWords * i, slotWords));
  return { count, slots, cursor: 0 };
}
// A breath up to A, an articulated reply and a quieter echo.
// Fingering, duration in control intervals, initial and final air effort,
// and an explicit stroke. Only player commands change during the swell.
const phrase = [
  [9, 146, 0.902, 1.026, true], [12, 76, 0.91, 0.90],
  [16, 74, 1.018, 1.06], [21, 104, 1.015, 0.884],
  [19, 68, 0.93, 0.982], [17, 66, 1.026, 0.98],
  [16, 83, 0.988, 0.93], [14, 86, 1.042, 0.956],
  [12, 82, 0.94, 0.88], [12, 70, 0.89, 0.926, true],
  [11, 76, 0.974, 1.034], [9, 84, 1.025, 0.967],
  [7, 78, 0.91, 0.935, true], [5, 93, 0.981, 0.965],
  [7, 85, 0.935, 0.91], [9, 315, 0.959, 0.901],
];

// Player's fingerings from low C to high C, rehearsed for a wet reed.
// Open keys (bit zero is hole 1), Pa, unloaded µm, lip travel, optional
// shaded key and stroke. Pressure and lip opening move together.
const fingers = [
  // Low C with the B pad down, the bell vent open and hole 21 shaded.
  // The weaker attack on three open vents can start two separate modes.
  [5242880, 7100, 402, 0.055, 20, 0.965],
  // Keep the right little finger down under C sharp. A fully open
  // lower joint leaves the note very sharp at a strong dynamic.
  [6815744, 5400, 301, 0, 19, 0.74],
  [7602176, 5500, 311, 0, 18, 0.59],
  [7733248, 5511, 311, 0.03, 17, 0.54],
  [7667712, 6380, 377, 0, 16, 0.65],
  [7634944, 4910, 282, 0],
  // Fork through F while holding its vent part way. This keeps the
  // lower mode sounding even on a soft D or a very strong descent.
  [7708672, 5710, 315, 0.18, 15, 0.32],
  [7688192, 6440, 375, 0.02, 12, 0.86],
  [7694336, 6400, 343, 0],
  [7627776, 6250, 335, 0.07],
  [7697664, 5800, 317, 0],
  [7697536, 5600, 328, 0],
  [7697600, 5500, 300, 0],
  [7699904, 6600, 271, 0.42],
  [7602208, 5790, 330, 0],
  [8126468, 6466, 265, 0],
  [7667716, 7140, 379, 0.06],
  // Roll the lower vent part way open from E. This leaves the octave
  // key down across E–F and takes less travel on the way back to E.
  [7667716, 8060, 304, 0.63, 18, 0.28],
  [7438340, 8970, 330, 0.76],
  [7696388, 8550, 397, 0.43],
  [7698436, 8750, 352, 0.43],
  [7697409, 8930, 352, 0.43],
  [7698441, 10300, 320, 0.51, 3, 0.71],
  [7693441, 9644, 366, 0.76],
  [7699649, 9300, 310, 0.71],
];

function ease(x) {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2 * u);
}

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
  const [[places, soundSpeed]] = rows(1, 2);
  if (places !== 4 || !(soundSpeed > 300 && soundSpeed < 400))
    throw Error("Unexpected microphone geometry");
  geometry.listening = { soundSpeed, seats: rows(places, 2), outlets: rows(23, 3) };
  if (!api.oboe_listen(1)) throw Error("Cannot position the microphone");
  if (!api.oboe_touch(64 / 127)) throw Error("Cannot initialise the fingers");
  if (!api.oboe_breath(0)) throw Error("Cannot initialise the airway");
  // Keep the tongue near the cane. Brace against most of the mean
  // pressure and allow the respiratory muscles 20 ms to adjust to load.
  // These are player choices, not measured anatomy.
  if (!api.oboe_posture(0.00095, 0.985, 0.020)) throw Error("Cannot prepare the mouth");
  const rest = api.oboe_block(0, 0, 0.00032, 0, 0, 23, 0);
  if (!rest) throw Error("Cannot seat the pads");
  const idle = new Float32Array(api.memory.buffer, rest + 4 * block, probes).slice();
  let key = 0,
    from = -1,
    held = false,
    breath = 1,
    vibrato = 0.45,
    attack = 5,
    articulation = "natural",
    stroke = "natural",
    strength = 64 / 127,
    release = 17,
    travel = 0,
    colour = 0,
    pressure = 0;
  let age = 0,
    beat = 0,
    wind = 0,
    load = 0,
    touch = 0,
    contactSpan = 0,
    tail = 0,
    clock = 0,
    remaining = 0,
    nextPressure = 0,
    dirty = true,
    packet = new Float32Array(api.memory.buffer, rest, frames);
  const decay = 84;
  let score = -1,
    left = 0;
  // Manual and CC92 strokes use the same contact as a key repetition.
  // Keep the fractional deadline so irregular periods do not drift to a
  // packet boundary. No timer runs while a fingering is released.
  let tongueHz = 0, nextTouch = Infinity;
  const events = [];
  let epoch, quiet = 0, started = false;
  // Map DOM timestamps to the sample clock of this breath. The worker
  // may already have computed a block. Preserve the within-block phase
  // of a late event and move subsequent events by the same delay.
  function play(event, frame = clock) {
    // The observer is independent of the player's sample clock. A mic
    // switch must not interrupt a ramp or shift the next MIDI timestamp.
    if ("mic" in event) {
      if (!Number.isInteger(event.mic) || !api.oboe_listen(event.mic))
        throw Error("Unknown microphone");
      return;
    }
    if (event.stop) {
      events.length = 0;
      if (event.stamp !== undefined) {
        if (!tail && score < 0 && epoch !== undefined)
          quiet += Math.max(0, event.stamp - epoch - clock);
        epoch = event.stamp - clock;
      }
      frame = clock;
    } else if (event.stamp !== undefined) {
      if (epoch === undefined || (!tail && score < 0 && !events.length)) {
        // The solver sleeps between phrases. Catch up inspiratory flow
        // without replaying silent audio or discarding the resting grip.
        if (epoch !== undefined) quiet += Math.max(0, event.stamp - epoch - clock);
        epoch = event.stamp - clock;
      }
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
    // Interrupted control knots start with the last pressure actually
    // delivered to the tract, including intervening expression messages.
    if (remaining) pressure = packet[block + 118];
    dirty = true;
    if ("articulation" in event) articulation = event.articulation;
    if ("breath" in event) breath = event.breath;
    if ("vibrato" in event) vibrato = event.vibrato;
    if ("attack" in event) attack = event.attack;
    if ("strike" in event) {
      if (!api.oboe_touch(event.strike)) throw Error("Invalid finger effort");
      strength = event.strike;
    }
    if ("travel" in event) travel = event.travel;
    if ("lip" in event) colour = event.lip;
    if ("tongueHz" in event && event.tongueHz !== tongueHz) {
      const hz = event.tongueHz;
      if (!(hz >= 0 && hz <= 9)) throw Error("Invalid tongue rate");
      // Preserve the fraction of a stroke still to go while sliding.
      const rest = Number.isFinite(nextTouch) ? (nextTouch - clock) * tongueHz : rate;
      tongueHz = hz;
      nextTouch = held && score < 0 && hz ? clock + rest / hz : Infinity;
    }
    if (event.demo) {
      nextTouch = Infinity;
      remaining = 0;
      score = 0;
      left = 0;
      return;
    }
    if (!("key" in event)) return;
    score = -1;
    finger(event);
    nextTouch = held && tongueHz ? clock + rate / tongueHz : Infinity;
  }
  function finger(event) {
    // Contact, key travel and the continuous breath have separate clocks.
    // An explicit note-off acts on its sample, including a very short tap.
    remaining = 0;
    if (event.key === null) {
      if (event.stop) stroke = "detached";
      release = event.stop ? 8 : (event.release ?? 17);
      held = false;
      return;
    }
    if (!fingers[event.key]) throw Error("Outside playable range");
    const repeat = held && key === event.key;
    stroke = event.legato && held && !repeat ? "slur" : articulation;
    if (started && quiet && !api.oboe_breath(Math.min(4 * rate, quiet)))
      throw Error("Cannot restore breath between phrases");
    started = true;
    quiet = 0;
    const crossing = key < 13 !== event.key < 13;
    const tap = !held || event.tongue || repeat;
    // Allow the right hand to finish its longer closures on the way
    // down. G to E needs the same help as a wider descent to E.
    const down = held && (event.key < 7 && key >= event.key + 2 || event.key === 13 && key >= 21);
    touch = stroke === "detached" && held ? attack + 12 : tap ? attack
      : stroke === "slur" ? 0 : down ? attack + 3
      : crossing || stroke === "portato" ? Math.max(3, attack - 1) : 0;
    // On the forked F sharp the two spring returns are still moving
    // on a quick attack. Keep the tongue seated until the fingers clear.
    if (!held && event.key === 6) touch += 5;
    // The low C extension also needs time for the pads to close,
    // even when the performer strikes hard. Leave slurs untouched.
    if (event.key === 0 && touch > 0) touch = Math.max(touch, 5);
    // From silence use the full seat. The portato brush only has a
    // column of moving air to interrupt after the first note.
    load = held && stroke === "portato" ? 0.38 + 0.14 * strength : 0.64 + 0.08 * strength;
    if (held && event.key === 3 && stroke === "natural") touch = Math.max(touch, 12);
    if (held && !repeat && event.key === 13 && stroke === "natural") {
      touch = 6;
      load = 0.20;
    }
    // The long column must re-form before the fork closes on a drop
    // to A. Stay seated about 11 ms longer. A held A needs no new fork.
    if (held && key >= 14 && event.key === 9 && stroke === "natural") touch += 4;
    // On repeated strokes the key is already seated and the tongue
    // only has its resting clearance to cross. A lighter, shorter
    // touch keeps the column moving between the two syllables.
    if (repeat) {
      // A long seal lets the forked A sag or the long column jump
      // register. Keep air under the half-open vents in particular.
      const shaded = key >= 1 && key <= 3;
      const light = stroke === "portato", separate = stroke === "detached";
      touch = key <= 9 ? 4 : Math.max(4, attack);
      if (key === 6) {
        load = separate ? 0.118 : light ? 0.092 : 0.106;
      } else if (shaded) {
        if (separate || light) load = (separate ? 0.105 : 0.09) + 0.045 * strength;
        else {
          touch = Math.max(4, attack);
          load *= 0.077 + 0.18 * strength * strength;
        }
      } else if (separate) {
        touch += key <= 9 ? 1 : 7;
        load = key <= 9 ? 0.143 : 0.235 + 0.065 * strength;
      } else if (light) load = 0.105 + 0.043 * strength;
      else load *= key === 4 ? 0.194 : 0.225;
    }
    contactSpan = touch;
    if (!held) wind = 0;
    // The tongue can start a new stroke while the fingers stay seated.
    // Restarting the fork on A at each repetition gives an audible chirp.
    beat = 0;
    if (!repeat) age = 0;
    from = held ? key : -1;
    key = event.key;
    held = true;
    tail = decay;
  }
  function knot() {
    // The phrase and jaw targets have a 128-sample control interval
    // independent of the size or phase of an output packet.
    if (score >= 0 && left-- === 0) {
      if (score === phrase.length) {
        score = -1;
        finger({ key: null });
      } else {
        const [note, beats, , , tongue] = phrase[score++];
        finger({ key: note, tongue, legato: articulation === "natural" && !tongue });
        left = beats - 1;
      }
    }
    remaining = block;
    dirty = true;
  }
  function command() {
    let [mask, p, opening, lip, h = 23, lift = 0] = fingers[key];
    const slur = stroke === "slur";
    // Unfork both quiet Gs in the reply. The open vent speaks on
    // less wind, leaving room for the next F to grow.
    if (score > 0 && key === 7) {
      mask = 7696384;
      h = 23;
      p = 5610;
      opening = 312;
      lip = 0.028;
    }
    // On a long descent to C, let the left little finger follow the
    // right. Keep the low B vent free through the attack. Closing both
    // extensions together can leave the column on its second mode.
    if (slur && from >= 4 && key === 0 && age < 47) mask |= 1 << 21;
    if (slur && from >= 4 && key === 0 && age < 24) {
      const x = Math.min(1, (24 - age) / 10);
      const a = x * x * (3 - 2 * x);
      if (age < 8) mask |= 1 << 15;
      lip -= 0.05 * a;
      opening *= 1 + 0.04 * a;
    }
    // Carry the wind on a descent. The low extensions need travel
    // time on the right pinky. Let the F vent stand open during the
    // stroke, then release the low B lever after the ring finger lands.
    if (slur && from >= 7 && key >= 1 && key <= 3 && age < 86) {
      const start = Math.min(1, (86 - age) / 48);
      const w = start * start * (3 - 2 * start);
      if (key === 1) {
        p += (6450 - p) * w;
        opening += (360 - opening) * w;
      } else {
        if (age < 38) mask &= ~(1 << 21);
        p += ((key === 2 ? 6600 : 6760) - p) * w;
        opening += ((key === 2 ? 361 : 379) - opening) * w;
        lift += ((key === 2 ? 1 : 0.9) - lift) * w;
      }
      const time = key === 3 ? 9 : 13;
      if (age < time) {
        mask |= 1 << 15;
        if (key === 1) lift = 0.95;
      }
      const u = Math.max(0, Math.min(1, (time + 7 - age) / 7));
      const startAir = u * u * (3 - 2 * u);
      p *= 1 + (key === 1 ? 0.05 : 0.03) * startAir;
      opening *= 1 + (key === 1 ? 0.03 : 0.015) * startAir;
    }
    if (slur && key === 3 && from >= 14 && age < 31) {
      // As the octave vent closes, let the lower blade drop away
      // from the lip. Keep the tongue clear through the descent.
      if (age < 25) mask |= 1 << 21;
      const u = Math.min(1, (31 - age) / 12);
      const w = u * u * (3 - 2 * u);
      opening *= 1 + 0.09 * w;
      lip -= 0.06 * w;
    }
    // The tongue stays clear on these octave drops. Roll the lip
    // across the reed while the octave key springs back.
    if (slur && from >= 14 && age < 17) {
      const u = Math.min(1, (17 - age) / 7);
      const w = u * u * (3 - 2 * u);
      if (key === 8) opening *= 1 + 0.16 * w;
      if (key === 9) {
        p *= 1 - 0.06 * w;
        opening *= 1 + 0.02 * w;
        lip -= 0.05 * w;
      }
      if (key >= 4 && key <= 6) {
        p *= 1 + 0.03 * w;
        opening *= 1 - 0.055 * w;
        lip += 0.05 * w;
      }
    }
    if (slur && key === 13 && from >= 20 && age < 21) {
      const w = Math.min(1, (21 - age) / 10);
      lip -= 0.26 * w;
      opening *= 1 + 0.11 * w;
      p *= 1 - 0.24 * w;
    }
    if (slur && key === 13 && age < 23) {
      const x = Math.min(1, (23 - age) / 11);
      const a = x * x * (3 - 2 * x);
      opening *= 1 + 0.11 * a;
      lip -= 0.19 * a;
      p *= 1 - 0.01 * a;
    }
    if (key === 6 && age > 12)
      opening *= 1 - 0.05 * Math.min(1, (age - 12) / 20);
    if (key === 6 && age < 40) {
      // A slurred descent can leave the long air column vibrating
      // on its second mode. Let the F vent open while the pads seat
      // and roll the lip back before closing down to a partial lift.
      const x = Math.min(1, (40 - age) / 12);
      const w = x * x * (3 - 2 * x);
      if (slur && from >= 7) {
        opening *= 1 + 0.08 * w;
        lip = Math.max(0, lip - 0.14 * w);
        lift += (1 - lift) * w;
      } else if (stroke === "portato") lift += (1 - lift) * w;
    }
    // Let the right ring finger lift clear before half-holing E4.
    // Asking for the partial stroke from rest tends to overblow the entry.
    if (key === 4 && age < 14) h = 23;
    // Let the low C spring finish its travel before shading the vent.
    // The partial opening at release can launch the second register.
    if (key === 0 && age < 24) h = 23;
    // Let the right index spring return freely on the way to G and
    // A-flat. Seating it on the first stroke can start the upper mode.
    if (key === 7 && age < 14) {
      mask = 7696384;
      h = 23;
    }
    if (key === 8 && age < 24) mask = 7698432;
    if (key === 9 && from < 0) {
      if (age < 15) mask = 7699456;
      const w = ease((32 - age) / 15);
      p *= 1 + 0.055 * w;
      opening *= 1 - 0.025 * w;
      lip -= 0.06 * w;
    }
    const repeat = from === key;
    const rolling = key >= 4 && key !== 6 && key !== 13;
    const drop = key === 9 && from >= 14 && stroke === "natural";
    const lower = (key === 4 || key === 5) && from >= 0 && stroke === "natural";
    if (held && from >= 0 && !repeat && rolling && !drop && !lower && beat < 12) {
      // The fingers lead a change of embouchure. Carry the previous
      // breath and jaw setting under them. Leave expression, including
      // a cut to zero pressure, on the controller's own sample clock.
      const ms = (beat + 1) * block * 1000 / rate;
      const previous = fingers[from];
      p += (previous[1] - p) * (1 - ease(ms / (slur ? 31 : 26)));
      opening += (previous[2] - opening) * (1 - ease(ms / 30));
      lip += (previous[3] - lip) * (1 - ease(ms / 26));
    }
    // The thumb can anticipate the octave vent in a known slur. A
    // live player gets only the follow-through after pressing E.
    if (score === 2 && left < 9 && slur) {
      const lead = ease((9 - left) / 9);
      if (left < 3) mask |= 1 << 2;
      p *= 1 + 0.15 * lead;
      opening *= 1 + 0.09 * lead;
    }
    if (held && key === 16 && from === 12 && slur) {
      const roll = ease((20 - beat) / 15);
      p *= 1 + 0.19 * roll;
      opening *= 1 - 0.10 * roll;
    }
    if (score === phrase.length) {
      const end = ease((age - 135) / 180);
      p *= 1 - 0.127 * end;
      opening *= 1 - 0.043 * end;
    }
    // Ease the breath for a connected ending. A detached stroke uses
    // the tongue against the moving tips while pressure is still high.
    const stopping = decay - tail;
    // End a connected tone on the breath. After a tongue stop, relax
    // the muscle over 32 ms while keeping the tip near the blades.
    // Jumping directly to the resting posture lets the compressed
    // blades spring apart and pumps another pulse through the bore.
    const stop = stroke === "detached" || stroke === "portato";
    const cutoff = stroke === "detached" ? 0 : Math.round(0.55 * (release - 8));
    const brush = from >= 0 && !stop && rolling && !slur;
    let press = load;
    if (touch > 0 && (brush || repeat)) {
      const taper = ease(Math.min(beat + 1, touch) / 2.7);
      press *= taper * (repeat ? 1 : drop ? 0.72 : lower ? 0.60 : 0.38);
    }
    const tongue = held ? (touch > 0 ? press : 0)
      : !stop || stopping < cutoff ? 0 : 0.68 * (1 - ease((stopping - release + 1) / 12));
    const depth = vibrato * Math.min(1, Math.max(0, (wind - 48) / 100));
    // Continue the player's breath pulse across fingers, as in the
    // Partita. The slower jaw motion follows the pressure change.
    const seconds = clock / rate;
    const phase = 2 * Math.PI * (5.1 * seconds + 0.22 * Math.sin(3 * seconds));
    const pulse = depth * Math.sin(phase);
    let phraseAir = 1;
    if (score > 0) {
      const [, span, from, to] = phrase[score - 1];
      const u = 1 - left / span;
      phraseAir = from + (to - from) * u * u * (3 - 2 * u);
      if (score === phrase.length) phraseAir += 0.079 * ease(u / 0.43) * ease((0.92 - u) / 0.48);
    }

    const effort = breath * phraseAir + (score > 0 ? 0.07 : 0.057) * pulse * Math.min(1, 4 * breath);
    // Keep the upper vents clear for the first 80 ms on a tongued
    // descent to A. Relax the grip as the right hand takes the fork.
    if (held && drop && beat < 41) {
      if (beat < 30) mask = 7699456;
      const hold = ease((41 - beat) / 24);
      p *= 1 + 0.02 * hold;
      opening *= 1 - 0.035 * hold;
      lip += 0.095 * hold;
    }
    // Seat E and F on a fresh breath impulse as the pads land.
    // Without this a light touch can leave the octave ringing.
    if (held && (lower || (repeat && (key === 4 || key === 5))) && beat < 43) {
      const push = ease((43 - beat) / 21) * Math.max(0.35, Math.min(1, (1.075 - effort) / 0.16));
      p *= 1 + 0.093 * push;
      opening *= 1 + 0.067 * push;
    }
    if (key === 4 && from < 0 && age < 40) {
      // Gather the blades slightly on a quiet E while the pad travels.
      const gather = Math.min(1, (40 - age) / 20) * Math.min(1, Math.max(0, (1 - effort) * 9));
      opening *= 1 - 0.04 * gather;
      p *= 1 + 0.02 * gather;
    }
    if (key === 7 && effort < 1) opening *= 1 - 0.025 * Math.min(1, (1 - effort) * 7);
    if (key === 0) {
      // A quiet repeat needs the narrower slit too. Release the jaw
      // gradually while the tongue returns to its resting clearance.
      if (repeat && beat < 40)
        opening *= 1 - 0.033 * ease((40 - beat) / 24) * ease((1.01 - effort) / 0.08);
      // Start the long column against a slightly narrower slit. Move
      // the lip contact in as the reed starts to speak. A forceful
      // breath needs less help from the jaw to close the blades.
      const push = Math.max(0, Math.min(1, (breath - 0.94) / 0.13));
      opening *= 1 - (0.055 - 0.035 * push) *
        Math.max(0, Math.min(1, (28 - age) / 18));
      lip -= 0.04 * (1 - push) * Math.max(0, Math.min(1, (48 - age) / 32));
    }
    if (key === 6) {
      // On a re-attack leave the fork still. Yield at the jaw through
      // the release instead of starting the longer finger motion again.
      if (repeat && beat < 42) {
        const yieldLip = ease((42 - beat) / 24);
        p *= 1 + 0.031 * yieldLip;
        opening *= 1 + 0.058 * yieldLip;
      }
      opening -= 60 * Math.max(0, 1 - Math.max(0.8, effort));
    }
    const target = p * effort;
    nextPressure = pressure;
    if (held) {
      // On the first note give the tip time to seat before building
      // pressure behind it. Keep the air moving on a rearticulation.
      if (wind >= 2) nextPressure += (target - pressure) * remaining /
        (remaining + block * Math.max(0, 4 - Math.min(wind, age)));
    } else if (stopping >= (stroke === "detached" ? 3 : 0))
      nextPressure *= Math.max(0, 1 - 1 / Math.max(1, release - stopping));
    if (held && repeat && beat < 43) {
      // Lighten the breath as the tip lands, then follow through.
      // Pressure alone is requested. Contact and flow set the break.
      const after = beat + 0.5 - contactSpan;
      const settle = ease((beat + 0.5) / 4) * ease(1 - after / 8);
      const liftOff = ease(after / 7) * ease((28 - after) / 19);
      const swing = (key >= 1 && key <= 4) || key === 6 ? 0.025
        : stroke === "portato" ? 0.035 : stroke === "detached" && key > 9 ? 0.085 : 0.06;
      nextPressure *= 1 + swing * (0.38 * liftOff - settle);
    }
    // On the forked A a moving lip readily excites the next bore mode.
    // Keep support steady and pulse the breath on that fingering.
    const support = key === 9 ? lip : Math.max(0, lip + 0.028 * depth * Math.sin(phase - 0.35) + 0.03 * colour);
    // Limit jaw travel on the bottom C and forked A. Release the air
    // without closing the rest opening as the breath controller reaches zero.
    const jaw = key === 0 ? 0.006 * (travel - colour) : key === 9 ? 0.004 * (colour - travel)
      : -0.018 * travel - 0.009 * colour;
    // Keep the static pressure-to-gap ratio on low C and G. A wider
    // opening on quiet C can let the third partial sound on its own.
    const slope = key === 0 || key === 7 || (key === 3 && effort > 1)
      || (key === 9 && effort < 1) ? 1 : 0.85;
    // Open the upper B-flat vent a little more as the air increases.
    if (key === 22) lift += Math.max(0, effort - 1);
    if (key === 2) lift = Math.min(1, lift + 0.88 * Math.max(0, effort - 1));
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
      // Give a simultaneous key change or release priority over a repeat.
      if (Math.round(nextTouch) <= clock) {
        if (remaining) pressure = packet[block + 118];
        finger({ key, tongue: true });
        nextTouch += rate / tongueHz;
      }
      const until = Math.min(events[0]?.frame ?? Infinity, Math.round(nextTouch)) - clock;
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
          if (held) {
            age++;
            beat++;
            wind++;
            if (touch) touch--;
          } else tail--;
        }
      } else {
        packet.fill(0, start, start + count);
        quiet += count;
        // The player keeps the last fingering between breaths. Leave
        // both the slider and the fingertip at their last solved pose.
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
    // Read only after the last release. The time charged on a new
    // attack still comes from the event clock, never from the display.
    recovery() {
      if (tail || score >= 0 || events.length) return;
      const address = api.oboe_recovery();
      if (address) return new Float32Array(api.memory.buffer, address, recoveryWords);
    },
    // Only the worker looks ahead in a written phrase. The solver has
    // a fixed heap after setup. A checkpoint stays inside this instance
    // and is valid at a packet boundary, between calls into Wasm.
    checkpoint() {
      const memory = new Uint8Array(api.memory.buffer).slice();
      const pending = events.slice();
      const state = [key, from, held, breath, vibrato, attack, articulation, stroke, strength, release,
        travel, colour, pressure, age, beat, wind, load, touch, tail, clock, remaining, nextPressure,
        dirty, score, left, epoch, quiet, started, tongueHz, nextTouch, contactSpan];
      return () => {
        new Uint8Array(api.memory.buffer).set(memory);
        events.length = 0;
        events.push(...pending);
        [key, from, held, breath, vibrato, attack, articulation, stroke, strength, release,
          travel, colour, pressure, age, beat, wind, load, touch, tail, clock, remaining, nextPressure,
          dirty, score, left, epoch, quiet, started, tongueHz, nextTouch, contactSpan] = state;
      };
    },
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
        this.returning = [];
        this.prime = processorOptions?.prime ?? 24;
        this.row = 0;
        this.running = false;
        // Retain each 128-frame contact row for inspecting a press too
        // short to see at display rate. The microphone still runs live.
        this.trace = new Float32Array(8 * (block + probes));
        this.cursor = 0;
        if (processorOptions?.module) {
          this.voice = instrument(new WebAssembly.Instance(processorOptions.module).exports);
          this.port.onmessage = ({ data }) => this.voice.play(data);
          return;
        }
        if (processorOptions?.ring) {
          this.bank = audioBank(processorOptions.ring);
          return;
        }
        this.port.onmessage = ({ data }) => {
          this.link = data;
          this.link.onmessage = ({ data }) => {
            if (data === "take") {
              // Keep at least one group of runway when the player takes
              // over a sounding phrase. Otherwise a key just before the
              // last frame of a group leaves no time for the round trip
              // and the first new solve. Commit before replying "taken"
              // so the worker restores the corresponding checkpoint.
              const q = this.queue;
              const reserve = q[Number(this.row > 0)];
              if (this.running && reserve?.rows && !reserve.committed) {
                reserve.committed = true;
                this.link.postMessage("started");
              }
              while (q.at(-1)?.rows && !q.at(-1).committed) q.pop();
              this.link.postMessage("taken");
            } else if (data.rows) this.queue.push(data);
            else this.queue.push(...data);
          };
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
        if (this.bank) {
          const { count, slots, cursor } = this.bank;
          const n = Atomics.load(count, 0);
          if (!this.running && n < this.prime && (!n || slots[(cursor + n - 1) % slots.length][frames])) return true;
          if (!n) {
            this.running = false;
            this.port.postMessage("underrun");
            return true;
          }
          const packet = slots[cursor];
          this.write(outputs[0][0], packet, packet[frames] === 1, packet[frames + 1]);
          this.bank.cursor = (cursor + 1) % slots.length;
          Atomics.sub(count, 0, 1);
          Atomics.notify(count, 0, 1);
          return true;
        }
        const q = this.queue;
        // Allow a short final tail to drain after a delivery stall.
        if (!this.running && q.length < this.prime && !q.at(-1)?.rows && q.at(-1)?.[frames] !== 0) return true;
        if (!q.length) {
          this.running = false;
          this.port.postMessage("underrun");
          return true;
        }
        const rows = q[0].rows;
        if (rows && !q[0].committed) {
          q[0].committed = true;
          this.link.postMessage("started");
        }
        const packet = rows ? rows[this.row++] : q.shift();
        this.write(outputs[0][0], packet, packet[frames] === 1, packet[frames + 1]);
        if (!rows) {
          // The final block owns a longer recovery trace. It did not come
          // from the pool, but it must still flush a short last batch.
          const recycle = this.returning;
          if (packet.length === frames + 2) recycle.push(packet);
          if (recycle.length === batch || (!this.running && recycle.length)) {
            this.link.postMessage(recycle, recycle.map(p => p.buffer));
            recycle.length = 0;
          }
        } else if (this.row === rows.length) {
          q.shift();
          this.row = 0;
        }
        return true;
      }
      write(out, packet, active, demo) {
        this.running = active;
        if (out.length !== block || sampleRate !== rate) throw Error("Unsupported audio clock");
        for (let i = 0; i < block; i++) out[i] = packet[i];
        this.trace.set(out, this.cursor);
        const base = 8 * block + (this.cursor / block) * probes;
        for (let i = 0; i < probes; i++) this.trace[base + i] = packet[block + i];
        this.cursor += block;
        if (this.cursor === 8 * block || !this.running) {
          this.trace.fill(0, this.cursor, 8 * block);
          // Keep the recovery with its final block. A queued phrase
          // can still be abandoned right up to its last group.
          const recovery = active ? undefined : this.voice
            ? this.voice.recovery()?.slice() : new Float32Array(packet.subarray(frames + 2));
          this.port.postMessage({ trace: this.trace, rows: this.cursor / block, active, demo,
            recovery, end: currentFrame + block });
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
      // The direct path has no queue. On a busy worker, allow one
      // long port-delivery stall during a camera or contact change.
      // Keep the shorter buffer if the solver can catch up quickly.
      const constrained = ms >= (0.625 * block) / 48;
      // Message ports can stall behind a long camera draw in WebKit.
      // On isolated pages pace the worker from the audio clock instead.
      // Keep the reversible preview path if the score needs a head start.
      const shared = !direct && ms < block / 48 && self.crossOriginIsolated &&
        typeof SharedArrayBuffer === "function";
      // An unisolated WebKit embed can hold returned arrays for a full
      // camera draw. Allow these extra transfers in flight, without
      // waiting for them to fill or using them as a playback target.
      const capacityLive = shared ? 24 : constrained ? 164 : 36;
      const options = {
        prime: shared ? 16 : constrained ? 52 : 24,
        lookahead: Math.ceil(capacityLive * block * 1000 / rate),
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
      if (shared) {
        link.close();
        const ring = new SharedArrayBuffer(8 + capacityLive * 4 * slotWords);
        const { slots, count } = audioBank(ring);
        let cursor = 0, timer;
        function produce() {
          let idle = 0;
          while (voice.active && !Atomics.load(count, 1)) {
            if (Atomics.load(count, 0) === slots.length) {
              // Only this dedicated worker waits. Back off if the audio
              // context is suspended, without losing a pending note-off.
              if (++idle > 12) {
                timer = setTimeout(produce, 30);
                return;
              }
              Atomics.wait(count, 0, slots.length, 16);
              continue;
            }
            idle = 0;
            const packet = slots[cursor];
            packet.set(voice.next());
            packet[frames] = Number(voice.active);
            packet[frames + 1] = voice.demoKey;
            if (!voice.active) {
              const recovery = voice.recovery();
              if (recovery) packet.set(recovery, frames + 2);
              else packet.fill(0, frames + 2);
            }
            cursor = (cursor + 1) % slots.length;
            Atomics.add(count, 0, 1);
          }
        }
        self.onmessage = ({ data }) => {
          clearTimeout(timer);
          Atomics.sub(count, 1, 1);
          voice.play(data);
          produce();
        };
        self.postMessage({ ...options, ring }, [impulse.buffer]);
        return;
      }
      const pool = Array.from({ length: capacityLive }, () => new Float32Array(frames + 2));
      // A known score can get a head start on a slower worker. Leave
      // time for message delivery and never reserve more than 48 MiB.
      // Transfer whole groups in advance. A return trip per block can
      // starve the mixer even when the solution is ready. Each group
      // remains reversible until the worklet plays its first sample.
      const group = 24;
      const duration = phrase.reduce((n, note) => n + note[1], 0);
      const capacity = Math.floor(48 * 1024 * 1024 /
        (api.memory.buffer.byteLength + group * (frames + 2) * 4));
      const future = [];
      const takeover = [];
      let preview = false, priming = false, began = 0, ahead = 0, sent = 0;
      const wake = new MessageChannel();
      let queued = false;
      const live = [];
      let deadline = 0;
      const reserveMs = 26 * block * 1000 / rate;
      function schedule() {
        if (takeover.length) return;
        if (preview) {
          if (priming && future.at(-1)?.rows.length === group) {
            // Measure the actual score, including yields and snapshots.
            // The tight startup loop misses both. Leave a quarter of
            // the callback for the mixer as in the direct path above.
            const spent = (performance.now() - began) / (group * future.length);
            const deficit = 1 - (0.75 * block / 48) / Math.max(ms, spent);
            ahead = Math.min(capacity, Math.max(4, Math.ceil(duration * deficit / group)));
            if (future.length >= ahead) priming = false;
          }
          if (!voice.active) priming = false;
          while (!priming && sent < future.length) {
            const { rows } = future[sent];
            if (rows.length < group && voice.active) break;
            link.postMessage({ rows }, rows.map((packet) => packet.buffer));
            sent++;
          }
          if (!voice.active && !future.length) preview = false;
        }
        if (!queued && voice.active && (preview
          ? future.length < ahead || future.at(-1).rows.length < group
          : pool.length)) {
          queued = true;
          if (constrained && !preview)
            setTimeout(resume, Math.max(0, deadline - performance.now() - reserveMs));
          else wake.port1.postMessage(0);
        }
      }
      // Yield after at most four blocks so incoming fingers take effect even
      // while filling the buffer. Nothing runs while the instrument rests.
      wake.port2.onmessage = resume;
      function resume() {
        queued = false;
        solve();
      }
      function solve() {
        if (takeover.length) return;
        if (constrained && !preview && voice.active && pool.length) {
          // Pace only the producer. Arm the next wake *before* solving
          // so the timer runs alongside the computation. A late return
          // must not push back every later batch. The finite pool still
          // stops production if the context is suspended. No clock
          // estimate here affects the player's sample or event times.
          const n = Math.min(batch, pool.length);
          // Recover missed time after a stall, up to one startup
          // cushion. Do not run a long catch-up burst after suspension.
          const earliest = performance.now() - options.prime * block * 1000 / rate;
          deadline = Math.max(earliest, deadline) + n * block * 1000 / rate;
          if (pool.length > batch) schedule();
        }
        for (let i = 0; i < batch && voice.active; i++) {
          if (preview && (!future.length || future.at(-1).rows.length === group)) {
            if (future.length === ahead) break;
            future.push({ resume: voice.checkpoint(), rows: [] });
          }
          if (!preview && !pool.length) break;
          const solved = voice.next();
          const recovery = voice.active ? undefined : voice.recovery();
          const packet = recovery ? new Float32Array(frames + 2 + recovery.length)
            : preview ? new Float32Array(frames + 2) : pool.pop();
          packet.set(solved);
          if (recovery) packet.set(recovery, frames + 2);
          packet[frames] = Number(voice.active);
          packet[frames + 1] = voice.demoKey;
          if (preview) future.at(-1).rows.push(packet);
          else live.push(packet);
        }
        if (live.length) {
          link.postMessage(live, live.map(p => p.buffer));
          live.length = 0;
        }
        schedule();
      }
      link.onmessage = ({ data }) => {
        if (data === "started") {
          future.shift();
          sent--;
        } else if (data === "taken") {
          sent = 0;
          for (const event of takeover) command(event);
          takeover.length = 0;
        } else {
          pool.push(...data);
          // A returned batch is itself a yield. Refill now instead of
          // paying another round through the browser's message queue.
          if (!queued && !preview && voice.active) return solve();
        }
        schedule();
      };
      function command(data) {
        if (future.length) {
          future[0].resume();
          future.length = 0;
        }
        preview = priming = !!data.demo && capacity > 0 && !voice.active;
        if (priming) {
          began = performance.now();
          ahead = capacity;
        }
        if (!voice.active) deadline = performance.now();
        voice.play(data);
      }
      self.onmessage = ({ data }) => {
        if (takeover.length || sent) {
          // Ordered on the same port as "started". Do not restore an
          // earlier pressure field under a note already being heard.
          if (!takeover.length) link.postMessage("take");
          takeover.push(data);
          return;
        }
        command(data);
        schedule();
      };
      self.postMessage(options, [impulse.buffer]);
    } catch (error) {
      self.postMessage({ error: String(error) });
    }
  };
}
