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

// The hand from low C to high C on the soaked reed: open keys (bit zero is
// hole 1), the breath of a middling effort in Pa, then the range the key was
// rehearsed over: breath, unloaded slit in µm and lip support. Most rows are
// the ones that play the Bach (instruments/descriptions/oboe/embouchure.json).
// C sharp 5 also names a hole the first finger rolls half off, and how far.
// The lowest five were tried again from every other key, because the long
// tube starts an octave up when it is hurried.
// G to B of the first octave have the slits at which this reed still closes in every period. Up to 18% wider, as here until
// 27 December, it only trembles: A flat came out hollow and 14 dB under the G. Their middling breaths make them about equally loud.
// The first finger of the right hand shades B 4, the middle one C 5: both stood 7 to 19 cents sharp of the page's own A.
// G 5 has slits 8% closer, against the same scale. Shading A 4, B flat 4 and E flat 5 brought them into tune as well, but it
// took 3 to 15 dB from their partials above 1.5 kHz, and listeners heard a flute; they stay as sharp as they were.
const fingers = [
  [7340032, 8800, [8300, 8800, 9944], [414, 430, 473], [0.1, 0.1, 0.1]],
  [6815744, 7700, [7400, 8000, 8500], [410.4, 437, 458.8], [0, 0, 0]],
  [7602176, 6400, [6000, 6800, 7400, 8600, 9800], [341.5, 359.5, 389.5, 443.4, 497.3], [0, 0, 0, 0, 0]],
  [7733248, 7200, [4200, 5200, 6400, 7800, 9200], [220, 272.4, 335.2, 408.6, 481.9], [0.08, 0.08, 0.08, 0.08, 0.08]],
  [7667712, 8000, [5600, 6400, 7500, 9300], [271.7, 311.4, 360.5, 444.1], [0.1, 0.1, 0.1, 0.1]],
  [7634944, 7280, [6000, 6900, 7800, 8800, 9800], [285, 327.8, 370.5, 418, 465.5], [0.2, 0.2, 0.2, 0.2, 0.2]],
  [7708672, 7320, [6600, 7800, 8800, 9800], [312, 358.8, 400.4, 445.1], [0.28, 0.28, 0.28, 0.28]],
  [7696384, 6200, [2700, 3246, 3902, 4691, 5640, 6781, 8152, 9800], [117.4, 146.2, 182.3, 226.6, 280.6, 349.5, 447.9, 541.4], [0, 0, 0, 0, 0, 0, 0, 0]],
  [7698432, 5900, [2700, 3246, 3902, 4691, 5640, 6781, 8152, 9800], [117.4, 146.2, 182.3, 225.5, 275.8, 335.6, 412, 508.9], [0, 0, 0, 0, 0, 0, 0, 0]],
  [7631872, 6250, [2700, 3246, 3902, 4691, 5640, 6781, 8152, 9800], [114.9, 144.4, 180.2, 223.9, 275.3, 337, 415.9, 478], [0, 0, 0, 0, 0, 0, 0, 0]],
  [7697664, 6500, [2700, 3246, 3902, 4691, 5640, 6781, 8152, 9800], [115.1, 139, 167.2, 205.1, 255.3, 310.8, 379.2, 444], [0.071, 0.074, 0.078, 0.082, 0.068, 0.049, 0.033, 0.036]],
  [7693440, 5900, [2700, 3246, 3902, 4691, 5640, 6781, 8152, 9800], [124, 151.9, 184.4, 226.9, 276.7, 337.2, 413.8, 492.5], [0, 0, 0, 0, 0.01, 0.024, 0.036, 0.036]],
  [7667904, 5850, [2700, 4000, 5200, 6500, 9600], [129.6, 182, 231.4, 289.2, 427.2], [0.12, 0.15, 0.17, 0.17, 0.17]],
  [7864352, 6860, [3400, 4200, 5200, 6500, 8100, 10000], [149, 212, 268, 341, 428.5, 441], [0, 0, 0, 0, 0, 0], [5, 0.1]],
  [7602208, 6580, [2700, 4125, 6302, 7789, 11900], [134.2, 191, 304.2, 400.6, 756.1], [0, 0.024, 0.034, 0.029, 0]],
  [7733252, 6580, [3400, 4200, 5200, 6500, 8100, 10000], [142, 177, 225, 296.5, 369.2, 419], [0, 0, 0, 0, 0, 0]],
  [8192004, 6580, [2700, 4125, 6302, 7789, 11900], [117.1, 185.6, 285.7, 350.5, 516.1], [0.06, 0.06, 0.06, 0.06, 0.06]],
  [7700484, 6860, [3400, 4200, 5200, 6500, 8100, 10000], [132.3, 168.4, 216.3, 279, 356.8, 440], [0.12, 0.12, 0.12, 0.12, 0.12, 0.12]],
  [7692292, 6860, [3400, 4200, 5200, 6500, 8100, 10000], [123.7, 156.5, 201.3, 259.8, 329.8, 413.9], [0.32, 0.32, 0.32, 0.32, 0.32, 0.32]],
  [7696388, 6860, [3000, 4749, 5975, 7517, 11900], [94.4, 155.6, 196.4, 245.3, 370.1], [0.317, 0.334, 0.33, 0.319, 0.274]],
  [7698434, 6860, [3000, 4749, 5975, 7517, 11900], [100.5, 165.5, 209, 261, 394.2], [0.412, 0.422, 0.416, 0.404, 0.36]],
  [7697409, 6860, [3000, 4749, 5975, 7517, 11900], [94.1, 157.4, 199.4, 249.1, 372.7], [0.416, 0.448, 0.449, 0.439, 0.388]],
  [7698441, 8610, [5292, 6223, 7318, 10119, 11900], [151.5, 182.5, 215.8, 286.1, 320.7], [0.459, 0.464, 0.465, 0.454, 0.442]],
  [7693441, 8060, [4500, 6223, 7318, 8605, 11900], [145, 191.6, 220.6, 254.3, 339.5], [0.737, 0.729, 0.719, 0.704, 0.661]],
  [7699649, 8060, [4500, 6223, 7318, 8605, 11900], [127.2, 180.9, 212.8, 248.1, 328.4], [0.709, 0.718, 0.711, 0.696, 0.643]],
];
// e^x for x <= 0 from products alone, so that every browser plays the same samples.
const fade = (x) => {
  let y = Math.max(0, 1 + x / 1024);
  for (let i = 0; i < 10; i++) y *= y;
  return y;
};
// Slurs whose keys must not all move together, by 25 x old key + new key: ms by
// which the opening keys follow the closing ones, and the wait of the octave keys.
const order = {
  15: [-6, 10], 18: [-6, 0], 43: [-6, 18], 63: [-3, 0], 88: [-3, 0], 113: [-3, 0], 134: [6, 0],
  129: [-6, 0], 138: [6, 0], 161: [-3, 0], 163: [-6, 0], 188: [-6, 0], 190: [-3, 10], 192: [0, 10],
  211: [-6, 0], 213: [-6, 0], 215: [-6, 18], 217: [-6, 18], 227: [-6, 0], 231: [3, 0],
  240: [-6, 18], 241: [3, 10], 242: [-6, 18], 243: [-3, 10], 265: [0, 18], 267: [6, 10],
  268: [6, 18], 276: [-6, 0], 281: [6, 0], 290: [3, 10], 291: [-6, 18], 292: [0, 10], 293: [0, 10],
  306: [3, 0], 313: [-6, 0], 315: [6, 18], 316: [-6, 18], 317: [0, 18], 318: [0, 10],
  328: [6, 0], 329: [-3, 0], 330: [6, 0], 331: [6, 0], 332: [-6, 0], 334: [-6, 0], 336: [-6, 0],
  346: [3, 10], 347: [6, 10], 348: [3, 10], 349: [6, 18], 359: [6, 0], 361: [-3, 0],
  367: [0, 10], 368: [6, 10], 369: [6, 0], 375: [3, -10], 376: [-3, -10], 379: [3, 0],
  380: [6, -10], 381: [3, -10], 383: [0, -10], 385: [-3, -10], 387: [-3, -10], 397: [3, 0],
  399: [-3, -10], 412: [-3, -10], 425: [-3, 0], 426: [-6, -10], 428: [3, 0], 430: [-3, 10],
  433: [-3, -10], 447: [0, -10], 449: [0, -10], 450: [-3, -10], 453: [6, 0], 455: [6, -10],
  457: [3, 10], 458: [-3, -10], 460: [-3, -10], 471: [0, 10], 474: [0, -10], 489: [6, 0],
  497: [0, -10], 499: [0, -10], 523: [-3, 0], 541: [3, 10], 542: [6, 0], 547: [6, 0],
  571: [-3, 0], 592: [0, 10], 594: [0, 18], 595: [0, 18], 613: [-3, 0], 617: [0, 10],
  619: [0, 18],
};
// What the player does in one swing of the vibrato: the jaw closes the slit and the chest pushes by these shares, and the
// lips take this much more hold. The mix that moved the pitch of a held note most and its loudness least, rehearsed for the
// recital's player (`bend` in descriptions/oboe/embouchure.json). A full vibrato goes 1.7 times as far, the most rehearsed.
// On these fingerings that made C sharp 5 and B flat 5 swell and fade by 3 to 9 dB. Theirs is the steadiest mix that
// still moves the pitch, of 9 and 4 tried. Low C stands so near its octave that every larger swing of 11 tried threw it
// there and back.
const LOW = [0.08, 0.1, 0], MIDDLE = [0.04, 0.05, 0.05], HIGH = [0, 0.06, 0.05];
const SWING = Array.from({ length: 25 }, (_, key) => key === 0 ? [0.008, 0, 0] : [13, 22].includes(key) ? [0.02, 0.05, 0]
  : key < 13 ? LOW : key < 19 || key === 24 ? MIDDLE : HIGH);
// D 4 to F sharp 4 held. On the breath that starts the long tube they stood 6 to 16 phon over the five keys above them. The
// player still starts them on it, then lets the breath down, 80 to 240 ms into the note, to HOLD at full effort. For each key
// the least breath that holds the note, the same under a full vibrato (on less, D, E and F fell out of their register), and
// slit and lips along the breath: the recital's rehearsed rows, for E flat its own of above. Chosen on this model alone.
// C sharp needs more breath than those, given last. Low C can be held 2.5 dB softer too, on slack lips from 6.6 kPa. Of 18 blind
// pairs on three pieces around it, with two ways to start it, that was chosen 3 times, so it stays on the breath that starts it.
const HOLD = 5000;
const STAY = {
  1: [5600, 7400, [5400, 6200, 7000, 7400, 8000, 8500], [291, 335, 380, 405, 437, 458.8], [0, 0, 0, 0, 0, 0], 8400],
  2: [3700, 5180, [3486, 4116, 4860, 5400, 6000, 6500, 7200, 8000, 9000, 9800], [177, 207, 245, 275, 303, 325, 360, 400, 450, 490], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
  3: [4200, 4200, [4200, 5200, 6400, 7800, 9200], [220, 272.4, 335.2, 408.6, 481.9], [0.08, 0.08, 0.08, 0.08, 0.08]],
  4: [3700, 5180, [2997, 3564, 4238, 5040, 5600, 6400, 7500, 9300], [128, 155, 193, 229, 260, 298, 345, 425], [0.18, 0.15, 0.09, 0.08, 0.08, 0.08, 0.1, 0.1]],
  5: [3700, 5180, [2700, 3211, 3818, 4541, 5400, 6000, 6900, 7800, 8800, 9800], [118.8, 141.3, 168, 199.8, 237.6, 285, 327.8, 370.5, 418, 465.5], [0.3, 0.3, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2]],
  6: [3700, 5180, [2966, 3518, 4173, 4950, 5500, 6000, 6600, 7400, 8200, 9000, 9800], [112, 138, 167, 212, 245, 267, 295, 333, 373, 408, 445], [0.44, 0.44, 0.34, 0.29, 0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 0.32]],
};
// Slit of the five lowest notes as they start, against that of the held note:
// closer at first, giving way as the reed answers. E flat asks for firmer lips
// too. Low E coming from another note needs an open slit and slack lips.
// Below this breath the seven lowest keys either stay silent or answer an octave up, and once up they stay there. On a breath
// that swells from nothing, as from a breath controller or the slider, the player waits with the tongue on the reed until there
// is enough; when it fades below, the note ends. From here to a third of the full effort they get the least breath that holds them.
const LONG = 7, SPEAKS = 0.2;
// Slurred from C 5 and higher to D, E flat and E at nearly full breath: slit, breath and control blocks. On these the chest
// can let the breath down at once, and the note no longer bulges by 8 to 10 dB. Softer, the older FALL lands more surely.
const FULL = { 2: [0.3, 0.3, 45], 3: [0.35, 0.4, 30], 4: [0.3, 0.3, 45] };
const START = [-0.25, -0.1, -0.05, -0.15, -0.1];
// The same five slurred to from C 5 and higher: slit, breath, and the control blocks they
// take to come back. Rehearsed from four keys at two breaths, in 37 ways; C and E flat
// again from eight keys, in ten.
const FALL = [[-0.05, 0.15, 90], [0.1, 0.2, 60], [0.2, 0.35, 90], [0.3, 0.4, 90], [0.2, 0.35, 45]];

// A tongued F 4 spoke 70 cents flat for 170 ms, as long as a quick note lasts. It now has the recital's rehearsed slit and
// lips, and a start of its own, let go over 80 ms: from silence a closer slit and firmer lips, within a phrase a wider slit
// and more breath. The one of 33 tried that came soonest to the held note's pitch without its octave; chosen on this model
// alone. Slurred to from C 5 and higher it takes the row it had, on which it leaves the octave sooner.
const F_FROM_ABOVE = [7634944, 7280, [6600, 6900, 7800, 8800, 9800], [348, 359.6, 400.2, 446.6, 496.5], [0, 0, 0, 0, 0]];

// Three slurs after which the long tube stood an octave up, or hollow, for 200 to 500 ms: to E flat 4 from G 4 to B 4, to F 4
// from D 5 and higher, and up to F sharp 4. Over these control blocks the player adds a share of slit and of breath, and lips,
// and takes them back. Rehearsed from 4 to 12 keys at 2 to 5 breaths, in 16 to 70 ways each, and kept because they also won
// at four other breaths after a longer note. Chosen on this model alone. Not cured: F 4 starts flat there (every start in tune
// stood 5 to 8 dB over the held note), and low C starts hollow now and then (the best way found made about as many as it cured).
const arrival = (key, from) => key === 3 && from >= LONG && from < 12 ? [0, 0.15, 0, 18]
  : key === 5 && from >= 14 ? [-0.3, -0.2, -0.1, 12]
  : key === 6 && from < 6 ? [-0.1, 0, 0.15, 25] : null;
// How a player ends a note that the tongue does not stop: the breath runs out, by this share of what it was, ms after the
// key is let go. Mouth pressure of an expert clarinettist at the end of a normal note, read from Fig. 4b of Almeida, Li, Smith
// and Wolfe, ISMRA 2016, paper 86, as far as that reed sounds; from there it goes on straight to nothing, by choice. Here too
// the reed stops on its own when too little is left.
const ENDS = [[0, 50, 84, 107, 131, 150, 320], [1, 0.92, 0.82, 0.74, 0.65, 0.59, 0]];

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
    stayed = 0,
    was = 0,
    tail = 0,
    clock = 0,
    waiting = -1,
    remaining = 0,
    nextPressure = 0,
    dirty = true,
    packet = new Float32Array(api.memory.buffer, rest, frames);
  // Length of the ending in blocks; mouth pressure, slit and lips when the key was let go.
  let decay = 84, given = 0, slit = 0, grip = 0;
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
      waiting = -1;
      nextTouch = Infinity;
      remaining = 0;
      score = 0;
      left = 0;
      return;
    }
    if (!("key" in event)) {
      if (score >= 0) return;
      if (held && key < LONG && breath < SPEAKS) {
        const k = key;
        finger({ key: null, release: 22 });
        nextTouch = Infinity;
        waiting = k;
      } else if (waiting >= 0 && breath >= SPEAKS + 0.03) {
        finger({ key: waiting });
        waiting = -1;
        nextTouch = tongueHz ? clock + rate / tongueHz : Infinity;
      }
      return;
    }
    score = -1;
    waiting = event.key !== null && event.key < LONG && breath < SPEAKS ? event.key : -1;
    if (waiting < 0) finger(event);
    else if (held) finger({ key: null, release: 22 });
    nextTouch = held && tongueHz ? clock + rate / tongueHz : Infinity;
  }
  function finger(event) {
    // Contact, key travel and the continuous breath have separate clocks.
    // An explicit note-off acts on its sample, including a very short tap.
    remaining = 0;
    if (event.key === null) {
      // The tongue also ends a note that is only tapped: staccato is too short for the breath.
      if (event.stop || held && beat * block < 0.15 * rate) stroke = "detached";
      release = event.stop ? 8 : (event.release ?? 17);
      // Detached notes end on the tongue, all others on the breath.
      if (held || event.stop) {
        given = pressure;
        decay = stroke === "detached" || stroke === "portato" ? 84 : Math.ceil((ENDS[0].at(-1) * release / 17 + 60) * rate / 1000 / block);
        if (tail) tail = decay;
      }
      held = false;
      return;
    }
    if (!fingers[event.key]) throw Error("Outside playable range");
    const repeat = held && key === event.key;
    // Overlapped keys slur. In the natural style the tongue helps across the registers and in drops to the longest tubes.
    const near = articulation === "natural" && !event.tongue && key < 13 === event.key < 13
      && !(event.key < 7 && key >= event.key + 2);
    stroke = held && !repeat && (event.legato || near) ? "slur" : articulation;
    if (started && quiet && !api.oboe_breath(Math.min(4 * rate, quiet)))
      throw Error("Cannot restore breath between phrases");
    started = true;
    quiet = 0;
    // From silence the tongue seals the reed while the breath builds. Within a phrase it is
    // the tip alone, long enough for the fingers to move under it.
    const tap = !held || event.tongue || repeat;
    touch = stroke === "slur" && !tap ? 0 : !held ? attack + (tail && event.key < 9 ? 7 : 3)
      : stroke === "detached" ? (event.key < 7 ? 17 : 13) : stroke === "portato" ? 6 : 9;
    if (event.key === 0 && touch) touch = Math.max(touch, 9);
    // Up to F sharp 4 the tongue stays longer, and from E flat 4 it presses harder: in fast
    // repeated notes the long tube still rang when it left, and the reed answered with the octave.
    load = !held ? 0.5 + 0.2 * strength
      : stroke === "detached" ? (event.key > 2 && event.key < 7 ? 0.45 : 0.36)
      : stroke === "portato" ? 0.19 : 0.272;
    if (held && !repeat) was = fingers[key][0];
    contactSpan = touch;
    stayed = beat * block * 1000 / rate;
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
  // Breath p with the slit and lips computed for it.
  function between(p, P, G, U) {
    let i = 1;
    while (i < P.length - 1 && P[i] < p) i++;
    const u = Math.max(0, Math.min(1, (p - P[i - 1]) / (P[i] - P[i - 1])));
    return [p, G[i - 1] + u * (G[i] - G[i - 1]), U[i - 1] + u * (U[i] - U[i - 1])];
  }
  // Breath, slit and lips of one key at an effort, along the range computed for it.
  function reach(k, effort, row = fingers[k]) {
    // Below the softest breath computed for the key the note would stop: the player goes there only to end it.
    const [, middle, P, G, U] = row;
    return between(Math.max(middle * effort, P[0] * Math.min(1, effort / (k < LONG ? SPEAKS : 0.35))), P, G, U);
  }
  // The same, ms into the note. From C sharp to F sharp 4 the breath is let down once the tube sounds. A slur
  // from a low key, on a tube that sounds already, needs no more than the held note's breath.
  function hold(k, effort, ms, sounding, above) {
    const start = above && k === 5 ? reach(k, effort, F_FROM_ABOVE) : reach(k, effort);
    if (!STAY[k]) return start;
    // C sharp waits until 250 ms: let down with the others, the third of three soft ones stayed up its octave for 150 ms.
    const [least, swung, P, G, U, all = HOLD] = STAY[k], w = sounding ? 1 : ease((ms - (k === 1 ? 250 : 80)) / 160);
    return between(Math.max(all * effort, (least + (swung - least) * vibrato) * Math.min(1, effort / SPEAKS)), P, G, U)
      .map((x, i) => start[i] + w * (x - start[i]));
  }
  function command() {
    const now = fingers[key][0];
    let mask = now;
    const ms = (beat + 0.5) * block * 1000 / rate, slur = stroke === "slur";
    const seconds = clock / rate, depth = vibrato * Math.min(1, Math.max(0, (wind - 48) / 100));
    const phase = 2 * Math.PI * (5.1 * seconds + 0.22 * Math.sin(3 * seconds)), pulse = depth * Math.sin(phase);
    let phraseAir = 1;
    if (score > 0) {
      const [, span, a, b] = phrase[score - 1], u = 1 - left / span;
      phraseAir = a + (b - a) * u * u * (3 - 2 * u);
      if (score === phrase.length) phraseAir *= 1 - 0.13 * ease((age - 135) / 180);
    }
    const effort = breath * phraseAir, [jaw, lips, chest] = SWING[key].map((x) => 1.7 * x * pulse * Math.min(1, 4 * breath));
    const full = slur && from >= 12 && effort >= 0.93 && FULL[key];
    // C sharp slurred to from G 4 and higher starts like a tongued one, and on a soft breath stays there: on less it fell silent.
    const far = key === 1 && from >= LONG, landing = slur && far ? ms * ease((effort - 0.4) / 0.1) : ms;
    let [p, opening, lip] = hold(key, effort, landing, slur && from >= 0 && (from < 12 && !far || !!full), slur && from >= 12);
    if (held && from >= 0 && from !== key) {
      // The chest and lips take over from the note before. Down to a low note the jaw goes first.
      const old = hold(from, effort, stayed, false), low = key < from && key <= 6;
      p += (old[0] - p) * (1 - ease(ms / 28));
      opening += (old[1] - opening) * (1 - ease(ms / (low ? 12 : 22)));
      lip += (old[2] - lip) * (1 - ease(ms / (low ? 12 : 22)));
      if (slur) {
        // Practised order: keys that open, keys that close and the octave keys, in ms.
        const [spread, octave] = order[from * 25 + key] ?? [0, 0], moved = now ^ was;
        const at = [moved & now & ~7 ? spread : 1e3, moved & was & ~7 ? -spread : 1e3, moved & 7 ? octave : 1e3];
        const first = Math.min(...at);
        mask = was;
        at.forEach((t, i) => {
          if (ms < t - first) return;
          if (i === 0) mask |= moved & now & ~7;
          else if (i === 1) mask &= ~(moved & was & ~7);
          else mask ^= moved & 7;
        });
        // The breath gives a little as the fingers move.
        p *= 1 - 0.12 * fade(-0.5 * ((ms - 8) / (ms < 8 ? 8 : 13)) ** 2);
      }
    }
    p *= 1 + chest;
    // The reed is held a little closer behind the tongue, except on low notes.
    if (!slur) opening *= 1 - 0.11 * Math.min(1, Math.max(0, (key - 6) / 6)) * (touch > 0 ? 1 : fade(-(beat - contactSpan) * block / rate / 0.06));
    if (key === 5 && !slur) {
      const w = 1 - ease((beat - contactSpan) / 30);
      if (from < 0) {
        opening *= 1 - 0.15 * w;
        lip += 0.15 * w;
      } else {
        opening *= 1 + 0.25 * w;
        p = Math.min(11900, p * (1 + 0.25 * w));
      }
    }
    // The long tube starts in its second mode unless the lips set the reed for it first.
    // Slurred down from G to B on a middling breath the reed is held closer for 80 ms: on the held slit the long tube often
    // answered an octave up for over 100 ms. At full breath that is not needed, and the note would start with a scoop.
    if (slur && key > 1 && key < LONG && from >= LONG && from < 12) opening *= 1 - 0.15 * (1 - ease(beat / 30)) * (1 - ease((effort - 0.65) / 0.15));
    else if (key <= 4 && (from !== key || key === 0)) {
      const settle = 1 - ease((beat - (slur ? 0 : contactSpan)) / 30);
      // A soft low C from the tongue needs the open slit, a full one the closed.
      const set = key || slur ? 1 : Math.min(1, Math.max(0, (effort - 0.7) / 0.15));
      const slack = key === 4 && from >= 0;
      if (slur && from >= 12) {
        // Slurred down from the second octave it stays there, for as long as the note is held,
        // unless the chest pushes and the jaw drops with the fingers.
        const [slit, push, hold] = full || FALL[key], w = 1 - ease(beat / hold);
        opening *= 1 + slit * w;
        p = Math.min(11900, p * (1 + push * w));
      } else {
        opening *= 1 + (slack ? 0.1 : START[key] * set) * settle;
        if (slack || key === 3) lip = Math.max(0, lip + (slack ? -0.1 : 0.1) * settle);
      }
    }
    // From open C sharp every finger lands at once. A closer reed takes the long tube over,
    // with firmer lips to F and more breath to F sharp.
    if (slur && from === 13 && (key === 5 || key === 6)) {
      const w = 1 - ease(beat / 30);
      opening *= 1 - 0.2 * w;
      if (key === 5) lip += 0.15 * w;
      else p *= 1 + 0.12 * w;
    }
    // Falls from the second octave. To G and A flat the chest pushes on while the octave
    // key shuts. To C sharp breath and lips ease until the left hand is off the keys.
    if (slur && from >= 16 && (key === 7 || key === 8)) {
      const w = 1 - ease((beat - 4) / 12);
      lip += 0.1 * w;
      p *= 1 + 0.12 * w;
    }
    if (slur && from >= 20 && key === 13) {
      const w = 1 - ease((beat - 20) / 12);
      lip = Math.max(0, lip - 0.15 * w);
      p *= 1 - 0.12 * w;
    }
    const arrives = held && slur && from >= 0 && arrival(key, from);
    if (arrives) {
      const [slit, push, lips, blocks] = arrives, w = 1 - ease(beat / blocks);
      opening *= 1 + slit * w;
      p = Math.min(11900, p * (1 + push * w));
      lip = Math.max(0, lip + lips * w);
    }
    const stopping = decay - tail, stop = stroke === "detached" || stroke === "portato";
    if (held) [slit, grip] = [opening, lip];
    else if (!stop) {
      // Slit and lips go down with the breath, along the range computed for the key, so that the pitch stays.
      const t = stopping * block * 1000 / rate * 17 / release, [T, share] = ENDS;
      let i = 1;
      while (i < T.length - 1 && T[i] < t) i++;
      const left = share[i - 1] + (share[i] - share[i - 1]) * Math.min(1, (t - T[i - 1]) / (T[i] - T[i - 1]));
      const [P, G, U] = (STAY[key] ?? fingers[key]).slice(2, 5), w = 1 - ease(t / 60);
      [p, opening, lip] = between(given * left, P, G, U);
      opening += (slit - opening) * w;
      lip += (grip - lip) * w;
      mask = now;
    }
    const cutoff = stroke === "detached" ? 0 : Math.round(0.55 * (release - 8));
    // From B 4 up the tip leaves the blades in 8 ms, as fast as reeds have been filmed to open, and not in one step: that
    // sent a knock down the bore ahead of the note. Lower notes need the quick release, or they start an octave up.
    const leaves = key > 10 && contactSpan ? Math.max(0, Math.min(1, (contactSpan - 1 - beat - 0.5) / 3 + 0.5)) : touch > 0 ? 1 : 0;
    const tongue = held ? (leaves ? load * leaves * ease((beat + 1) / 2.7) : 0)
      : !stop || stopping < cutoff ? 0 : 0.68 * (1 - ease((stopping - release + 1) / 12));
    nextPressure = pressure;
    if (held) {
      // On the first note the tip seats before pressure builds behind it.
      if (wind >= 2) nextPressure += (p - pressure) * remaining / (remaining + block * Math.max(0, 4 - Math.min(wind, age)));
      // Struck again while the last note still fades, a key starts as from silence, or the long tube answers an octave up.
      else if (from < 0) nextPressure *= 0.25;
    } else if (!stop) nextPressure = p;
    else if (stopping >= (stroke === "detached" ? 3 : 0))
      nextPressure *= Math.max(0, 1 - 1 / Math.max(1, release - stopping));
    const support = Math.max(0, lip + lips + 0.03 * colour);
    const gap = (1 - 0.018 * travel - 0.009 * colour) * (1 - jaw);
    const [hole, lift] = mask === now && fingers[key][5] || [23, 0];
    if (!api.oboe_begin(mask, nextPressure, opening * 1e-6 * gap, support, tongue, hole, lift, remaining))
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
        dirty, score, left, epoch, quiet, started, tongueHz, nextTouch, contactSpan, was, waiting, decay, given, slit, grip];
      return () => {
        new Uint8Array(api.memory.buffer).set(memory);
        events.length = 0;
        events.push(...pending);
        [key, from, held, breath, vibrato, attack, articulation, stroke, strength, release,
          travel, colour, pressure, age, beat, wind, load, touch, tail, clock, remaining, nextPressure,
          dirty, score, left, epoch, quiet, started, tongueHz, nextTouch, contactSpan, was, waiting, decay, given, slit, grip] = state;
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
