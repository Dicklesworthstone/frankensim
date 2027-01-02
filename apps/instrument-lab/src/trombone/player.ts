import { DURATION, indexAt, type Note, type Score } from "./score.ts";
import { clamp, hand, hz, mix, route, smooth, strokes, TRAVEL, type Position } from "./positions.ts";
import { ORDER, RATE } from "./solver.ts";

// Breath, tongue, two moving lip edges, hand. The player and the visitors
// share this embouchure. The duct chooses whether and where it oscillates.
export type Set = { pa: number; throat: number; mass: number; spring: number; reach: number; gap: number };

export function setFor(m: number): Set {
  const f = hz(m);
  // Proportional effort (Pa per Hz) and roll-in. See marcello-sonata.md
  // for the isolated blows used to find these playable combinations.
  const breath = m <= 48 ? 16.2 : m <= 53 ? 15.6 : m <= 60 ? 15.1 : m <= 62 ? 14.4
    : m <= 64 ? 13.2 : m <= 67 ? 11.9 : 12.2;
  const roll = m <= 48 ? .67 : m < 61 ? .77 : m < 63 ? .735 : m <= 65 ? .78 : .81;
  const bend = m <= 45 ? 1.083 : m <= 51 ? 1.07 : m <= 53 ? 1.043 : m < 57 ? 1.03
    : m < 60 ? 1.012 : m < 63 ? .99 : m <= 65 ? .963 : m < 68 ? .948 : .955;
  const mass = .000294 * roll * hz(58) / f;
  const edge = {
    pa: breath * f, throat: (m <= 53 ? 47 : m < 59 ? 38 : m <= 68 ? 32 : 45) * 1e-6,
    mass, spring: mass * (2 * Math.PI * bend * f) ** 2,
    reach: .00125 + .000085 * (m - 58), gap: .00017 * (hz(58) / f) ** 1.5,
  };
  // Unroll and bring the edge forward for the long low notes. On the
  // exposed A2, let a lighter section of tissue vibrate. At the top
  // leave more room before the two edges come together.
  if (m <= 46) {
    const free = m < 42 || m === 45 ? .65 : m === 42 || m === 46 ? .8 : 1;
    edge.mass *= free;
    edge.spring *= free * (m === 46 ? .98 : m === 45 ? .93 : .955) ** 2;
    edge.reach = m <= 44 ? .00095 : m === 45 ? .0012 : .00065;
    // On the two longest tubes, bring the lips a little closer.
    // Otherwise a long reach from rest can give a weak, wavering E2.
    if (m < 42) edge.gap *= .92;
  } else if (m >= 71) {
    edge.gap *= 2;
    if (m === 72) edge.spring *= 1.03 ** 2;
  }
  return edge;
}

export function support(m: number) {
  return 1.28 * (1.155 - .16 * smooth((m - 51) / 7) - .09 * smooth((m - 60) / 9));
}

export function blend(a: Set, b: Set, u: number): Set {
  return {
    pa: mix(a.pa, b.pa, u), throat: mix(a.throat, b.throat, u),
    mass: mix(a.mass, b.mass, u), spring: mix(a.spring, b.spring, u),
    reach: mix(a.reach, b.reach, u), gap: mix(a.gap, b.gap, u),
  };
}

function crescendo(n: Note, t: number) {
  const p = n.hairpin ?? n.phrase, span = n.hairpin ? n : n.phrase;
  const u = clamp((t - span.start) / (span.end - span.start));
  const [a, b, c] = p.dynamics;
  const level = u < p.crest ? mix(a!, b!, smooth(u / p.crest)) : mix(b!, c!, smooth((u - p.crest) / (1 - p.crest)));
  // Muscle effort at the six written marks. A local hairpin takes
  // over the breath. The longer phrase markings are gentler shadings.
  return n.hairpin ? .56 + .134 * level : .972 + .093 * (level - 3);
}

// Little time to fill a long tube on a running bass. Give the edge
// more room to move and use a short push of the breath.
function running(n: Note) {
  return n.movement % 2 === 0 ? smooth((.27 - (n.end - n.start)) / .07) * smooth((60 - n.midi) / 3) : 0;
}

// Strokes of the blade. Legato in one register takes a light 'd' to
// interrupt the moving pitch. Between registers the tongue can stay down.
type Gesture = { start: number; release: number; down: number; depth: number; rise: number };
function articulate(notes: Note[], path: Position[]) {
  const list: Gesture[] = [];
  for (let k = 0; k < notes.length; k++) {
    const n = notes[k]!, prev = notes[k - 1];
    const rest = !prev || n.start > prev.end + .07;
    const slur = n.touch === "~" && !rest;
    const leap = prev ? Math.abs(n.midi - prev.midi) : 0;
    const same = prev && path[k]!.partial === path[k - 1]!.partial;
    if (slur && !same) continue;
    const fast = n.movement % 2 === 0;
    const down = fast ? .013 : .019;
    const rise = fast ? .014 : .019;
    const advance = n.midi < 54 ? .039 : n.midi >= 63 ? .024 : .029;
    const release = n.start - advance - .002 * running(n) + (path[k - 1]?.turn ? .008 : 0);
    let shut = slur ? (leap ? .012 : .027) : !leap ? .041 : leap >= 7 ? .052 : fast ? .027 : .037;
    if (prev?.touch === ".") shut += Math.min(.048, .13 * (prev.end - prev.start));
    const start = rest ? (prev?.end ?? 0) + .017
      : Math.max(prev.start + .005, release - shut - rise);
    // Brush the ridge to renew a tied note. Ease off on long ties.
    // A change of pitch on the same partial usually needs a distinct
    // tongue stroke to hide the slide. On a long decrescendo let the
    // two notes flow into each other instead.
    const span = prev ? prev.end - prev.start : 0;
    let depth = 1;
    if (slur) depth = leap ? 1 - .038 * smooth((span - .5) / .5)
      : .972 - .004 * smooth((span - 1.35) / 1.4);
    if (release > start) list.push({ start, release, down, depth, rise });
  }
  const end = notes.at(-1)!.end;
  list.push({ start: end + .02, release: DURATION, down: .014, depth: 1, rise: .034 });
  return list;
}

function tongue(t: number, strokes: Gesture[]) {
  const g = strokes[indexAt(strokes, t)];
  if (!g) return 1;
  const up = g === strokes[0] ? 1 : smooth((t - g.start) / g.rise);
  return g.depth * up * (1 - smooth((t - g.release) / g.down));
}

// Let the lip edges draw together before the blade seals. Otherwise
// the jet is still drawing hundreds of mL/s from the small air pocket
// in front of the tongue. A detached stroke has time for a longer
// preparatory movement. Never borrow the attack of a very short note.
function consonant(notes: Note[], t: number, k: number) {
  const prev = notes[k - 1], n = notes[k];
  if (!n || !prev || n.touch === "~" || n.start - prev.end > .07) return 0;
  const left = n.start - t;
  const quick = n.movement % 2 === 0, short = prev.touch === ".";
  const lead = short ? .095 : quick ? .071 : .077;
  const length = short ? .043 : .04;
  const pivot = Math.min(lead, (prev.end - prev.start) * .50);
  const back = Math.min(.032, pivot * .36), fall = Math.min(length, pivot * .62);
  const shape = smooth((pivot + fall - left) / fall) *
    smooth((left - back) / (pivot - back));
  return shape * (short ? 1 : quick ? .76 : .56);
}

// A late, narrow vibrato comes out of changes in effort and stiffness.
// It never modulates the solved sound. Each held note has its own phase.
function expression(n: Note, t: number, k: number) {
  const d = n.end - n.start, age = t - n.start, u = clamp(age / d);
  const quick = n.movement % 2 === 0;
  const beat = 2 * Math.PI * (4.86 * age + .037 * Math.sin(7.8 * t) + .064 * Math.sin(2.6 * t + k));
  const breadth = smooth((d - 2.1) / .8) * smooth((age - .84) / 1.08);
  const wobble = (1 + .54 * breadth) * smooth((d - .32) / .6) * smooth((age - .11) / .47) * Math.sin(beat);
  const emphasis = n.touch === "!" ? .085 : n.touch === "." ? .044 : n.touch === "~" ? -.03 : 0;
  const lean = emphasis * (1 - smooth((age - .04) / Math.min(.27, d)));
  const bloom = d > .42 ? .08 * Math.sin(Math.PI * u) - .048 : (quick ? .047 : .034) * (1 - 2 * u);
  const arch = crescendo(n, t);
  const weight = 1 + lean + (n.hairpin ? 0 : bloom) + .014 * Math.sin(9.4 * t) + .008 * Math.sin(5.7 * t + k);
  return {
    strength: arch * (weight + .039 * wobble), taut: 1 + .029 * wobble + .005 * Math.sin(12.1 * t),
    aperture: .72 + .28 * smooth((arch - .54) / .55),
  };
}

// The right wrist rocks late in longer notes. Stop well before the
// neighbouring stroke. Use derivatives of the complete gesture so the
// feed-forward effort agrees with the starts and ends of the vibrato.
function rock(n: Note, age: number, k: number, rest: number, into: number[]) {
  const d = n.end - n.start;
  if (d < .48 || age <= .105 || age >= d - .12) return;
  const extent = Math.min(.0082 + .0026 * smooth((d - 2.1) / .8), rest, TRAVEL - rest)
    * smooth((d - .48) / .68);
  const rate = 4.81 + .24 * Math.sin(1.3 * k) + (n.movement === 3 ? -.18 : 0);
  const phase = 2 * Math.PI * (rate * age + .066 * Math.sin(6.91 * age + k));
  const speed = 2 * Math.PI * (rate + .066 * 6.91 * Math.cos(6.91 * age + k));
  const acc = -2 * Math.PI * .066 * 6.91 ** 2 * Math.sin(6.91 * age + k);
  const rise = Math.min(.72, .45 * (d - .225)), fall = Math.min(.26, .43 * (d - .225));
  const [a, b, c] = hand({ from: 0, delta: extent, start: .105, duration: rise }, age);
  const [u, v, w] = hand({ from: 1, delta: -1, start: d - .12 - fall, duration: fall }, age);
  const amp = a! * u!, vel = b! * u! + a! * v!, force = c! * u! + 2 * b! * v! + a! * w!;
  const s = Math.sin(phase), cos = Math.cos(phase);
  into[0] = into[0]! + amp * s;
  into[1] = into[1]! + vel * s + speed * amp * cos;
  into[2] = into[2]! + (force - speed * speed * amp) * s + (2 * vel * speed + acc * amp) * cos;
}

export function performance(score: Score, load: number) {
  const { notes } = score, chosen = route(notes), path = strokes(notes, chosen);
  const blade = articulate(notes, chosen);
  // In a fast lip shake, start the downward change a little early so
  // the old harmonic can die before the return. The hand lingers at the
  // longer stop. Keep the high note free to ring on the way back up.
  const shake = notes.map((n, k) => n.touch === "~" && notes[k + 1]?.touch === "~" &&
    n.end - n.start <= .135 && chosen[k - 1]!.partial > chosen[k]!.partial &&
    chosen[k + 1]!.partial === chosen[k - 1]!.partial);
  const settings = notes.map((n, k) => {
    const s = setFor(n.midi);
    if (shake[k]) s.spring *= .965 ** 2;
    return s;
  });
  // Bring the lips to the next stance under the tongue; bridge a slur
  // much faster, without interrupting the breath between harmonics.
  const changes = notes.map((n, k) => {
    const prev = notes[k - 1];
    const rest = prev ? n.start - prev.end : 0;
    // Going down a partial while drawing the slide IN raises the
    // resonance we are leaving. Unload the lip as the wrist starts
    // moving. A short shake has no time for that long preparation.
    const inward = prev && rest < .02 && n.touch === "~" && chosen[k - 1]!.partial > chosen[k]!.partial
      ? smooth((chosen[k - 1]!.metres - chosen[k]!.metres - .03) / .068)
        * smooth((prev.end - prev.start - .18) / .10) : 0;
    const duration = rest > .17 ? .085 : n.touch === "~" ? .023 : .038;
    const lead = rest > .17 ? .066 : shake[k] ? .023 : n.touch === "~" ? .014 + .006 * inward : .036;
    return { start: n.start - lead - .6 * duration, duration, inward };
  });

  function write(t: number, count: number, row: Float64Array) {
    const k = Math.max(0, indexAt(changes, t));
    const note = notes[k]!, prev = notes[k - 1], next = notes[k + 1];
    const move = changes[k]!, u = smooth((t - move.start) / move.duration);
    const a = settings[k]!, posture = prev && u < 1 ? blend(settings[k - 1]!, a, u) : a;
    const draw = expression(note, t, k);
    const age = t - note.start;
    const pause = note.start - (prev?.end ?? 0);
    const left = note.end - t;
    const rest = (next?.start ?? DURATION) - note.end;
    let pressure = posture.pa * draw.strength;
    if (prev && pause < .08 && u < 1) {
      pressure = mix(settings[k - 1]!.pa * expression(prev, t, k - 1).strength, a.pa * draw.strength, u);
    }
    // Give the bottom octave more room. A short high accent wants a
    // crisp release of the tongue, with much less of a shove from behind.
    pressure *= mix(support(prev?.midi ?? note.midi), support(note.midi), u);
    const attack = note.touch === "~" ? 0 : note.touch === "!" ? .125 : pause >= .1 ? .18 : .10;
    pressure *= 1 + attack * smooth((age + .045) / .04) * (1 - smooth((age - .001) / .055));
    if (note.touch !== "~" && pause < .08) {
      pressure *= 1 - .25 * smooth((age + .067) / .027) * (1 - smooth((age + .04) / .051));
    }
    // Support eases before the consonant, so that the tongue catches
    // an already narrowing stream. Leave the line whole on a lip slur.
    const lean = (timeLeft: number, out: Note) => {
      const fall = Math.min(.084, .34 * (out.end - out.start));
      return smooth((fall + .062 - timeLeft) / fall) * smooth((timeLeft - .022) / .04);
    };
    if (next && rest < .08 && next.touch !== "~") pressure *= 1 - .38 * lean(left, note);
    if (prev && pause < .08 && note.touch !== "~") pressure *= 1 - .38 * lean(-age, prev);
    // A descending lip slur can stick in the old register, especially
    // in a short shake. Yield the air as the lip unrolls, then restore
    // support on the new slot without putting the tongue in the way.
    if (prev && note.touch === "~" && chosen[k]!.partial < chosen[k - 1]!.partial) {
      pressure *= 1 - (.46 - .16 * move.inward) * smooth(u * 1.4) * (1 - smooth((age + .009) / .031));
    }
    if (pause >= .08) pressure *= smooth((age + Math.min(.062, pause)) / .03);
    if (rest >= .08) {
      const taper = Math.min(.18, .31 * (note.end - note.start));
      pressure *= smooth((left + .041) / (taper + .041));
    }
    let nose = 0;
    let closure = tongue(t, blade);
    // The lips anticipate the next entrance while the jaw finishes
    // drawing through the corners. Changing posture must not cut that
    // breath short. Reserve time to lift the blade and charge the tract.
    const before = age < 0 && prev;
    const length = before ? pause : rest;
    const remain = before ? -age : (next?.start ?? DURATION) - t;
    const elapsed = length - remain;
    const source = before || note;
    const cue = source.draws?.find(c => t > c.start && t < c.end);
    const lift = .003 + .17 * smooth((length - .7) / .59);
    const opening = cue ? t - cue.start : elapsed - lift;
    const closing = cue ? cue.end - t : remain - .062;
    if ((cue || (!source.draws && length > .14)) && opening > 0 && closing > 0) {
      const draw = smooth(opening / .022) * smooth(closing / .022);
      nose = Number(cue?.nose ?? (length > 1.8));
      if (!nose) closure *= 1 - draw;
      // Spread the work across a short catch breath. A long intake
      // can afford the gentler, more rounded rise and fall.
      const span = cue ? cue.end - cue.start : length - lift - .062;
      const floor = mix(.88, .58, smooth(((cue ? span : length) - .43) / .25));
      const arc = mix(floor, 1, Math.sin(Math.PI * opening / span));
      // Breath marks describe the effort at the peak of each draw.
      // The chest and open corners decide how much actually gets in.
      const mark = source.breath ?? 2;
      const inhale = [680, 935, 1290, 1800, 2490, 3400][mark]!;
      pressure = -inhale * draw * (nose ? 1 : arc);
    }
    const pulse = running(note) * smooth((age + .044) / .032) * smooth((left - .044) / .025);
    const glottis = posture.throat * (1 + .10 * pulse);
    const seal = Math.max(consonant(notes, t, k), consonant(notes, t, k + 1));
    const quick = Math.max(running(note), next ? running(next) : 0);
    const push = (.145 + .045 * smooth((1.06 - draw.strength) / .25)) * (note.midi <= 54 ? 1.12 : 1);
    pressure *= (1 - .84 * seal) * (1 + pulse * push);
    // Keep the blade clear on a descending lip slur. Narrow and
    // unroll the edge before the change, then give the new note air.
    const inTime = age < .075 ? age : -left;
    const inward = age < .075 ? move.inward : changes[k + 1]?.inward ?? 0;
    const shade = inward * smooth((inTime + .1) / .043) * smooth((.008 - inTime) / .021);
    const renew = inward * smooth((inTime + .012) / .012) * smooth((.075 - inTime) / .048);
    pressure *= (1 - .32 * shade) * (1 + .175 * renew);
    const gap = posture.gap * draw.aperture * (1 + .04 * pulse)
      - (.00025 - .000052 * quick) * seal - .000112 * shade;
    const motion = path[Math.max(0, indexAt(path, t))]!;
    const wrist = hand(motion, t);
    rock(note, age, k, chosen[k]!.metres, wrist);
    const [x, v, acc] = wrist;
    row.set([count, pressure, closure, nose, glottis, posture.mass,
      posture.spring * draw.taut * (1 - .012 * shade) ** 2, posture.reach, gap, x!, v!, acc!, load]);
  }

  return { chosen, path, write, row: new Float64Array(ORDER), frames: Math.round(DURATION * RATE) };
}
