// The live trumpeter. Keys, breath and wheels come in; orders to lungs, tongue, lips and fingers go
// out, a row a millisecond, for FrankenSim's engine (crates/fs-valve-column-live, `Orders`).
// Nothing here knows a sound: which note speaks is settled between the lips and the tube.
// The recital's player (data/instruments/phrases/trumpet-voluntary.md) reads ahead in the score.
// This one cannot, so each gesture starts at the key and takes the time that the body needs.

export const RATE = 48_000
/** Audio frames solved at a time, and numbers the engine gives for each. */
export const BLOCK = 128, PROBES = 9
/** Frames between two pictures. The queue of sound is longer, so a picture is here before it is heard. */
export const PICTURE = 2 * BLOCK
/** Frames between two notes of the pressure in the tube, at least a dozen in every vibration. */
export const SNAP = 4
/** Frames of the player at rest that are shown before the first key: as many as a view needs to see that nothing vibrates. */
export const STILL = 7 * PICTURE
/** Seconds of the body's slow curves that a view shows before now. The engine works on until a rest is as long. */
export const PAST = 8
/** What a picture holds besides: the controls as the body delivered them, and the body. */
export const DRIVES = 11, LIMBS = 11 + 6 * 3
/** Pa at full scale. The recital is blown harder and has 12 there. */
export const FULL_SCALE_PA = 8
/** Values in a row: a frame count and twelve orders. */
export const ROW = 13
const STEP = RATE / 1000
/** Audio frames in this many milliseconds. */
const ms = (t: number) => t * STEP

/** One sounding pitch: the valves of the usual fingering, and the lips' own frequency over the note's. */
type Setting = { valves: string, lips: number, breath: number }

// Lips: the tension at which the note stands nearest to equal temperament on this tube, softly and hard blown, and
// still has room on both sides before the buzz falls to the next slot (each note solved at twelve tensions and three
// strengths). Under B flat 3 no tension reaches it: the lowest notes stay 10 to 20 cents flat, as on many trumpets.
// Breath: of a note as strong as its neighbours, times EFFORT for each hertz.
const CHART: Record<number, Setting> = {
  52: { valves: '123', lips: 1.22, breath: 1 }, 53: { valves: '13', lips: 1.22, breath: 1 }, 54: { valves: '23', lips: 1.22, breath: 1 },
  55: { valves: '12', lips: 1.2, breath: 1 }, 56: { valves: '1', lips: 1.18, breath: 1 }, 57: { valves: '2', lips: 1.14, breath: 1 },
  58: { valves: '', lips: 1.08, breath: 1 }, 59: { valves: '123', lips: .97, breath: 1 }, 60: { valves: '13', lips: .98, breath: 1 },
  61: { valves: '23', lips: .98, breath: 1 }, 62: { valves: '12', lips: 1.01, breath: 1 }, 63: { valves: '1', lips: 1.04, breath: 1 },
  64: { valves: '2', lips: 1.04, breath: 1 }, 65: { valves: '', lips: 1.03, breath: 1 }, 66: { valves: '23', lips: 1.01, breath: 1 },
  67: { valves: '12', lips: .99, breath: 1 }, 68: { valves: '1', lips: 1.04, breath: 1 }, 69: { valves: '2', lips: .95, breath: 1 },
  70: { valves: '', lips: .99, breath: 1 }, 71: { valves: '12', lips: .99, breath: 1 }, 72: { valves: '1', lips: 1.03, breath: 1 },
  73: { valves: '2', lips: 1.03, breath: 1 }, 74: { valves: '', lips: 1.03, breath: 1 }, 75: { valves: '1', lips: 1.01, breath: 1 },
  76: { valves: '2', lips: 1, breath: 1 }, 77: { valves: '', lips: 1.01, breath: 1 }, 78: { valves: '23', lips: 1.01, breath: 1 },
  79: { valves: '12', lips: 1.01, breath: 1 }, 80: { valves: '1', lips: 1.01, breath: 1.15 }, 81: { valves: '2', lips: 1.01, breath: 1.15 },
  82: { valves: '', lips: 1.01, breath: 1.15 },
}
export const NOTES = Object.keys(CHART).map(Number)
export const valvesOf = (note: number) => CHART[note]?.valves ?? ''
export const hz = (note: number) => 440 * 2 ** ((note - 69) / 12)

// The lips' rest gap, m: closer as the pitch climbs, by the one rule of the recital (whose tune takes twice as much on its low F).
// Below F4 that rule would leave them too far apart to be drawn shut, and the gap grows more slowly.
const wide = (note: number) => Math.min(1, Math.max(0, (65 - note) / 2))
const opening = (note: number) => {
  const rule = 4.5e-5 * (587.33 / hz(note)) ** 1.5, low = 9.8e-5 * (349.23 / hz(note)) ** .5
  return rule + (low - rule) * wide(note)
}

// The recital player's own numbers, with their sources in its notes.
const EFFORT = 13               // Pa of lung pressure for each hertz of the note, Fletcher and Tarnopolsky
const LIP = 1.7e-4              // kg, the moving part of both lips at B flat 4; it falls as one over the pitch, Adachi and Sato
const GLOTTIS = 8e-5            // m^2, half closed, as trained players hold it (Mukai 1992)
const PUFF = .35, EASE = 40     // breath above the note's own as the tongue lets go, and ms until it is spent
const SPREAD = [.68, 1.27] as const   // breath of the softest and the strongest key, times the note's own
const THIN = .24                // more of it for the softest key at the top: with less, soft slurs miss their note there and the wheel loses it
const TOUCH = 7, HOME = 16       // ms in which the tongue is told to shut, and until it is home: quicker than the recital's, which starts its strokes before the beat
const HOLD = { same: 36, other: 22 }  // ms the tongue stays up between two notes
const VALVE = { down: 14.5, up: 20.2 }   // ms from the order until the piston is halfway
const GLIDE = 30, LEAD = 8       // ms the lips take from note to note in a slur, as in the piece's trills, and by which their middle comes before the pistons'
const READY = 18                 // ms the breath needs behind the closed tongue
const SPENT = 60, TURN = 15      // ms in which the breath ends a note, and in which breathing in turns to blowing
const TAP = 5                    // ms from the tongue's release until the breath may end the shortest note
// Part of its breath the softest and the strongest slur keep while the lips move. With more, a loud slur stays on the resonance it comes
// from. With less, the lips stop in a soft one, and the new note is late. Of 1,280 slurs of 1 to 12 semitones, from the softest to the
// loudest, one takes longer than 0.2 s to stand on its note.
const SLUR_AIR = [1, .35] as const
// Vibrato of the jaw: the part of the lips' tension that it moves, 2 to 3 cents of pitch for each hundredth on the solved
// trumpet, and the breath that gives way against it, so that the sound does not brighten as the pitch climbs.
const SWAY = .04, YIELD = 1.3
/** The most of it. From G flat 5 up the resonances lie so close that a wide one shakes the lips off their note. */
const swing = (note: number) => note < 78 ? 1.6 : .48
// How far the tension can be turned down and up, in semitones, before the lips leave their note or stop: solved in steps of a tenth to a
// half on every held note at three to five strengths, the smallest taken. The wheel goes to MARGIN of it. The pitch follows only a
// little, because the tube holds it: down by 60 to 185 cents below G flat 4 and by 10 to 140 above, up by no more than 90.
const ROOM: Record<number, readonly [down: number, up: number]> = {
  52: [6, .5], 53: [6, .5], 54: [6, .5], 55: [6, 1.2], 56: [6, 1.5], 57: [5, 2], 58: [4.5, 3.5], 59: [2.5, 4], 60: [3.5, 4], 61: [3.5, 4],
  62: [2.5, 4], 63: [2.5, 3.5], 64: [2.5, 3], 65: [2.5, 1.2], 66: [2.5, .5], 67: [2.5, 1.5], 68: [2.5, .5], 69: [1.5, 3.5], 70: [3.5, 4], 71: [4.5, 4],
  72: [3.5, 3], 73: [2.5, 3], 74: [2.5, 2], 75: [1.2, 2], 76: [1, 2], 77: [1, 1.5], 78: [.4, .9], 79: [.6, .5], 80: [1, .5], 81: [.9, .5], 82: [.6, .4],
}
const MARGIN = .85
const UNSTEADY = .02, HEARD = .24, WANDER = 3  // no muscle holds a force still, Dideriksen and others
const UNEVEN = .0055             // nor do lips repeat themselves exactly: their own pitch, between 15 and 240 Hz, as in the recital's player

/** 0 before a, 1 after b, smooth between, as limbs start and stop. */
function ease(t: number, a: number, b: number) {
  const x = Math.min(1, Math.max(0, (t - a) / Math.max(b - a, 1)))
  return x * x * x * (10 - 15 * x + 6 * x * x)
}

/** One thing the body holds. A new move starts from wherever the last ones have got to. */
class Hold {
  private moves: { to: number, from: number, until: number }[] = []
  private value: number
  constructor(value: number) { this.value = value }
  go(to: number, from: number, until: number) { this.moves.push({ to, from, until: Math.max(until, from + 1) }) }
  /** Leave out what has not begun by then. */
  forget(after: number) { this.moves = this.moves.filter(m => m.from < after) }
  at(t: number) {
    while (this.moves[0] && t >= this.moves[0].until) this.value = this.moves.shift()!.to
    let v = this.value
    for (const m of this.moves) v += (m.to - v) * ease(t, m.from, m.until)
    return v
  }
}

/** Unevenness of a muscle, rms 1. Slow: between half and four cycles a second. Quick: 15 to 240, evenly spread. */
function wander(seed: number, quick = false) {
  const length = quick ? 32 : 7, parts = Array.from({ length }, (_, i) => {
    const r = (k: number) => { const x = Math.sin(seed * 91.7 + i * 47.3 + k * 13.1) * 43758.5453; return x - Math.floor(x) }
    const x = (i + .2 + .6 * r(1)) / length
    return { f: quick ? 15 + 225 * x : .5 * 8 ** x, p: 2 * Math.PI * r(2) }
  })
  return (t: number) => parts.reduce((s, q) => s + Math.sin(2 * Math.PI * q.f * t / RATE + q.p), 0) * Math.sqrt(2 / parts.length)
}

export type Ask = {
  note: number
  /** 0 to 1: how strongly the note is blown. */
  strength: number
  /** Start with the tongue. Without it a new key is a slur. */
  tongued: boolean
}
type Event = { at: number } & (
  | { press: Ask } | { release: true } | { strength: number } | { bend: number } | { vibrato: number } | { open: number } | { air: number } | { rest: true })

export class LivePlayer {
  /** Audio frames ordered so far. */
  now = 0
  /** The key that sounds, or is about to. */
  note = -1
  private events: Event[] = []
  private breath = new Hold(0)
  private gate = new Hold(0)
  private lips = new Hold(hz(70) * CHART[70]!.lips)
  private gap = new Hold(opening(70))
  private mass = new Hold(LIP)
  private front = new Hold(1.6e-3)
  private down = new Set<string>()
  private strength = .6
  /** The wheel, -1 to 1, and the semitones by which it turns the lips' tension. */
  private bend = 0
  private lean = new Hold(0)
  /** 0 to 1: the part of the breath that a breath controller or a pedal lets through. */
  private air = new Hold(1)
  private vibrato = 0
  private open = 0
  private since = 0
  private ended = 0
  private drawing = false
  private lungs = 1
  private still = [wander(1), wander(2), wander(3), wander(4, true)] as const

  /** Every order takes effect at its own audio frame. One that is already past happens now. */
  tell(event: Event) {
    const at = Math.max(Math.round(event.at), this.now)
    let i = this.events.length
    while (i && this.events[i - 1]!.at > at) i--
    this.events.splice(i, 0, { ...event, at })
  }

  /** How full the engine's lungs are, 0 to 1. The player breathes when no key is down. */
  filled(part: number) { this.lungs = part }

  /** Nothing sounding, nothing planned, and no breath half drawn. */
  get idle() { return this.note < 0 && !this.events.length && !this.drawing && this.now - this.ended > ms(400) }

  private blow(note: number) {
    const loud = SPREAD[1], soft = SPREAD[0] + THIN * Math.min(1, Math.max(0, (note - 74) / 4))
    return EFFORT * hz(note) * CHART[note]!.breath * soft * (loud / soft) ** this.strength
  }

  private leaning(note: number) { return this.bend * MARGIN * ROOM[note]![this.bend < 0 ? 0 : 1] }

  private take(e: Event) {
    const t = this.now
    if ('press' in e) this.press(e.press, t)
    else if ('release' in e) this.end(t)
    else if ('strength' in e) {
      this.strength = e.strength
      if (this.note >= 0) this.breath.go(this.blow(this.note), t, t + ms(24))
    } else if ('bend' in e) {
      this.bend = e.bend
      if (this.note >= 0) this.lean.go(this.leaning(this.note), t, t + ms(8))
    } else if ('air' in e) this.air.go(e.air, t, t + ms(24))
    else if ('vibrato' in e) this.vibrato = e.vibrato
    else if ('open' in e) this.open = e.open
    else if (this.note < 0) {
      // Between phrases the jaw drops and the lungs fill. A key cuts it short.
      this.drawing = this.lungs < .9
    }
  }

  private press(ask: Ask, t: number) {
    const set = CHART[ask.note]
    if (!set) return
    const before = this.note, sounding = before >= 0, f = hz(ask.note)
    this.strength = ask.strength
    const wanted = new Set(set.valves)
    let hand = 0
    for (const v of '123') if (wanted.has(v) !== this.down.has(v)) hand = Math.max(hand, wanted.has(v) ? VALVE.down : VALVE.up)
    this.down = wanted
    const lip = f * set.lips, gap = opening(ask.note)
    const mass = LIP * 466.16 / f, front = Math.max(4e-4, 1e-3 + 1.29e-4 * 12 * Math.log2(f / 349.23))
    const force = this.blow(ask.note), lean = this.leaning(ask.note)
    for (const h of [this.breath, this.gate, this.lips, this.lean, this.gap, this.mass, this.front]) h.forget(t)
    // The breath that was planned for after the last note would fall into this one.
    this.events = this.events.filter(e => !('rest' in e))
    this.note = ask.note
    // While the tongue still holds the breath back there is no buzz to slur from: the newer key takes over the start.
    if (sounding && !ask.tongued && t > this.since) {
      // One breath, one buzz: the lips' glide passes its middle just before the pistons do, and stops at the new note.
      const a = t + Math.max(0, ms(hand || GLIDE / 2) - ms(GLIDE) / 2 - ms(LEAD)), b = a + ms(GLIDE)
      for (const [h, v] of [[this.lips, lip], [this.lean, lean], [this.gap, gap], [this.mass, mass], [this.front, front]] as const) h.go(v, a, b)
      // The player eases the air while the lips move and gives it back once they are there, so a loud slur lets go of the old note.
      this.breath.go(force * (SLUR_AIR[0] + (SLUR_AIR[1] - SLUR_AIR[0]) * ask.strength), Math.max(t, a - ms(12)), a + ms(12))
      this.breath.go(force, b - ms(16), b + ms(24))
      return
    }
    const wait = this.drawing ? TURN : 0
    this.drawing = false
    const shut = t, free = this.sealed(t)
    const release = t + ms(Math.max(hand, wait + (free ? READY : before === ask.note ? HOLD.same : HOLD.other)))
    if (!free) this.gate.go(0, shut, shut + ms(TOUCH))
    // The push for this note may not swell the end of the one before.
    const from = free ? t : t + ms(HOME / 2)
    this.breath.go(force * (1 + PUFF), from, release - ms(2))
    this.breath.go(force, release, release + ms(EASE))
    for (const [h, v] of [[this.lips, lip], [this.lean, lean], [this.gap, gap], [this.mass, mass], [this.front, front]] as const) h.go(v, from, release)
    this.gate.go(1, release, release + ms(2))
    this.since = release
  }

  private sealed(t: number) { return this.gate.at(t) < .02 }

  private end(t: number) {
    if (this.note < 0) return
    // A key let go before the tongue is still sounds: the stroke it began is carried through.
    t = Math.max(t, this.since + ms(TAP))
    this.note = -1; this.ended = t
    for (const h of [this.breath, this.gate]) h.forget(t)
    // The breath, not the tongue, ends a note. Then the tongue goes up and waits for the next.
    this.breath.go(0, t, t + ms(SPENT))
    this.gate.go(0, t + ms(SPENT + 2), t + ms(SPENT + 2 + TOUCH))
    // With the lungs half empty the next breath is caught at once.
    this.tell({ at: t + ms(this.lungs < .5 ? SPENT + 30 : 300), rest: true })
  }

  /** Orders for the next audio frames, as rows of `ROW` numbers. A row ends where an event falls. */
  rows(frames: number) {
    const out: number[] = [], stop = this.now + frames
    while (this.now < stop) {
      while (this.events[0] && this.events[0].at <= this.now) this.take(this.events.shift()!)
      const next = Math.min(stop, this.events[0]?.at ?? Infinity, (Math.floor(this.now / STEP) + 1) * STEP)
      const count = next - this.now
      this.now = next
      this.row(out, count)
    }
    return out
  }

  private row(out: number[], count: number) {
    const t = this.now, on = this.note >= 0
    if (this.drawing && (on || this.lungs > .98)) this.drawing = false
    const grow = on ? ease(t, this.since + ms(120), this.since + ms(420)) : 0
    // The wheel has turned the lips part of the way to where they leave the note. By as large a part the vibrato is narrower.
    const lean = this.lean.at(t), left = on ? Math.max(0, 1 - Math.abs(lean) / ROOM[this.note]![lean < 0 ? 0 : 1]) : 0
    const beat = on ? this.vibrato * swing(this.note) * left * grow * Math.sin(2 * Math.PI * 4.4 * (t - this.since) / RATE) + WANDER * UNSTEADY * this.still[2](t) : 0
    const lips = this.lips.at(t) * 2 ** (lean / 12) * (1 + SWAY * beat + HEARD * UNSTEADY * this.still[1](t) + UNEVEN * this.still[3](t))
    const mass = this.mass.at(t)
    const effort = this.drawing ? -2200 : this.breath.at(t) * this.air.at(t) * (1 + UNSTEADY * this.still[0](t) - YIELD * SWAY * beat)
    out.push(count, effort, this.drawing ? 0 : 1 - this.gate.at(t), 0, GLOTTIS, mass, mass * (2 * Math.PI * lips) ** 2,
      this.front.at(t), this.gap.at(t) + this.open,
      this.down.has('3') ? 1 : 0, this.down.has('2') ? 1 : 0, this.down.has('1') ? 1 : 0, 0)
  }
}
