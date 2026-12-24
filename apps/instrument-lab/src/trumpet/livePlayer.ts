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
/** What a picture holds besides: the controls as the body delivered them, and the body. */
export const DRIVES = 11, LIMBS = 11 + 6 * 3
/** Pa at full scale, as in the recital. */
export const FULL_SCALE_PA = 8
/** Values in a row: a frame count and twelve orders. */
export const ROW = 13
const STEP = RATE / 1000
/** Audio frames in this many milliseconds. */
const ms = (t: number) => t * STEP

/** One sounding pitch: the valves of the usual fingering, and the lips' own frequency over the note's. */
type Setting = { valves: string, lips: number, breath: number }

// Lips: the tension at which the note stands nearest to equal temperament on this tube and still has
// room on both sides before the buzz falls to the next slot (each note solved at fourteen to twenty tensions).
// The recital's notes keep its settings, chosen by the partials of an anechoic trumpet; F4 and the notes under it
// stand nearer the middle of their slots, for keys struck hard. Breath: of a note as strong as its neighbours,
// times EFFORT for each hertz.
const CHART: Record<number, Setting> = {
  52: { valves: '123', lips: 1.17, breath: .97 }, 53: { valves: '13', lips: 1.17, breath: .97 }, 54: { valves: '23', lips: 1.18, breath: .97 },
  55: { valves: '12', lips: 1.16, breath: .97 }, 56: { valves: '1', lips: 1.16, breath: .97 }, 57: { valves: '2', lips: 1.15, breath: 1 },
  58: { valves: '', lips: 1.14, breath: 1.1 }, 59: { valves: '123', lips: .98, breath: 1.2 }, 60: { valves: '13', lips: 1, breath: 1.2 },
  61: { valves: '23', lips: 1, breath: 1.2 }, 62: { valves: '12', lips: 1, breath: 1.2 }, 63: { valves: '1', lips: 1, breath: 1.2 },
  64: { valves: '2', lips: 1, breath: 1.2 }, 65: { valves: '', lips: 1.02, breath: 1.228 }, 66: { valves: '23', lips: .98, breath: 1.19 },
  67: { valves: '12', lips: .98, breath: 1.15 }, 68: { valves: '1', lips: 1.02, breath: 1.11 }, 69: { valves: '2', lips: 1.04, breath: 1.079 },
  70: { valves: '', lips: 1.037, breath: 1.034 }, 71: { valves: '12', lips: 1.02, breath: 1.02 }, 72: { valves: '1', lips: 1.039, breath: 1.005 },
  73: { valves: '2', lips: 1.04, breath: .97 }, 74: { valves: '', lips: 1.01, breath: .934 }, 75: { valves: '1', lips: .974, breath: .883 },
  76: { valves: '2', lips: .979, breath: .86 }, 77: { valves: '', lips: .985, breath: .842 }, 78: { valves: '23', lips: .98, breath: .847 },
  79: { valves: '12', lips: .97, breath: .853 }, 80: { valves: '1', lips: .98, breath: .85 }, 81: { valves: '2', lips: .98, breath: .85 },
  82: { valves: '', lips: .98, breath: .85 },
}
export const NOTES = Object.keys(CHART).map(Number)
export const valvesOf = (note: number) => CHART[note]?.valves ?? ''
export const hz = (note: number) => 440 * 2 ** ((note - 69) / 12)
/** Semitones that each valve adds to the tube, and the harmonic of that tube on which a note is played. */
const LOWER: Record<string, number> = { 1: 2, 2: 1, 3: 3 }
const harmonic = (note: number) => Math.round(2 ** ((note - 46 + [...valvesOf(note)].reduce((s, v) => s + LOWER[v]!, 0)) / 12))

// The lips' rest gap, m: closer as the pitch climbs, for all of the recital's notes by one rule.
// Below F4 that rule would leave them too far apart to be drawn shut, and the gap grows more slowly.
const wide = (note: number) => Math.min(1, Math.max(0, (67 - note) / 2))
const opening = (note: number) => {
  const rule = 6e-5 * (587.33 / hz(note)) ** 1.8, low = 1.53e-4 * (349.23 / hz(note)) ** .5
  return rule + (low - rule) * wide(note)
}

// The recital player's own numbers, with their sources in its notes.
const EFFORT = 10.8             // Pa of lung pressure for each hertz of the note, Fletcher and Tarnopolsky
const LIP = 8.15e-5             // kg, a lip at B flat 4; it falls as one over the pitch, Adachi and Sato
// m^2, half closed, as trained players hold it (Mukai 1992). Wide open, the windpipe's own resonance near
// 460 Hz takes the lips over: G4 on valves 1 and 2 then sounds at 464 Hz, at no resonance of the trumpet.
const GLOTTIS = 4e-5
const PUFF = .05, EASE = 40     // breath above the note's own as the tongue lets go, and ms until it is spent
const SPREAD = [.68, 1.27] as const   // breath of the softest and the strongest key, times the note's own
const THIN = .12                // more of it for the softest key at the top, where less does not close the lips
const TOUCH = 7, HOME = 16       // ms in which the tongue is told to shut, and until it is home
const HOLD = { same: 36, other: 22 }  // ms the tongue stays up between two notes
const VALVE = { down: 14.5, up: 20.2 }   // ms from the order until the piston is halfway
const GLIDE = 50                 // ms the lips take from note to note in a slur
// Where the new note is another harmonic of the tube, they go past it by these parts of it, and come back in this many ms.
const LEAP = { up: .06, down: .12 } as const, SETTLE = 40
const READY = 18                 // ms the breath needs behind the closed tongue
const SPENT = 60                 // ms in which the breath ends a note
// Vibrato of the jaw: the part of the lips' tension that it moves, as with the recital's player. On the solved
// trumpet that swings the pitch by 2 to 7 cents, depending on the note.
const SWAY = .025
const UNSTEADY = .02, HEARD = .24, WANDER = 8  // no muscle holds a force still, Dideriksen and others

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

/** Slow unevenness of a muscle, rms 1, between half and four cycles a second. */
function wander(seed: number) {
  const parts = Array.from({ length: 7 }, (_, i) => {
    const r = (k: number) => { const x = Math.sin(seed * 91.7 + i * 47.3 + k * 13.1) * 43758.5453; return x - Math.floor(x) }
    return { f: .5 * 8 ** ((i + .2 + .6 * r(1)) / 7), p: 2 * Math.PI * r(2) }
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
  | { press: Ask } | { release: true } | { strength: number } | { bend: number } | { vibrato: number } | { open: number } | { rest: true })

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
  private bend = 0
  private vibrato = 0
  private sway = new Hold(0)
  private open = 0
  private since = 0
  private ended = 0
  private drawing = false
  private lungs = 1
  private still = [wander(1), wander(2), wander(3)] as const

  /** Every order takes effect at its own audio frame. One that is already past happens now. */
  tell(event: Event) {
    const at = Math.max(Math.round(event.at), this.now)
    let i = this.events.length
    while (i && this.events[i - 1]!.at > at) i--
    this.events.splice(i, 0, { ...event, at })
  }

  /** How full the engine's lungs are, 0 to 1. The player breathes when no key is down. */
  filled(part: number) { this.lungs = part }

  /** Nothing sounding, nothing planned. */
  get idle() { return this.note < 0 && !this.events.length && this.now - this.ended > ms(400) }

  private blow(note: number) {
    const loud = SPREAD[1], soft = SPREAD[0] + THIN * Math.min(1, Math.max(0, (note - 74) / 5))
    return EFFORT * hz(note) * CHART[note]!.breath * soft * (loud / soft) ** this.strength
  }

  private take(e: Event) {
    const t = this.now
    if ('press' in e) this.press(e.press, t)
    else if ('release' in e) this.end(t)
    else if ('strength' in e) {
      this.strength = e.strength
      if (this.note >= 0) this.breath.go(this.blow(this.note), t, t + ms(24))
    } else if ('bend' in e) this.bend = e.bend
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
    const force = this.blow(ask.note)
    for (const h of [this.breath, this.gate, this.lips, this.gap, this.mass, this.front]) h.forget(t)
    this.note = ask.note
    if (sounding && !ask.tongued) {
      // One breath, one buzz: the lips' glide passes its middle as the pistons do.
      const a = t + Math.max(0, ms(hand || GLIDE / 2) - ms(GLIDE) / 2), b = a + ms(GLIDE)
      for (const [h, v] of [[this.gap, gap], [this.mass, mass], [this.front, front]] as const) h.go(v, a, b)
      const cross = harmonic(ask.note) - harmonic(before), leap = cross > 0 ? LEAP.up : cross < 0 ? -LEAP.down : 0
      this.lips.go(lip * (1 + leap), a, b)
      if (leap) this.lips.go(lip, b, b + ms(SETTLE))
      this.breath.go(force, t, t + ms(24))
      return
    }
    const wait = this.drawing ? 50 : 0
    this.drawing = false
    const shut = t, free = this.sealed(t)
    const release = t + ms(Math.max(hand, wait + (free ? READY : before === ask.note ? HOLD.same : HOLD.other)))
    if (!free) this.gate.go(0, shut, shut + ms(TOUCH))
    // The push for this note may not swell the end of the one before.
    const from = free ? t : t + ms(HOME / 2)
    this.breath.go(force * (1 + PUFF), from, release - ms(2))
    this.breath.go(force, release, release + ms(EASE))
    for (const [h, v] of [[this.lips, lip], [this.gap, gap], [this.mass, mass], [this.front, front]] as const) h.go(v, from, release)
    this.gate.go(1, release, release + ms(2))
    this.since = release
  }

  private sealed(t: number) { return this.gate.at(t) < .02 }

  private end(t: number) {
    if (this.note < 0) return
    this.note = -1; this.ended = t
    for (const h of [this.breath, this.gate]) h.forget(t)
    // The breath, not the tongue, ends a note. Then the tongue goes up and waits for the next.
    this.breath.go(0, t, t + ms(SPENT))
    this.gate.go(0, t + ms(SPENT + 2), t + ms(SPENT + 2 + TOUCH))
    this.tell({ at: t + ms(300), rest: true })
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
    const beat = this.vibrato * 1.6 * grow * Math.sin(2 * Math.PI * 4.4 * (t - this.since) / RATE) + (on ? WANDER * UNSTEADY * this.still[2](t) : 0)
    const lips = this.lips.at(t) * 2 ** (this.bend / 12) * (1 + SWAY * beat + HEARD * UNSTEADY * this.still[1](t))
    const mass = this.mass.at(t)
    const effort = this.drawing ? -2200 : this.breath.at(t) * (1 + UNSTEADY * this.still[0](t))
    out.push(count, effort, this.drawing ? 0 : 1 - this.gate.at(t), 0, GLOTTIS, mass, mass * (2 * Math.PI * lips) ** 2,
      this.front.at(t), this.gap.at(t) + this.open,
      this.down.has('3') ? 1 : 0, this.down.has('2') ? 1 : 0, this.down.has('1') ? 1 : 0, 0)
  }
}
