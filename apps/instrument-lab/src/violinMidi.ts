import {midiPermission} from './live/midiInput.ts'
import {listenToMidi} from './live/midiPorts.ts'
import {monophonicMidi, type Expression, type Held} from './live/monophonicMidi.ts'

export {midiPermission}

/** Dynamics and vibrato 0..1, pressure as a share of the player's usual load. */
export type Bow = {level: number, pressure: number, vibrato: number}
const limit = (x: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x))

/** What a MIDI player asks of the bow arm and the left wrist. The sliders give
 * the resting hand, reached at velocity 64. The string decides the sound.
 *
 * Velocity runs from a slow, light draw to a fast, heavy one. A breath
 * controller takes over from velocity and expression scales either. A closed
 * pedal or a breath at zero stops the arm while the key stays down. Aftertouch
 * adds weight, the soft pedal takes some off. The wheel (CC 1) adds vibrato.
 * CC 74 moves the contact point from 42 mm off the bridge to 20 mm. At its
 * centre the arm finds its own place.
 * These are choices about playing, not measurements of a player. */
export function bowGesture(rest: Bow, m: Expression) {
  const effort = limit((m.breath ?? m.velocity * 127 / 128) * m.expression)
  const soft = effort < .5
  // A key attack has a minimum draw, even at velocity 1. Continuous
  // controls can instead bring the moving bow all the way to rest.
  const start = m.breath === undefined ? .075 * limit(m.expression) : 0
  const weight = soft ? .6 + .8 * effort : .7 + .6 * effort
  const reach = limit(m.timbre, -1, 1)
  return {
    level: soft ? 2 * effort * rest.level : rest.level + (2 * effort - 1) * (1 - rest.level),
    // The fingers have less leverage at the tip. Leave the force and
    // travel limits intact at forte. For pianissimo let a gentle key
    // draw more slowly than the on-screen slider's 0.13 m/s floor.
    ...(soft ? {speed: start + 2 * effort * (.13 + .47 * rest.level - start)} : {}),
    pressure: limit(rest.pressure * weight * (1 + .5 * limit(m.pressure)) * (1 - .35 * limit(m.soft)), .5, 1.5),
    vibrato: limit(rest.vibrato + m.modulation),
    // The solver refuses a contact outside its range, by however little.
    station: reach === 0 ? 0 : limit(.026 - (reach > 0 ? .006 : .016) * reach, .02, .042)
  }
}

type Player = {
  available: () => boolean
  outside: (device: string, note: number) => void
  /** The newest key's controllers, ahead of any change of note. */
  bow: (expression: Expression, device?: string, changingKey?: boolean) => void
  /** `again` names the finger this strike replaces on the same key. */
  press: (id: string, note: number, bend: number, again?: string) => void
  bend: (id: string, semitones: number) => void
  lift: (id: string, cancelled: boolean, releaseFrames: number) => void
}

/** Turn the shared MIDI key state into fingers. Each strike is a new finger,
 * so a key repeated under the sustain pedal gets a new stroke. */
export function violinHands(player: Player) {
  const held = new Map<string, Held>()
  const fingers = new Map<string, {key: Held, id: string}>()
  let serial = 0
  let lead: Held | undefined
  return monophonicMidi(held, {
    available: player.available,
    supports: note => note >= 55 && note <= 88,
    outside: player.outside,
    changed(_attack, release, cancel) {
      const newest = Array.from(held.values()).at(-1)
      if (newest) player.bow(newest.read!(), newest.device, newest !== lead)
      for (const [token, {id,key}] of fingers) if (!held.has(token)) {
        fingers.delete(token)
        // The shared player reports the leading key's release velocity,
        // including partial sustain. A slow release takes up to 30 ms to
        // lift the hair. Cancellation always interrupts contact immediately.
        const frames = key === lead && release !== undefined ? Math.round(1440 * (1 - limit(release))) : 0
        player.lift(id, cancel !== undefined && token.startsWith(cancel), frames)
      }
      lead = newest
      for (const [token, key] of held) {
        const {bend} = key.read!()
        const finger = fingers.get(token)
        if (finger?.key === key) player.bend(finger.id, bend)
        else {
          const id = 'midi/' + token + '#' + ++serial
          fingers.set(token, {key, id})
          player.press(id, key.note, bend, finger?.id)
        }
      }
    }
  })
}

export const connect = (player: Player, report: Parameters<typeof listenToMidi>[1]) =>
  listenToMidi(violinHands(player), report)
