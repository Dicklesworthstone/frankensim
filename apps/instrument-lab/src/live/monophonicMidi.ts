import { MidiGestures } from './midiGestures.ts'
import type { MidiExpressionMessage } from './midiInput.ts'

// Channel values are gestures. Only the player knows what, for example,
// a semitone of wheel travel means for a lip or a finger.
const rest = () => ({
  breath: undefined as number | undefined, expression: 1, modulation: 0,
  pressure: 0, bend: 0, timbre: 64 / 127, sustain: 0, sostenuto: 0, soft: 0, legato: false
})
type Channel = ReturnType<typeof rest>
type Input = { channels: Channel[], gestures: MidiGestures, keyboard: boolean }
type Strike = {
  port: Input, channel: number, velocity: number, pressure?: number,
  lifted?: number, caught: Set<Channel>
}
export type Expression = {
  velocity: number, pressure: number, bend: number, timbre: number,
  breath?: number, expression: number, modulation: number, soft: number, legato?: boolean,
  tremolo?: number
}
export type Held = { note: number, device?: string, read?: () => Expression }
type Hooks = {
  available: () => boolean
  supports: (note: number) => boolean
  outside: (name: string, note: number) => void
  changed: (attack: boolean, release?: number, cancel?: string, time?: number, pressed?: boolean) => void
  // Some wind setups put air and pedals on a separate device with a
  // fixed transmit channel. Wheel and key pressure stay on the keyboard.
  omniAccessories?: boolean
  expressionAsBreath?: boolean
  breathChanged?: (key: Held) => void
  // For one breath strip shared by typing, touch and MIDI. Restore the
  // previous strip on unplug, including when no MIDI note is down.
  lastBreath?: (value?: number) => void
  // A player with independent contacts can lift an earlier pad without
  // disturbing the newest key. Report each after sustain and sostenuto.
  lifted?: (note: Held, release: number) => void
  cancelZone?: boolean
}

/** One column of air. MIDI, pointers and typing share the same ordered keys.
 * Settle a whole message before resuming any earlier held fingering. */
export function monophonicMidi(held: Map<string, Held>, hooks: Hooks) {
  const inputs = new Set<Input>()
  const keys = new Map<string, Strike>()
  const strips = new Map<Channel, number>()
  function controls({port, channel}: Strike) {
    const manager = port.gestures.manager(channel)
    const group: Channel[] = []
    function include(input: Input) {
      group.push(input.channels[channel]!)
      if (manager !== channel) group.push(input.channels[manager]!)
    }
    include(port)
    // A breath box or pedalboard can accompany another keyboard. As soon
    // as it plays notes, its controls belong to that keyboard alone.
    for (const other of inputs) if (other !== port && !other.keyboard) {
      if (hooks.omniAccessories) group.push(...other.channels)
      else include(other)
    }
    return group
  }
  function airChanged(channel: Channel) {
    if (hooks.lastBreath) {
      const removed = strips.delete(channel)
      if (channel.breath !== undefined) strips.set(channel, channel.breath)
      if (removed || channel.breath !== undefined) hooks.lastBreath(Array.from(strips.values()).at(-1))
    }
    if (!hooks.breathChanged) return
    for (const [id, key] of keys) {
      const note = held.get(id)
      if (note && controls(key).includes(channel)) hooks.breathChanged(note)
    }
  }
  function read(key: Strike): Expression {
    const group = controls(key)
    const result: Expression = {
      velocity: key.velocity, pressure: 0, bend: 0, timbre: 0, soft: 0, expression: 1, modulation: 0
    }
    // Query the active MPE zone, not the most recent CC on the port.
    // A pedalboard may send its depth on a different channel.
    let depth = key.port.gestures.tremolo(key.channel)
    for (const input of inputs) if (input !== key.port && !input.keyboard) {
      if (hooks.omniAccessories) {
        for (const ch of input.channels.keys()) depth = Math.max(depth, input.gestures.tremolo(ch))
      } else depth = Math.max(depth, input.gestures.tremolo(key.channel))
    }
    if (depth) result.tremolo = depth
    for (const c of group) {
      result.breath ??= c.breath
      result.soft = Math.max(result.soft, c.soft)
      if (c.legato) result.legato = true
      // An expression pedal can have its own transmit channel. With
      // expressionAsBreath the event already went to c.breath instead.
      result.expression *= c.expression
      if (hooks.omniAccessories && !key.port.channels.includes(c)) continue
      result.pressure += c === group[0] ? key.pressure ?? c.pressure : c.pressure
      result.bend += c.bend
      result.timbre += (127 * c.timbre - 64) / 64
      result.modulation = Math.max(result.modulation, c.modulation)
    }
    return result
  }
  const current = () => Array.from(held.keys()).at(-1)
  function settle(before: string | undefined, attack: boolean, cancel?: string, time?: number, pressed?: boolean) {
    let release: number | undefined
    for (const [id, key] of keys) {
      if (cancel && id.startsWith(cancel)) {
        keys.delete(id)
        held.delete(id)
      } else if (key.lifted !== undefined) {
        const group = controls(key)
        const pedal = Math.max(...group.map(c => c.sustain))
        if (pedal >= .5 || group.some(c => key.caught.has(c))) continue
        const velocity = key.lifted * (1 - 2 * pedal)
        if (id === before) release = velocity
        const note = held.get(id)
        if (note) hooks.lifted?.(note, velocity)
        keys.delete(id)
        held.delete(id)
      }
    }
    if (cancel || before !== current() || held.get(current() ?? '')?.read) hooks.changed(attack, release, cancel, time, pressed)
  }
  function attach(id: string, name: string) {
    const prefix = 'm/' + encodeURIComponent(id) + '/'
    const channels = Array.from({length: 16}, rest)
    let attack = false, poly = false
    const gestures = new MidiGestures(g => {
      const c = channels[g.channel]!
      const token = prefix + g.channel + '/' + ('note' in g ? g.note : '')
      if (g.kind === 'press') {
        port.keyboard = true
        const key: Strike = {port, channel:g.channel, velocity:g.velocity, caught:new Set()}
        attack = current() === token
        keys.set(token,key)
        held.delete(token)
        held.set(token,{note:g.note, device:name+' · Ch '+(g.channel+1), read:() => read(key)})
      } else if (g.kind === 'release') {
        const key = keys.get(token)
        if (key) key.lifted = g.velocity
      } else if (g.kind === 'control') {
        const control = hooks.expressionAsBreath && g.control === 'expression' ? 'breath' : g.control
        c[control] = g.value
        if (control === 'breath') airChanged(c)
      } else if (g.kind === 'pedal') {
        if (g.pedal === 'sostenuto' && c.sostenuto !== g.value) {
          for (const key of keys.values()) {
            if (!g.value) key.caught.delete(c)
            else if (key.lifted === undefined && controls(key).includes(c)) key.caught.add(c)
          }
        }
        c[g.pedal] = g.value
      } else if (g.kind === 'bend') c.bend = g.semitones
      else if (g.kind === 'timbre') c.timbre = g.value
      else if (!poly) c.pressure = g.value
      else {
        const key = keys.get(token)
        if (key) key.pressure = g.value
      }
    })
    const port: Input = {channels, gestures, keyboard:false}
    return {
      foot: (channel: number) => gestures.foot(channel),
      accept(message: MidiExpressionMessage, time: number) {
        if (message.kind === 'noteon') {
          if (!hooks.available()) return
          if (!hooks.supports(message.key)) { hooks.outside(name, message.key); return }
        }
        inputs.add(port)
        const before = current()
        let cancel: string | undefined
        if (message.kind === 'cc') {
          const ch = message.channel
          const c = channels[ch]
          if (!c) return
          if (message.controller === 68) c.legato = message.value >= 64
          if (message.controller === 120 || message.controller === 123) {
            cancel = prefix + ch + '/'
            // A manager's panic can also end the whole zone. Drop its
            // members together before deciding which earlier key resumes.
            if (hooks.cancelZone) for (const [token, key] of keys) {
              if (key.port === port && gestures.manager(key.channel) === ch) {
                keys.delete(token)
                held.delete(token)
              }
            }
          }
          if (message.controller === 121) {
            for (const k of keys.values()) {
              k.caught.delete(c)
              if (k.port === port && k.channel === ch) k.pressure = undefined
            }
            Object.assign(c,rest())
            airChanged(c)
          }
        }
        attack = false
        poly = message.kind === 'polypressure'
        gestures.accept(message, time)
        settle(before,attack,cancel,time,message.kind === 'noteon')
      },
      reset() {
        const before = current()
        inputs.delete(port)
        for (const k of keys.values()) for (const c of channels) k.caught.delete(c)
        for (const c of channels) Object.assign(c,rest())
        if (hooks.lastBreath) {
          let removed = false
          for (const c of channels) if (strips.delete(c)) removed = true
          if (removed) hooks.lastBreath(Array.from(strips.values()).at(-1))
        }
        port.keyboard = false
        gestures.reset()
        settle(before,false,prefix)
      }
    }
  }
  // End a performance without losing pre-negotiated MPE zones, bend
  // ranges or the current controller settings. The host silences once.
  return Object.assign(attach, { clear() {
    keys.clear()
    held.clear()
    for (const port of inputs) for (const channel of port.channels.keys()) {
      port.gestures.accept({kind:'cc', channel, controller:123, value:0})
    }
  } })
}
