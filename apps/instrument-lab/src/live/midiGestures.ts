import type { MidiExpressionMessage } from "./midiInput";

/**
 * What a player did on a MIDI controller, normalised to 0..1 (bend in semitones),
 * never a sound. Each instrument maps these to its player's physical controls:
 * a key's velocity to a hammer's or a finger's speed, breath to blowing pressure,
 * pressure and timbre to bow force and bow position, sustain to pedal travel.
 *
 * `note` is null when a message acts on every note of its channel (on an MPE master
 * channel, of its whole zone), and on a member channel before its note arrives: MPE
 * controllers send a note's starting bend and pressure just ahead of its note on.
 */
export type MidiGesture =
  | { kind: "press"; channel: number; note: number; velocity: number }
  | { kind: "release"; channel: number; note: number; velocity: number }
  | { kind: "bend"; channel: number; note: number | null; semitones: number }
  | { kind: "pressure"; channel: number; note: number | null; value: number }
  | { kind: "timbre"; channel: number; note: number | null; value: number }
  | { kind: "pedal"; channel: number; pedal: "sustain" | "sostenuto" | "soft"; value: number }
  | { kind: "control"; channel: number; control: "modulation" | "breath" | "expression"; value: number };

/** The MPE defaults: a member channel bends 48 semitones, every other channel 2. */
export const MEMBER_BEND_SEMITONES = 48;
export const MASTER_BEND_SEMITONES = 2;
const NULL_PARAMETER = 0x3fff;

interface Channel {
  bendRange: number;
  bend: number;
  legato: boolean;
  tremolo: number;
  general: number[];
  rpn: number;
  /** Most significant byte and least significant byte of controllers 0 to 31. */
  msb: number[];
  lsb: number[];
  wide: boolean[];
  notes: Set<number>;
  /** A key has been played here. */
  played: boolean;
  /** Bend, pressure or CC 74 has come since the last key was let go. */
  ahead: boolean;
  /** RPN 0 has set the bend range. */
  told: boolean;
}

const fresh = (bendRange: number): Channel => ({
  bendRange, bend: 0, legato: false, tremolo: 0, rpn: NULL_PARAMETER,
  general: [0, 0, 0, 0],
  msb: new Array(32).fill(0), lsb: new Array(32).fill(0), wide: new Array(32).fill(false), notes: new Set(),
  played: false, ahead: false, told: false,
});

/**
 * Configure itself from what the controller sends, with nothing for the visitor to set.
 *
 * An ordinary keyboard and an MPE controller both work without a choice. The MPE lower
 * zone is assumed (master channel 1, members 2 to 16, zero-based 0 and 1..15) until an
 * MPE configuration message (RPN 6) says otherwise. A controller may send that message
 * only at power-on, so without one its keys tell an ordinary keyboard on channels 2 to
 * 16 (`recognise`). A note on a member channel owns that channel's bend, pressure and
 * timbre (CC 74). Bend ranges start at the MPE defaults and follow RPN 0. Controllers
 * 0 to 31 become 14-bit values once their partner 32 to 63 arrives. All Sound Off and
 * All Notes Off release the held notes; Reset All Controllers returns bend, pressure,
 * timbre and pedals to rest.
 */
export class MidiGestures {
  private readonly channels: Channel[] = [];
  private lowerMembers = 15;
  private upperMembers = 0;
  /** Two keys together on one channel: an ordinary keyboard, whatever its channel. */
  private ordinary = false;
  /** A configuration message has set the zones. */
  private configured = false;

  private readonly emit: (gesture: MidiGesture, timeStamp: number) => void;
  constructor(emit: (gesture: MidiGesture, timeStamp: number) => void) {
    this.emit = emit;
    this.restore();
  }

  /** True on a member channel of an MPE zone, where expression belongs to one note. */
  isMember(channel: number): boolean {
    return (channel >= 1 && channel <= this.lowerMembers)
      || (this.upperMembers > 0 && channel >= 15 - this.upperMembers && channel <= 14);
  }

  /** The channel whose controls apply to the whole zone, or this channel outside a zone. */
  manager(channel: number): number {
    return this.isMember(channel) ? (channel <= this.lowerMembers ? 0 : 15) : channel;
  }

  bendRange(channel: number): number {
    return this.channels[channel]!.bendRange;
  }

  /** CC 68 asks the player to connect successive notes. Sample it at
   * note-on so a later switch change cannot alter a pending attack. */
  legato(channel: number): boolean {
    return this.channels[channel]!.legato || this.channels[this.manager(channel)]!.legato;
  }

  /** CC 92 tremolo amount. A player can use this to request repeated
   * strokes. Keep the stronger of the member and zone requests. */
  tremolo(channel: number): number {
    return Math.max(this.channels[channel]!.tremolo, this.channels[this.manager(channel)]!.tremolo);
  }

  /** Channel-local CC 4. A pedal may be its own device on an unrelated
   * channel. CC 36 supplies the fine part when the sender uses both. */
  foot(channel: number): number {
    return this.continuous(this.channels[channel]!, 4);
  }

  private continuous(state: Channel, cc: number): number {
    return state.wide[cc] ? (state.msb[cc]! * 128 + state.lsb[cc]!) / 16383 : state.msb[cc]! / 127;
  }

  /** General-purpose controls 5–8. As with legato, allow a foot
   * switch on the zone manager to affect each member's next attack. */
  general(channel: number, cc: 80 | 81 | 82 | 83): number {
    const i = cc - 80;
    return Math.max(this.channels[channel]!.general[i]!, this.channels[this.manager(channel)]!.general[i]!);
  }

  private scope(channel: number, state: Channel): number | null {
    if (this.ordinary || !this.isMember(channel)) return null;
    let last: number | null = null;
    for (const note of state.notes) last = note;
    return last;
  }

  private wheel(channel: number, state: Channel, timeStamp: number): void {
    this.emit({ kind: "bend", channel, note: this.scope(channel, state),
      semitones: state.bend / 8192 * state.bendRange }, timeStamp);
  }

  accept(message: MidiExpressionMessage, timeStamp = 0): void {
    const state = this.channels[message.channel];
    if (!state) return;
    switch (message.kind) {
      case "noteon":
        // Retriggering a held key makes it the newest on this member.
        state.notes.delete(message.key);
        this.recognise(message.channel, state, timeStamp);
        state.notes.add(message.key);
        state.played = true;
        this.emit({ kind: "press", channel: message.channel, note: message.key, velocity: message.velocity / 127 }, timeStamp);
        return;
      case "noteoff":
        state.notes.delete(message.key);
        if (state.notes.size === 0) state.ahead = false;
        this.emit({ kind: "release", channel: message.channel, note: message.key, velocity: message.velocity / 127 }, timeStamp);
        return;
      case "pitchbend":
        state.bend = message.value;
        state.ahead = true;
        this.wheel(message.channel, state, timeStamp);
        return;
      case "channelpressure":
        state.ahead = true;
        this.emit({ kind: "pressure", channel: message.channel, note: this.scope(message.channel, state), value: message.value / 127 }, timeStamp);
        return;
      case "polypressure":
        this.emit({ kind: "pressure", channel: message.channel, note: message.key, value: message.value / 127 }, timeStamp);
        return;
      case "cc":
        this.controller(message.channel, state, message.controller, message.value, this.scope(message.channel, state), timeStamp);
        return;
    }
  }

  /**
   * An MPE controller gives every new note a channel of its own while one is free, and
   * sends the note's bend, pressure or CC 74 ahead of it (MPE 1.0, sections 2.2.1 and
   * 3.3.1). A second key on one channel, with the other members silent, is therefore an
   * ordinary keyboard: its wheel bends 2 semitones and acts on all its keys. A single key
   * with nothing sent ahead of it is taken for one as well, until a key on another
   * member shows that the notes have channels of their own.
   */
  private recognise(channel: number, state: Channel, timeStamp: number): void {
    if (this.configured || this.ordinary || !this.isMember(channel)) return;
    const others = this.channels.filter((_, index) => index !== channel && this.isMember(index));
    const alone = !others.some((other) => other.played);
    this.ordinary = state.notes.size > 0 && others.every((other) => other.notes.size === 0);
    if (alone && state.ahead && !this.ordinary) return;
    this.channels.forEach((other, index) => {
      if (other.told || !this.isMember(index)) return;
      const range = this.ordinary || (alone && other === state) ? MASTER_BEND_SEMITONES : MEMBER_BEND_SEMITONES;
      const changed = other.bendRange !== range;
      other.bendRange = range;
      // A wheel held off centre now bends by another amount.
      if (changed && other.bend !== 0) this.wheel(index, other, timeStamp);
    });
  }

  /** Release every held note (a disconnect or a change of device) and return to the defaults. */
  reset(timeStamp = 0): void {
    this.channels.forEach((state, channel) => this.releaseAll(channel, state, timeStamp));
    this.lowerMembers = 15;
    this.upperMembers = 0;
    this.ordinary = this.configured = false;
    this.restore();
  }

  private restore(): void {
    for (let channel = 0; channel < 16; ++channel) {
      this.channels[channel] = fresh(this.isMember(channel) ? MEMBER_BEND_SEMITONES : MASTER_BEND_SEMITONES);
    }
  }

  private releaseAll(channel: number, state: Channel, timeStamp: number): void {
    for (const note of state.notes) this.emit({ kind: "release", channel, note, velocity: 0 }, timeStamp);
    state.notes.clear();
    state.ahead = false;
  }

  private controller(channel: number, state: Channel, number: number, value: number, note: number | null, timeStamp: number): void {
    // A most significant byte resets its partner; the pair is a 14-bit value once the partner has been seen.
    if (number < 32) {
      state.msb[number] = value;
      state.lsb[number] = 0;
    } else if (number < 64) {
      state.lsb[number - 32] = value;
      state.wide[number - 32] = true;
    }
    const pair = number < 64 ? number % 32 : -1;
    const control = (name: "modulation" | "breath" | "expression"): void =>
      this.emit({ kind: "control", channel, control: name, value: this.continuous(state, pair) }, timeStamp);
    switch (number) {
      case 1: case 33: control("modulation"); return;
      case 2: case 34: control("breath"); return;
      case 11: case 43: control("expression"); return;
      case 64: this.emit({ kind: "pedal", channel, pedal: "sustain", value: value / 127 }, timeStamp); return;
      case 66: this.emit({ kind: "pedal", channel, pedal: "sostenuto", value: value >= 64 ? 1 : 0 }, timeStamp); return;
      case 67: this.emit({ kind: "pedal", channel, pedal: "soft", value: value / 127 }, timeStamp); return;
      case 68: state.legato = value >= 64; return;
      case 74: state.ahead = true; this.emit({ kind: "timbre", channel, note, value: value / 127 }, timeStamp); return;
      case 80: case 81: case 82: case 83: state.general[number - 80] = value / 127; return;
      case 92: state.tremolo = value / 127; return;
      case 101: state.rpn = (value << 7) | (state.rpn & 0x7f); return;
      case 100: state.rpn = (state.rpn & 0x3f80) | value; return;
      // A non-registered parameter deselects the registered one, so its data is not misread.
      case 98: case 99: state.rpn = NULL_PARAMETER; return;
      case 6: case 38: this.parameter(channel, state, timeStamp); return;
      case 120: case 123: this.releaseAll(channel, state, timeStamp); return;
      case 121: this.rest(channel, state, timeStamp); return;
    }
  }

  private parameter(channel: number, state: Channel, timeStamp: number): void {
    const semitones = state.msb[6]!, cents = state.lsb[6]!;
    if (state.rpn === 0) {
      state.bendRange = semitones + cents / 100;
      state.told = true;
      if (state.bend !== 0) this.wheel(channel, state, timeStamp);
    } else if (state.rpn === 6 && (channel === 0 || channel === 15)) {
      // MPE configuration: the number of member channels of the zone this master channel leads.
      this.configured = true;
      this.ordinary = false;
      const members = Math.min(semitones, 15);
      if (channel === 0) this.lowerMembers = members;
      else this.upperMembers = members;
      if (this.lowerMembers + this.upperMembers > 14) {
        if (channel === 0) this.upperMembers = Math.max(0, 14 - this.lowerMembers);
        else this.lowerMembers = Math.max(0, 14 - this.upperMembers);
      }
      // The specification resets every channel of the zones to the default bend ranges.
      this.channels.forEach((other, index) => {
        other.bendRange = this.isMember(index) ? MEMBER_BEND_SEMITONES : MASTER_BEND_SEMITONES;
        other.told = false;
      });
      // A wheel held off centre can change both range and scope without
      // sending another pitch packet. Publish after all ranges are ready.
      this.channels.forEach((other, index) => {
        if (other.bend !== 0) this.wheel(index, other, timeStamp);
      });
    }
  }

  private rest(channel: number, state: Channel, timeStamp: number): void {
    state.bend = 0;
    state.legato = false;
    state.tremolo = 0;
    state.general.fill(0);
    state.msb.fill(0);
    state.lsb.fill(0);
    state.wide.fill(false);
    state.rpn = NULL_PARAMETER;
    this.emit({ kind: "bend", channel, note: null, semitones: 0 }, timeStamp);
    this.emit({ kind: "pressure", channel, note: null, value: 0 }, timeStamp);
    for (const pedal of ["sustain", "sostenuto", "soft"] as const) this.emit({ kind: "pedal", channel, pedal, value: 0 }, timeStamp);
  }
}
