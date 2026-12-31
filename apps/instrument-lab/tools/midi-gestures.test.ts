import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeMidiExpression, decodeMidiMessage, LiveMidiInput, type MidiExpressionMessage } from "../src/live/midiInput.ts";
import { MASTER_BEND_SEMITONES, MEMBER_BEND_SEMITONES, MidiGestures, type MidiGesture } from "../src/live/midiGestures.ts";

function play() {
  const gestures: MidiGesture[] = [];
  const midi = new MidiGestures((gesture) => gestures.push(gesture));
  const send = (...packets: number[][]): void => {
    for (const data of packets) {
      const message = decodeMidiExpression(data);
      assert.ok(message, `decodes ${data}`);
      midi.accept(message!);
    }
  };
  return { midi, gestures, send, take: () => gestures.splice(0) };
}

test("the expression decoder reads bend and both pressures and still refuses the rest", () => {
  assert.deepEqual(decodeMidiExpression([0xe0, 0, 64]), { kind: "pitchbend", channel: 0, value: 0 });
  assert.deepEqual(decodeMidiExpression([0xe3, 0, 0]), { kind: "pitchbend", channel: 3, value: -8192 });
  assert.deepEqual(decodeMidiExpression([0xef, 127, 127]), { kind: "pitchbend", channel: 15, value: 8191 });
  assert.deepEqual(decodeMidiExpression([0xd2, 99]), { kind: "channelpressure", channel: 2, value: 99 });
  assert.deepEqual(decodeMidiExpression([0xa1, 60, 64]), { kind: "polypressure", channel: 1, key: 60, value: 64 });
  assert.deepEqual(decodeMidiExpression([0x91, 60, 100]), decodeMidiMessage([0x91, 60, 100]));
  for (const data of [null, [], [0xd0], [0xd0, 1, 2], [0xd0, 128], [0xe0, 0], [0xe0, 0, 128], [0xa0, 60],
    [0xc0, 1], [0xf8], [0xf0, 1, 0xf7], [60, 1, 2], [0xe0, 1.5, 3], [0xd0, -1]]) {
    assert.equal(decodeMidiExpression(data), null, `refuses ${data}`);
  }
  // The old decoder's consumers treat any non-controller message as a note: it must not change.
  for (const data of [[0xe0, 0, 64], [0xa0, 60, 64], [0xd0, 1]]) assert.equal(decodeMidiMessage(data), null);
});

test("CC 92 follows the current MPE zone and resets without synthesizing a key", () => {
  const { send, midi, gestures } = play();
  send([0xb0, 92, 80], [0xb1, 92, 120], [0xb2, 92, 32]);
  assert.equal(midi.tremolo(1), 120 / 127);
  assert.equal(midi.tremolo(2), 80 / 127);
  send([0xb0, 101, 0], [0xb0, 100, 6], [0xb0, 6, 1]);
  assert.equal(midi.tremolo(2), 32 / 127);
  assert.deepEqual(gestures, []);
  send([0xb1, 121, 0]);
  assert.equal(midi.tremolo(1), 80 / 127);
  midi.reset();
  assert.equal(midi.tremolo(1), 0);
});

test("CC 68 connects notes in its current zone without generating a note or a hold pedal", () => {
  const { send, midi, gestures } = play();
  send([0xb1, 68, 63]);
  assert.equal(midi.legato(1), false);
  send([0xb1, 68, 64]);
  assert.equal(midi.legato(1), true);
  assert.equal(midi.legato(2), false);
  send([0xb0, 68, 127]);
  assert.equal(midi.legato(2), true);
  // Reduce the lower zone to one member, then clear the local switch.
  send([0xb0, 101, 0], [0xb0, 100, 6], [0xb0, 6, 1], [0xb1, 68, 0]);
  assert.equal(midi.legato(2), false);
  assert.equal(midi.legato(1), true);
  assert.deepEqual(gestures, []);
  send([0xb0, 121, 0]);
  assert.equal(midi.legato(1), false);
  send([0xb1, 68, 64]);
  midi.reset();
  assert.equal(midi.legato(1), false);
});

test("an ordinary keyboard on channel 1: notes, release velocity, 2-semitone bend, half pedal", () => {
  const { gestures, send, midi } = play();
  send([0x90, 60, 127], [0x80, 60, 64], [0xe0, 127, 127], [0xb0, 64, 64], [0xb0, 66, 100], [0xb0, 67, 32]);
  assert.equal(midi.bendRange(0), MASTER_BEND_SEMITONES);
  assert.deepEqual(gestures.slice(0, 2), [
    { kind: "press", channel: 0, note: 60, velocity: 1 },
    { kind: "release", channel: 0, note: 60, velocity: 64 / 127 },
  ]);
  const bend = gestures[2] as Extract<MidiGesture, { kind: "bend" }>;
  assert.equal(bend.note, null);
  assert.ok(Math.abs(bend.semitones - 2 * 8191 / 8192) < 1e-12);
  assert.deepEqual(gestures.slice(3), [
    { kind: "pedal", channel: 0, pedal: "sustain", value: 64 / 127 },
    { kind: "pedal", channel: 0, pedal: "sostenuto", value: 1 },
    { kind: "pedal", channel: 0, pedal: "soft", value: 32 / 127 },
  ]);
});

test("RPN 0 sets the bend range, in semitones and cents, and a held bend follows it", () => {
  const { send, take, midi } = play();
  send([0xe0, 0, 96]); // +4096: half of full scale
  take();
  send([0xb0, 101, 0], [0xb0, 100, 0], [0xb0, 6, 12]);
  assert.equal(midi.bendRange(0), 12);
  assert.deepEqual(take(), [{ kind: "bend", channel: 0, note: null, semitones: 6 }]);
  send([0xb0, 38, 50]);
  assert.equal(midi.bendRange(0), 12.5);
  // A non-registered parameter deselects RPN 0, so its data entry changes nothing.
  send([0xb0, 99, 1], [0xb0, 98, 2], [0xb0, 6, 3]);
  assert.equal(midi.bendRange(0), 12.5);
});

test("MPE with no configuration: each member channel's bend, pressure and timbre belong to its note", () => {
  const { send, take, midi } = play();
  assert.ok(midi.isMember(1) && midi.isMember(15) && !midi.isMember(0));
  assert.equal(midi.bendRange(1), MEMBER_BEND_SEMITONES);
  send([0x91, 60, 90], [0x92, 64, 80]);
  take();
  send([0xe1, 0, 96], [0xd2, 127], [0xb2, 74, 127]);
  assert.deepEqual(take(), [
    { kind: "bend", channel: 1, note: 60, semitones: 24 },
    { kind: "pressure", channel: 2, note: 64, value: 1 },
    { kind: "timbre", channel: 2, note: 64, value: 1 },
  ]);
  // Polyphonic pressure names its key on any channel.
  send([0xa0, 62, 127]);
  assert.deepEqual(take(), [{ kind: "pressure", channel: 0, note: 62, value: 1 }]);
});

test("an ordinary keyboard on channel 2: a chord shows it, and the wheel bends all its keys by 2 semitones", () => {
  const { send, take, midi } = play();
  // The wheel was moved before the first key, as an MPE note's bend would be.
  send([0xe1, 0, 96], [0x91, 60, 90]);
  assert.equal(midi.bendRange(1), MEMBER_BEND_SEMITONES);
  take();
  send([0x91, 64, 90]);
  assert.deepEqual(take(), [
    { kind: "bend", channel: 1, note: null, semitones: 1 },
    { kind: "press", channel: 1, note: 64, velocity: 90 / 127 },
  ]);
  // It stays one on any channel, and one key at a time.
  send([0x81, 60, 64], [0x81, 64, 64], [0x92, 67, 90], [0xe2, 0, 0], [0xd2, 127]);
  assert.deepEqual(take().slice(3), [
    { kind: "bend", channel: 2, note: null, semitones: -2 },
    { kind: "pressure", channel: 2, note: null, value: 1 },
  ]);
  // A pedal unit on channel 1 still reaches it.
  assert.equal(midi.manager(1), 0);
  // The controller has the last word.
  send([0xb0, 101, 0], [0xb0, 100, 6], [0xb0, 6, 15]);
  assert.equal(midi.bendRange(1), MEMBER_BEND_SEMITONES);
  send([0x91, 60, 90], [0x91, 64, 90]);
  assert.equal(midi.bendRange(1), MEMBER_BEND_SEMITONES);
  midi.reset();
  assert.equal(midi.bendRange(1), MEMBER_BEND_SEMITONES);
});

test("one key at a time on channel 2: nothing sent ahead means a keyboard, until another member plays", () => {
  const { send, take, midi } = play();
  send([0x91, 60, 90], [0xe1, 0, 96]);
  assert.deepEqual(take().at(-1), { kind: "bend", channel: 1, note: 60, semitones: 1 });
  // The wheel springs back after the key; the next key alone changes nothing.
  send([0x81, 60, 64], [0xe1, 0, 64], [0x91, 62, 90], [0xe1, 0, 96]);
  assert.deepEqual(take().at(-1), { kind: "bend", channel: 1, note: 62, semitones: 1 });
  // A second member: each note has its own channel, so the held bend is an MPE one.
  send([0xe2, 0, 64], [0x92, 65, 90]);
  assert.deepEqual(take().slice(1), [
    { kind: "bend", channel: 1, note: 62, semitones: 24 },
    { kind: "press", channel: 2, note: 65, velocity: 90 / 127 },
  ]);
  assert.equal(midi.bendRange(2), MEMBER_BEND_SEMITONES);
});

test("MPE sends a note's expression ahead of it, and its first note already bends 48 semitones", () => {
  for (const packet of [[0xe1, 0, 64], [0xd1, 0], [0xb1, 74, 64]]) {
    const { send, midi } = play();
    send(packet, [0x91, 60, 90]);
    assert.equal(midi.bendRange(1), MEMBER_BEND_SEMITONES, `${packet}`);
  }
  // A range that the controller has set is not touched.
  const { send, midi } = play();
  send([0xb1, 101, 0], [0xb1, 100, 0], [0xb1, 6, 12], [0x91, 60, 90], [0x91, 64, 90]);
  assert.equal(midi.bendRange(1), 12);
});

test("an MPE configuration message sets the zones and resets their bend ranges", () => {
  const { send, midi } = play();
  send([0xb1, 101, 0], [0xb1, 100, 0], [0xb1, 6, 12]);
  assert.equal(midi.bendRange(1), 12);
  // Lower zone of 7 members, then an upper zone of 7: channels 1..7 and 8..14.
  send([0xb0, 101, 0], [0xb0, 100, 6], [0xb0, 6, 7]);
  assert.equal(midi.bendRange(1), MEMBER_BEND_SEMITONES);
  send([0xbf, 101, 0], [0xbf, 100, 6], [0xbf, 6, 7]);
  assert.ok(midi.isMember(7) && midi.isMember(8) && midi.isMember(14) && !midi.isMember(15));
  // Zero members turns the lower zone off: channel 1 bends like an ordinary channel.
  send([0xb0, 101, 0], [0xb0, 100, 6], [0xb0, 6, 0]);
  assert.ok(!midi.isMember(1));
  assert.equal(midi.bendRange(1), MASTER_BEND_SEMITONES);
});

test("a held wheel follows its latest key, new sensitivity and zone on the same event", () => {
  const { send, take } = play();
  // Notes share a member channel once all of a configured zone's are taken.
  send([0xb0, 101, 0], [0xb0, 100, 6], [0xb0, 6, 15]);
  send([0x91, 60, 85], [0x91, 64, 85], [0x91, 60, 90], [0xe1, 0, 96]);
  assert.deepEqual(take().at(-1), { kind: "bend", channel: 1, note: 60, semitones: 24 });
  send([0xb1, 101, 0], [0xb1, 100, 0], [0xb1, 6, 12]);
  assert.deepEqual(take(), [{ kind: "bend", channel: 1, note: 60, semitones: 6 }]);
  send([0xb0, 101, 0], [0xb0, 100, 6], [0xb0, 6, 0]);
  assert.deepEqual(take(), [{ kind: "bend", channel: 1, note: null, semitones: 1 }]);
  send([0xb0, 6, 7]);
  assert.deepEqual(take(), [{ kind: "bend", channel: 1, note: 60, semitones: 24 }]);
});

test("14-bit controllers: the partner refines the value, and a new MSB resets it", () => {
  const { send, take } = play();
  send([0xb0, 2, 64]);
  assert.deepEqual(take(), [{ kind: "control", channel: 0, control: "breath", value: 64 / 127 }]);
  send([0xb0, 34, 127]);
  assert.deepEqual(take(), [{ kind: "control", channel: 0, control: "breath", value: (64 * 128 + 127) / 16383 }]);
  send([0xb0, 2, 32]);
  assert.deepEqual(take(), [{ kind: "control", channel: 0, control: "breath", value: (32 * 128) / 16383 }]);
  send([0xb0, 1, 127], [0xb0, 11, 0]);
  assert.deepEqual(take(), [
    { kind: "control", channel: 0, control: "modulation", value: 1 },
    { kind: "control", channel: 0, control: "expression", value: 0 },
  ]);
});

test("All Notes Off releases what is held; Reset All Controllers returns to rest; reset() releases everything", () => {
  const { send, take, midi } = play();
  send([0x90, 60, 90], [0x90, 64, 90], [0x93, 67, 90]);
  take();
  send([0xb0, 123, 0]);
  assert.deepEqual(take(), [
    { kind: "release", channel: 0, note: 60, velocity: 0 },
    { kind: "release", channel: 0, note: 64, velocity: 0 },
  ]);
  send([0xb3, 121, 0]);
  assert.deepEqual(take().map((g) => g.kind), ["bend", "pressure", "pedal", "pedal", "pedal"]);
  midi.reset();
  assert.deepEqual(take(), [{ kind: "release", channel: 3, note: 67, velocity: 0 }]);
});

test("connectIfAllowed connects only when permission is already granted, and never asks", async () => {
  for (const [answer, connects] of [["granted", true], ["prompt", false], ["denied", false], ["throws", false]] as const) {
    let asked = 0;
    const states: string[] = [];
    const live = new LiveMidiInput({
      requestAccess: async () => { ++asked; return Object.assign(new EventTarget(), { inputs: new Map() }) as unknown as MIDIAccess; },
      queryPermission: async () => { if (answer === "throws") throw new TypeError("no such permission"); return answer; },
      onMessage: () => {}, onReset: () => {}, onState: (state) => states.push(state.status),
    });
    assert.equal(await live.connectIfAllowed(), connects, answer);
    assert.equal(asked, connects ? 1 : 0, answer);
    // Connected with no device: it waits for one to be plugged in, as after a click.
    assert.equal(states.at(-1), connects ? "waiting" : "disconnected", answer);
    // A second call while connected does nothing.
    assert.equal(await live.connectIfAllowed(), false, answer);
    live.dispose();
  }
});

test("LiveMidiInput delivers expressions beside the unchanged note and controller messages", async () => {
  class Input extends EventTarget {
    state = "connected";
    connection = "closed";
    constructor(readonly id: string, readonly name = id) { super(); }
    async open() { this.connection = "open"; return this; }
    send(data: number[]) {
      const event = new Event("midimessage");
      Object.defineProperties(event, { data: { value: new Uint8Array(data) }, timeStamp: { value: 7 } });
      this.dispatchEvent(event);
    }
  }
  class Access extends EventTarget { inputs = new Map<string, Input>(); }
  const device = new Input("pad");
  const access = new Access();
  access.inputs.set(device.id, device);
  const messages: string[] = [], expressions: MidiExpressionMessage[] = [];
  const live = new LiveMidiInput({
    requestAccess: async () => access as unknown as MIDIAccess,
    onMessage: (message) => messages.push(message.kind),
    onExpression: (message) => expressions.push(message),
    onReset: () => {}, onState: () => {},
  });
  await live.connect();
  for (let i = 0; i < 8; ++i) await Promise.resolve();
  device.send([0x90, 60, 100]);
  device.send([0xe0, 0, 64]);
  device.send([0xd0, 5]);
  assert.deepEqual(messages, ["noteon"]);
  assert.deepEqual(expressions.map((m) => m.kind), ["noteon", "pitchbend", "channelpressure"]);
  live.dispose();
});
