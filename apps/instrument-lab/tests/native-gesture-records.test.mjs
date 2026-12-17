import assert from "node:assert/strict";
import test from "node:test";
import {readFile} from "node:fs/promises";
import {nativeGestureTracks, editNativeGestureTrack} from "../src/native-gesture-records.mjs";

const reed = await readFile(new URL("../../../crates/fs-couple/examples/reed-two-medium-tone-hole.performance", import.meta.url), "utf8");
const flue = await readFile(new URL("../../../crates/fs-couple/examples/flue-embouchure.performance", import.meta.url), "utf8");
const bow = await readFile(new URL("../../../crates/fs-couple/examples/bowed-string.performance", import.meta.url), "utf8");
const gesture = (kind = "pressure-pa", target = "blowing-pressure", initial = "0e0") =>
  "frankensim-gesture-schedule-v1\ncontrol_rate_hz\t1000\ntracks\t1\ntrack\tcontrol\t" + target
  + "\ninitial\t" + kind + "\t" + initial + "\nevents\t0\n";
const event = (time, transition, ...values) => ({time, transition, values});
const voice = name => readFile(new URL("../../../data/instruments/descriptions/voice/" + name + ".performance", import.meta.url), "utf8");

test("G3 voice edits preserve the measured tract, comments and other schedules across an opening gesture", async () => {
  const song = (await voice("dvtd-s1-lila-C3-word"))
    .replace("subglottal 0.15", "# before the change\n  subglottal\t0.15").replaceAll("\n", "\r\n");
  const {duration, tracks} = nativeGestureTracks(song);
  assert.equal(duration, 1.5);
  assert.deepEqual(tracks.map(track => track.id), ["subglottal", "rest_gap", "fold_tension", "tract_move"]);
  assert.deepEqual(tracks.map(track => track.voice.sampleRate), [192000, 48000, 48000, 192000]);
  for (const track of tracks) assert.equal(editNativeGestureTrack(song, track, track), song);
  const [pressure, gap, tension] = tracks;
  const events = structuredClone(pressure.events);
  events[1].values[0] = "420";
  const next = editNativeGestureTrack(song, pressure, {events});
  assert.equal(next, song.replace("0.15 489.687", "0.15 420"));
  assert.throws(() => editNativeGestureTrack(next, gap, gap), /changed/);
  const opened = editNativeGestureTrack(song, gap, {events:[event("0", "0", "3.57e-4"), event(".2", "0", "6e-4")]});
  assert.equal(opened, song.replace("\r\ntermination ", "\r\nrest_gap 0 3.57e-4\r\nrest_gap .2 6e-4\r\ntermination "));
  assert.equal(editNativeGestureTrack(opened, nativeGestureTracks(opened).tracks[1], {events:[]}), song);
  const scaled = structuredClone(tension.events);
  scaled[0].values = ["1.05", ".8", "0"];
  assert.equal(editNativeGestureTrack(song, tension, {events:scaled}),
    song.replace("fold_tension 0 1.02423 1.0 1.0", "fold_tension 0 1.05 .8 0"));
});

test("voice point controls reject invalid times, missing pressure, nonphysical openings and tension scales", async () => {
  const song = await voice("dvtd-s1-ala-C3-vcv");
  const [pressure, gap, tension] = nativeGestureTracks(song).tracks;
  for (const events of [[], [event("0", "0", "-1")], [event("0", ".5", "2")], [event("NaN", "0", "0")],
    [event("1", "0", "0"), event("1.0", "0", "2")], Array(4097).fill(event("0", "0", "0"))]) {
    assert.throws(() => editNativeGestureTrack(song, pressure, {events}));
  }
  assert.throws(() => editNativeGestureTrack(song, gap, {events:[event("0", "0", "0")]}), /greater than/);
  for (const values of [["4.1", "1", "1"], ["1", "5", "1"], ["1", "1", "19"], ["1", "-1", "1"]]) {
    assert.throws(() => editNativeGestureTrack(song, tension, {events:[event("0", "0", ...values)]}));
  }
});

test("moving a consonant preserves geometry and timing resolution, including back-to-back moves", async () => {
  const song = await voice("dvtd-s1-ala-C3-vcv");
  const motion = nativeGestureTracks(song).tracks.find(track => track.id === "tract_move");
  assert.equal(editNativeGestureTrack(song, motion, motion), song);
  const retime = (start, end, back = ".723") => editNativeGestureTrack(song, motion,
    {events:[event(start, "0", end), event("0.628", "0", back)]});
  assert.equal(retime("0.42", "0.6", "0.723"), song.replace("tract_move 0.45 0.628", "tract_move 0.42 0.6"));
  assert.throws(() => retime(".45", ".63"), /overlapping/);
  assert.throws(() => retime(".45", ".45001"), /mechanics step/);
  assert.throws(() => retime(".45", ".6", "1.501"), /at most/);
  assert.throws(() => editNativeGestureTrack(song, motion, {events:[]}), /each original/);
});

test("fixed orifices expose only tap pressure and keep the rig's own clock", async () => {
  const rig = await voice("dvtd-s1-12-schoen-sh-rig-501mW-stevens");
  const {tracks, duration} = nativeGestureTracks(rig);
  assert.equal(duration, 3);
  assert.deepEqual(tracks.map(track => track.id), ["subglottal"]);
  assert.equal(tracks[0].voice.sampleRate, 26000);
  assert.equal(editNativeGestureTrack(rig, tracks[0], tracks[0]), rig);
});

test("the real pressure starter round-trips and edits only its selected command", () => {
  const schedule = nativeGestureTracks(reed);
  const track = schedule.tracks[0];
  assert.equal(track.kind, "pressure-pa");
  assert.ok(schedule.controlRate > 0);
  assert.ok(schedule.duration > 0);
  assert.equal(editNativeGestureTrack(reed, track, track), reed);
  const next = editNativeGestureTrack(reed, track, {initial: ["0"],
    events: [event("0", ".005", "1200"), event(".01", ".002", "0")]});
  assert.equal(next.slice(0, track.start), reed.slice(0, track.start));
  const decoded = nativeGestureTracks(next);
  assert.deepEqual(decoded.tracks[0].events, [
    event("0e0", "5e-3", "1.2e3"), event("1e-2", "2e-3", "0e0"),
  ]);
  assert.equal(decoded.duration, schedule.duration);
  assert.equal(decoded.controlRate, schedule.controlRate);
});

test("a flute embouchure edit preserves the complete independent pressure track", () => {
  const schedule = nativeGestureTracks(flue);
  assert.equal(schedule.duration, 0.5); // 24,000 audio frames, 48 kHz output, 96 kHz mechanics
  assert.equal(nativeGestureTracks(flue.replaceAll("\n", "\r\n")).duration, 0.5);
  assert.equal(nativeGestureTracks(flue.replace("clock 96000 48000", "clock 96000 0")).duration, null);
  const track = schedule.tracks.find(track => track.kind === "angle-rad");
  assert.ok(track);
  const next = editNativeGestureTrack(flue, track, {initial: ["-.1"], events: [event(".02", ".03", ".05")]});
  assert.equal(nativeGestureTracks(next).duration, schedule.duration);
  assert.equal(next.slice(0, track.start), flue.slice(0, track.start));
  assert.equal(nativeGestureTracks(next).tracks[0].original, schedule.tracks[0].original);
  assert.equal(nativeGestureTracks(next).tracks[1].events[0].values[0], "5e-2");
});

test("bow coordinates share each authored ramp, including native-legal interruptions", () => {
  const track = nativeGestureTracks(bow).tracks[0];
  assert.equal(track.fields.length, 3);
  const next = editNativeGestureTrack(bow, track, {initial: ["0", "0", ".2"],
    events: [event("0", ".03", "-.3", "2", ".2"), event(".005", ".02", ".25", "1", ".15")]});
  assert.deepEqual(nativeGestureTracks(next).tracks[0].events[1], event("5e-3", "2e-2", "2.5e-1", "1e0", "1.5e-1"));
  for (const values of [["0", "-1", ".2"], ["0", "1", "0"], ["0", "1", "1"]]) {
    assert.throws(() => editNativeGestureTrack(bow, track, {initial: values, events: []}));
  }
});

test("native value domains refuse nonfinite values, negative pressure and invalid fractions", () => {
  for (const [kind, target, initial, invalid] of [
    ["pressure-pa", "blowing-pressure", "0e0", ["-1", "", "NaN", "Infinity", "0x10"]],
    ["length-m", "rest-aperture", "1e-3", ["-1"]],
    ["tension-n", "string-tension\t0", "1e2", ["-1"]],
    ["fraction", "sustain", "0e0", ["-1", "1.01"]],
    ["multiplier", "pre-stress", "1e0", ["0", "-.1"]],
  ]) {
    const text = gesture(kind, target, initial);
    const track = nativeGestureTracks(text).tracks[0];
    for (const value of invalid) assert.throws(() => editNativeGestureTrack(text, track, {initial: [value], events: []}));
  }
});

test("times strictly increase and ramps are finite and nonnegative", () => {
  const text = gesture(), track = nativeGestureTracks(text).tracks[0];
  for (const events of [
    [event("-1", "0", "0")], [event("0", "-1", "0")], [event("0", "Infinity", "0")],
    [event("1", "0", "0"), event("1", "0", "0")], [event("1", "0", "0"), event("0", "0", "0")],
  ]) assert.throws(() => editNativeGestureTrack(text, track, {initial: ["0"], events}));
  assert.equal(nativeGestureTracks(editNativeGestureTrack(text, track, {initial: ["-0"], events: []})).tracks[0].initial[0], "-0e0");
});

test("discrete strike, fret and termination commands preserve their exact payload type", () => {
  for (const [kind, target, initial, values] of [
    ["strike", "hammer\t0", "0e0", ["1.5"]],
    ["fret", "fret\t0", "0\t0e0\t0e0\t0e0", ["1", ".1", ".002", "-.5"]],
    ["termination-swap", "termination-swap", "abc\t0e0", ["def", ".02"]],
  ]) {
    const text = gesture(kind, target, initial), track = nativeGestureTracks(text).tracks[0];
    assert.equal(track.stepOnly, true);
    assert.throws(() => editNativeGestureTrack(text, track, {initial: track.initial, events: [event("0", ".1", ...values)]}), /zero ramp/);
    const next = editNativeGestureTrack(text, track, {initial: track.initial, events: [event("0", "0", ...values)]});
    assert.equal(nativeGestureTracks(next).tracks[0].kind, kind);
  }
});

test("typed v2 parameter paths and dimensional declarations survive edits", () => {
  const target = "param\tpart:" + "a".repeat(64) + "\tblowing_pressure\t-1\t1\t-2\t0\t0\t0";
  const text = gesture("pressure-pa", target).replace("schedule-v1", "schedule-v2");
  const track = nativeGestureTracks(text).tracks[0];
  const next = editNativeGestureTrack(text, track, {initial: ["3000"], events: []});
  const decoded = nativeGestureTracks(next);
  assert.equal(decoded.version, 2);
  assert.equal(decoded.tracks[0].target, target);
  assert.ok(next.includes("initial\tpressure-pa\t3e3"));
});

test("all original physical records, CRLF and final-newline choices survive", () => {
  for (const text of [reed.replaceAll("\n", "\r\n"), reed.trimEnd()]) {
    const track = nativeGestureTracks(text).tracks[0];
    const next = editNativeGestureTrack(text, track, {initial: ["0"], events: []});
    assert.equal(next.slice(0, track.start), text.slice(0, track.start));
    assert.equal(next.endsWith("\n"), text.endsWith("\n"));
    if (text.includes("\r\n")) assert.ok(!next.replaceAll("\r\n", "").includes("\n"));
  }
});

test("editing an old track cannot overwrite an independently changed source", () => {
  const text = gesture(), track = nativeGestureTracks(text).tracks[0];
  assert.throws(() => editNativeGestureTrack(text.replace("pressure-pa\t0", "pressure-pa\t1"), track,
    {initial: ["100"], events: []}), /changed/);
});

test("malformed schedules fail by name and unsupported sources stay editable as text", () => {
  assert.equal(nativeGestureTracks("frankensim-material-strings-v1\n"), null);
  assert.throws(() => nativeGestureTracks(gesture().replace("events\t0", "events\t10000")), /exceed/);
  assert.throws(() => nativeGestureTracks(gesture().replace("control_rate_hz\t1000", "control_rate_hz\t0")), /control rate/);
  assert.throws(() => nativeGestureTracks(gesture().replace("initial\t", "initial  ")), /tab-separated/);
  assert.throws(() => nativeGestureTracks(gesture() + "unexpected\n"), /Unexpected/);
});
