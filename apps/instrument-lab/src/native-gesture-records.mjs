// Structured editing of the native fs_scenario::gesture wire format.
// Values remain commands in SI units. The native renderer owns sampling,
// physical admission and each performer's limits and supported targets.
const numberPattern = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const nonnegative = {minimum: 0};
const FIELDS = {
  "length-m": [{label: "Length (m)", ...nonnegative}],
  fraction: [{label: "Fraction", minimum: 0, maximum: 1}],
  multiplier: [{label: "Multiplier", minimum: 0, exclusiveMinimum: true}],
  "tension-n": [{label: "Tension (N)", ...nonnegative}],
  "force-n": [{label: "Force (N)"}],
  "pressure-pa": [{label: "Pressure (Pa)", ...nonnegative}],
  "velocity-m-s": [{label: "Velocity (m/s)"}],
  "angle-rad": [{label: "Angle (rad)"}],
  bow: [{label: "Bow velocity (m/s)"}, {label: "Normal force (N)", ...nonnegative},
    {label: "Station fraction", minimum: 0, maximum: 1, exclusiveMinimum: true, exclusiveMaximum: true}],
  fret: [{label: "Engaged", choices: ["0", "1"]}, {label: "Position (m)"},
    {label: "Obstacle height (m)"}, {label: "Velocity (m/s)"}],
  strike: [{label: "Strike velocity (m/s)"}],
  "termination-swap": [{label: "Termination digest", text: true}, {label: "Fade (s)", ...nonnegative}],
};
const eventKinds = new Set(["fret", "strike", "termination-swap"]);

function nativeNumber(value, label, limits = {}) {
  const text = String(value).trim();
  const number = Number(text);
  if (!numberPattern.test(text) || !Number.isFinite(number)) throw new Error(label + " must be a finite number.");
  if (limits.minimum !== undefined && (limits.exclusiveMinimum ? number <= limits.minimum : number < limits.minimum)) {
    throw new Error(label + " must be " + (limits.exclusiveMinimum ? "greater than " : "at least ") + limits.minimum + ".");
  }
  if (limits.maximum !== undefined && (limits.exclusiveMaximum ? number >= limits.maximum : number > limits.maximum)) {
    throw new Error(label + " must be " + (limits.exclusiveMaximum ? "less than " : "at most ") + limits.maximum + ".");
  }
  // Rust's {:e} uses the shortest significand and an exponent without a plus
  // sign or padded zeroes. Preserve negative zero as the native encoder does.
  return Object.is(number, -0) ? "-0e0" : number.toExponential().replace("e+", "e");
}

function encodeValues(track, values) {
  if (values.length !== track.fields.length) throw new Error("The track needs every declared value.");
  return values.map((value, i) => {
    const field = track.fields[i];
    const text = String(value).trim();
    if (field.choices) {
      if (!field.choices.includes(text)) throw new Error(field.label + " must be 0 or 1.");
      return text;
    }
    if (field.text) {
      if (!text || /\s/.test(text)) throw new Error(field.label + " must be a nonempty token.");
      return text;
    }
    return nativeNumber(text, field.label, field);
  });
}

/** Read existing tracks, preserving their addresses, ordering and source spans. */
export function nativeGestureTracks(source) {
  const rows = Array.from(source.matchAll(/[^\n]*(?:\n|$)/g)).filter(match => match[0].length).map(match => ({
    text: match[0].replace(/\r?\n$/, ""), start: match.index, end: match.index + match[0].length,
  }));
  const schema = rows.findIndex(row => /^frankensim-gesture-schedule-v[12]$/.test(row.text));
  if (schema < 0) return null;
  const version = Number(rows[schema].text.at(-1));
  let at = schema + 1;
  const read = (key, length) => {
    const row = rows[at++];
    const fields = row?.text.split("\t") ?? [];
    if (fields[0] !== key || (length !== undefined && fields.length !== length)) {
      throw new Error("Gesture line " + at + " needs a tab-separated " + key + " record.");
    }
    return fields;
  };
  const count = key => {
    const value = read(key, 2)[1];
    if (!/^\+?\d+$/.test(value) || !Number.isSafeInteger(Number(value))) throw new Error("Invalid " + key + " count.");
    return Number(value);
  };
  const controlRate = count("control_rate_hz");
  if (controlRate < 1 || controlRate > 4294967295) throw new Error("The native control rate must fit a positive u32.");
  const trackCount = count("tracks");
  if (trackCount > Math.floor((rows.length - at) / 3)) throw new Error("The declared tracks exceed the schedule source.");
  const tracks = [];
  for (let i = 0; i < trackCount; i++) {
    const start = rows[at].start;
    const header = read("track");
    if (!header[1]?.trim() || !header[2]) throw new Error("A gesture track needs its original ID and target.");
    const initial = read("initial");
    const kind = initial[1];
    const fields = FIELDS[kind];
    if (!fields || initial.length !== fields.length + 2) throw new Error("Unsupported gesture value fields for " + header[1] + ".");
    const eventCount = count("events");
    if (eventCount > rows.length - at) throw new Error("The declared events exceed the schedule source.");
    const events = [];
    for (let j = 0; j < eventCount; j++) {
      const event = read("event", fields.length + 4);
      if (event[3] !== kind) throw new Error("Gesture " + header[1] + " changes value type.");
      events.push({time: event[1], transition: event[2], values: event.slice(4)});
    }
    const end = rows[at - 1].end;
    tracks.push({id: header[1], target: header.slice(2).join("\t"), kind, fields,
      stepOnly: eventKinds.has(kind), initial: initial.slice(2), events, start, end,
      original: source.slice(start, end), header: rows[at - eventCount - 3].text});
  }
  if (rows.slice(at).some(row => row.text)) throw new Error("Unexpected records after the gesture schedule.");
  const audio = source.slice(0, rows[schema].start).match(/^audio[ \t]+(\d+)[ \t]+(\d+)(?:[ \t].*)?\r?$/m);
  const duration = audio && Number(audio[1]) > 0 ? Number(audio[2]) / Number(audio[1]) : null;
  return {version, controlRate, duration, tracks};
}

/** Replace one original track, retaining all other source text byte for byte. */
export function editNativeGestureTrack(source, track, values) {
  if (source.slice(track.start, track.end) !== track.original) {
    throw new Error("This gesture changed in the source. Discard the pending edits and select it again.");
  }
  const initial = encodeValues(track, values.initial);
  let lastTime = -1;
  const events = values.events.map((event, i) => {
    const time = nativeNumber(event.time, "Event " + (i + 1) + " start time", nonnegative);
    const transition = nativeNumber(event.transition, "Event " + (i + 1) + " ramp duration", nonnegative);
    if (Number(time) <= lastTime) throw new Error("Event start times must strictly increase.");
    lastTime = Number(time);
    if (track.stepOnly && Number(transition) !== 0) throw new Error("Discrete gestures require a zero ramp duration.");
    return ["event", time, transition, track.kind, ...encodeValues(track, event.values)].join("\t");
  });
  // Emit the selected block in the strict native spelling. Other tracks,
  // physical cards, control clock, CRLF bytes and final-newline choice survive.
  const newline = track.original.includes("\r\n") ? "\r\n" : "\n";
  const suffix = track.original.endsWith("\n") ? newline : "";
  const replacement = [track.header, ["initial", track.kind, ...initial].join("\t"),
    "events\t" + events.length, ...events].join(newline) + suffix;
  return source.slice(0, track.start) + replacement + source.slice(track.end);
}
