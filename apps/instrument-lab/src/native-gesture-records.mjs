// Structured editing of native fs_scenario::gesture and voice performance records.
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

// VoiceDescription has independent linear point sequences, without an initial
// command or ramp durations. Their rows may be interleaved with other records.
function voiceGestureTracks(source, rows) {
  const records = rows.filter(row => !/^\s*(?:#|$)/.test(row.text))
    .map(row => ({...row, words:row.text.trim().split(/\s+/)}));
  const first = key => records.find(row => row.words[0] === key)?.words;
  const [, rate, samples, ratio] = first("audio") ?? [];
  if (![rate, samples, ratio].every(value => Number.isSafeInteger(Number(value)) && Number(value) > 0)) {
    throw new Error("Voice gestures need an audio rate, sample count and mechanics ratio.");
  }
  const pressure = records.find(row => row.words[0] === "subglottal");
  if (!pressure) throw new Error("Voice gestures need at least one subglottal pressure point.");
  const duration = Number(samples) / Number(rate), mechanics = Number(rate) * Number(ratio);
  const tracks = [];
  function add(id, target, fields, sampleRate = Number(rate)) {
    const moves = id === "tract_move";
    const points = records.filter(row => row.words[0] === id);
    if (points.length > (moves ? 64 : 4096)) throw new Error("Too many " + id + " rows.");
    const events = points.map(({words}) => {
      if (words.length !== (moves ? 5 : fields.length + 2)) throw new Error("Incomplete or extra fields in " + id + " row.");
      // The measured destination and the native shape count stay on the original row.
      return {time:words[1], transition:"0", values:words.slice(2, 2 + fields.length)};
    });
    // Match voice_instrument_description.py when adding a missing fold schedule
    // so a CLI and a browser edit of the same lowered card have identical bytes.
    const insertion = records.find(row => row.words[0] === "termination"
      || (id === "rest_gap" && row.words[0] === "fold_tension"));
    const start = points[0]?.start ?? insertion?.start ?? pressure.start;
    const end = points.at(-1)?.end ?? start;
    tracks.push({id, target, kind:id, fields, initial:[], events, stepOnly:false, start, end,
      original:source.slice(start, end), header:id, voice:{source, points, sampleRate, moves}});
  }
  const fixed = first("glottal_orifice");
  add("subglottal", first("subglottal_tube") ? "Rig tap pressure" : first("subglottal_airway") ? "Lung pressure" : "Breath pressure",
    FIELDS["pressure-pa"], mechanics);
  const fold = first("fold");
  if (!fixed && fold?.[1] === "two_mass") {
    add("rest_gap", "Fold opening at rest (default " + fold[8] + " m)",
      [{label:"Whole gap (m)", minimum:0, exclusiveMinimum:true}]);
  }
  const modulation = first("tension_modulation"), flutter = first("tension_flutter");
  if (!fixed && (first("fold_tension") || modulation || flutter)) {
    const amplitude = Number(modulation?.[2] ?? 0);
    const deviation = Math.max(Number(flutter?.[4] ?? 0), Number(first("tension_flutter_second")?.[4] ?? 0));
    add("fold_tension", "Fold tension", [
      {label:"Stiffness scale", minimum:0.25, maximum:4},
      {label:"Vibrato scale", minimum:modulation ? 0 : 1, maximum:!modulation ? 1 : amplitude ? 0.5 / amplitude : undefined},
      {label:"Flutter scale", minimum:flutter ? 0 : 1, maximum:!flutter ? 1 : deviation ? 0.1 / deviation : undefined},
    ]);
  }
  if (first("tract_move")) {
    add("tract_move", "Vocal tract timing", [{label:"End (s)", minimum:0, maximum:duration}], mechanics);
  }
  return {version:1, controlRate:Number(rate), duration, tracks};
}

function editVoicePoints(source, track, events) {
  if (track.id === "subglottal" && !events.length) throw new Error("Keep at least one pressure point.");
  if (events.length > 4096) throw new Error("A voice gesture can have at most 4096 points.");
  const {points, moves, sampleRate} = track.voice;
  if (moves && events.length !== points.length) throw new Error("Keep each original tract move.");
  let last = -1, cursor = 0;
  const parts = [];
  const newline = source.includes("\r\n") ? "\r\n" : "\n";
  for (let i = 0; i < Math.max(events.length, points.length); i++) {
    const point = points[i], event = events[i];
    if (point) {
      parts.push(source.slice(cursor, point.start));
      cursor = point.end;
    } else if (i === 0) {
      // The first new point has no row to replace.
      parts.push(source.slice(0, track.start));
      cursor = track.start;
    }
    if (!event) continue;
    const time = Number(nativeNumber(event.time, (moves ? "Move " : "Point ") + (i + 1) + " time", nonnegative));
    if (Number(event.transition) !== 0) throw new Error("Voice points have no ramp duration.");
    encodeValues(track, event.values);
    const words = [track.id, event.time, ...event.values].map(value => String(value).trim());
    if (moves) {
      const end = Number(event.values[0]);
      if (time < last || end <= time) throw new Error("Tract moves must run forward without overlapping.");
      if (Math.round(end * sampleRate) - Math.round(time * sampleRate) < Number(point.words[4])) {
        throw new Error("Allow at least one mechanics step per tract shape.");
      }
      words.push(point.words[3], point.words[4]);
      last = end;
    } else {
      if (time <= last) throw new Error("Point times must strictly increase.");
      last = time;
    }
    if (point) {
      // Keep whitespace, numeric spelling, and every unrelated byte intact.
      let at = 0;
      parts.push(source.slice(point.start, point.end).replace(/\S+/g, () => words[at++]));
    } else {
      if (cursor === source.length && !source.endsWith("\n")) parts.push(newline, words.join(" "));
      else parts.push(words.join(" "), newline);
    }
  }
  return parts.join("") + source.slice(cursor);
}

/** Read existing tracks, preserving their addresses, ordering and source spans. */
export function nativeGestureTracks(source) {
  const rows = Array.from(source.matchAll(/[^\n]*(?:\n|$)/g)).filter(match => match[0].length).map(match => ({
    text: match[0].replace(/\r?\n$/, ""), start: match.index, end: match.index + match[0].length,
  }));
  if (rows.find(row => !/^\s*(?:#|$)/.test(row.text))?.text.trim() === "frankensim-voice-performance-v1") {
    return voiceGestureTracks(source, rows);
  }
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
  const body = source.slice(0, rows[schema].start);
  const audio = body.match(/^audio[ \t]+(\d+)[ \t]+(\d+)(?:[ \t].*)?\r?$/m);
  let duration = audio && Number(audio[1]) > 0 ? Number(audio[2]) / Number(audio[1]) : null;
  if (rows[0].text === "frankensim-flue-performance-v1") {
    // The first clock is the mechanical rate. Output counts audio frames, including the tail.
    const rate = Number(body.match(/^clock[ \t]+\d+[ \t]+(\d+)[ \t]*\r?$/m)?.[1]);
    const frames = Number(body.match(/^output[ \t]+(\d+)[ \t]+/m)?.[1]);
    duration = Number.isSafeInteger(rate) && rate > 0 && Number.isSafeInteger(frames) && frames > 0
      ? frames / rate : null;
  }
  return {version, controlRate, duration, tracks};
}

/** Replace one original track, retaining all other source text byte for byte. */
export function editNativeGestureTrack(source, track, values) {
  if (track.voice ? source !== track.voice.source : source.slice(track.start, track.end) !== track.original) {
    throw new Error("This gesture changed in the source. Discard the pending edits and select it again.");
  }
  if (track.voice) return editVoicePoints(source, track, values.events);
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
