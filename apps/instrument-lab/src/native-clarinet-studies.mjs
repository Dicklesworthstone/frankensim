import {editNativeGestureTrack, nativeGestureTracks} from "./native-gesture-records.mjs";

// The index and each performance come from the same Buffet Prestige specimen.
// Select the authored card: its excitation and hole-loss laws can vary by note.
export const CLARINET_STUDY_DIRECTORY = "data/instruments/descriptions/clarinet/performances";

// The paired D3 phrases use one continuous performance each. Only the first
// pressure cycle changes within a pair. Tongue contact is never retriggered.
export function clarinetTransitionStarters(readFile) {
  const canonicalPath = CLARINET_STUDY_DIRECTORY + "/BbClar.mf.D3.performance";
  return [1, 2.5].flatMap(entry => [true, false].map(prior => ({
    name: "clarinet-pressure" + (entry === 1 ? "" : "-long") + (prior ? "" : "-rest") + ".performance",
    canonicalPath, renderer:"wind", decimate:false, group:"B♭ clarinet · D3 re-entry",
    label: `${entry} s · ${prior ? "A · after a breath" : "B · after rest"}`,
    intro: `Concert D3 at ${entry} s. ${prior ? "An earlier breath releases from 0.900 to 0.960 s." : "Blowing pressure stays at zero until entry."} The reed and bore run continuously from time zero.`,
    help: `Render A and keep it. Render B for the same entry time. Set shared time to ${entry} s and measure the next 150 ms by band. The same pressure ramp follows both histories. Any retained grid delay remains in the WAV. Rest leaves the solver running.`,
    source: async () => {
      const card = await readFile(canonicalPath);
      const schedule = nativeGestureTracks(card);
      const blow = schedule?.tracks[0];
      if (schedule?.tracks.length !== 1 || schedule.controlRate !== 48000
          || blow?.target !== "blowing-pressure" || blow.kind !== "pressure-pa"
          || blow.events.length !== 2 || Number(blow.initial[0]) !== 0 || Number(blow.events[1].values[0]) !== 0
          || Number(blow.events[0].time) !== 0.115 || Number(blow.events[1].transition) !== 0.06
          || !/^audio 48000 127200 20\r?$/m.test(card) || !/^compile_limits 600000 8192\r?$/m.test(card))
        throw new Error("The D3 source no longer matches the paired pressure study.");
      const [rise, fall] = blow.events;
      const events = prior ? [rise, {...fall, time:"0.9"}] : [];
      events.push({...rise, time:String(entry)}, {...fall, time:String(entry + 1.45)});
      // Keep the original tail and the paired study's shared compile budget.
      return editNativeGestureTrack(card, blow, {initial:blow.initial, events})
        .replace(/^audio 48000 127200 20/m, `audio 48000 ${127200 + (entry - 1) * 48000} 20`)
        .replace(/^compile_limits 600000 8192/m, "compile_limits 1200000 16384");
    },
  })));
}

export function clarinetStudyStarters(index, readFile) {
  const [header, ...rows] = index.trimEnd().split(/\r?\n/).map(line => line.split("\t"));
  const columns = Object.fromEntries(header.map((name, i) => [name, i]));
  const required = ["written", "concert", "register", "open_holes", "file"];
  if (required.some(name => columns[name] === undefined)) throw new Error("Missing clarinet fingering index column");

  return rows.map(row => {
    const written = row[columns.written];
    const concert = row[columns.concert];
    const register = row[columns.register];
    const holes = row[columns.open_holes];
    const file = row[columns.file];
    const name = CLARINET_STUDY_DIRECTORY + "/" + file;
    return {
      name,
      label: "Written " + written + " · concert " + concert + " · " + register + " register",
      renderer: "wind",
      source: () => readFile(name),
      decimate: false,
      intro: "Buffet Prestige B♭ clarinet, written " + written + " (concert " + concert + "), " + register
        + " register. " + (holes === "-" ? "All measured tone holes are closed." : "Open tone-hole IDs: " + holes.split(",").join(", ") + "."),
      help: "Each fingering loads its complete original performance, including its bore, reed, slit, tone-hole records and blowing gesture. The reference pitch names identify the fingering; the native reed and bore determine the sounding pitch. The built-in woodwind breath pack supplies the inlet gas. Edit the ambient record to compare atmospheres.",
    };
  });
}
