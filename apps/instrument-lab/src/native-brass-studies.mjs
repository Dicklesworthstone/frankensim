// The steady, original-clock subset of lower_lip_performance.py. Keep the
// authored decimal tokens and the entire bore, player and gas description.
export function brassStudyStarters(family, table, readHead) {
  const directory = "data/instruments/descriptions/" + family;
  const instrument = family[0].toUpperCase() + family.slice(1);
  const [schema, header, ...rows] = table.trimEnd().split(/\r?\n/);
  if (schema !== "frankensim.lip-description.v1" || !header.startsWith("key\tvalue\t"))
    throw new Error("Unsupported brass description for " + family);
  const entries = rows.map(row => row.split("\t", 2));
  const values = new Map(entries);
  function need(key) {
    const value = values.get(key);
    if (!value || value === "UNKNOWN") throw new Error("Missing " + family + " " + key);
    return value;
  }
  const rate = Number(need("audio.rate_hz"));
  const frames = rate * Number(need("audio.duration_s"));
  if (!Number.isSafeInteger(rate) || rate <= 0 || !Number.isSafeInteger(frames) || frames <= 0)
    throw new Error("Invalid audio clock for " + family);
  const control = need("gesture.control_rate_hz");
  const pattern = values.get("output.file_pattern") ?? need("output.prefix") + "." + need("player.level") + ".{note}.performance";

  return entries.flatMap(([key, value], index) => {
    if (!key.startsWith("note.")) return [];
    const note = key.slice(5);
    const fields = value.trim().split(/\s+/);
    if (fields.length !== 7 && fields.length !== 8) throw new Error("Invalid brass gesture for " + note);
    const [headKey, stress, attack, sustain, exponent, rise, hold, override = "-"] = fields;
    const ramp = override === "-" ? need("gesture.sustain_ramp_s") : override;
    const headPath = need(headKey);
    const numeric = [stress, attack, sustain, rise, hold, ramp, control];
    if (exponent !== "-") numeric.push(exponent);
    if (numeric.some(token => !Number.isFinite(Number(token)))) throw new Error("Invalid brass control for " + note);
    const fingering = note.replace(/^hold-/, "").replace(/(^|-)t[\d.e+-]+$/, "")
      .replace(/^hand-/, "cupped hand · ").replace("v2-", "valve 2 · ");
    const label = [instrument, fingering, "×" + Number(stress)].filter(Boolean).join(" · ");
    return [{
      name: directory + "/" + pattern.replace("{note}", note),
      canonicalPath: directory + "/description.tsv#L" + (index + 3),
      group: instrument + " · steady controls",
      label,
      renderer: "lip",
      decimate: false,
      async source() {
        const head = (await readHead(headPath)).replace(/\r\n?/g, "\n");
        if (!head.trim()) throw new Error("Empty brass head " + headPath);
        return "frankensim-lip-performance-v1\naudio " + rate + " " + frames + "\n"
          + head + (head.endsWith("\n") ? "" : "\n")
          + (exponent === "-" ? "" : "lip_area_exponent " + exponent + "\n")
          + "schedule\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t" + control + "\n"
          + "tracks\t2\ntrack\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t2\n"
          + "event\t0e0\t" + rise + "\tpressure-pa\t" + attack + "\n"
          + "event\t" + hold + "\t" + ramp + "\tpressure-pa\t" + sustain + "\n"
          + "track\tlip\tpre-stress\ninitial\tmultiplier\t" + stress + "\nevents\t0\n";
      },
      intro: label + " lip pre-stress. Blowing pressure rises to " + Number(attack) + " Pa and settles at "
        + Number(sustain) + " Pa. These are authored controls. The lip and bore determine the sounding pitch.",
      help: "In Player gestures, edit blow for pressure or lip for pre-stress. The original bore, gas and "
        + rate + " Hz audio clock stay in the source. " + need("lip.model"),
    }];
  });
}
