// The index and each performance come from the same Buffet Prestige specimen.
// Select the authored card: its excitation and hole-loss laws can vary by note.
export const CLARINET_STUDY_DIRECTORY = "data/instruments/descriptions/clarinet/performances";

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
