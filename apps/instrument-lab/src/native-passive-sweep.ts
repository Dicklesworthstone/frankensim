/** The uniform dry-air output of music_render instrument --impedance. */
interface Sweep {
  schema: string;
  scope: string;
  description_id: string;
  specimen_dir: string;
  fingering_chart: string;
  fingering_source_id: string | null;
  fingering: string;
  written: string;
  concert: string;
  register: string;
  open_holes: string;
  described_holes: boolean;
  hole_lengths: string;
  open_hole_interaction: {law: string; epsilon: number; piston: boolean} | null;
  gas: string;
  temperature_k: number;
  static_pa: number;
  loss: string;
  termination: string;
  subdivisions: number;
  segments: number;
  tone_holes: number;
  columns: string[];
  samples: [number, number, number][];
  peak_indices: number[];
  independent_fallback_indices: number[];
}

export function readPassiveSweep(text: string, charts: ReadonlyMap<string, {rows:string; scope:string}>) {
  const s: Sweep = JSON.parse(text);
  if (s?.schema !== "frankensim.passive-impedance.v1" || s.scope !== "passive bore only, no played pitch"
      || JSON.stringify(s.columns) !== '["hz","real_pa_s_m3","imag_pa_s_m3"]') {
    throw new Error("Choose a passive impedance v1 JSON file from music_render instrument --impedance.");
  }
  const tmmi = s.open_hole_interaction;
  if (s.gas !== "dry_air_ussa1976" || s.loss !== "Bessel" || s.termination !== "FlangedOpen"
      || ![s.temperature_k, s.static_pa].every(v => Number.isFinite(v) && v > 0)
      || !Number.isInteger(s.subdivisions) || s.subdivisions < 1 || s.subdivisions > 16
      || !Number.isInteger(s.segments) || s.segments < 1 || !Number.isInteger(s.tone_holes) || s.tone_holes < 0
      || typeof s.described_holes !== "boolean" || !["engine","lefebvre-scavone-2012"].includes(s.hole_lengths)
      || (!s.described_holes && (s.hole_lengths !== "engine" || tmmi !== null))
      || (tmmi !== null && (tmmi?.law !== "tmmi" || !Number.isFinite(tmmi.epsilon) || typeof tmmi.piston !== "boolean"))) {
    throw new Error("Missing or unsupported air, bore or hole settings.");
  }
  const row = [s.fingering, s.written, s.concert, s.register, s.open_holes];
  if (![...row, s.description_id, s.specimen_dir, s.fingering_chart, s.fingering_source_id === null ? "-" : s.fingering_source_id]
      .every(v => typeof v === "string" && v.trim() && !/[\r\n\t]/.test(v))
      || !/^(-|[+-]?\d+(,[+-]?\d+)*)$/.test(s.open_holes)) throw new Error("Invalid specimen or fingering.");
  const holes = s.open_holes === "-" ? [] : s.open_holes.split(",").map(Number);
  if (!holes.every(Number.isSafeInteger) || new Set(holes).size !== holes.length || holes.length > s.tone_holes) {
    throw new Error("Invalid open holes.");
  }
  const chart = charts.get(s.fingering_chart);
  // Inline description fingerings have no chart source. Keep these explicitly unverified.
  if (chart && s.fingering_chart !== s.specimen_dir + "/fingerings.tsv") throw new Error("Chart belongs to another specimen.");
  const entry = chart?.rows.split(/\r?\n/).find(line => line.startsWith(s.fingering + "\t"));
  const checked = entry !== undefined;
  if (chart && (checked || s.fingering_source_id !== null)
      && !entry?.startsWith([...row, s.fingering_source_id, ""].join("\t"))) {
    throw new Error("Fingering, concert label, register, open holes or source disagrees with the bundled chart.");
  }

  const rows = s.samples;
  if (!Array.isArray(rows) || rows.length < 3 || rows.length > 8193) throw new Error("Expected 3 to 8193 samples.");
  const modulus = rows.map((r, i) => {
    if (!Array.isArray(r) || r.length !== 3 || !r.every(Number.isFinite) || r[0] <= (i ? rows[i-1]![0] : 0)) {
      throw new Error("Expected increasing positive frequencies and finite complex impedance.");
    }
    return Math.hypot(r[1], r[2]);
  });
  const hz = rows.map(r => r[0]);
  const last = hz.at(-1)!;
  if (!Number.isFinite(last * rows.length * 2 * Math.PI)
      || last - hz[0]! < Math.max(1e-12, last * 1e-12) || !modulus.every(Number.isFinite)) {
    throw new Error("The sweep range cannot be plotted.");
  }
  const peaks = modulus.flatMap((v, i) => i > 0 && i < rows.length - 1
    && v > modulus[i-1]! && v > modulus[i+1]! ? [i] : []);
  if (JSON.stringify(peaks) !== JSON.stringify(s.peak_indices)) throw new Error("Peak indices disagree with the sweep.");
  const fallback = s.independent_fallback_indices;
  if (!Array.isArray(fallback) || fallback.some((i, j) => !Number.isInteger(i) || i < 0 || i >= rows.length
      || (j > 0 && i <= fallback[j-1]!))) throw new Error("Invalid hole fallback indices.");
  return {...s, chartScope:checked ? chart?.scope : undefined, holes, hz, magnitude:modulus.map(z => z / 1e6)};
}

export type PassiveSweep = ReturnType<typeof readPassiveSweep>;

export const BUFFET_CHART = "data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016/fingerings.tsv";

// Scalar only, data/instruments/ledger.tsv, unsw-dickens-france-smith-wolfe-clarinet-impedance.
// Locate a sampled frequency, never pick or fit a model resonance by its distance from the measurement.
export function clarinetReference(s: PassiveSweep) {
  if (!s.chartScope || s.fingering_chart !== BUFFET_CHART || s.fingering !== "e3"
      || s.written !== "E3" || s.concert !== "D3" || s.open_holes !== "-") return;
  const hz = 150.7;
  const nearest = hz < s.hz[0]! || hz > s.hz.at(-1)! ? null : s.hz.reduce((best, f, i) =>
    Math.abs(f - hz) < Math.abs(s.hz[best]! - hz) ? i : best, 0);
  return {hz, nearest};
}

export function comparePassiveSweeps(a: PassiveSweep, b: PassiveSweep): string {
  if (a.hz.length !== b.hz.length || a.hz.some((v, i) => v !== b.hz[i])) {
    throw new Error("Use the same frequency grid for both sweeps.");
  }
  const x = a.open_hole_interaction, y = b.open_hole_interaction;
  if (a.temperature_k !== b.temperature_k || a.static_pa !== b.static_pa || a.subdivisions !== b.subdivisions
      || a.described_holes !== b.described_holes || a.hole_lengths !== b.hole_lengths
      || x?.epsilon !== y?.epsilon || x?.piston !== y?.piston) {
    throw new Error("Match air state, subdivisions and hole model before comparing sweeps.");
  }
  if (a.specimen_dir !== b.specimen_dir && (a.concert !== b.concert || a.register !== b.register)) {
    throw new Error("Match concert pitch and register when comparing different bodies.");
  }
  if (a.specimen_dir !== b.specimen_dir || a.fingering_chart !== b.fingering_chart) {
    return "uses different bodies or charts. Hole numbers may refer to different locations.";
  }
  if (a.description_id !== b.description_id || a.segments !== b.segments || a.tone_holes !== b.tone_holes) {
    return "changes the bore description or modelled segments";
  }
  const opened = b.holes.filter(h => !a.holes.includes(h));
  const closed = a.holes.filter(h => !b.holes.includes(h));
  return [opened.length && `opens hole${opened.length > 1 ? "s" : ""} ${opened.join(", ")}`,
    closed.length && `closes hole${closed.length > 1 ? "s" : ""} ${closed.join(", ")}`]
    .filter(Boolean).join(" · ") || "same open holes";
}
