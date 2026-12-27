// The flying engine beside published measurements: the rows of `flyer_comparisons()` (crates/fs-flyer-wasm,
// src/comparison.rs) and how they read. scripts/comparisons.mjs writes them to comparisons.json, which the page shows,
// and to the table in the README.

/** One quantity as the engine reports it. */
export interface Comparison {
  /** The part of the aircraft or of the flight. */
  part: string;
  quantity: string;
  /** Empty for a coefficient. */
  unit: string;
  reference: number;
  /** `measured`: nothing in the engine was set from it. `fitted`: a number in the engine was. `calculated`: from somebody else's model. */
  kind: "measured" | "fitted" | "calculated";
  source: string;
  /** The engine's value; null when the engine has none, as the speed at the end of the rail of a launch that stays on it. */
  ours: number | null;
  /** The greatest difference the engine's tests allow, as a share of the reference; null for a row that is only reported. */
  limit: number | null;
  remark: string;
}

/** Three significant digits, and no exponent. */
export const inShort = (value: number): string => {
  const digits = Math.max(0, 2 - Math.floor(Math.log10(Math.abs(value))));
  return value === 0 ? "0" : value.toFixed(Math.min(digits, 6));
};

/** The engine's value less the reference, as a share of it: `+6 %`, `−0.5 %`. */
export function difference(row: Comparison): string {
  if (row.ours === null) return "none";
  const percent = 100 * (row.ours / row.reference - 1);
  const text = Math.abs(percent).toFixed(Math.abs(percent) < 9.95 ? 1 : 0);
  return `${/^0(\.0)?$/.test(text) ? "" : percent < 0 ? "−" : "+"}${text} %`;
}

/** What a row's reference is, where that changes how to read the difference. */
export const kindNote = (row: Comparison): string =>
  row.kind === "fitted" ? "Fitted: the engine was set to meet it." : row.kind === "calculated" ? "Calculated by others, not measured." : "";

/** The rows in their order, by part. */
export function byPart(rows: readonly Comparison[]): [string, Comparison[]][] {
  const parts = new Map<string, Comparison[]>();
  for (const row of rows) parts.set(row.part, [...(parts.get(row.part) ?? []), row]);
  return [...parts];
}

/** The table of the README. */
export function markdown(rows: readonly Comparison[]): string {
  const sources = [...new Set(rows.map((r) => r.source))];
  const lines = ["| Quantity | Published | Engine | Difference | Held to | Source | Remark |", "|---|---|---|---|---|---|---|"];
  for (const r of rows) {
    const unit = r.unit === "" ? "" : ` ${r.unit}`;
    const remark = [kindNote(r), r.remark].filter((t) => t !== "").join(" ");
    lines.push(
      `| ${r.quantity} | ${inShort(r.reference)}${unit} | ${r.ours === null ? "none" : `${inShort(r.ours)}${unit}`} | ${difference(r)} | ${
        r.limit === null ? "—" : `${Number((100 * r.limit).toFixed(1))} %`
      } | ${sources.indexOf(r.source) + 1} | ${remark} |`,
    );
  }
  return [...lines, "", ...sources.map((s, i) => `${i + 1}. ${s}`)].join("\n");
}
