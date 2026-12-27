// Runs the page's engine against published measurements and prints one line for each quantity.
//
//   node scripts/comparisons.mjs [--engine=src/wasm-pkg] [--log] [--write]
//
// --write stores the table the page shows, src/missions/comparisons.json, and the one in README.md.
// --log prints the rows as JSON lines with the engine's version, for a record. The same engine gives the same files.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { engineVersion } from "../src/kernel/protocol.ts";
import { difference, inShort, markdown } from "../src/missions/comparisons.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const options = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const engine = resolve(options.engine ?? resolve(root, "src/wasm-pkg"));
const pkg = await import(pathToFileURL(resolve(engine, "fs_flyer_wasm.js")).href);
const bytes = readFileSync(resolve(engine, "fs_flyer_wasm_bg.wasm"));
pkg.initSync({ module: bytes });
const version = engineVersion(bytes);
const rows = JSON.parse(pkg.flyer_comparisons());

for (const row of rows) {
  if ("log" in options) console.log(JSON.stringify({ engine: version, ...row }));
  else console.log(`${row.part}: ${row.quantity}: ${inShort(row.reference)} ${row.unit} (${row.kind}), engine ${row.ours === null ? "none" : inShort(row.ours)}, ${difference(row)}`);
}
const missed = rows.filter((r) => r.limit !== null && !(Math.abs(r.ours / r.reference - 1) <= r.limit));
for (const row of missed) console.log(`OUTSIDE ITS LIMIT: ${row.quantity}`);
process.exitCode = missed.length === 0 ? 0 : 1;

if ("write" in options) {
  writeFileSync(resolve(root, "src/missions/comparisons.json"), `${JSON.stringify({ engine: version, rows }, null, 1)}\n`);
  const readme = resolve(root, "README.md");
  const text = readFileSync(readme, "utf8");
  const [open, close] = ["<!-- comparisons: written by npm run comparisons -- --write -->\n", "\n<!-- /comparisons -->"];
  const from = text.indexOf(open);
  const to = text.indexOf(close);
  if (from < 0 || to < from) throw new Error("README.md has no place marked for the table");
  writeFileSync(readme, `${text.slice(0, from + open.length)}\nEngine ${version}.\n\n${markdown(rows)}\n${text.slice(to)}`);
  console.log(`Wrote ${rows.length} rows for engine ${version}.`);
}
