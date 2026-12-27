// The table of the engine beside published measurements: how a row reads, and that the page, the README and the
// installed engine say the same.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { COMPARISONS_HTML } from "../src/hud.ts";
import { engineVersion } from "../src/kernel/protocol.ts";
import { browserEngine } from "./flyerTestEngine.ts";
import { byPart, type Comparison, difference, inShort, kindNote, markdown } from "../src/missions/comparisons.ts";
import stored from "../src/missions/comparisons.json" with { type: "json" };

const rows = stored.rows as Comparison[];
const row = (change: Partial<Comparison>): Comparison => ({
  part: "Wings", quantity: "Lift", unit: "", reference: 0.5, kind: "measured", source: "A tunnel", ours: 0.53, limit: 0.08, remark: "", ...change,
});

test("a row reads in three digits, with its difference and what its reference is", () => {
  assert.deepEqual([0, 0.066212, 1.225, 13.858, 285.63, 348.9].map(inShort), ["0", "0.0662", "1.23", "13.9", "286", "349"]);
  assert.equal(difference(row({})), "+6.0 %");
  assert.equal(difference(row({ ours: 0.4 })), "−20 %");
  assert.equal(difference(row({ ours: 0.5 })), "0.0 %");
  assert.equal(difference(row({ ours: null })), "none", "a launch that never leaves the rail has no speed at its end");
  assert.equal(kindNote(row({})), "");
  assert.match(kindNote(row({ kind: "fitted" })), /set to meet it/);
  assert.match(kindNote(row({ kind: "calculated" })), /not measured/);
});

test("rows stay with their part, and the README's table names every source once", () => {
  const two = [row({}), row({ part: "Propellers", source: "A stand", unit: "N", limit: null }), row({ quantity: "Drag", kind: "fitted" })];
  assert.deepEqual(byPart(two).map(([part, of]) => [part, of.length]), [["Wings", 2], ["Propellers", 1]]);
  const text = markdown(two);
  assert.match(text, /\| Lift \| 0\.500 \| 0\.530 \| \+6\.0 % \| 8 % \| 1 \|  \|/);
  assert.match(text, /\| Lift \| 0\.500 N \| 0\.530 N \| \+6\.0 % \| — \| 2 \|/);
  assert.ok(text.endsWith("1. A tunnel\n2. A stand"));
});

test("the stored table keeps the limits it states, and would not with the engine a fifth off", () => {
  const held = rows.filter((r) => r.limit !== null);
  assert.ok(held.length >= 15, `${held.length} rows are held to a limit`);
  for (const r of held) {
    const off = (ours: number): number => Math.abs(ours / r.reference - 1);
    assert.ok(off(r.ours!) <= r.limit!, `${r.quantity}: ${difference(r)}`);
    assert.ok(off(0.8 * r.ours!) > r.limit! && off(1.2 * r.ours!) > r.limit!, `${r.quantity} would hide a fifth`);
  }
  for (const part of ["Wings and canard", "Propellers", "Air", "Flight", "Stability"]) {
    assert.ok(rows.some((r) => r.part === part), part);
  }
  assert.ok(rows.every((r) => r.source.length > 10), "every row names where its reference comes from");
});

test("the page and the README show the stored table", () => {
  for (const r of rows) assert.ok(COMPARISONS_HTML.includes(difference(r)), r.quantity);
  assert.equal(COMPARISONS_HTML.match(/<tr><td>/g)!.length, rows.length);
  const readme = readFileSync(new URL("../README.md", import.meta.url), "utf8");
  assert.ok(readme.includes(`Engine ${stored.engine}.\n\n${markdown(rows)}\n`), "run npm run comparisons -- --write");
});

const wasm = new URL("../src/wasm-pkg/fs_flyer_wasm_bg.wasm", import.meta.url);
const skip = existsSync(wasm) ? false : "no engine package";
test("the installed engine computes the stored table", { skip }, async () => {
  if (engineVersion(readFileSync(wasm)) === stored.engine) return;
  // Another build. The same source built in another folder has other bytes, but it computes the same numbers.
  const engine = await browserEngine();
  assert.deepEqual(JSON.parse(engine.flyer_comparisons()), rows, "run npm run comparisons -- --write after installing an engine");
});
