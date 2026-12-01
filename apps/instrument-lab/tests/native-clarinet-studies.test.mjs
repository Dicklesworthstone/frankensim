import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { CLARINET_STUDY_DIRECTORY, clarinetStudyStarters } from "../src/native-clarinet-studies.mjs";

const repository = new URL("../../../", import.meta.url);
const read = path => readFile(new URL(path, repository), "utf8");
const index = await read(CLARINET_STUDY_DIRECTORY + "/index.tsv");

test("each indexed written pitch loads its original concert-pitch card on demand", async () => {
  const reads = [];
  const studies = clarinetStudyStarters(index, path => {
    reads.push(path);
    return read(path);
  });
  assert.equal(reads.length, 0);
  const names = new Set();
  const rows = index.trimEnd().split(/\r?\n/).slice(1);
  assert.equal(studies.length, rows.length);
  for (const [i, study] of studies.entries()) {
    const [, written, concert, register, holes, , , segments, count, file] = rows[i].split("\t");
    const path = CLARINET_STUDY_DIRECTORY + "/" + file;
    assert.equal(study.name, path);
    assert.equal(study.label, "Written " + written + " · concert " + concert + " · " + register + " register");
    assert.ok(!names.has(path));
    names.add(path);
    const native = await study.source();
    assert.equal(reads.length, i + 1);
    assert.equal(reads.at(-1), path);
    assert.equal(native, await read(path));
    const records = native.trimEnd().split(/\r?\n/);
    assert.equal(records[0], "frankensim-reed-performance-v1");
    assert.ok(records.includes("segments " + segments));
    const holeRecords = records.filter(line => line.startsWith("hole "));
    assert.equal(holeRecords.length, Number(count));
    // The card walks from the mouthpiece to the bell. The specimen numbers
    // physical holes starting at the bell end, including the register vent.
    const open = holeRecords.reverse().flatMap((line, j) => line.endsWith(" 1") ? [j + 1] : []);
    assert.equal(open.join(",") || "-", holes);
  }
  assert.ok(studies.some(study => study.label.includes("altissimo")));
});

test("a missing original rejects the selected fingering without substituting another card", async () => {
  const [study] = clarinetStudyStarters(index, async path => { throw new Error("Missing " + path); });
  await assert.rejects(study.source, {message: "Missing " + study.name});
});

test("the chart tolerates CRLF and resolves named columns", async () => {
  const reordered = "register\tconcert\topen_holes\tfile\twritten\r\nsecond\tA4\t24\tstudy.performance\tB4\r\n";
  const [study] = clarinetStudyStarters(reordered, async path => path);
  assert.equal(study.label, "Written B4 · concert A4 · second register");
  assert.equal(await study.source(), CLARINET_STUDY_DIRECTORY + "/study.performance");
  assert.throws(() => clarinetStudyStarters("written\tconcert\nB4\tA4", read), /column/);
});
