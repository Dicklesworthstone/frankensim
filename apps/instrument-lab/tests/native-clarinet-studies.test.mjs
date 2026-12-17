import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { CLARINET_STUDY_DIRECTORY, clarinetStudyStarters, clarinetTransitionStarters } from "../src/native-clarinet-studies.mjs";
import { nativeGestureTracks } from "../src/native-gesture-records.mjs";

const repository = new URL("../../../", import.meta.url);
const read = path => readFile(new URL(path, repository), "utf8");
const index = await read(CLARINET_STUDY_DIRECTORY + "/index.tsv");

test("G3 D3 re-entry changes only the prior pressure cycle within each continuous pair", async () => {
  const studies = clarinetTransitionStarters(read);
  const path = CLARINET_STUDY_DIRECTORY + "/BbClar.mf.D3.performance";
  const original = await read(path);
  assert.equal(new Set(studies.map(s => s.name)).size, 4);
  for (const [i, study] of studies.entries()) {
    assert.equal(study.canonicalPath, path);
    const card = await study.source();
    const long = i >= 2;
    const frames = long ? 199200 : 127200;
    const [head, body] = card.split("compile_limits ");
    assert.equal(head, original.split("compile_limits ")[0].replace("audio 48000 127200", "audio 48000 " + frames));
    assert.ok(body.startsWith("1200000 16384\nschedule\n"));
    const {duration, tracks} = nativeGestureTracks(card);
    assert.equal(duration, frames / 48000);
    assert.equal(tracks.length, 1);
    const events = tracks[0].events.map(e => [Number(e.time), Number(e.transition), Number(e.values[0])]);
    const entry = long ? 2.5 : 1;
    assert.deepEqual(events, [
      ...(i % 2 === 0 ? [[0.115, 0.02, 1800], [0.9, 0.06, 0]] : []),
      [entry, 0.02, 1800], [long ? 3.95 : 2.45, 0.06, 0],
    ]);
  }
  const [changed] = clarinetTransitionStarters(async () => original.replace("audio 48000", "audio 24000"));
  await assert.rejects(changed.source, /no longer matches/);
});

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
