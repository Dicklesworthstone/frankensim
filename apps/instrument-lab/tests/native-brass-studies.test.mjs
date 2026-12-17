import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { brassStudyStarters } from "../src/native-brass-studies.mjs";
import { performanceRenderer, validateSource } from "../src/native-experiment.mjs";
import { editNativeGestureTrack, nativeGestureTracks } from "../src/native-gesture-records.mjs";

const read = path => readFile(new URL("../../../" + path, import.meta.url), "utf8");
const directory = "data/instruments/descriptions/";

test("G0 steady brass studies preserve the bore, clock and both authored gesture tracks", async () => {
  for (const [family, count] of Object.entries({trombone: 6, trumpet: 5, horn: 6, tuba: 6})) {
    const path = directory + family + "/description.tsv";
    const table = await read(path);
    const rows = table.trimEnd().split(/\r?\n/).map(row => row.split("\t"));
    const values = new Map(rows);
    const studies = brassStudyStarters(family, table, read);
    assert.equal(studies.length, count);
    assert.equal(new Set(studies.map(s => s.name)).size, count);
    for (const study of studies) {
      const [key, row] = rows[Number(study.canonicalPath.split("#L")[1]) - 1];
      const [head, stress, attack, sustain, exponent, rise, hold, ramp = values.get("gesture.sustain_ramp_s")] = row.split(" ");
      const note = key.slice(5);
      assert.equal(study.name, directory + family + "/" + (family === "tuba" ? "Tuba.mf." : "") + note + ".performance");
      const source = await study.source();
      assert.equal(performanceRenderer(source), "lip");
      validateSource(new TextEncoder().encode(source), study.renderer);
      assert.equal(study.decimate, false);
      const rate = Number(values.get("audio.rate_hz"));
      const frames = rate * Number(values.get("audio.duration_s"));
      const original = (await read(values.get(head))).replace(/\r\n/g, "\n");
      assert.equal(source.split("\nschedule\n")[0] + "\n",
        `frankensim-lip-performance-v1\naudio ${rate} ${frames}\n` + original
        + (exponent === "-" ? "" : "lip_area_exponent " + exponent + "\n"));
      const {controlRate, duration, tracks} = nativeGestureTracks(source);
      assert.equal(controlRate, Number(values.get("gesture.control_rate_hz")));
      assert.equal(duration, Number(values.get("audio.duration_s")));
      assert.deepEqual(tracks.map(t => [t.id, t.target, t.initial]), [
        ["blow", "blowing-pressure", ["0e0"]], ["lip", "pre-stress", [stress]],
      ]);
      assert.deepEqual(tracks[0].events, [
        {time: "0e0", transition: rise, values: [attack]},
        {time: hold, transition: ramp, values: [sustain]},
      ]);
      assert.deepEqual(tracks[1].events, []);
      for (const track of tracks) assert.equal(editNativeGestureTrack(source, track, track), source);
    }
  }
});

test("incomplete brass descriptions cannot silently substitute another head or gesture", async () => {
  const table = await read(directory + "trombone/description.tsv");
  assert.throws(() => brassStudyStarters("trombone", table.replace("1.2e4", "UNKNOWN"), read), /Invalid brass control/);
  const [study] = brassStudyStarters("trombone", table, async () => "");
  await assert.rejects(study.source(), /Empty brass head/);
});

test("loose performance files select the native owner, including commented voice and flow rigs", async () => {
  for (const [file, renderer] of [
    ["reed-two-medium-tone-hole.performance", "wind"], ["resolved-dg.performance", "resolved"],
    ["material_strings/pluck-and-bow.material-strings", "strings"], ["plate-mesh.performance", "plate"],
    ["finite_gas_string/browser-feedback-flow.string", "finite-gas-string"],
  ]) assert.equal(performanceRenderer(await read("crates/fs-couple/examples/" + file)), renderer);
  assert.equal(performanceRenderer(await read(directory + "voice/dvtd-s1-11-bass-s-rig-1997mW.performance")), "voice-rig");
  assert.equal(performanceRenderer(await read(directory + "voice/dvtd-s1-la-C3-word.performance")), "voice");
  assert.equal(performanceRenderer("frankensim-lip-performance-v1\r\n"), "lip");
  assert.equal(performanceRenderer("# unexpected\nfrankensim-lip-performance-v1\n"), undefined);
  assert.equal(performanceRenderer("unknown"), undefined);
});
