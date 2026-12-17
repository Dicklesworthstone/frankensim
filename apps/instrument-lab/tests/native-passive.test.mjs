import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {BUFFET_CHART, clarinetReference, comparePassiveSweeps, readPassiveSweep} from "../src/native-passive-sweep.ts";

// music_render instrument data/instruments/descriptions/{oboe/description-conservatoire-v1,bassoon/description}.tsv
// --impedance {g4,g5} 200 1000 81 (or c3 20 620 61) 293.15 101325 1 --described-holes
const read = path => readFileSync(new URL("../../../" + path, import.meta.url), "utf8");
const [g4,g5,c3] = ["oboe-g4","oboe-g5","bassoon-c3"].map(name =>
  JSON.parse(read(`data/instruments/passive-impedance/${name}.json`)));
const charts = new Map([g4,c3].map(s => [s.fingering_chart, {rows:read(s.fingering_chart),scope:"authored"}]));
charts.set(BUFFET_CHART,{rows:read(BUFFET_CHART),scope:"mapped"});
const parse = data => readPassiveSweep(JSON.stringify(data), charts);

test("G3 · written E3 selects the measured frequency independently of the model peak", () => {
  // Manufactured sweep. The maximum is at 150 and the closest sample at 151.
  const d3 = {...g4, specimen_dir:BUFFET_CHART.slice(0,-"/fingerings.tsv".length), fingering_chart:BUFFET_CHART,
    description_id:"clarinet-buffet-prestige-taillard2016-reed-v1", tone_holes:24, segments:113,
    fingering:"e3", written:"E3", concert:"D3", register:"first", open_holes:"-",
    fingering_source_id:"moers-kergomard-2011-normal-fingerings",
    samples:[[149,1,0],[150,3,0],[151,2,0],[152,1,0]], peak_indices:[1]};
  assert.deepEqual(clarinetReference(parse(d3)),{hz:150.7,nearest:2});
  assert.equal(clarinetReference(parse({...d3,samples:d3.samples.map(([f,x]) => [f+2,x,0])})).nearest,null);
  assert.equal(clarinetReference(parse({...d3,fingering_chart:"standalone.tsv"})),undefined);
  assert.equal(clarinetReference(parse({...d3,fingering:"f3",written:"F3",concert:"D#3",open_holes:"1"})),undefined);
  assert.throws(() => parse({...d3,open_holes:"1"}), /bundled chart/);
});

test("G3 · native octave vent pair and C3 retain chart identity, sample units and dry-bore peaks", () => {
  const a = parse(g4), b = parse(g5), c = parse(c3);
  assert.equal(comparePassiveSweeps(a,b), "opens hole 3");
  assert.equal(comparePassiveSweeps(b,a), "closes hole 3");
  assert.equal(a.magnitude[22].toFixed(3), "418.261");
  assert.equal(b.magnitude[22].toFixed(4), "82.7529");
  assert.deepEqual([a,b,c].map(s => s.hz.length), [81,81,61]);
  assert.deepEqual([a,b,c].map(s => s.peak_indices.map(i => Math.round(s.hz[i]))),
    [[420,910],[560,920],[130,280,410,470,560,600]]);
  for (const s of [a,b,c]) {
    assert.equal(s.chartScope, "authored");
    assert.deepEqual(s.independent_fallback_indices, []);
  }
});

test("a substituted specimen, concert pitch, vent or chart source cannot pass as the bundled row", () => {
  assert.throws(() => parse({...g4, specimen_dir:c3.specimen_dir}), /another specimen/);
  assert.throws(() => parse({...g4, open_holes:"1,01", fingering_chart:"standalone.tsv"}), /open holes/);
  for (const patch of [{concert:"G5"}, {open_holes:g5.open_holes}, {fingering_source_id:null}]) {
    assert.throws(() => parse({...g4,...patch}), /bundled chart/);
  }
  const other = parse({...g4, fingering_chart:"standalone.tsv"});
  assert.equal(other.chartScope, undefined);
  assert.match(comparePassiveSweeps(parse(g4),other), /different locations/);
  const historical = {...other, specimen_dir:"other/bore"};
  assert.match(comparePassiveSweeps(parse(g4),historical), /different bodies/);
  for (const patch of [{concert:"G5"}, {register:"second"}]) {
    assert.throws(() => comparePassiveSweeps(parse(g4), {...historical,...patch}), /concert pitch and register/);
  }
});

test("reject incompatible comparisons and broken axes, units, peaks and fallback markers", () => {
  const a = parse(g4);
  assert.throws(() => comparePassiveSweeps(a,parse(c3)), /frequency grid/);
  for (const patch of [{static_pa:90000}, {subdivisions:2}, {open_hole_interaction:null}]) {
    assert.throws(() => comparePassiveSweeps(a,parse({...g5,...patch})), /Match air/);
  }
  assert.throws(() => parse({...g4, columns:["hz","re","im"]}), /impedance v1/);
  assert.throws(() => parse({...g4, samples:[g4.samples[0],...g4.samples]}), /increasing/);
  assert.throws(() => parse({...g4, peak_indices:[0]}), /Peak indices/);
  assert.throws(() => parse({...g4, independent_fallback_indices:[81]}), /fallback indices/);
  assert.deepEqual(parse({...g4, independent_fallback_indices:[22]}).independent_fallback_indices, [22]);
});
