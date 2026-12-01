import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {applyMeasuredTract, measuredTracts, supportsMeasuredTract} from '../src/native-player-tract.mjs';
import {serializeNativeExperiment, validateInput} from '../src/native-experiment.mjs';

const file = path => readFileSync(new URL('../../../' + path, import.meta.url), 'utf8');
const table = file('data/instruments/descriptions/players/kaburagi2021-saxophonists-tract-area-functions.tsv');
const reed = file('crates/fs-couple/examples/reed-viscous-slit.performance');
const dg = file('crates/fs-couple/examples/material_modal_valve/paired-dg-chimney.performance');
const profiles = measuredTracts(table);
const lung = {kind:'lung'}, mouth = {kind:'mouth', tauS:0.02};
const sections = text => text.split('\n').filter(l => l.startsWith('player_tract_section '))
  .map(l => l.split(' ').slice(1).map(Number));

test('every MRI posture uses Table 1 length, Fig. 4/5 orientation, and original native wire format', () => {
  const lengthsCm = [15.6,15.5,14.9,16.0,15.5,16.0,17.1,18.2,16.0,17.6,17.3,16.8];
  const tableRows = table.split('\n').filter(l => /^\d+\t/.test(l)).map(l => l.split('\t'));
  for (const [i, profile] of profiles.entries()) {
    const out = applyMeasuredTract(reed, profile, mouth, false);
    const rows = sections(out);
    assert.equal(rows.length, 40);
    rows.forEach(([length, area], j) => {
      assert.ok(Math.abs(length * 40 * 100 - lengthsCm[i]) < 1e-12);
      assert.equal(area, Number(tableRows[39 - j][i + 1]) * 1e-4);
    });
    assert.equal(out.replace(/player_tract mouth 0\.02\n(?:player_tract_section [^\n]+\n){40}/, ''), reed);
    const packet = new TextEncoder().encode(serializeNativeExperiment(out, [], {decimate:false}));
    assert.equal(new TextDecoder().decode(validateInput(packet, true).source), out);
  }
});

test('optional glottis adds exactly the published participant dimensions; pressure, wall, and airway can be retained', () => {
  const original = reed.replace('compile_limits', 'player_tract mouth 0.05\nplayer_tract_section 0.03 0.0001\nplayer_tract_wall 1 2 3\nplayer_airway weibel-1963 saab-2021-table-1-B 17\ncompile_limits');
  for (const p of profiles) {
    const updated = applyMeasuredTract(original, p, {kind:'existing'}, true);
    assert.ok(updated.includes('player_tract mouth 0.05\n'));
    assert.ok(updated.includes('player_tract_wall 1 2 3\nplayer_airway weibel-1963 saab-2021-table-1-B 17\ncompile_limits'));
    assert.equal(sections(updated).length, 41);
    const [length, area] = sections(updated).at(-1);
    assert.ok(Math.abs(length - (p.name[0] === 'A' ? 0.0025 : 0.0030)) < 1e-17);
    assert.ok(Math.abs(area - (p.name[0] === 'A' ? 0.22e-4 : 0.24e-4)) < 1e-19);
    assert.equal(p.glottis.posture, p.name[0] === 'A' ? 'A_long_mid' : 'B_short_mid');
    assert.equal(applyMeasuredTract(updated, p, {kind:'existing'}, true), updated);
  }
});

test('DG insertion respects its source grammar and preserves all following records', () => {
  for (const base of [dg, dg.replace('slit_length', 'supply none\nslit_length')]) {
    const anchor = base.includes('supply none') ? 'supply none' : 'slit_length';
    const updated = applyMeasuredTract(base, profiles[4], lung, false);
    assert.ok(updated.startsWith(base.slice(0, base.indexOf(anchor)) + 'player_tract lung\n'));
    assert.ok(updated.endsWith(base.slice(base.indexOf(anchor))));
    assert.equal(sections(updated).length, 40);
  }
});

test('refuses incomplete observations, ambiguous blocks, competing upstream owners and unsupported sources', () => {
  assert.throws(() => measuredTracts(table.replace('40\t2.9099', '41\t2.9099')), /table/);
  assert.throws(() => measuredTracts(table.replace('40\t2.9099', '40\t-1')), /dimensions/);
  assert.throws(() => applyMeasuredTract(reed, profiles[0], {kind:'mouth', tauS:NaN}, false), /pressure/);
  assert.throws(() => applyMeasuredTract(reed, profiles[0], {kind:'existing'}, false), /pressure/);
  for (const key of ['upstream_tract', 'finite_gas', 'supply circular 0.01 0.002 4']) assert.throws(
    () => applyMeasuredTract(dg.replace('slit_length', key + '\nslit_length'), profiles[0], lung, false), /coupling/);
  assert.throws(() => applyMeasuredTract(reed.replace('compile_limits', 'player_tract_section 0.01 0.0002\ncompile_limits'), profiles[0], lung, false), /header/);
  assert.equal(supportsMeasuredTract('frankensim-voice-performance-v1\n'), false);
});

test('preserves CRLF native cards while replacing tract rows', () => {
  const source = reed.replaceAll('\n', '\r\n');
  const actual = applyMeasuredTract(source, profiles[0], lung, false);
  assert.equal(actual, applyMeasuredTract(reed, profiles[0], lung, false).replaceAll('\n', '\r\n'));
  assert.equal(applyMeasuredTract(actual, profiles[0], {kind:'existing'}, false), actual);
});
