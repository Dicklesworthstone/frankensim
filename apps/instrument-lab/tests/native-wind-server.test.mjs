// Actual HTTP and subprocess tests with an explicitly synthetic executable.
// This proves the adapter, not Rust execution, acoustics, or instrument realism.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, mkdir, readFile, readdir, realpath, rm, symlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, isAbsolute} from 'node:path';
import http from 'node:http';
import {nativeGasRegions, editNativeGasRegion} from '../src/native-gas-records.mjs';
import {serializeNativeExperiment} from '../src/native-experiment.mjs';
import {renderNativePerformance} from '../src/native-wind-client.mjs';
import {bridgeTracePlan, compareSourceAt, readBridgeTrace, sourceReadings, traceBands, windWindow,
  readFlueTrace, readReedTrace, reedTracePlan} from '../src/native-flue-trace.mjs';
import {createNativeWindServer} from '../tools/serve-native-wind.mjs';
import {MAX_SOURCE_BYTES, MAX_ATTACHMENTS, MAX_ATTACHMENT_FILE_BYTES, validateInput, validateSource} from '../tools/native-wind-protocol.mjs';

const source = (mode = 'ok') => Buffer.from(`frankensim-reed-performance-v1\r\n${mode}\r\n# UTF-8: 音; $() '--help'\r\n`);
const bundle = (bytes = source(), files = []) => Buffer.from(JSON.stringify({
  format:'frankensim-native-wind-input-v1', source:bytes.toString('base64'),
  attachments:files.map(([path, bytes]) => ({path, bytes:bytes.toString('base64')})),
}));
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(fn) { for (let i = 0; i < 400; i++) { if (await fn()) return; await pause(10); } throw new Error('Timed out waiting for test condition.'); }
const flueSource = 'frankensim-flue-performance-v1\nclock 96000 48000\noutput 2 5 1000000\n';
const reedSource = 'frankensim-reed-performance-v1\naudio 96000 4 20\n';
const stringCard = 'frankensim-material-strings-v3\naudio 96000 4 20 128\n';
const forceRows = 'sample\tconnection_0_n\tconnection_1_n\n1\t-3e0\t0e0\n2\t4e0\t2e0\n3\t0e0\t1e-6\n4\t0e0\t-2e0\n';
const bladeRows = '4e-4 -3e-2\n0e0 0e0\n-1e-6 -2e-3\n2e-4 1e0\n';
const flowHeader = `frankensim-aperture-flows-v3
mechanics_rate_hz 96000
output_rate_hz 48000
window_frames 4
aperture outlet node 1 center_m 0e0 0e0
values outward_volume_flow_m3_s f64le aperture_order_per_mechanical_frame
labium values eta_m offset_m f64le after_apertures_per_mechanical_frame
labium cut_half_width_m 1e-4
labium forced_jet_half_width_m none
work f64le after_labium_per_mechanical_frame inlet_positive_into_bore
work values inlet_m3_s inlet_pa cut_m3_s volume_pa jet_pa noise_pa contraction_pa inertia_pa load_pa mouth_storage_change_j radiation_j numerical_j bore_inlet_work_j bore_storage_change_j interior_loss_j terminal_loss_j coupled_terminal_work_j driven_work_j
data
`;
async function setup(options = {}) {
  const {withStrings = false, withVoiceRig = false, withFiniteGasString = false, withMaterialCompiler = false, ...serverOptions} = options;
  const dir = await mkdtemp(join(tmpdir(), 'native-wind-test-')), dist = join(dir, 'dist'), tempRoot = join(dir, 'jobs');
  await mkdir(dist); await mkdir(tempRoot); await writeFile(join(dist, 'index.html'), '<title>Synthetic adapter test</title>');
  const receipt = join(dir, 'receipt.json'), engine = join(dir, 'fixture.mjs');
  const fixture = `#!${process.execPath}
// Synthetic process fixture: never presented as native physics.
import {readFileSync, writeFileSync, statSync} from 'node:fs';
const args = process.argv.slice(2), offset = ['wind', 'resolved', 'lip', 'voice', 'plate'].includes(args[0]) ? 1 : 0;
const finite = args.includes('--history-output');
const inputPath = args[offset], outputPath = args[finite ? 2 : offset + 1], input = readFileSync(inputPath);
const text = input.toString(), requested = /^# read-files (.+)$/m.exec(text);
// Plate grammar has no comments: inspect its material path and gas CLI paths
// only in this synthetic witness so a complete original plate can be submitted.
const plateFiles = args[0] === 'plate' ? text.split(/\\r?\\n/).map(row => row.trim().split(/\\s+/))
 .filter(row => row[0] === 'section' && row[1] === 'material')
 .map(row => row[row[2] === 'isotropic' ? 4 : 5]) : [];
if (args[0] === 'plate') for (let i = 0; i < args.length; i++)
 if (args[i] === '--gas-component') plateFiles.push(...args.slice(i + 1, i + 4));
const files = (requested ? JSON.parse(requested[1]) : [...new Set(plateFiles)]).map(path => ({
 path, bytes:readFileSync(path).toString('base64'), mode:statSync(path).mode & 0o777,
}));
writeFileSync(${JSON.stringify(receipt)}, JSON.stringify({args, cwd:process.cwd(), bytes:input.toString('base64'), files, pid:process.pid,
 directoryMode:statSync(process.cwd()).mode & 0o777, sourceMode:statSync(inputPath).mode & 0o777}));
if (text.includes('test-refuse')) { console.error('synthetic parser refusal'); process.exit(2); }
if (text.includes('test-log')) { process.stderr.write(Buffer.alloc(300000, 120)); await new Promise(() => setInterval(() => {}, 1000)); }
if (text.includes('test-hang')) { process.on('SIGTERM', () => {}); await new Promise(() => setInterval(() => {}, 1000)); }
if (text.includes('test-invalid')) { writeFileSync(outputPath, 'not a wave'); process.exit(0); }
if (text.includes('test-large')) { writeFileSync(outputPath, Buffer.alloc(4097)); process.exit(0); }
if (text.includes('test-delay')) await new Promise(resolve => setTimeout(resolve, 200));
const wav = Buffer.alloc(48); wav.write('RIFF'); wav.writeUInt32LE(40, 4); wav.write('WAVEfmt ', 8);
wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(48000, 24);
wav.writeUInt32LE(96000, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(4, 40);
if (text.includes('test-wrong-rate')) { wav.writeUInt32LE(16000, 24); wav.writeUInt32LE(32000, 28); }
const nativeRate = /^# test-native-rate (\\d+)$/m.exec(text);
if (nativeRate) { wav.writeUInt32LE(Number(nativeRate[1]), 24); wav.writeUInt32LE(2 * Number(nativeRate[1]), 28); }
if (args.length === 2 && text.includes('frankensim-voice-performance-v1')) {
 const hz = Number(/^audio (\\d+) /m.exec(text)[1]);
 wav.writeUInt32LE(hz, 24); wav.writeUInt32LE(2 * hz, 28);
 console.log(JSON.stringify({suite:'voice-rig', site_clip:false, output_rate_hz:hz,
  samples:text.includes('test-mismatch') ? 3 : 2, clipped:1, rms_pa:0.125, mean_glottal_flow_last_2_s_m3_s:0.0003}));
}
writeFileSync(outputPath, wav);
const force = args.indexOf('--bridge-force');
if (force >= 0) {
 const data = ${JSON.stringify(forceRows)};
 writeFileSync(args[force+1], text.includes('truncated') ? data.slice(0,-1) : data);
}
const trace = args.indexOf('--glottal-trace');
const flows = args.indexOf('--aperture-flows');
const reed = text.startsWith(${JSON.stringify(reedSource)});
if (flows >= 0 && reed) {
 const data = ${JSON.stringify(bladeRows)};
 writeFileSync(args[flows+1], text.includes('truncated') ? data.slice(0,-1) : data);
} else if (flows >= 0) {
 const rows = Buffer.alloc(4 * 21 * 8);
 rows.writeDoubleLE(-3, (2 * 21 + 4) * 8);
 rows.writeDoubleLE(4, (3 * 21 + 4) * 8);
 writeFileSync(args[flows+1], Buffer.concat([Buffer.from(${JSON.stringify(flowHeader)}), text.includes('truncated') ? rows.subarray(1) : rows]));
}
const wavDigest = 'a'.repeat(64), inputDigest = 'b'.repeat(64);
if (trace >= 0) {
 const binary = args[trace + 1], data = Buffer.alloc(64);
 data.writeFloatLE(0.00037, 0);
 writeFileSync(binary, data);
 writeFileSync(binary.replace(/\\.f32$/, '.json'), JSON.stringify({
  schema:'frankensim-voice-glottal-trace-v1', columns:['gap_m','flow_m3_s','x_lower_m','x_upper_m'],
  dtype:'f32le', rows:4, rate_hz:96000, fold_length_m:0.014, input_blake3:inputDigest,
  wav_blake3:text.includes('wrong-trace') ? 'c'.repeat(64) : wavDigest,
 }));
}
if (reed || text.startsWith('frankensim-flue-performance-v1') || ['lip', 'voice', 'plate'].includes(args[0])) writeFileSync(outputPath.replace(/\\.wav$/, '.provenance.json'), JSON.stringify({
 schema:'frankensim-music-render-provenance-v1', sample_rate_hz:wav.readUInt32LE(24), samples:2,
 ...(trace >= 0 ? {fixture:'voice-input',wav_blake3:wavDigest,voice_input:{blake3:inputDigest,mechanics_rate_hz:96000}} : {}),
 ...(reed ? {reed_input:{massive_reed:!text.includes('massless')}} : {}),
 ...(reed || flows >= 0 ? {fixture:reed ? 'reed-input' : 'flue-input',observation:{mechanics_sample_rate_hz:text.includes('clock-mismatch') ? 48000 : 96000,
   mechanics_samples:4,output_sample_rate_hz:48000}} : {}),
 full_scale_pa:args[0] === 'plate' ? 1 : 20, clipped_samples:0,
}));
if (!finite && offset === 0) console.error('samples=2; rate_Hz=' + wav.readUInt32LE(24) + '; clips=0; full_scale_Pa=20');
if (finite) {
 const history = text.includes('test-history-large') ? Buffer.alloc(257, 49)
  : text.includes('test-history-invalid') ? Buffer.from([255])
  : Buffer.from('time_s,pressure_pa\\r\\n0.000020833333333333333,0\\r\\n');
 if (!text.includes('test-history-missing')) writeFileSync(args[args.indexOf('--history-output') + 1], history);
 if (!text.includes('test-no-calibration')) console.error('samples=2; rate_Hz=48000; clips=0; full_scale_Pa=1e-2');
}
`;
  await writeFile(engine, fixture, {mode:0o700});
  const compiler = join(dir, 'material-compiler.mjs'), compilerReceipt = join(dir, 'compiler.json');
  if (withMaterialCompiler) await writeFile(compiler, `#!${process.execPath}
// Synthetic compiler transport witness; no material normalization or physics.
import {readFileSync, writeFileSync, truncateSync} from 'node:fs';
import {dirname, join} from 'node:path';
const args = process.argv.slice(2);
if (args[0] !== 'matdb-pack') process.exit(3);
const manifest = args[args.indexOf('--manifest') + 1], output = args[args.indexOf('--out') + 1];
const source = readFileSync(manifest), table = readFileSync(join(dirname(manifest), 'properties.tsv'));
writeFileSync(${JSON.stringify(compilerReceipt)}, JSON.stringify({args, pid:process.pid,
 manifest:source.toString('base64'), table:table.toString('base64')}));
if (source.toString().includes('compile-refuse')) { console.error('synthetic material refusal'); process.exit(2); }
if (source.toString().includes('compile-hang')) {
 process.on('SIGTERM', () => {}); await new Promise(() => setInterval(() => {}, 1000));
}
writeFileSync(output, Buffer.concat([Buffer.from('compiled transport witness\\0'), source, table]), {flag:'wx', mode:0o600});
if (source.toString().includes('compile-large')) truncateSync(output, ${MAX_ATTACHMENT_FILE_BYTES + 1});
`, {mode:0o700});
  const app = createNativeWindServer({engine, materialCompiler:withMaterialCompiler ? compiler : null, stringsEngine:withStrings ? engine : null,
    voiceRigEngine:withVoiceRig ? engine : null,
    finiteGasStringEngine:withFiniteGasString ? engine : null, dist, tempRoot, ...serverOptions});
  await new Promise((accept, reject) => {app.server.once('error', reject); app.server.listen(0, '127.0.0.1', accept);});
  const url = `http://127.0.0.1:${app.server.address().port}`;
  const status = () => fetch(url + '/api/native-wind/status').then(r => r.json());
  const initial = await status();
  const run = (bytes = source(), extra = {}) => fetch(url + '/api/native-wind/render', {method:'POST',
    headers:{'Content-Type':'text/plain;charset=utf-8', 'X-Native-Wind-Token':initial.token}, body:bytes, ...extra});
  const runBundle = bytes => run(bytes, {headers:{'Content-Type':'application/json', 'X-Native-Wind-Token':initial.token}});
  return {...app, url, dir, receipt, compilerReceipt, tempRoot, status, initial, run, runBundle,
    async cleanup() { await app.shutdown(); await rm(dir, {recursive:true, force:true}); }};
}
const native = {skip:process.platform === 'win32'};

test('reed blade capture uses the plain opening tap, retaining native WAV and mechanical frames', native, async () => {
  const app = await setup();
  try {
    const render = async (suffix, reedTrace = true) => {
      await until(async () => !(await app.status()).busy);
      return renderNativePerformance(reedSource + suffix, [], app.initial, {reedTrace, decimate:true},
        undefined, (path, options) => fetch(app.url + path, options));
    };
    const plain = await render('', false), result = await render('');
    const {args,cwd} = JSON.parse(await readFile(app.receipt,'utf8'));
    assert.deepEqual(args.slice(-3), ['--decimate','--aperture-flows',join(cwd,'.output.flows')]);
    assert.equal(plain.reedTrace, undefined);
    assert.deepEqual(await result.wave.arrayBuffer(), await plain.wave.arrayBuffer());
    assert.deepEqual(result.receipt, plain.receipt);
    assert.equal(result.receipt.samples, 2);
    assert.equal(result.reedTrace.rows, 4);
    assert.equal(Buffer.from(result.reedTrace.bytes).toString(), bladeRows);
    await assert.rejects(render('truncated\n'), /reed frame 3/);
    await assert.rejects(render('clock-mismatch\n'), /reed trace clock/);
    await assert.rejects(render('massless\n'), /reed trace clock/);
    await assert.rejects(renderNativePerformance(reedSource, [], {...app.initial,supportsReedTrace:false},
      {reedTrace:true, decimate:true}), /reed trace support/);
  } finally { await app.cleanup(); }
});

test('G3 reed traces keep signed blade positions and end-of-step times on the solver clock', () => {
  const plan = reedTracePlan(reedSource, true);
  const read = text => readReedTrace(Buffer.from(text), plan);
  const a = read(bladeRows), b = read(bladeRows.replace('-1e-6', '0e0'));
  const {series:[opening],firstDifference} = windWindow(a,b,0,1,4);
  assert.deepEqual(opening.x, [2,3,4].map(i => i * 1000 / 96000));
  assert.deepEqual(opening.y, [0,-0.001,0.2]);
  assert.deepEqual([opening.minimum,opening.maximum,opening.zero,opening.negative], [-0.001,0.2,1,1]);
  assert.equal(firstDifference,2);
  assert.deepEqual(windWindow(a,b,1,0,4).series[0].y, [-0.03,0,-0.002,1]);
  assert.equal(windWindow(a,b,1,0,4).firstDifference,null);
  const slower = readReedTrace(Buffer.from(bladeRows), reedTracePlan(reedSource.replace('96000','48000')));
  assert.throws(() => windWindow(a,slower,0,0,4), /clocks/);
  for (const bad of ['NaN','1e999','0x1','', '4e-4 2e0']) assert.throws(() => read(bladeRows.replace('4e-4',bad)), /frame 0/);
  assert.throws(() => read(bladeRows + '0e0 0e0\n'), /Extra/);
  assert.throws(() => reedTracePlan(reedSource), /decimation/);
  assert.throws(() => reedTracePlan(reedSource.replace(' 4 ', ' 5 '),true), /frames/);
  assert.throws(() => reedTracePlan(reedSource.replace(' 4 ', ' 999998 '),true), /32 MiB/);
});

test('G3 · each source uses the same 150 ms as the WAV, including after decimation', () => {
  const wav = {renderer:'wind', sampleRateHz:48000, samples:7202};
  for (const ratio of [1, 2, 4]) {
    const plan = reedTracePlan(`frankensim-reed-performance-v1\naudio ${48000*ratio} ${7202*ratio} 20\n`, ratio > 1);
    const outside = '1e0 1e0\n'.repeat(ratio);
    const trace = readReedTrace(Buffer.from(outside + '-1e-6 -2e0\n' +
      '4e-4 2e0\n'.repeat(7200*ratio - 2) + '0e0 2e0\n' + outside), plan);
    // Rounding on the solver clock first would include an extra outlier at 4x.
    assert.deepEqual(sourceReadings(trace,wav,0.6/48000), {
      'Minimum opening (mm)':-0.001, 'Maximum opening (mm)':0.4,
      'Steps at zero':1, 'Steps below zero':1, 'Blade speed (m/s RMS)':2,
    });
    assert.throws(() => sourceReadings(trace,wav,3/48000), /150 ms/);
    assert.throws(() => sourceReadings(trace,{...wav,samples:7201},0), /duration/);
    const narrow = {...wav,receiverBandHz:1000};
    const blade = compareSourceAt(trace,narrow,trace,narrow,0.6/48000,0,true);
    assert.equal(blade.upperHz,1000);
    assert.ok(Math.abs(blade.a.rms - 2) < 1e-9);
    assert.equal(blade.a.high,null);
  }
});

test('G3 · opposite inlet flows retain RMS while signed work cancels over the selected steps', () => {
  const header = flowHeader.replace('window_frames 4','window_frames 14404');
  const data = Buffer.alloc(14404 * 21 * 8);
  for (let i = 0; i < 14404; i++) {
    data.writeDoubleLE(i % 2 ? 1e-6 : -1e-6,(i*21+3)*8);
    data.writeDoubleLE(3,(i*21+4)*8);
  }
  for (const [i,value] of [[1,1],[2,-3e-6],[14401,1e-6],[14402,1]])
    data.writeDoubleLE(value,(i*21+15)*8);
  const trace = readFlueTrace(Buffer.concat([Buffer.from(header),data]));
  const levels = sourceReadings(trace,{renderer:'wind',sampleRateHz:48000,samples:7202},1/48000);
  assert.equal(levels['Inlet pressure (Pa RMS)'],3);
  assert.ok(Math.abs(levels['Inlet flow (mL/s RMS)'] - 1) < 1e-12);
  assert.ok(Math.abs(levels['Net work into bore (µJ)'] + 2) < 1e-12);
  assert.throws(() => traceBands(trace,15,2), /per-step work/);
  const wav = {renderer:'wind',sampleRateHz:48000,samples:7202};
  assert.ok(Math.abs(compareSourceAt(trace,wav,trace,wav,1/48000).a.rms - 3) < 1e-10);
  for (let i = 0; i < 14404; i++) trace.data.setFloat64(i * trace.stride + 3 * 8, 2e-6, true);
  assert.ok(Math.abs(compareSourceAt(trace,wav,trace,wav,1/48000,1).a.rms - 2) < 1e-10);
});

test('flue capture keeps WAV and calibration, reaches mouth work and rejects incompatible traces', native, async () => {
  const app = await setup();
  try {
    const request = (path, options) => fetch(app.url + path, options);
    const render = (text, flueTrace) => renderNativePerformance(text, [], app.initial, {flueTrace}, undefined, request);
    const plain = await render(flueSource, false);
    assert.equal(plain.flueTrace, undefined);
    await until(async () => !(await app.status()).busy);
    const result = await render(flueSource, true);
    const {args,cwd} = JSON.parse(await readFile(app.receipt,'utf8'));
    assert.deepEqual(args.slice(-3), ['--aperture-flows',join(cwd,'.output.flows'),'--mouth-work']);
    assert.deepEqual(await result.wave.arrayBuffer(), await plain.wave.arrayBuffer());
    assert.deepEqual(result.receipt, plain.receipt);
    const trace = result.flueTrace;
    assert.equal(trace.channels[trace.inlet].unit, 'Pa');
    assert.deepEqual(windWindow(trace,null,trace.inlet,2,4).series[0].y, [-3,4]);
    await until(async () => !(await app.status()).busy);
    await assert.rejects(render(flueSource + '# truncated\n',true), /trace length/);
    await until(async () => !(await app.status()).busy);
    await assert.rejects(render(flueSource + '# clock-mismatch\n',true), /trace clock/);
    await assert.rejects(render(source().toString(),true), /flue v1/);
    await assert.rejects(render(flueSource.replace('output 2','output 999999'),true), /32 MiB/);
    await assert.rejects(renderNativePerformance(flueSource, [], {...app.initial,supportsFlueTrace:false}, {flueTrace:true}), /trace support/);
  } finally { await app.cleanup(); }
});

test('G3 · compare raw flue frames before the selected window and keep signed flows and work', () => {
  const rows = Buffer.alloc(4 * 21 * 8);
  const read = (header = flowHeader) => readFlueTrace(Buffer.concat([Buffer.from(header),rows]));
  const a = read();
  rows.writeDoubleLE(-0.000003, 0);
  rows.writeDoubleLE(5, (21+4)*8);
  rows.writeDoubleLE(-0.000002, (2*21+20)*8);
  const b = read();
  assert.equal(windWindow(a,b,a.inlet,2,4).firstDifference, 1);
  assert.equal(windWindow(a,b,a.inlet,0,4).series[1].rms, 2.5);
  assert.equal(windWindow(b,null,0,0,2).series[0].y[0], -3);
  assert.equal(windWindow(b,null,20,0,4).series[0].sum, -2);
  assert.throws(() => windWindow(a,read(flowHeader.replace('node 1','node 2')),0,0,2), /apertures/);
  assert.throws(() => read(flowHeader.replace('inlet_pa','jet_pa')), /channel order/);
  rows.writeDoubleLE(NaN, 8);
  assert.throws(() => read(), /Nonfinite/);
});

test('fold capture is opt-in, pairs the original files to the voice render and keeps ordinary PCM identical', native, async () => {
  const app = await setup();
  try {
    const source = 'frankensim-voice-performance-v1\naudio 48000 2 2\n';
    const request = (path, options) => fetch(app.url + path, options);
    const capture = {renderer:'voice', glottalTrace:true};
    const render = (text, options) => renderNativePerformance(text, [], app.initial, options, undefined, request);
    const plain = await render(source, {renderer:'voice'});
    assert.equal(plain.voiceTrace, undefined);
    await until(async () => !(await app.status()).busy);
    const result = await render(source, capture);
    const {args, cwd} = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.deepEqual(args.slice(-2), ['--glottal-trace', join(cwd, 'output.glottal.f32')]);
    assert.deepEqual(await result.wave.arrayBuffer(), await plain.wave.arrayBuffer());
    assert.deepEqual(result.receipt, plain.receipt);
    assert.equal(result.voiceTrace.header.rate_hz, 96000);
    assert.equal(result.voiceTrace.bytes.length, 64);
    assert.equal(Buffer.from(result.voiceTrace.bytes).readFloatLE(), Math.fround(0.00037));
    await until(async () => !(await app.status()).busy);
    await assert.rejects(render(source + '# wrong-trace\n', capture), /calibration/);
    await assert.rejects(renderNativePerformance(source, [], {...app.initial, supportsGlottalTrace:false}, capture), /trace support/);
    await assert.rejects(render(source, {...capture, renderer:'wind'}), /sung voice/);
  } finally { await app.cleanup(); }
});

test('material strings reuse the exact source packet, gas associations and explicit profile paths', native, async () => {
  const app = await setup({withStrings:true, engine:null});
  try {
    assert.deepEqual(app.initial.renderers, {wind:false, strings:true, resolved:false, lip:false, voice:false, 'voice-rig':false, plate:false, 'finite-gas-string':false});
    assert.equal(app.initial.supportsCoatingStrainGuard, true);
    assert.equal(app.initial.available, true);
    assert.ok(app.initial.supportedSchemas.includes('frankensim-material-strings-v3'));
    const names = ['wire.pack', 'body.pack', 'shape.body', 'finger.stops', 'contact.thermal', 'gas/s', 'gas/n', 'gas/t'];
    const bytes = Buffer.from('frankensim-material-strings-v3\r\n# read-files ' + JSON.stringify(names) + '\r\n# original 音\r\n');
    const files = names.map((name, i) => [name, Buffer.from([0, 255, i, 13, 10])]);
    const packet = JSON.parse(bundle(bytes, files));
    packet.renderer = 'strings'; packet.decimate = true;
    packet.stringProfiles = {bodyPath:'shape.body', stopPath:'finger.stops', contactThermalPath:'contact.thermal'};
    packet.coatingStrainGuard = {maximumBytes:536870912, maximumWork:1000000000000};
    packet.gasSources = {components:[{speciesPath:'gas/s', nasa9Path:'gas/n', transportPath:'gas/t'}], waterSpecies:null, phase:'frozen'};
    const response = await app.runBundle(JSON.stringify(packet));
    assert.equal(response.status, 200); assert.equal((await response.arrayBuffer()).byteLength, 48);
    const receipt = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(receipt.bytes, bytes.toString('base64'));
    assert.deepEqual(receipt.args, [join(receipt.cwd, 'input.performance'), join(receipt.cwd, 'output.wav'),
      '--self-contained', '--decimate', ...names.flatMap(name => ['--attached-source', name]),
      '--gas-water', 'none', '--gas-phase', 'frozen', '--gas-component', 'gas/s', 'gas/n', 'gas/t',
      '--body-profile', 'shape.body', '--stop-profile', 'finger.stops', '--contact-thermal', 'contact.thermal',
      '--coating-strain-guard', '536870912', '1000000000000']);
    assert.deepEqual(receipt.files.map(file => [file.path, file.bytes]), files.map(([path, bytes]) => [path, bytes.toString('base64')]));
    await until(async () => !(await app.status()).busy);
    assert.equal((await app.run()).status, 503, 'a configured string performer must not substitute for a missing wind performer');
  } finally { await app.cleanup(); }
});

test('G3 · string forces retain signed connection order and every pre-decimation step', native, async () => {
  const app = await setup({withStrings:true, engine:null});
  try {
    const render = async (text, bridgeTrace = true) => {
      await until(async () => !(await app.status()).busy);
      return renderNativePerformance(text, [], app.initial, {renderer:'strings', decimate:true, bridgeTrace},
        undefined, (path, opts) => fetch(app.url + path, opts));
    };
    const plain = await render(stringCard, false), result = await render(stringCard);
    const {args,cwd} = JSON.parse(await readFile(app.receipt,'utf8'));
    assert.deepEqual(args.slice(-3), ['--decimate','--bridge-force',join(cwd,'.output.forces.tsv')]);
    assert.equal(plain.bridgeTrace,undefined);
    assert.deepEqual(await result.wave.arrayBuffer(), await plain.wave.arrayBuffer());
    assert.deepEqual(result.receipt,plain.receipt);
    assert.equal(result.receipt.samples,2);
    const trace = result.bridgeTrace;
    assert.equal(Buffer.from(trace.bytes).toString(), forceRows);
    const data = windWindow(trace,undefined,0,0,4).series[0];
    assert.deepEqual(data.x,[1,2,3,4].map(i => i * 1000 / 96000));
    assert.deepEqual(data.y,[-3,4,0,0]);
    assert.equal(data.rms,2.5);
    assert.deepEqual(windWindow(trace,undefined,1,2,4).series[0].y,[1e-6,-2]);
    await assert.rejects(render(stringCard+'# truncated\n'), /line end/);
    await assert.rejects(render(stringCard.replace('96000','192000')), /clock and duration/);
  } finally { await app.cleanup(); }
});

test('G3 · force windows use the native string clock even without receiver bandwidth', () => {
  const plan = bridgeTracePlan(stringCard.replace('96000 4', '44100 6616'));
  const rows = Array.from({length:6616},(_,i) => `${i+1}\t${i ? '-2e0' : '7e0'}\n`);
  const trace = readBridgeTrace(Buffer.from('sample\tconnection_0_n\n' + rows.join('')),plan);
  assert.deepEqual(sourceReadings(trace,{renderer:'strings',sampleRateHz:44100,samples:6616},1/44100),
    {'Connection 0 (N RMS)':2});
  assert.ok(Math.abs(traceBands(trace,0,1).rms - 2) < 1e-10);
  assert.throws(() => traceBands(trace,0,2), /150 ms/);
});

test('G3 · same high force, weaker low band and a different solver clock change only the share', () => {
  const wav = {renderer:'strings',sampleRateHz:48000,samples:14400};
  const force = (rate, low) => {
    const rows = rate * 3 / 10;
    const data = Array.from({length:rows},(_,i) => {
      const t = (i+1) / rate;
      const n = i < rows / 2 ? 10 : low*Math.sin(2*Math.PI*1000*t) + 3*Math.sin(2*Math.PI*6000*t);
      return `${i+1}\t0e0\t${n.toExponential().replace('e+','e')}\n`;
    });
    return readBridgeTrace(Buffer.from('sample\tconnection_0_n\tconnection_1_n\n' + data.join('')), {rate,rows});
  };
  const a = force(48000,4), b = force(96000,1);
  const result = compareSourceAt(a,wav,b,wav,0.15,1);
  assert.equal(result.upperHz,12000);
  for (const [side,total] of [[result.a,25],[result.b,10]]) {
    assert.ok(Math.abs(side.rms - Math.sqrt(total/2)) < 1e-8);
    assert.ok(Math.abs(side.high - 3/Math.SQRT2) < 1e-8);
    assert.ok(Math.abs(side.highShare - 9/total) < 1e-8);
  }
  assert.deepEqual(compareSourceAt(a,wav,b,wav,0.15).a, {rms:0, high:0, highShare:null});
  assert.throws(() => compareSourceAt(a,wav,b,wav,0,1,true), /receiver band/);
  assert.throws(() => compareSourceAt(a,wav,b,wav,0,2), /source channel/);
  assert.throws(() => compareSourceAt(a,wav,b,wav,0.151), /150 ms/);
});

test('connection force import rejects shifted columns, skipped or extra samples and incomplete clocks', () => {
  const plan = bridgeTracePlan(stringCard);
  assert.equal(plan.outputRate,96000);
  assert.equal(plan.samples,4);
  const read = text => readBridgeTrace(Buffer.from(text),plan);
  assert.throws(() => read(forceRows.replace('_1_n','_2_n')),/network order/);
  assert.throws(() => read(forceRows.replace('\n3\t','\n4\t')),/sample 3/);
  assert.throws(() => read(forceRows.replace('1e-6','1e999')),/Invalid connection/);
  assert.throws(() => read(forceRows+'5\t0e0\t0e0\n'),/Extra/);
  assert.throws(() => bridgeTracePlan(stringCard.replace(' 4 ',' 3 '),true),/complete/);
  assert.throws(() => bridgeTracePlan(stringCard.replace(' 4 ',' 5000000 ')),/32 MiB/);
});

test('material-string HTTP output retains authored clocks and calibration without changing native source bytes', native, async () => {
  const app = await setup({withStrings:true, engine:null});
  try {
    for (const rate of [44100, 96000, 384000]) {
      const source = `frankensim-material-strings-v3\r\naudio ${rate} 2 20 128\r\n# test-native-rate ${rate}\n`;
      const response = await app.runBundle(serializeNativeExperiment(source, [], {renderer:'strings'}));
      assert.equal(response.status, 200);
      const wave = Buffer.from(await response.arrayBuffer()), receipt = JSON.parse(response.headers.get('x-native-pressure-receipt'));
      assert.equal(wave.readUInt32LE(24), rate); assert.equal(receipt.sampleRateHz, rate);
      assert.equal(receipt.fullScalePa, 20); assert.equal(receipt.samples, 2);
      const record = JSON.parse(await readFile(app.receipt, 'utf8'));
      assert.equal(record.bytes, Buffer.from(source).toString('base64'));
      assert.deepEqual(record.args, [join(record.cwd, 'input.performance'), join(record.cwd, 'output.wav'), '--self-contained']);
      await until(async () => !(await app.status()).busy);
    }
    for (const outputRate of [48000, 96000]) {
      const source = `frankensim-material-strings-v3\naudio 96000 4 20 128\n# test-native-rate ${outputRate}\n`;
      const response = await app.runBundle(serializeNativeExperiment(source, [], {renderer:'strings', decimate:true}));
      assert.equal(response.status, outputRate === 48000 ? 200 : 502);
      if (outputRate === 48000) assert.equal(Buffer.from(await response.arrayBuffer()).readUInt32LE(24), 48000);
      else assert.match((await response.json()).error, /output clock/);
      const record = JSON.parse(await readFile(app.receipt, 'utf8'));
      assert.equal(record.bytes, Buffer.from(source).toString('base64'));
      assert.deepEqual(record.args, [join(record.cwd, 'input.performance'), join(record.cwd, 'output.wav'), '--self-contained', '--decimate']);
      await until(async () => !(await app.status()).busy);
    }
  } finally { await app.cleanup(); }
});

test('lip and voice carry edited atmospheres, original comments and exact gas sources to their own native command', native, async () => {
  const app = await setup();
  try {
    const originalVoice = await readFile(new URL('../../../data/instruments/descriptions/voice/tom1999-a-C3-speech-comf-flanagan.performance', import.meta.url), 'utf8');
    assert.ok(originalVoice.startsWith('# Voice performance:'));
    for (const renderer of ['lip', 'voice']) {
      assert.equal(app.initial.renderers[renderer], true);
      assert.ok(app.initial.supportedSchemas.includes(`frankensim-${renderer}-performance-v1`));
      const original = renderer === 'voice' ? originalVoice
        : 'frankensim-lip-performance-v1\n# Synthetic transport witness; no acoustic claim\nambient moist_air 293.15 101325 0\n';
      const [ambient] = nativeGasRegions(original);
      const changed = editNativeGasRegion(original, ambient, {kind:'thermochemical', temperature:'310', pressure:'90000',
        basis:'mole', components:[{species:'source-N2', fraction:'0.8'}, {species:'source-He', fraction:'0.2'}]});
      const components = [0, 1].map(i => ({speciesPath:`gas/${i}/species`, nasa9Path:`gas/${i}/nasa9`, transportPath:`gas/${i}/transport`}));
      const names = components.flatMap(component => Object.values(component));
      const files = names.map((path, i) => ({path, bytes:Buffer.from([0, 255, i, 13, 10])}));
      const rate = renderer === 'lip' ? 16000 : 48000;
      const source = changed + `\n# read-files ${JSON.stringify(names)}\n# test-native-rate ${rate}\n`;
      const response = await app.runBundle(serializeNativeExperiment(source, files, {renderer,
        gasSources:{components, waterSpecies:null, phase:'frozen'}}));
      assert.equal(response.status, 200);
      const wav = Buffer.from(await response.arrayBuffer());
      assert.equal(wav.readUInt32LE(24), rate);
      const calibration = JSON.parse(response.headers.get('x-native-pressure-receipt'));
      assert.equal(calibration.renderer, renderer); assert.equal(calibration.sampleRateHz, rate);
      const record = JSON.parse(await readFile(app.receipt, 'utf8'));
      assert.equal(record.bytes, Buffer.from(source).toString('base64'));
      assert.deepEqual(record.args, [renderer, join(record.cwd, 'input.performance'), join(record.cwd, 'output.wav'),
        '--gas-water', 'none', '--gas-phase', 'frozen',
        ...components.flatMap(component => ['--gas-component', ...Object.values(component)])]);
      assert.deepEqual(record.files.map(file => [file.path, file.bytes]), files.map(file => [file.path, file.bytes.toString('base64')]));
      await until(async () => !(await app.status()).busy);
    }
  } finally { await app.cleanup(); }
});

test('mesh plates pass compiled material sections and edited thermochemical sources to the native plate command', native, async () => {
  const app = await setup({withMaterialCompiler:true});
  try {
    assert.equal(app.initial.renderers.plate, true);
    assert.ok(app.initial.supportedSchemas.includes('frankensim-plate-performance-v2'));
    const original = await readFile(new URL('../../../crates/fs-couple/examples/plate-mesh.performance', import.meta.url), 'utf8');
    const [ambient] = nativeGasRegions(original);
    const changed = editNativeGasRegion(original, ambient, {kind:'thermochemical', temperature:'310', pressure:'90000',
      basis:'mole', components:[{species:'source-N2', fraction:'0.8'}, {species:'source-He', fraction:'0.2'}]});
    const source = changed.replace(original.split('\n').find(line => line.startsWith('section ')),
      'section material isotropic 0.003 materials/plate.fsmatpk transport-witness T=310');
    const components = [0, 1].map(i => ({speciesPath:`gas/${i}/species`, nasa9Path:`gas/${i}/nasa9`, transportPath:`gas/${i}/transport`}));
    const gasFiles = components.flatMap(component => Object.values(component))
      .map((path, i) => ({path, bytes:Buffer.from([0, 255, i, 13, 10])}));
    const manifest = Buffer.from('original manifest transport witness\r\n'), table = Buffer.from('original material table transport witness\r\n');
    const files = [{path:'materials/manifest.tsv', bytes:manifest}, {path:'materials/properties.tsv', bytes:table}, ...gasFiles];
    const materialState = {chemistry:'synthetic', phase:'solid', process:'transport-witness', revision:0};
    const response = await app.runBundle(serializeNativeExperiment(source, files, {renderer:'plate',
      materialManifests:[{packPath:'materials/plate.fsmatpk', manifestPath:'materials/manifest.tsv', materialState}],
      gasSources:{components, waterSpecies:null, phase:'frozen'}}));
    assert.equal(response.status, 200);
    const wav = Buffer.from(await response.arrayBuffer());
    assert.equal(wav.readUInt32LE(24), 48000);
    const calibration = JSON.parse(response.headers.get('x-native-pressure-receipt'));
    assert.equal(calibration.renderer, 'plate'); assert.equal(calibration.fullScalePa, 1);
    const record = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(record.bytes, Buffer.from(source).toString('base64'));
    assert.deepEqual(record.args, ['plate', join(record.cwd, 'input.performance'), join(record.cwd, 'output.wav'),
      '--gas-water', 'none', '--gas-phase', 'frozen',
      ...components.flatMap(component => ['--gas-component', ...Object.values(component)])]);
    const compiled = Buffer.concat([Buffer.from('compiled transport witness\0'), manifest, table]);
    assert.deepEqual(record.files.map(file => [file.path, file.bytes]),
      [['materials/plate.fsmatpk', compiled.toString('base64')], ...gasFiles.map(file => [file.path, file.bytes.toString('base64')])]);
    const compiler = JSON.parse(await readFile(app.compilerReceipt, 'utf8'));
    assert.deepEqual(compiler.args.slice(-5), ['--material-state', 'synthetic', 'solid', 'transport-witness', '0']);
    assert.equal(compiler.manifest, manifest.toString('base64')); assert.equal(compiler.table, table.toString('base64'));
  } finally { await app.cleanup(); }
});

test('lip, voice and plate refuse unsupported decimation and unbound sources before invoking the native executable', native, async () => {
  const app = await setup();
  try {
    for (const renderer of ['lip', 'voice', 'plate']) {
      const source = `frankensim-${renderer}-performance-v${renderer === 'plate' ? 2 : 1}\n`;
      for (const options of [{decimate:true}, {gasSources:{components:[{speciesPath:'../outside', nasa9Path:'n', transportPath:'t'}],
        waterSpecies:null, phase:'frozen'}}, {stringProfiles:{}}]) {
        const response = await app.runBundle(serializeNativeExperiment(source, [], {renderer, ...options}));
        assert.equal(response.status, 400);
        await response.arrayBuffer();
        await until(async () => !(await app.status()).busy);
      }
    }
    await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
    const response = await app.runBundle(serializeNativeExperiment('frankensim-lip-performance-v1\n# test-refuse\n', [], {renderer:'lip'}));
    assert.equal(response.status, 400);
    assert.match((await response.json()).error, /synthetic parser refusal/);
  } finally { await app.cleanup(); }
});

test('research voice rig preserves original inputs, reports flow and keeps its WAV outside calibrated site comparisons', native, async () => {
  const app = await setup({withVoiceRig:true, engine:null});
  try {
    assert.equal(app.initial.renderers.voice, false);
    assert.equal(app.initial.renderers['voice-rig'], true);
    const request = (path, options) => fetch(app.url + path, options);
    const options = {renderer:'voice-rig'};
    for (const [name, hz] of [['11-bass-s-rig-1003mW-stevens', 40000], ['12-schoen-sh-rig-501mW-stevens', 26000]]) {
      const original = await readFile(new URL(`../../../data/instruments/descriptions/voice/dvtd-s1-${name}.performance`, import.meta.url), 'utf8');
      const result = await renderNativePerformance(original, [], app.initial, options, undefined, request);
      const record = JSON.parse(await readFile(app.receipt, 'utf8'));
      assert.deepEqual(record.args, [join(record.cwd, 'input.performance'), join(record.cwd, 'output.wav')]);
      assert.equal(record.bytes, Buffer.from(original).toString('base64'));
      assert.equal(Buffer.from(await result.wave.arrayBuffer()).readUInt32LE(24), hz);
      assert.equal(result.receipt, null);
      assert.equal(result.voiceRig.output_rate_hz, hz);
      assert.equal(result.voiceRig.clipped, 1);
      assert.equal(result.voiceRig.mean_glottal_flow_last_2_s_m3_s, 0.0003);
      await until(async () => !(await app.status()).busy);
    }
    const card = 'frankensim-voice-performance-v1\naudio 40000 120000 1\n# test-mismatch\n';
    await assert.rejects(renderNativePerformance(card, [], app.initial, options, undefined, request), /measurements do not match/);
    await assert.rejects(renderNativePerformance(card, [], {...app.initial, renderers:{}}, options), /FSIM_VOICE_RIG/);
    assert.throws(() => validateInput(Buffer.from(serializeNativeExperiment(card, [], {...options, decimate:true})), true), /decimation/);
    assert.throws(() => validateInput(Buffer.from(serializeNativeExperiment(card, [{path:'gas', bytes:source()}], options)), true), /self-contained/);
  } finally { await app.cleanup(); }
});

test('voice and plate outputs keep the native 48 kHz requirement while lip output retains its own clock', native, async () => {
  const app = await setup();
  try {
    for (const renderer of ['voice', 'plate']) {
      const response = await app.runBundle(serializeNativeExperiment(`frankensim-${renderer}-performance-v${renderer === 'plate' ? 2 : 1}\n# test-wrong-rate\n`, [], {renderer}));
      assert.equal(response.status, 502); assert.match((await response.json()).error, /output clock/);
      await until(async () => !(await app.status()).busy);
    }
  } finally { await app.cleanup(); }
});

test('original shell assembly sources reach the same native string renderer without browser lowering', native, async () => {
  const app = await setup({withStrings:true, engine:null, timeoutMs:7200000});
  try {
    assert.equal(app.initial.timeoutMs, 7200000, 'a declared full-body budget is not capped at ten minutes');
    const names = ['geometry/shell.tsv', 'geometry/choices.assembly', 'materials/body.pack'];
    const bytes = Buffer.from('frankensim-material-strings-v3\n# read-files ' + JSON.stringify(names) + '\n');
    const files = names.map((name, index) => [name, Buffer.from(`original source ${index}\r\n`)]);
    const packet = JSON.parse(bundle(bytes, files));
    packet.renderer = 'strings'; packet.decimate = true;
    packet.stringProfiles = {shellTablePath:names[0], shellOptionsPath:names[1]};
    packet.coatingStrainGuard = {maximumBytes:536870912, maximumWork:1000000000000};
    const response = await app.runBundle(JSON.stringify(packet));
    assert.equal(response.status, 200);
    assert.equal((await response.arrayBuffer()).byteLength, 48);
    const receipt = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(receipt.bytes, bytes.toString('base64'));
    assert.deepEqual(receipt.args, [join(receipt.cwd, 'input.performance'), join(receipt.cwd, 'output.wav'),
      '--self-contained', '--decimate', ...names.flatMap(name => ['--attached-source', name]),
      '--shell-table', names[0], '--assembly-options', names[1],
      '--coating-strain-guard', '536870912', '1000000000000']);
    assert.deepEqual(receipt.files.map(file => [file.path, file.bytes]),
      files.map(([path, content]) => [path, content.toString('base64')]));
  } finally { await app.cleanup(); }
  assert.throws(() => createNativeWindServer({timeoutMs:14400001}), /Invalid local rendering budget/);
});

test('resolved gas fields and material sources run through their own native command unchanged', native, async () => {
  const app = await setup({timeoutMs:120000});
  try {
    assert.equal(app.initial.renderers.resolved, true);
    assert.equal(app.initial.timeoutMs, 120000);
    assert.ok(app.initial.supportedSchemas.includes('frankensim-resolved-dg-performance-v1'));
    const names = ['fields/initial.txt', 'wall.fsmatpk', 'gas/species', 'gas/nasa9', 'gas/transport'];
    const bytes = Buffer.from('frankensim-resolved-dg-performance-v1\r\n# read-files '
      + JSON.stringify(names) + '\r\n# original physical states µ\r\n');
    const files = names.map((name, i) => [name, Buffer.from([0, 255, i, 13, 10])]);
    const packet = JSON.parse(bundle(bytes, files));
    packet.renderer = 'resolved'; packet.decimate = true;
    packet.gasSources = {components:[{speciesPath:'gas/species', nasa9Path:'gas/nasa9',
      transportPath:'gas/transport'}], waterSpecies:null, phase:'frozen'};
    const response = await app.runBundle(JSON.stringify(packet));
    assert.equal(response.status, 200); assert.equal((await response.arrayBuffer()).byteLength, 48);
    const record = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(record.bytes, bytes.toString('base64'));
    assert.deepEqual(record.args, ['resolved', join(record.cwd, 'input.performance'), join(record.cwd, 'output.wav'),
      '--self-contained', '--decimate', ...names.flatMap(name => ['--attached-source', name]),
      '--gas-water', 'none', '--gas-phase', 'frozen', '--gas-component', 'gas/species', 'gas/nasa9', 'gas/transport']);
    assert.deepEqual(record.files.map(file => [file.path, file.bytes]), files.map(([path, bytes]) => [path, bytes.toString('base64')]));
  } finally { await app.cleanup(); }
});


test('edited resolved named mixtures reach the native service as the exact portable source', native, async () => {
  const app = await setup();
  try {
    const original = await readFile(new URL('../../../crates/fs-couple/examples/resolved-dg-radiating-mouth.performance', import.meta.url), 'utf8');
    const source = original.replace('fluid_limits 144 250 600', 'fluid_limits 144 280 320');
    const primary = nativeGasRegions(source).find(region => region.key === 'gas');
    const values = {kind:'mixture', temperature:'310', pressure:'90000', basis:'mass',
      components:[{species:'N2', fraction:'0.7'}, {species:'O2', fraction:'0.2'}, {species:'He', fraction:'0.1'}]};
    const changed = editNativeGasRegion(source, primary, values, true);
    assert.equal(changed, source.replace('gas dry-air 300 100000',
      'gas mixture 310 90000 mass 3 N2 0.7 O2 0.2 He 0.1')
      .replace('dg_exterior 300 100000 0', 'dg_exterior 300 90000 0'));
    const response = await app.runBundle(serializeNativeExperiment(changed, [], {renderer:'resolved', decimate:true}));
    assert.equal(response.status, 200);
    assert.equal((await response.arrayBuffer()).byteLength, 48);
    const record = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(record.bytes, Buffer.from(changed).toString('base64'));
    assert.deepEqual(record.args, ['resolved', join(record.cwd, 'input.performance'),
      join(record.cwd, 'output.wav'), '--self-contained', '--decimate']);
    assert.deepEqual(record.files, []);
  } finally { await app.cleanup(); }
});

test('renderer and profile declarations refuse mismatched schemas, unlisted paths and arbitrary flags', () => {
  const bytes = Buffer.from('frankensim-material-strings-v1\nopaque');
  for (const renderer of ['strings', 'wind', 'resolved', 'shell', null]) {
    const packet = {...JSON.parse(bundle(bytes, [['body.profile', Buffer.from('original')]])), renderer};
    if (renderer === 'strings') {
      assert.equal(validateInput(Buffer.from(JSON.stringify(packet)), true).renderer, 'strings');
      for (const stringProfiles of [{bodyPath:'missing'}, {stopPath:'../body.profile'}, {observerStore:'body.profile'}, {bodyPath:null}])
        assert.throws(() => validateInput(Buffer.from(JSON.stringify({...packet, stringProfiles})), true), /String profiles/);
    } else assert.throws(() => validateInput(Buffer.from(JSON.stringify(packet)), true));
  }
  const wind = {...JSON.parse(bundle(source(), [['body.profile', Buffer.from('original')]])), stringProfiles:{bodyPath:'body.profile'}};
  assert.throws(() => validateInput(Buffer.from(JSON.stringify(wind)), true), /String profiles/);
  const resolved = {...JSON.parse(bundle(Buffer.from('frankensim-resolved-dg-performance-v1\n'))), renderer:'resolved'};
  assert.equal(validateInput(Buffer.from(JSON.stringify(resolved)), true).renderer, 'resolved');
  for (const renderer of ['wind', 'strings'])
    assert.throws(() => validateInput(Buffer.from(JSON.stringify({...resolved, renderer})), true));
  assert.throws(() => validateInput(Buffer.from(JSON.stringify({...resolved, stringProfiles:{}})), true), /String profiles/);
});

test('string source packets cannot fall back to the wind executable', native, async () => {
  const app = await setup();
  try {
    const packet = {...JSON.parse(bundle(Buffer.from('frankensim-material-strings-v3\nopaque'))), renderer:'strings'};
    const response = await app.runBundle(JSON.stringify(packet));
    assert.equal(response.status, 503);
    assert.match((await response.json()).error, /material-string executable/);
    await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
  } finally { await app.cleanup(); }
});

test('transport retains exact UTF-8 and admits the original native wind source families', () => {
  const bytes = source(); assert.equal(validateSource(bytes), bytes);
  const flute = Buffer.from('frankensim-flue-dg-performance-v1\nopaque'); assert.equal(validateSource(flute), flute);
  const nolle = Buffer.from('frankensim-flue-performance-v1\nopaque'); assert.equal(validateSource(nolle), nolle);
  for (const bad of [Buffer.alloc(0), Buffer.from([0xff]), Buffer.from('frankensim-material-strings-v1\nunsupported'), Buffer.alloc(MAX_SOURCE_BYTES + 1)])
    assert.throws(() => validateSource(bad));
  assert.throws(() => createNativeWindServer({engine:'relative-executable'}), /absolute/);
});

test('loopback status/static service, token, origin and confined assets', native, async () => {
  const app = await setup({engine:'/nonexistent/music_render'});
  try {
    assert.equal(app.initial.available, false); assert.equal(app.initial.busy, false);
    assert.equal(app.initial.maximumSourceBytes, MAX_SOURCE_BYTES);
    assert.equal((await app.run()).status, 503);
    assert.match(await (await fetch(app.url)).text(), /Synthetic adapter test/);
    await writeFile(join(app.dir, 'private.js'), 'private'); await symlink(join(app.dir, 'private.js'), join(app.dir, 'dist', 'leak.js'));
    assert.equal((await fetch(app.url + '/leak.js')).status, 404);
    assert.equal((await fetch(app.url + '/api/native-wind/status', {headers:{Origin:'https://example.com'}})).status, 403);
    const forbiddenHost = await new Promise(resolve => http.get(app.url + '/api/native-wind/status',
      {headers:{Host:'attacker.example'}}, res => {res.resume(); resolve(res.statusCode);}));
    assert.equal(forbiddenHost, 403);
    assert.equal((await app.run(source(), {headers:{'Content-Type':'text/plain'}})).status, 403);
    assert.equal((await app.run(source(), {headers:{'Content-Type':'application/octet-stream', 'X-Native-Wind-Token':app.initial.token}})).status, 415);
    assert.equal((await fetch(app.url + '/api/execute')).status, 404);
  } finally { await app.cleanup(); }
});

test('built MIDI and opaque binary assets retain their bytes without opening paths outside dist', native, async () => {
  const app = await setup({engine:'/nonexistent/music_render'});
  try {
    const bytes = Buffer.from([77, 84, 104, 100, 0, 255, 128, 1]);
    for (const [name, type] of [['phrase.mid', 'audio/midi'], ['phrase.midi', 'audio/midi'], ['body.fsb', 'application/octet-stream']]) {
      await writeFile(join(app.dir, 'dist', name), bytes);
      const response = await fetch(app.url + '/' + name);
      assert.equal(response.status, 200); assert.equal(response.headers.get('content-type'), type);
      assert.equal(response.headers.get('content-length'), String(bytes.length)); assert.equal(response.headers.get('accept-ranges'), 'bytes');
      assert.deepEqual(Buffer.from(await response.arrayBuffer()), bytes);
    }
    const head = await fetch(app.url + '/phrase.mid', {method:'HEAD', headers:{Range:'bytes=1-2'}});
    assert.equal(head.status, 200); assert.equal(head.headers.get('content-type'), 'audio/midi');
    assert.equal(head.headers.get('content-length'), String(bytes.length)); assert.equal((await head.arrayBuffer()).byteLength, 0);
    await writeFile(join(app.dir, 'private.fsb'), bytes);
    await symlink(join(app.dir, 'private.fsb'), join(app.dir, 'dist', 'leak.fsb'));
    await writeFile(join(app.dir, 'dist', '.hidden.fsb'), bytes);
    for (const path of ['/leak.fsb', '/.hidden.fsb', '/%2e%2e%2fprivate.fsb'])
      assert.equal((await fetch(app.url + path)).status, 404);
  } finally { await app.cleanup(); }
});

test('static audio serves single byte ranges, suffixes, full fallbacks and unsatisfiable 416 responses', native, async () => {
  const app = await setup({engine:'/nonexistent/music_render'});
  try {
    const bytes = Buffer.from('0123456789abcdef');
    await writeFile(join(app.dir, 'dist', 'clip.wav'), bytes);
    for (const [range, start, end] of [['bytes=2-5', 2, 5], ['bytes=10-', 10, 15],
      ['bytes=-3', 13, 15], ['bytes=14-99', 14, 15], ['bytes=-99', 0, 15]]) {
      const response = await fetch(app.url + '/clip.wav', {headers:{Range:range}});
      assert.equal(response.status, 206); assert.equal(response.headers.get('content-type'), 'audio/wav');
      assert.equal(response.headers.get('content-range'), `bytes ${start}-${end}/${bytes.length}`);
      assert.equal(response.headers.get('content-length'), String(end - start + 1));
      assert.deepEqual(Buffer.from(await response.arrayBuffer()), bytes.subarray(start, end + 1));
    }
    for (const range of ['bytes=16-', 'bytes=-0', 'bytes=9-2']) {
      const response = await fetch(app.url + '/clip.wav', {headers:{Range:range}});
      assert.equal(response.status, 416); assert.equal(response.headers.get('content-range'), 'bytes */16');
      assert.equal(response.headers.get('content-length'), '0'); assert.equal((await response.arrayBuffer()).byteLength, 0);
    }
    for (const headers of [{Range:'bytes=0-1,4-5'}, {Range:'items=1-3'}, {Range:'bytes=0-1', 'If-Range':'"unknown"'}]) {
      const response = await fetch(app.url + '/clip.wav', {headers}); assert.equal(response.status, 200);
      assert.equal(response.headers.get('content-length'), '16'); assert.deepEqual(Buffer.from(await response.arrayBuffer()), bytes);
    }
    await writeFile(join(app.dir, 'dist', 'empty.bin'), Buffer.alloc(0));
    const empty = await fetch(app.url + '/empty.bin'); assert.equal(empty.status, 200); assert.equal(empty.headers.get('content-length'), '0');
    const range = await fetch(app.url + '/empty.bin', {headers:{Range:'bytes=0-'}});
    assert.equal(range.status, 416); assert.equal(range.headers.get('content-range'), 'bytes */0');
  } finally { await app.cleanup(); }
});

test('exact native arguments and bytes, private cwd, real returned WAV and cleanup', native, async () => {
  const app = await setup();
  try {
    const bytes = source(), response = await app.run(bytes);
    assert.equal(response.status, 200); assert.match(response.headers.get('content-type'), /^audio\/wav/);
    const wave = Buffer.from(await response.arrayBuffer()); assert.equal(wave.toString('ascii', 0, 4), 'RIFF'); assert.equal(wave.length, 48);
    const receipt = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(receipt.bytes, bytes.toString('base64')); assert.equal(receipt.args.length, 4); assert.equal(receipt.args[0], 'wind');
    assert.equal(receipt.args[1], join(receipt.cwd, 'input.performance')); assert.equal(receipt.args[2], join(receipt.cwd, 'output.wav'));
    assert.equal(receipt.args[3], '--self-contained');
    assert.ok(isAbsolute(receipt.cwd)); assert.ok(receipt.cwd.startsWith(await realpath(app.tempRoot) + '/'));
    assert.equal(receipt.directoryMode, 0o700); assert.equal(receipt.sourceMode, 0o600);
    await until(async () => !(await app.status()).busy); assert.deepEqual(await readdir(app.tempRoot), []);
  } finally { await app.cleanup(); }
});

test('one active render; native refusal, malformed WAV and output/log limits never publish audio', native, async () => {
  const app = await setup({maximumOutputBytes:1024});
  try {
    const first = app.run(source('test-delay'));
    await until(async () => (await app.status()).busy);
    assert.equal((await app.run()).status, 409); assert.equal((await first).status, 200);
    await until(async () => !(await app.status()).busy);
    for (const [mode, status, message] of [['test-refuse', 400, /synthetic parser refusal/],
      ['test-invalid', 502, /WAV/], ['test-large', 502, /output limit/], ['test-log', 502, /diagnostics/]]) {
      const response = await app.run(source(mode)); assert.equal(response.status, status);
      assert.match(response.headers.get('content-type'), /application\/json/); assert.match((await response.json()).error, message);
      assert.equal((await app.status()).busy, false); assert.deepEqual(await readdir(app.tempRoot), []);
    }
  } finally { await app.cleanup(); }
});

test('bounded source uploads including chunked bodies', native, async () => {
  const app = await setup();
  try {
    const complete = [];
    app.server.prependListener('request', (req, res) => {
      if (req.method === 'POST') res.once('finish', () => complete.push(req.complete));
    });
    const fixed = await app.run(Buffer.alloc(MAX_SOURCE_BYTES + 1));
    assert.equal(fixed.status, 413);
    assert.match((await fixed.json()).error, /request limit/);
    const result = await new Promise((accept, reject) => {
      const req = http.request(app.url + '/api/native-wind/render', {method:'POST', headers:{
        'Content-Type':'text/plain', 'X-Native-Wind-Token':app.initial.token, 'Transfer-Encoding':'chunked'}}, res => {
          res.resume(); res.once('end', () => accept(res.statusCode)); });
      req.on('error', reject); req.write(Buffer.alloc(MAX_SOURCE_BYTES)); req.end(Buffer.from('x'));
    });
    assert.equal(result, 413); await until(async () => !(await app.status()).busy);
    assert.deepEqual(complete, [true, true], 'closing during a write can reset the client before it reads the 413');
    assert.deepEqual(await readdir(app.tempRoot), []);
    await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
    assert.equal((await app.run()).status, 200);
  } finally { await app.cleanup(); }
});

test('a stalled oversized upload gets a bounded refusal without occupying the renderer', native, async () => {
  const app = await setup({timeoutMs:200});
  try {
    const status = await new Promise((accept, reject) => {
      const req = http.request(app.url + '/api/native-wind/render', {method:'POST', signal:AbortSignal.timeout(3000),
        headers:{'Content-Type':'text/plain', 'X-Native-Wind-Token':app.initial.token,
          'Content-Length':MAX_SOURCE_BYTES + 1}}, res => {
        res.resume(); res.once('end', () => accept(res.statusCode));
      });
      req.on('error', reject);
      req.flushHeaders();
    });
    assert.equal(status, 413);
    assert.equal((await app.status()).busy, false);
    await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
  } finally { await app.cleanup(); }
});

test('timeout, browser abort and shutdown kill the child and remove its private files', native, async () => {
  const timed = await setup({timeoutMs:500});
  try { const result = await timed.run(source('test-hang')); assert.equal(result.status, 504);
    assert.match((await result.json()).error, /execution budget/); assert.equal((await timed.status()).busy, false);
    const record = JSON.parse(await readFile(timed.receipt, 'utf8')); assert.throws(() => process.kill(record.pid, 0));
    assert.deepEqual(await readdir(timed.tempRoot), []);
  } finally { await timed.cleanup(); }
  for (const shutdown of [false, true]) {
    const app = await setup(), controller = new AbortController();
    try {
      const pending = app.run(source('test-hang'), {signal:controller.signal}).catch(e => e);
      await until(async () => { try { await readFile(app.receipt); return true; } catch { return false; } });
      const record = JSON.parse(await readFile(app.receipt, 'utf8'));
      if (shutdown) await app.shutdown(); else controller.abort();
      await pending;
      if (!shutdown) await until(async () => !(await app.status()).busy);
      assert.throws(() => process.kill(record.pid, 0)); assert.deepEqual(await readdir(app.tempRoot), []);
    } finally { await app.cleanup(); }
  }
});

test('material valve source and nested binary packs reach the native process without translation', native, async () => {
  const app = await setup();
  try {
    const paths = ['materials/reed.fsmcdpk', 'materials/wall.fsmcdpk'];
    const bytes = Buffer.from('frankensim-material-modal-dg-valve-v1\n# read-files ' + JSON.stringify(paths) + '\n# µ source\n');
    const first = Buffer.from([0, 255, 128, 13, 10, 39, 36, 40, 41]);
    const second = Buffer.from('independent source material bytes');
    assert.equal(app.initial.maximumAttachments, MAX_ATTACHMENTS);
    assert.equal(app.initial.maximumAttachmentFileBytes, MAX_ATTACHMENT_FILE_BYTES);
    const response = await app.runBundle(bundle(bytes, [[paths[0], first], [paths[1], second]]));
    assert.equal(response.status, 200);
    assert.equal((await response.arrayBuffer()).byteLength, 48);
    const record = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(record.bytes, bytes.toString('base64'));
    assert.deepEqual(record.files, [
      {path:paths[0], bytes:first.toString('base64'), mode:0o600},
      {path:paths[1], bytes:second.toString('base64'), mode:0o600},
    ]);
    assert.equal(record.args[0], 'wind');
    assert.deepEqual(record.args.slice(3), ['--self-contained', '--attached-source', paths[0], '--attached-source', paths[1]]);
    await until(async () => !(await app.status()).busy);
    assert.deepEqual(await readdir(app.tempRoot), []);
    // A material swap is only a source-byte change; no CLI flags or PCM gain change.
    const replacement = Buffer.from([91, 4, 3, 2, 1, 0]);
    assert.equal((await app.runBundle(bundle(bytes, [[paths[0], replacement], [paths[1], second]]))).status, 200);
    const swapped = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(swapped.files[0].bytes, replacement.toString('base64'));
    assert.equal(swapped.bytes, record.bytes); assert.equal(swapped.args.length, 8);
  } finally { await app.cleanup(); }
});

test('attachment envelopes refuse traversal, collisions, malformed bytes and excess files before execution', native, async () => {
  const app = await setup();
  try {
    const one = Buffer.from([1,2,3]);
    for (const path of ['../outside', '/absolute', 'a/../b', 'a//b', 'a\\b', 'a:b',
      '.hidden', 'a/.hidden', 'a b', '-flag', 'input.performance', 'output.wav', 'output.provenance.json', 'input.performance/child']) {
      const response = await app.runBundle(bundle(source(), [[path, one]]));
      assert.equal(response.status, 400, path);
    }
    for (const paths of [['same', 'same'], ['parent', 'parent/child'], ['parent/child', 'parent']]) {
      assert.equal((await app.runBundle(bundle(source(), paths.map(path => [path, one])))).status, 400);
    }
    const malformed = JSON.parse(bundle().toString());
    for (const bytes of ['AA=A', 'AB==', 'abc', '!!!!', '']) {
      malformed.attachments = [{path:'wall.fsmcdpk', bytes}];
      assert.equal((await app.runBundle(Buffer.from(JSON.stringify(malformed)))).status, 400);
    }
    assert.equal((await app.runBundle(bundle(source(), Array.from({length:MAX_ATTACHMENTS+1}, (_, i) => [String(i), one])))).status, 400);
    await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
    assert.deepEqual(await readdir(app.tempRoot), []);
  } finally { await app.cleanup(); }
});

test('native missing-file refusal is visible and failed source jobs keep no attachments', native, async () => {
  const app = await setup();
  try {
    const bytes = Buffer.from('frankensim-material-modal-dg-valve-v1\n# read-files ["missing.fsmcdpk"]\n');
    const response = await app.runBundle(bundle(bytes, [['different.fsmcdpk', Buffer.from([1])]]));
    assert.equal(response.status, 400); assert.match((await response.json()).error, /Native renderer refused/);
    assert.deepEqual(await readdir(app.tempRoot), []);
  } finally { await app.cleanup(); }
});

test('source and per-file byte budgets apply to the decoded attachment envelope', () => {
  const packet = bundle(source(), [['wall.fsmcdpk', Buffer.alloc(MAX_ATTACHMENT_FILE_BYTES + 1, 7)]]);
  assert.throws(() => validateInput(packet, true), /byte limit|base64/);
  assert.throws(() => validateInput(bundle(Buffer.alloc(MAX_SOURCE_BYTES + 1, 97)), true), /byte limit|base64/);
  assert.throws(() => validateInput(Buffer.from([0xff]), true), /UTF-8 JSON/);
});

test('native decimation is explicit while original source clocks and bytes stay unchanged', native, async () => {
  const app = await setup();
  try {
    const bytes = Buffer.from('frankensim-flue-dg-performance-v1\nconfig 96000 96 37 0.2 1e-5\n');
    const packet = JSON.parse(bundle(bytes).toString());
    packet.decimate = true;
    const response = await app.runBundle(Buffer.from(JSON.stringify(packet)));
    assert.equal(response.status, 200);
    assert.equal((await response.arrayBuffer()).byteLength, 48);
    const record = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(record.bytes, bytes.toString('base64'));
    assert.deepEqual(record.args.slice(3), ['--self-contained', '--decimate']);
    for (const value of [1, 'true', null]) {
      packet.decimate = value;
      assert.throws(() => validateInput(Buffer.from(JSON.stringify(packet)), true), /decimation/);
    }
    delete packet.decimate; packet.gain = 2;
    assert.throws(() => validateInput(Buffer.from(JSON.stringify(packet)), true), /unsupported fields/);
  } finally { await app.cleanup(); }
});

test('gas declarations bind only explicitly attached original pack bytes and fixed native arguments', native, async () => {
  const app = await setup();
  try {
    assert.equal(app.initial.supportsGasSources, true);
    const paths = ['gas/custom.species', 'gas/custom.nasa9', 'gas/custom.transport'];
    const bytes = Buffer.from('frankensim-flue-performance-v1\n# read-files ' + JSON.stringify(paths) + '\n');
    const originals = paths.map((path, index) => [path, Buffer.from([0, 255, index, 13, 10])]);
    const packet = JSON.parse(bundle(bytes, originals).toString());
    packet.gasSources = {components:[{speciesPath:paths[0], nasa9Path:paths[1], transportPath:paths[2]}],
      waterSpecies:null, phase:'frozen'};
    const response = await app.runBundle(Buffer.from(JSON.stringify(packet)));
    assert.equal(response.status, 200); assert.equal((await response.arrayBuffer()).byteLength, 48);
    const record = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(record.bytes, bytes.toString('base64'));
    assert.deepEqual(record.files, originals.map(([path, bytes]) => ({path, bytes:bytes.toString('base64'), mode:0o600})));
    assert.deepEqual(record.args.slice(3), ['--self-contained',
      ...paths.flatMap(path => ['--attached-source', path]),
      '--gas-water', 'none', '--gas-phase', 'frozen', '--gas-component', ...paths]);
    await until(async () => !(await app.status()).busy);
    assert.deepEqual(await readdir(app.tempRoot), []);
  } finally { await app.cleanup(); }
});

test('gas associations refuse missing source paths and absent phase or water policy before execution', () => {
  const paths = ['gas/s', 'gas/n', 'gas/t'];
  const base = JSON.parse(bundle(source(), paths.map(path => [path, Buffer.from([1])])).toString());
  const component = {speciesPath:paths[0], nasa9Path:paths[1], transportPath:paths[2]};
  const valid = {components:[component], waterSpecies:null, phase:'frozen'};
  const packet = gasSources => Buffer.from(JSON.stringify({...base, gasSources}));
  assert.deepEqual(validateInput(packet(valid), true).gasSources, valid);
  assert.equal(validateInput(packet({...valid, phase:'liquid-water', waterSpecies:'authored-water'}), true).gasSources.waterSpecies, 'authored-water');
  for (const bad of [null, [], {}, {...valid, phase:undefined}, {...valid, waterSpecies:undefined},
    {...valid, waterSpecies:''}, {...valid, waterSpecies:'none'}, {...valid, waterSpecies:'two words'},
    {...valid, phase:'liquid-water'}, {...valid, phase:'automatic'}, {...valid, components:[]},
    {...valid, components:Array.from({length:129}, () => component)}, {...valid, arbitraryFlag:'--gain'},
    {...valid, components:[{...component, speciesPath:'../outside'}]},
    {...valid, components:[{...component, nasa9Path:'unlisted.nasa9'}]},
    {...valid, components:[{...component, transportPath:undefined}]},
    {...valid, components:[{...component, modelCoefficients:[1, 2, 3]}]}]) {
    assert.throws(() => validateInput(packet(bad), true), /[Gg]as|[Ee]very gas|[Cc]hoose an explicit|liquid-water/);
  }
});

function finiteGasPacket(mode = '') {
  const paths = ['materials/wire.pack', 'gas/local.gas', 'gas/reservoir.gas', 'gas/species', 'gas/nasa9', 'gas/transport'];
  const bytes = Buffer.from('frankensim-finite-gas-string-v1\r\n# read-files ' + JSON.stringify(paths)
    + '\r\n# original temperature and feedback source µ\r\n' + mode + '\r\n');
  const files = paths.map((path, i) => [path, Buffer.from([0, 255, i, 13, 10])]);
  const packet = {...JSON.parse(bundle(bytes, files)), renderer:'finite-gas-string', decimate:false,
    finiteGasString:{solidPath:paths[0], gasRecordPath:paths[1]},
    gasSources:{components:[{speciesPath:paths[3], nasa9Path:paths[4], transportPath:paths[5]}],
      waterSpecies:null, phase:'frozen'}};
  return {packet, paths, files, bytes};
}

test('finite-gas strings run the existing executable with exact physical inputs and return calibrated WAV plus CSV', native, async () => {
  const app = await setup({withFiniteGasString:true, engine:null});
  try {
    assert.equal(app.initial.available, true);
    assert.equal(app.initial.renderers['finite-gas-string'], true);
    assert.equal(app.initial.renderers.wind, false);
    assert.equal(app.initial.maximumHistoryBytes, 16 * 1024 * 1024);
    assert.ok(app.initial.supportedSchemas.includes('frankensim-finite-gas-string-v1'));
    const f = finiteGasPacket();
    const response = await app.runBundle(JSON.stringify(f.packet));
    assert.equal(response.status, 200); assert.match(response.headers.get('content-type'), /application\/json/);
    const result = await response.json();
    assert.equal(result.format, 'frankensim-finite-gas-string-result-v1');
    const wave = Buffer.from(result.wave, 'base64');
    assert.equal(wave.length, 48); assert.equal(wave.readUInt32LE(24), 48000);
    assert.equal(Buffer.from(result.history, 'base64').toString(), 'time_s,pressure_pa\r\n0.000020833333333333333,0\r\n');
    assert.equal(result.receipt.renderer, 'finite-gas-string');
    assert.equal(result.receipt.samples, 2); assert.equal(result.receipt.fullScalePa, 0.01);
    const record = JSON.parse(await readFile(app.receipt, 'utf8'));
    assert.equal(record.bytes, f.bytes.toString('base64'));
    assert.deepEqual(record.args, [join(record.cwd, 'input.performance'), f.paths[0], join(record.cwd, 'output.wav'),
      '--gas-record', f.paths[1], '--self-contained', '--history-output', join(record.cwd, 'output.history.csv'),
      '--require-sample-rate', '48000', ...f.paths.flatMap(path => ['--attached-source', path]),
      '--gas-water', 'none', '--gas-phase', 'frozen', '--gas-component', ...f.paths.slice(3)]);
    assert.deepEqual(record.files.map(file => [file.path, file.bytes]), f.files.map(([path, bytes]) => [path, bytes.toString('base64')]));
    await until(async () => !(await app.status()).busy);
    assert.deepEqual(await readdir(app.tempRoot), []);
    assert.equal((await app.run()).status, 503, 'finite-gas rendering cannot substitute for a missing wind executable');
  } finally { await app.cleanup(); }
});

test('an unconfigured finite-gas executable refuses without substituting another performer', native, async () => {
  const app = await setup({withStrings:true});
  try {
    assert.equal(app.initial.renderers['finite-gas-string'], false);
    const response = await app.runBundle(JSON.stringify(finiteGasPacket().packet));
    assert.equal(response.status, 503); assert.match((await response.json()).error, /finite.gas/i);
    await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
  } finally { await app.cleanup(); }
});

test('finite-gas history, sample-rate and calibration failures never return a partial experiment', native, async () => {
  const app = await setup({withFiniteGasString:true, maximumHistoryBytes:64});
  try {
    assert.equal(app.initial.maximumHistoryBytes, 64);
    for (const mode of ['test-history-large', 'test-history-invalid', 'test-history-missing', 'test-no-calibration', 'test-wrong-rate']) {
      const response = await app.runBundle(JSON.stringify(finiteGasPacket(mode).packet));
      assert.equal(response.status, 502, mode);
      const result = await response.json();
      assert.equal(typeof result.error, 'string'); assert.equal(result.wave, undefined); assert.equal(result.history, undefined);
      await until(async () => !(await app.status()).busy);
      assert.deepEqual(await readdir(app.tempRoot), []);
    }
  } finally { await app.cleanup(); }
});

test('attached material manifests compile through xtask arguments and feed the actual native source paths', native, async () => {
  const app = await setup({withMaterialCompiler:true});
  try {
    assert.equal(app.initial.supportsMaterialManifests, true);
    const names = ['sources/manifest.tsv', 'sources/properties.tsv', 'reed.pack'];
    const input = Buffer.from('frankensim-material-modal-valve-v1\r\n# read-files ' + JSON.stringify(names) + '\r\n');
    const manifest = Buffer.from('original manifest µ\r\n');
    const packet = JSON.parse(bundle(input, [[names[0], manifest], [names[1], Buffer.from('original table\r\n')]]));
    packet.materialManifests = [{packPath:'reed.pack', manifestPath:names[0],
      materialState:{chemistry:'authored composite', phase:'solid', process:'measured-state', revision:0}}];
    for (const table of [Buffer.from('original table\r\n'), Buffer.from('authored data-only material variant\r\n')]) {
      packet.attachments[1].bytes = table.toString('base64');
      const response = await app.runBundle(JSON.stringify(packet));
      assert.equal(response.status, 200); assert.equal((await response.arrayBuffer()).byteLength, 48);
      const compiled = JSON.parse(await readFile(app.compilerReceipt, 'utf8'));
      const record = JSON.parse(await readFile(app.receipt, 'utf8'));
      assert.deepEqual(compiled.args, ['matdb-pack', '--manifest', join(record.cwd, names[0]),
        '--out', join(record.cwd, 'reed.pack'), '--material-state',
        'authored composite', 'solid', 'measured-state', '0']);
      assert.equal(compiled.manifest, manifest.toString('base64'));
      assert.equal(compiled.table, table.toString('base64'));
      const expectedPack = Buffer.concat([Buffer.from('compiled transport witness\0'), manifest, table]);
      assert.deepEqual(record.files.map(file => [file.path, file.bytes]),
        [[names[0], manifest.toString('base64')], [names[1], table.toString('base64')],
          ['reed.pack', expectedPack.toString('base64')]]);
      assert.equal(record.bytes, input.toString('base64'));
      assert.deepEqual(record.args, ['wind', join(record.cwd, 'input.performance'), join(record.cwd, 'output.wav'),
        '--self-contained', ...names.flatMap(name => ['--attached-source', name])]);
      await until(async () => !(await app.status()).busy);
    }
  } finally { await app.cleanup(); }
});

test('unavailable, refusing or oversized material compilation never starts the native performer', native, async () => {
  for (const [mode, expected] of [[null, 503], ['compile-refuse', 400], ['compile-large', 502]]) {
    const app = await setup({withMaterialCompiler:mode !== null});
    try {
      const packet = JSON.parse(bundle(source(), [
        ['source/manifest.tsv', Buffer.from(mode ?? 'original manifest')],
        ['source/properties.tsv', Buffer.from('original source table')]]));
      packet.materialManifests = [{packPath:'reed.pack', manifestPath:'source/manifest.tsv'}];
      assert.equal(app.initial.supportsMaterialManifests, mode !== null);
      const response = await app.runBundle(JSON.stringify(packet));
      assert.equal(response.status, expected);
      assert.match((await response.json()).error, /compiler|material pack/);
      await until(async () => !(await app.status()).busy);
      await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
    } finally { await app.cleanup(); }
  }
});

test('browser cancellation includes a running material compiler and prevents subsequent rendering', native, async () => {
  const app = await setup({withMaterialCompiler:true});
  try {
    const packet = JSON.parse(bundle(source(), [
      ['source/manifest.tsv', Buffer.from('compile-hang')],
      ['source/properties.tsv', Buffer.from('original source table')]]));
    packet.materialManifests = [{packPath:'reed.pack', manifestPath:'source/manifest.tsv'}];
    const controller = new AbortController();
    const pending = app.run(JSON.stringify(packet), {signal:controller.signal,
      headers:{'Content-Type':'application/json', 'X-Native-Wind-Token':app.initial.token}}).catch(error => error);
    await until(async () => { try { await readFile(app.compilerReceipt); return true; } catch { return false; } });
    const record = JSON.parse(await readFile(app.compilerReceipt, 'utf8'));
    controller.abort(); await pending;
    await until(async () => !(await app.status()).busy);
    assert.throws(() => process.kill(record.pid, 0));
    await assert.rejects(readFile(app.receipt), {code:'ENOENT'});
  } finally { await app.cleanup(); }
});

test('spawn error with a missing interpreter returns 503 immediately and clears busy state', native, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'native-wind-bad-interp-'));
  const dist = join(dir, 'dist'), tempRoot = join(dir, 'jobs'), badEngine = join(dir, 'bad-engine.sh');
  await mkdir(dist); await mkdir(tempRoot);
  await writeFile(badEngine, '#!/nonexistent-frankensim-interpreter-xyz\nexit 0\n', {mode:0o700});
  const app = createNativeWindServer({engine:badEngine, dist, tempRoot, timeoutMs:15000});
  await new Promise((accept, reject) => { app.server.once('error', reject); app.server.listen(0, '127.0.0.1', accept); });
  try {
    const url = `http://127.0.0.1:${app.server.address().port}`;
    const initial = await fetch(url + '/api/native-wind/status').then(r => r.json());
    const t0 = Date.now();
    const response = await fetch(url + '/api/native-wind/render', {
      method:'POST', body:source(),
      headers:{'Content-Type':'text/plain', 'X-Native-Wind-Token':initial.token},
    });
    const elapsed = Date.now() - t0;
    assert.equal(response.status, 503);
    assert.ok(elapsed < 5000, `expected immediate 503 on spawn error, waited ${elapsed}ms`);
    assert.match((await response.json()).error, /could not be started/);
    await until(async () => !(await fetch(url + '/api/native-wind/status').then(r => r.json())).busy);
  } finally {
    await app.shutdown();
    await rm(dir, {recursive:true, force:true});
  }
});
