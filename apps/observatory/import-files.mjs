// Browser File objects (or equivalent readers) are the only source of bytes.
// A complete validated run is returned once; callers publish it atomically.
import {MAX_BYTES, MAX_POINTS, SCHEMA, validateSnapshot as validateSignalSnapshot, parseCSV} from './protocol.mjs';
import {MESH_SCHEMA, MESH_LIMITS, fail, validateMeshSnapshot} from './mesh-data.mjs';
import {parseVTK, parsePVD, localVTKPath} from './import-vtu.mjs';
import {ANALYSIS_SCHEMA, PROBE_SCHEMA, readAnalysisReport, validateAnalysisSnapshot} from './analysis-data.mjs';

import {isSystemResultSchema, readSystemReport} from './system-scene.mjs';

export function importKind(files) {
  const selected=Array.from(files);
  if (!selected.length) fail('Select a result file.');
  const manifests=selected.filter(f=>/\.pvd$/i.test(f.name));
  if (manifests.length>1) fail('Select one PVD collection at a time.');
  if (manifests.length===1) return 'collection';
  if (selected.length!==1) fail('For a recorded sequence, select its PVD collection together with all referenced VTU/VTR files.');
  return /\.(vtu|vtr)$/i.test(selected[0].name)?'mesh':'signal';
}

// These are coordinate names emitted by the native system report. Domain-specific
// coordinates outside this table keep their original label and unspecified unit.
const systemUnits = new Map(Object.entries({
  position_m:'m', displacement_m:'m', extension_m:'m', gap_m:'m', velocity_m_s:'m/s',
  angle_rad:'rad', angular_velocity_rad_s:'rad/s', force_n:'N', torque_nm:'N·m',
  temperature_k:'K', pressure_pa:'Pa', heat_w:'W', current_a:'A', voltage_v:'V',
  energy_j:'J', energy_in_j:'J', heat_rate_w:'W', charge_c:'C', flux_wb:'Wb', volume_m3:'m³', flow_m3_s:'m³/s',
  time_s:'s', sample_count:'1', ratio:'1', torque_n_m:'N·m', twist_rad:'rad',
}));

async function systemSignal(report, title, chooseChannels) {
  const rows = report.samples;
  if (!Array.isArray(rows) || rows.length < 2 || rows.length > MAX_POINTS)
    fail(`Import a system result with 2–${MAX_POINTS} recorded samples. Set the scene’s sample interval before running it.`);
  const channels = new Map();
  let previousTime = -1;
  for (const [index, row] of rows.entries()) {
    if (!Number.isFinite(row?.time_s) || row.time_s < 0 || row.time_s <= previousTime)
      fail('System sample times must be finite, nonnegative and strictly increasing.');
    previousTime = row.time_s;
    if (!row.values || typeof row.values !== 'object' || Array.isArray(row.values))
      fail('A system sample is missing its values object.');
    for (const [name, value] of Object.entries(row.values)) {
      if (!channels.has(name)) channels.set(name, {name,
        unit:systemUnits.get(name.split('.').at(-1)) ?? 'unspecified',
        first:-1, last:-1, count:0, issue:!name.trim() || name.length > 100 ? 'Invalid channel label.' : null});
      const channel = channels.get(name);
      // Initial port values and absent trailing values have no implied samples.
      if (value === null) continue;
      if (channel.count && channel.last !== index - 1)
        channel.issue ??= `Channel ${name} has an internal gap. A continuous trace cannot represent it.`;
      if (!Number.isFinite(value) || Math.abs(value) > 1e100)
        channel.issue ??= `Channel ${name} must contain finite numbers (magnitude <= 1e100).`;
      if (!channel.count) channel.first = index;
      channel.last = index;
      channel.count++;
    }
  }
  if (!channels.size) fail('This result contains no recorded channels.');
  for (const channel of channels.values()) {
    if (channel.count < 2) channel.issue ??= `Channel ${channel.name} needs at least two reported values.`;
  }
  if (channels.size > 1 && !chooseChannels) fail('Choose recorded channels to inspect.');
  const names = channels.size === 1 ? [...channels.keys()] : await chooseChannels(
    [...channels.values()].map(({name, unit, first, last, count, issue}) => ({
      name, unit, start_s:rows[first]?.time_s ?? null, end_s:rows[last]?.time_s ?? null,
      sample_count:count, issue,
    })));
  if (names == null) return null;
  if (!Array.isArray(names) || !names.length || names.length > 12)
    fail('Select 1–12 recorded channels.');
  if (new Set(names).size !== names.length) fail('Select each recorded channel only once.');
  const selected = names.map(name => {
    const channel = channels.get(name);
    if (!channel) fail('A selected channel does not occur in this result.');
    if (channel.issue) fail(channel.issue);
    return channel;
  });
  const {first, last, count} = selected[0];
  if (selected.some(channel => channel.first !== first || channel.last !== last))
    fail('Selected channels have different recorded intervals. Import them separately; no samples are trimmed or filled.');
  const recorded = rows.slice(first, last + 1);
  const notes = [`Recorded ${names.join(', ')} at ${count} of ${rows.length} accepted sample times. No samples trimmed, filled or interpolated.`,
    `Selected ${selected.length} of ${channels.size} channels in the original report.`];
  if (report.no_claim) notes.push(report.no_claim);
  return validateSignalSnapshot({schema:SCHEMA, title, source:{
    model:'FrankenSim system scene', material:'See the original scene and its material cards.', notes,
  }, traces:{time_s:recorded.map(row => row.time_s), series:selected.map(channel => ({
    label:channel.name, unit:channel.unit, values:recorded.map(row => row.values[channel.name]),
  }))}});
}

export async function readImport(files, {lengthUnit,timeUnit,chooseChannels,onSystemReport}={}) {
  const selected=Array.from(files),kind=importKind(selected);
  if (selected.length>MESH_LIMITS.frames+1) fail('Select at most one PVD collection and 512 frame files.');
  const paths=new Map(); let bytes=0;
  for (const file of selected) {
    const path=localVTKPath(file.webkitRelativePath||file.name);
    if (paths.has(path)) fail(`Ambiguous selected path: ${path}. Select the results folder to retain directory names.`);
    if (!Number.isSafeInteger(file.size) || file.size<0 || typeof file.text!=='function') fail('Invalid selected file.');
    bytes+=file.size;
    if (bytes>MESH_LIMITS.bytes) fail('Selected files exceed the aggregate 32 MiB input budget.');
    paths.set(path,file);
  }
  let decodedBytes=0;
  const read=async file=>{
    const text=await file.text();
    if (typeof text!=='string') fail('The selected file could not be read as text.');
    decodedBytes+=new TextEncoder().encode(text).length;
    if (decodedBytes>MESH_LIMITS.bytes) fail('Decoded input exceeds the aggregate 32 MiB budget.');
    return text;
  };
  if (kind!=='collection') {
    const file=selected[0],csv=/\.csv$/i.test(file.name);
    if (csv && file.size>MAX_BYTES) fail('Signal CSV files remain limited to 8 MiB.');
    const text=await read(file),title=file.name.slice(0,190);
    if (kind==='mesh') return parseVTK(text,{lengthUnit,title});
    if (csv) {
      if (new TextEncoder().encode(text).length>MAX_BYTES) fail('Signal CSV files remain limited to 8 MiB.');
      return parseCSV(text,title);
    }
    const raw=JSON.parse(text);
    if (raw.schema===MESH_SCHEMA) return validateMeshSnapshot(raw);
    // Analysis snapshots retain the original JSON text; its escaped wrapper can
    // exceed 8 MiB. The aggregate limit still applies, and the inner report has
    // its own 8 MiB admission boundary.
    if (raw.schema === ANALYSIS_SCHEMA) return validateAnalysisSnapshot(raw);
    if (file.size>MAX_BYTES || new TextEncoder().encode(text).length>MAX_BYTES) fail('Signal and analysis JSON files remain limited to 8 MiB.');
    if (raw.schema === PROBE_SCHEMA || raw.schema === 'frankensim.cli.result.v1') return readAnalysisReport(text, title);
    if (isSystemResultSchema(raw.schema)) {
      const snapshot = await systemSignal(readSystemReport(text), title, chooseChannels);
      if (snapshot) onSystemReport?.(text);
      return snapshot;
    }
    return validateSignalSnapshot(raw);
  }
  const scales={s:1,ms:.001,us:.000001};
  if (!Object.hasOwn(scales,timeUnit)) fail('Declare the PVD timestep unit explicitly: s, ms or us.');
  const [manifestPath,manifest]=[...paths].find(([,file])=>/\.pvd$/i.test(file.name));
  const frames=parsePVD(await read(manifest)),basePath=manifestPath.slice(0,manifestPath.lastIndexOf('/')+1);
  // Resolve the entire collection before reading any frame. Browser selection
  // does not convey permission to fetch missing neighbors or guess their names.
  const entries=frames.map(frame=>{
    const path=basePath+frame.file,file=paths.get(path);
    if (!file) fail(`Missing PVD frame: ${path}. Select the manifest and every referenced file, or import their results folder.`);
    return {...frame,file,path};
  });
  // Identical entity ordering is required. Hold one geometry plus the admitted
  // field rows, rather than retaining a full mesh for every recorded frame.
  const identity=s=>JSON.stringify([s.mesh.positions_m,s.mesh.triangles,s.mesh.triangle_cells,
    s.mesh.cell_count,s.mesh.source_cells,s.mesh.source_types,
    s.mesh.fields.map(f=>[f.label,f.unit,f.association,f.components]),s.source]);
  let result,signature,valueCount=0;
  const times=[],seen=new Map();
  for (const entry of entries) {
    let snapshot=seen.get(entry.path);
    if (!snapshot) {
      snapshot=parseVTK(await read(entry.file),{lengthUnit});
      // Repeated references to a single file may carry distinct explicit times.
      // Cache only that file's field rows; the common geometry lives in result.
      if (!result) {
        result=snapshot; signature=identity(snapshot);
        valueCount=snapshot.mesh.positions_m.length*3+snapshot.mesh.triangles.length*4
          +snapshot.mesh.source_cells.reduce((n,c)=>n+c.length+1,0);
        result={...snapshot,mesh:{...snapshot.mesh,fields:snapshot.mesh.fields.map(f=>({...f,values:[]}))}};
      } else if (identity(snapshot)!==signature) fail('Sequence changed geometry, field layout or source; import these as separate runs.');
      snapshot=snapshot.mesh.fields.map(f=>f.values[0]);
      seen.set(entry.path,snapshot);
    }
    valueCount+=snapshot.reduce((n,row)=>n+row.length,0);
    if (valueCount>MESH_LIMITS.values) fail('Sequence exceeds the 2,000,000-value working-set budget.');
    snapshot.forEach((row,i)=>result.mesh.fields[i].values.push(row));
    times.push(entry.time*scales[timeUnit]);
  }
  result.mesh.time_s=times;
  result.title=manifest.name.slice(0,190);
  result.source.notes=result.source.notes.filter(n=>!n.startsWith('Static snapshot:'));
  result.source.notes.push(`Recorded times come from the PVD collection, explicitly interpreted as ${timeUnit} and converted to seconds. Frames are replayed without interpolation.`);
  return validateMeshSnapshot(result);
}
