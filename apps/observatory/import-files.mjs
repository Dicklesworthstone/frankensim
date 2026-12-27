// Browser File objects (or equivalent readers) are the only source of bytes.
// A complete validated run is returned once; callers publish it atomically.
import {MAX_BYTES, MAX_POINTS, SCHEMA, validateSnapshot as validateSignalSnapshot, parseCSV} from './protocol.mjs';
import {FAN_STUDY, readFanStudy} from './fan-network.mjs';
import {MESH_SCHEMA, MESH_LIMITS, CHT_SCHEMA, fail, validateMeshSnapshot, coolingSnapshot, chtSnapshot,
  FIN_STUDY_SCHEMA, finVariant, readFinStudy, GRID_STUDY_SCHEMA, readGridStudy} from './mesh-data.mjs';
import {parseVTK, parsePVD, localVTKPath} from './import-vtu.mjs';
import {ANALYSIS_SCHEMA, PROBE_SCHEMA, PROBABILITY_SCHEMA, readAnalysisReport, readPlateSensitivity, readProbabilityStudy, readStartupPair, validateAnalysisSnapshot} from './analysis-data.mjs';

import {PIPE_WAVE, isSystemResultSchema, readSystemReport} from './system-scene.mjs';
import {designRanking, galleryStudy, readGalleryUncertainty} from './assembly-gallery.mjs';

export function importKind(files) {
  const selected=Array.from(files);
  if (!selected.length) fail('Select a result file.');
  const manifests=selected.filter(f=>/\.pvd$/i.test(f.name));
  if (manifests.length>1) fail('Select one PVD collection at a time.');
  if (manifests.length===1) return 'collection';
  if (selected.length===2 && selected.some(f=>/\.json$/i.test(f.name)) && selected.some(f=>/\.vtr$/i.test(f.name)))
    return 'cht';
  if (selected.length===2 && selected.every(f=>/\.json$/i.test(f.name))) return 'json-pair';
  if (selected.some(f=>f.name.endsWith('.report.json')) && selected.some(f=>f.name.endsWith('.field.vtu'))) {
    if (selected.length===2 || (selected.length===3 && selected.some(f=>f.name.endsWith('.json') && !f.name.endsWith('.report.json'))))
      return 'cooling';
    fail('Select one cooling report and field, optionally with their sizing JSON.');
  }
  if (selected.length!==1) fail('For a recorded sequence, select its PVD collection together with all referenced VTU/VTR files.');
  return /\.(vtu|vtr)$/i.test(selected[0].name)?'mesh':'signal';
}

// These are coordinate names emitted by the native system report. Domain-specific
// coordinates outside this table keep their original label and unspecified unit.
const systemUnits = new Map(Object.entries({
  position_m:'m', displacement_m:'m', extension_m:'m', gap_m:'m', velocity_m_s:'m/s',
  position_x_m:'m', position_y_m:'m', position_z_m:'m',
  velocity_x_m_s:'m/s', velocity_y_m_s:'m/s', velocity_z_m_s:'m/s',
  angular_velocity_x_rad_s:'rad/s', angular_velocity_y_rad_s:'rad/s', angular_velocity_z_rad_s:'rad/s',
  orientation_w:'1', orientation_x:'1', orientation_y:'1', orientation_z:'1',
  closure_m:'m', reaction_n:'N', closed:'1', slip_m_s:'m/s', stuck:'1',
  angle_rad:'rad', angular_velocity_rad_s:'rad/s', force_n:'N', torque_nm:'N·m',
  temperature_k:'K', pressure_pa:'Pa', heat_w:'W', current_a:'A', voltage_v:'V',
  min_temperature_k:'K', max_temperature_k:'K', reference_density_kg_m3:'kg/m³',
  resistance_ohm:'Ω', viscosity_pa_s:'Pa·s', conductance_w_k:'W/K',
  interface_points:'1', resistance_m2_k_w:'m² K/W', opening:'1',
  min_resistance_m2_k_w:'m² K/W', max_resistance_m2_k_w:'m² K/W',
  density_kg_m3:'kg/m³', specific_internal_energy_j_kg:'J/kg',
  mass_kg:'kg', mass_rate_kg_s:'kg/s', enthalpy_rate_w:'W',
  crank_angle_rad:'rad', cycle_angle_rad:'rad', largest_step_rad:'rad',
  burned_fraction:'1', gas_mass_kg:'kg', charge_temperature_k:'K', cycles:'1', ideal_efficiency:'1',
  last_cycle_speed_rad_s:'rad/s', last_cycle_peak_pressure_pa:'Pa', last_cycle_efficiency:'1',
  last_cycle_work_j:'J', last_cycle_fuel_heat_j:'J', last_cycle_wall_heat_j:'J', last_cycle_exhaust_heat_j:'J',
  fuel_heat_j:'J', wall_heat_j:'J', leak_heat_j:'J', crevice_heat_j:'J', friction_work_j:'J',
  shaft_work_j:'J', leak_mass_kg:'kg', peak_pressure_pa:'Pa', peak_temperature_k:'K', efficiency:'1',
  energy_residual_j:'J', mass_residual_kg:'kg', indicated_efficiency:'1',
  nitrogen_residual:'1', equivalence_ratio:'1', egr_mass_fraction:'1', spark_deg:'°', zones:'1',
  first_zone_peak_temperature_k:'K', last_zone_peak_temperature_k:'K', one_zone_peak_temperature_k:'K',
  energy_j:'J', energy_in_j:'J', heat_rate_w:'W', charge_c:'C', flux_wb:'Wb', volume_m3:'m³', flow_m3_s:'m³/s',
  remaining_charge_c:'C', polarization_charge_c:'C', bus_charge_c:'C', soc:'1',
  polarization_v:'V', bus_v:'V', terminal_v:'V', heat_series_w:'W', heat_polarization_w:'W',
  energy_tolerance_j:'J', solve_relative:'1', solve_max_iterations:'1', backtracking_halvings:'1',
  flux_linkage_wb:'Wb', gap_velocity_m_s:'m/s', attraction_n:'N', net_force_n:'N',
  below_spill_m3:'m³', volume_defect_m3:'m³', outfall_m3_s:'m³/s', outlet_m3_s:'m³/s',
  depth_m:'m', max_depth_m:'m', speed_m_s:'m/s', max_speed_m_s:'m/s',
  time_s:'s', sample_count:'1', ratio:'1', torque_n_m:'N·m', twist_rad:'rad',
  specific_enthalpy_j_kg:'J/kg', liquid_mass_fraction:'1', bulk_density_kg_m3:'kg/m³',
  held_torque_nm:'N·m', integral_torque_nm:'N·m', sample_phase_s:'s',
  work_j:'J', traction_x_n:'N', traction_y_n:'N', force_x_n:'N', force_y_n:'N',
  slip_x_m_s:'m/s', slip_y_m_s:'m/s', spin_speed_m_s:'m/s', spin_moment_nm:'N·m',
  owner_steps:'1', environment_heat_w:'W',
  rotor_momentum_n_m_s:'N·m·s', stator_momentum_n_m_s:'N·m·s',
  rotor_rad_s:'rad/s', stator_rad_s:'rad/s', relative_rad_s:'rad/s',
  battery_bus_charge_c:'C', input_bus_charge_c:'C', output_bus_charge_c:'C',
  input_node_charge_c:'C', output_node_charge_c:'C', converter_flux_wb:'Wb', motor_flux_wb:'Wb',
  converter_current_a:'A', motor_current_a:'A', lead_current_a:'A', battery_bus_v:'V', inverter_bus_v:'V',
  period_s:'s', interval_absolute_j:'J', interval_relative:'1', cycle_absolute_j:'J',
  cycle_relative:'1', cycle_max_intervals:'1', motor_torque_n_m:'N·m', torque_command_n_m:'N·m',
  d_current_a:'A', q_current_a:'A', phase_a_current_a:'A', phase_b_current_a:'A', phase_c_current_a:'A',
  duty_a:'1', duty_b:'1', duty_c:'1', samples:'1', current_limited_samples:'1',
  power_limited_samples:'1', voltage_limited_samples:'1', current_limit_a:'A', sample_period_s:'s',
  rotor_work_out_j:'J', stator_work_out_j:'J', heat_j:'J', drawn_from_storage_j:'J',
  driver_rad_s:'rad/s', driven_rad_s:'rad/s', driver_torque_n_m:'N·m', driven_torque_n_m:'N·m',
  tooth_force_n:'N', mesh_twist_rad:'rad', mesh_stiffness_n_m_rad:'N·m/rad',
  contact_ratio:'1', undercut_margin_teeth:'1',
}));

function systemUnit(name) {
  if (/\.emissions\.(?:one_zone_|equilibrium_|outlet_)?(?:no|no2|nox)_ppm$/.test(name)) return 'ppm wet';
  if (name.endsWith('.emissions.pt_rh_temperature_k')) return 'K';
  if (name.endsWith('.emissions.nox_conversion')) return '1';
  if (name.endsWith('.emissions.nox_g_per_kwh')) return 'g/kWh';
  // Modal coordinates are mass-normalized. The attachment's velocity
  // is the physical velocity at the contact and has its own SI suffix.
  return /\.mode\d+\.displacement$/.test(name) ? 'm·√kg' : /\.mode\d+\.velocity$/.test(name) ? 'm·√kg/s'
    : /\.(?:carried|mass_fraction)\d+$/.test(name) ? '1'
    : /\.species\d+_mass_kg$/.test(name) ? 'kg'
    : /\.carried\d+_rate_kg_s$/.test(name) ? 'kg/s'
    : /\.flux\d+_wb$/.test(name) ? 'Wb'
    : /\.charge\d+_c$/.test(name) ? 'C'
    : /\.heat\d+_w$/.test(name) ? 'W'
    : /\.heat_[a-z_]+_([wj])$/.test(name) ? (name.endsWith('_w') ? 'W' : 'J')
    : systemUnits.get(name.split('.').at(-1)) ?? 'unspecified';
}

// A final state can include unsampled quantities (e.g. closed-cycle work).
// Keep the tuple intact: both element names and state fields may contain dots.
export function finalReadings(text, title) {
  const r = readSystemReport(text,null,{finalState:true});
  const names = new Set(), rows = new Map(), cylinders = [];
  const ids = r.schema==='frankensim.system.result.v1' ? new Set(r.element_ids) : null;
  const label = s => typeof s==='string' && s.trim() && s.length<=512;
  if (!Array.isArray(r.elements) || !Number.isFinite(r.time_s) || r.time_s<0)
    fail('Expected a native end time and per-element state.');
  for (const e of r.elements) {
    if (!label(e?.name) || !label(e.kind) || names.has(e.name) ||
        (ids && (e.id!==e.name || !ids.has(e.id))) || !e.state || typeof e.state!=='object' || Array.isArray(e.state))
      fail('Expected unique system elements with matching names and final states.');
    names.add(e.name);
    if (e.kind==='engine_cylinder' && e.emissions?.trace!=null) {
      const {fuel,trace,zones,mixture_source:source} = e.emissions;
      if (!['methane','natural_gas'].includes(fuel) || !['declared','fuel_heat'].includes(source) ||
          !Number.isInteger(zones) || zones<2 || zones>12 || !Array.isArray(trace) || trace.length<2 || trace.length>720 ||
          !trace.every((p,i)=> Number.isFinite(p?.angle_deg) && (!i || p.angle_deg>trace[i-1].angle_deg) &&
            Number.isFinite(p.pressure_pa) && p.pressure_pa>0 &&
            Number.isFinite(p.burned_fraction) && p.burned_fraction>=0 && p.burned_fraction<=1 &&
            Array.isArray(p.zone_temps_k) && p.zone_temps_k.length===zones &&
            [p.no_ppm_wet,p.no2_ppm_wet,p.equilibrium_no_ppm_wet,...p.zone_temps_k].every(x=>Number.isFinite(x) && x>=0)))
        fail('Expected crank samples with increasing angles, pressure, burn fraction, one temperature per zone and nonnegative wet ppm.');
      const cylinder = {name:e.name,fuel,trace,zones,source};
      if (typeof e.emissions.fixed_pt_rh_source==='string') {
        const { 'emissions.pt_rh_temperature_k':temperature, 'emissions.nox_ppm':inlet,
          'emissions.outlet_nox_ppm':outlet, 'emissions.nox_conversion':efficiency } = e.state;
        if (![temperature,inlet,outlet,efficiency].every(Number.isFinite) || temperature<=0 ||
            inlet<0 || outlet<0 || outlet>inlet || efficiency<0 || efficiency>1 ||
            Math.abs(outlet-inlet*(1-efficiency))>1e-10*Math.max(1,inlet))
          fail('Expected a fixed catalyst temperature, inlet, outlet and corresponding NOx conversion.');
        cylinder.catalyst = {temperature,inlet,outlet,efficiency,citation:e.emissions.fixed_pt_rh_source};
      }
      cylinders.push(cylinder);
    } else if (e.kind==='engine_cylinder' && typeof e.emissions?.unavailable==='string') {
      cylinders.push({name:e.name,unavailable:e.emissions.unavailable});
    }
    for (const [field,value] of Object.entries(e.state)) {
      if (!label(field) || (value!==null && !Number.isFinite(value))) fail('Invalid final system reading.');
      const unit = systemUnit('.'+field);
      rows.set(JSON.stringify([e.name,e.kind,field]),{name:e.name,kind:e.kind,field,unit,value});
    }
  }
  if (!rows.size || (ids && ids.size!==names.size)) fail('Missing final system readings or elements.');
  return {title,text,time:r.time_s,rows,cylinders,scope:typeof r.no_claim==='string' ? r.no_claim : ''};
}

async function systemSignal(report, title, chooseChannels) {
  const rows = report.samples;
  const pipe = report.schema===PIPE_WAVE;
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
      if (!channels.has(name)) channels.set(name, {name,unit:pipe?'Pa':systemUnit(name),
        first:-1, last:-1, count:0, issue:!name.trim() || name.length > 100 ? 'Invalid channel label.' : null});
      const channel = channels.get(name);
      // Initial port values and absent trailing values have no implied samples.
      if (value === null) continue;
      if (channel.count && channel.last !== index - 1)
        channel.issue ??= `Channel ${name} has an internal gap. A continuous trace cannot represent it.`;
      if (!Number.isFinite(value) || Math.abs(value) > 1e100)
        channel.issue ??= `Channel ${name} must contain finite numbers (magnitude <= 1e100).`;
      if (!channel.count) channel.first = index;
      else if (value !== rows[channel.first].values[name]) channel.varies = true;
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
    [...channels.values()].map(({name, unit, first, last, count, issue, varies}) => ({
      name, unit, start_s:rows[first]?.time_s ?? null, end_s:rows[last]?.time_s ?? null,
      sample_count:count, issue, ...(!varies && !issue ? {constant:true} : {}),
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
  if (pipe) {
    notes.push('Pressure at the reported grid positions. The whole-pipe peak can lie between recorded samples or probes.');
    if (report.cavitation_detected) notes.push('Cavitation flagged. The liquid model does not resolve vapour cavities.');
  }
  if (report.no_claim) {
    // Several physical owners can contribute to one native disclosure. Keep
    // all of it, including the spaces, within the snapshot's per-note limit.
    let rest = report.no_claim;
    while (typeof rest === 'string' && rest.length > 1500 && notes.length < 11) {
      const end = rest.lastIndexOf(' ',1499) + 1;
      if (!end) break;
      notes.push(rest.slice(0,end));
      rest = rest.slice(end);
    }
    notes.push(rest);
  }
  return validateSignalSnapshot({schema:SCHEMA, title, source:{
    model:pipe ? report.solver : 'FrankenSim system scene',
    material:pipe ? report.fluid_card : 'See the original scene and its material cards.', notes,
  }, traces:{time_s:recorded.map(row => row.time_s), series:selected.map(channel => ({
    label:channel.name, unit:channel.unit, ...(pipe && {fieldPressure:true}),
    values:recorded.map(row => row.values[channel.name]),
  }))}});
}

export function readFinGrid(grid,scene,row,mode='base') {
  if (typeof grid?.field!=='string' || typeof grid.report!=='string')
    fail('Missing a completed fin design field or report.');
  const refine=mode!=='base', variant=finVariant(scene,row,mode), title=variant.output.vtk;
  const source=JSON.stringify(variant,null,2)+'\n';
  if (refine && grid.source!==source) fail('The finer solve changed the requested scene.');
  const s=chtSnapshot(grid.report,time=>parseVTK(grid.field,{title,lengthUnit:'m',time}));
  const raw=JSON.parse(grid.report), study=s.cht.study;
  if (!!study!==(mode==='study') || (study && (raw.threads!==1 || study.splits.join()!=='2,3,4' ||
      study.quantities.find(q=>q.name==='source:chip')?.values[0]!==row.peak)))
    fail('Three-grid result does not match the original fin study.');
  const r=study?raw.fine_result:raw, chip=r.sources?.[0], heat=scene.sources[0].power_w;
  // Halving spacing in all three directions preserves the physical volumes.
  const scale=refine?8:1;
  if (r.solver!=='fv-simplec' || r.cells!==768*scale || r.voxel_m!==(refine ? .0005 : .001) || r.graded ||
      r.materials.length!==1 || r.materials[0].name!=='aluminium' || r.materials[0].cells!==(80+30*row.count)*scale ||
      chip?.name!=='chip' || r.sources.length!==1 || chip.cells!==32*scale || chip.power_w!==heat ||
      chip.max_temperature_k!==s.cht.peak || (!refine && (s.cht.peak!==row.peak || s.cht.flow!==row.flow)) ||
      Math.abs(s.cht.heat-heat)>1e-9 || Math.abs(s.cht.out-heat)>1e-6)
    fail('Replayed grid disagrees with fin design '+(row.index+1)+'.');
  return {snapshot:s,scene:source};
}

// Inspecting another candidate never evaluates the request from an import.
// The local companion supplies the individual reports and VTRs up front.
export function readFinBundle(bundle) {
  if (bundle?.schema!==FIN_STUDY_SCHEMA || typeof bundle.source!=='string' || bundle.source.length>65536)
    fail('Expected the exported fin study with its input scene.');
  const scene=JSON.parse(bundle.source), study=readFinStudy(scene,bundle.report);
  if (!Array.isArray(bundle.grids) || bundle.grids.length!==study.rows.length)
    fail('Fin study fields must match all evaluation slots.');
  for (const row of study.rows) {
    const grid=bundle.grids[row.index];
    if (row.reason) {
      if (grid!==null) fail('A refused design cannot supply a field.');
      continue;
    }
    Object.assign(row,readFinGrid(grid,scene,row));
  }
  return study;
}

// A receipt records the chosen point separately from the last (possibly
// rejected) trial. No model paths, options or solver instructions are followed.
function designReceipt(result) {
  const r = result.receipt, b = r.best_design;
  const label = s => typeof s === 'string' && s.length <= 200 && s.trim().length && !/[\x00-\x1f\x7f]/.test(s);
  const list = a => Array.isArray(a) && a.length <= 256;
  const point = p => Number.isFinite(p?.raw_objective_qoi) && Number.isFinite(p.scalar_objective)
    && Number.isFinite(p.max_violation) && p.max_violation >= 0 && p.feasible === (p.max_violation === 0);
  if (result.command !== 'study' || result.status !== 'ok' || result.study_status !== 'completed'
      || result.authority !== 'Estimated' || r.schema !== 'frankensim.cli.study-run-receipt.v1'
      || r.driver !== result.driver || r.status !== 'completed' || r.authority !== 'Estimated'
      || ![r.name, r.analysis, r.solver_used, r.stop_reason, b?.objective_unit].every(label)
      || !Number.isSafeInteger(r.evaluations_used) || r.evaluations_used < 1 || !point(b)
      || !['target', 'minimize', 'maximize'].includes(r.objective_sense)
      || (r.objective_sense === 'target' ? !Number.isFinite(r.objective_target) : r.objective_target !== null))
    fail('Open a completed native design estimate with a selected point.');

  if (!list(r.variables) || !list(r.card_variables) || !list(b.x) || !list(b.discrete)
      || (!b.x.length && !b.discrete.length) || b.x.length !== r.variables.length || b.discrete.length !== r.card_variables.length
      || r.variables.some((v,i) => ![v?.name,v?.owner,v?.field,v?.si_dimensions].every(label)
        || ![v.lower,v.upper,v.selected].every(Number.isFinite) || v.selected !== b.x[i]
        || v.selected < v.lower || v.selected > v.upper)
      || r.card_variables.some((v,i) => !label(v?.name) || !label(v.part) || !Number.isSafeInteger(b.discrete[i])
        || b.discrete[i] < 0 || typeof v.card_hash !== 'string' || !/^[a-f0-9]{64}$/.test(v.card_hash)))
    fail('The selected variables must match the design and its bounds.');

  if (!list(r.constraints) || !list(b.constraint_values) || !list(b.constraint_units)
      || b.constraint_values.length !== r.constraints.length || b.constraint_units.length !== r.constraints.length
      || r.constraints.some((c,i) => ![c?.name,c?.probe,c?.stat,c?.unit].every(label)
        || !Number.isFinite(c.limit) || !Number.isFinite(c.value) || c.value !== b.constraint_values[i]
        || c.unit !== b.constraint_units[i] || !['at-most','at-least'].includes(c.relation)
        || c.nominal_compliant !== (c.relation === 'at-most' ? c.value <= c.limit : c.value >= c.limit)
        || !['pass','fail','indeterminate','unassessed'].includes(c.robust_status))
      || b.feasible !== r.constraints.every(c => c.nominal_compliant))
    fail('The selected design and its recorded limits disagree.');

  if ('scenario_results' in b || 'worst_scenario' in b) {
    const cases = b.scenario_results;
    if (!list(cases) || !cases.length || cases.some(c => !label(c?.name) || !point(c))
        || new Set(cases.map(c => c.name)).size !== cases.length)
      fail('Expected distinct design scenarios with finite results.');
    // The objective and the most restrictive constraint can come from
    // different cases. The solver picks the latter first when infeasible.
    const binding = cases.reduce((a,c) => c.max_violation > a.max_violation
      || c.max_violation === a.max_violation && c.scalar_objective > a.scalar_objective ? c : a);
    const objective = cases.reduce((a,c) => c.scalar_objective > a.scalar_objective ? c : a);
    if (binding.name !== b.worst_scenario || binding.max_violation !== b.max_violation
        || objective.scalar_objective !== b.scalar_objective || objective.raw_objective_qoi !== b.raw_objective_qoi)
      fail('The design summary disagrees with its scenario results.');
  }
  designRanking(r);
  return r;
}

// The CLI brackets a change between yes and either no or undecided. When
// terms are missing, these answers only cover the measured budget.
function coolingChanges(result) {
  const r = result.what_would_change, finite = Number.isFinite;
  const label = v => typeof v === 'string' && v.trim() && v.length <= 512;
  const list = v => Array.isArray(v) && v.length <= 512;
  const count = v => Number.isSafeInteger(v) && v >= 0;
  const solved = p => typeof p?.run === 'string' && /^[a-f0-9]{64}$/.test(p.run)
    && ['yes','no','undecided'].includes(p.answer) && finite(p.room);
  if (!['solve','run'].includes(result.command) || result.status !== 'completed' ||
      !solved(r) || result.run !== r.run || !count(r.solves) || !list(r.inputs) ||
      ![r.unmeasured_terms,r.zero_inputs].every(a => list(a) && a.every(label)))
    fail('Expected a completed cooling search for the same run.');
  const yes = r.answer === 'yes';
  const point = (p,key,side) => solved(p) && finite(p[key]) && (p.answer === 'yes') === side;
  const change = (t,key) => point(t.same,key,yes) && point(t.changed,key,!yes) &&
    t.same.run !== t.changed.run && t.changed.run !== r.run && t.same[key] !== t.changed[key];
  const inputs = new Map();
  for (const t of r.inputs) {
    if (!label(t?.input) || inputs.has(t.input) || !label(t.unit) || !finite(t.declared) ||
        !count(t.solves) || (t.refused && (!finite(t.refused.value) || !label(t.refused.why))) ||
        (t.breaks != null && !label(t.breaks))) fail('Invalid cooling input or refusal.');
    inputs.set(t.input,t);
    if (t.finding === 'limit' || t.finding === 'between') {
      const x = t.finding === 'limit' ? t.limit : t.straight_line_estimate;
      if (!change(t,'value') || !finite(x) || x < Math.min(t.same.value,t.changed.value)
          || x > Math.max(t.same.value,t.changed.value)) fail('Expected two solved points bracketing the change.');
    } else if (t.finding === 'holds') {
      if (!point(t.last,'value',yes)) fail('Expected the last tested value.');
    } else if (t.finding !== 'no-effect' || !Array.isArray(t.tested) ||
               t.tested.length !== 2 || !t.tested.every(finite)) fail('Expected the tested range.');
  }
  const p = r.pair;
  if (p != null && (yes || !Array.isArray(p.inputs) || p.inputs.length !== 2 ||
      p.inputs.some(i => !inputs.has(i?.input) || inputs.get(i.input).unit !== i.unit ||
        inputs.get(i.input).declared !== i.declared) || p.inputs[0].input === p.inputs[1].input ||
      !(p.finding === 'holds' ? finite(p.room) : p.finding === 'limit' && p.inputs.every(i=>finite(i.limit))
        && change(p,'share_of_range') && p.same.share_of_range >= 0 &&
        p.same.share_of_range < p.changed.share_of_range && p.changed.share_of_range <= 1)))
    fail('Expected two reported cooling inputs and their combined result.');
  return r;
}

const FIT_RESULT = 'frankensim.as-built-result.v1', MODES_RESULT = 'frankensim.modes-result.v1';
function readMeasurement(r) {
  const finite=Number.isFinite, size=v=>finite(v) && v>=0, count=v=>size(v) && Number.isSafeInteger(v);
  const label=v=>typeof v==='string' && v.trim().length>0;
  const rows=(a,valid)=>Array.isArray(a) && a.length<=1024 && a.every(v=>v!=null && valid(v));
  if (r.status!=='ok' || !label(r.no_claim) || !r.points?.length)
    fail('Expected measured points and the scope of the result.');
  if (r.schema===FIT_RESULT) {
    const q=r.qois?.[0], limit=r.tolerance, u=r.uncertainty, low=r.no_alignment_below;
    const vector=v=>Array.isArray(v) && v.length===3 && v.every(finite);
    if (r.command!=='as-built' || !['um','mm','cm','m','inch'].includes(r.unit) ||
        q?.name!=='largest-deviation' || q.unit!==r.unit || !size(q.value) || !size(low) || low>q.value ||
        !size(r.least_squares_largest) || !size(u) || (r.hint!==null && !label(r.hint)) ||
        (limit===null ? r.verdict!==null : !size(limit) || !['fits','does-not-fit','not-decided'].includes(r.verdict)) ||
        (r.verdict==='fits' && q.value>limit-u) || (r.verdict==='does-not-fit' && low<=limit+u) ||
        !vector(r.translation) || !rows(r.rotation,vector) || r.rotation.length!==3 ||
        !rows(r.points,p=>label(p.point) && size(p.off_by) && [p.x,p.y,p.z].every(finite)))
      fail('Expected an alignment, point deviations and consistent tolerance bounds in the design unit.');
  } else {
    const pole=m=>size(m.frequency_hz) && size(m.damping_ratio);
    const optional=v=>v===null || size(v), e=r.expected;
    if (r.command!=='modes' || !size(r.from_hz) || !size(r.to_hz) || r.to_hz<r.from_hz ||
        !rows(r.points,label) || !count(r.lines) || typeof r.conjugated!=='boolean' ||
        !optional(r.unexplained) || (r.cut_short!==null && !label(r.cut_short)) ||
        !rows(r.doubtful,pole) || !rows(r.modes,m=>pole(m) && optional(m.frequency_spread_hz) &&
          optional(m.damping_spread) && optional(m.width_in_lines) &&
          rows(m.shape,p=>finite(p.re) && finite(p.im)) && m.shape.length===r.points.length &&
          m.shape.every((p,i)=>p.point===r.points[i])) ||
        (e!==undefined && (!count(e?.outside_the_band) || !rows(e.not_expected_hz,size) ||
          !rows(e.not_measured_hz,size) || !rows(e.pairs,p=>size(p.expected_hz) && size(p.measured_hz) &&
            (p.alike===null || (size(p.alike) && p.alike<=1))))))
      fail('Expected measured modes with frequencies in Hz and a complex shape at each listed point.');
  }
  return r;
}

const LAYERS_RESULT = 'frankensim.layers-result.v1';
function readLayerReport(r) {
  const label = v => typeof v==='string' && v.trim().length>0;
  const finite = Number.isFinite, size = v => finite(v) && v>=0;
  const rows = (a, valid) => Array.isArray(a) && a.length<=1024 && a.every(v=>v!=null && valid(v));
  const face = v => v?.unit==='K' && size(v.value);
  const t=r.transmittance, req=r.requirements?.[0];
  const quantity=req?.qoi ?? 'heat', unit=quantity==='heat'?'W':'K';
  const studded=t?.least!==undefined || t?.most!==undefined;
  if (r.command!=='layers' || r.status!=='ok' || !['inward','outward'].includes(r.direction) ||
      !['W/(m2 K)','W/(m K)'].includes(t?.unit) || !size(t.value) ||
      (studded && (t.unit!=='W/(m2 K)' || !size(t.least) || !size(t.most) ||
        t.least>t.value || t.value>t.most || quantity!=='heat')) ||
      !rows(r.layers,l=>label(l.name) && face(l.inner_face) && face(l.outer_face)) || !r.layers.length ||
      !rows(r.qois,q=>size(q.value)) || r.qois.length!==3 ||
      !['heat','inner-face','outer-face'].every(name=>r.qois.some(q=>q.name===name && q.unit===(name==='heat'?'W':'K'))) ||
      !rows(r.requirements,q=>['heat','inner-face','outer-face'].includes(q.qoi) &&
        ['at-least','at-most'].includes(q.relation) && ['indeterminate','satisfied','violated'].includes(q.outcome) &&
        finite(q.effective_limit) && finite(q.left) && size(q.known_error)) || r.requirements.length>1 ||
      !rows(r.budget_terms,b=>label(b.kind) && b.qoi===quantity && b.unit===unit && rows(b.unstated ?? [],label) &&
        (b.unstated?.length ? b.value===null && size(b.stated_part) : size(b.value))) || !r.budget_terms.length ||
      (req && req.outcome!=='indeterminate' && r.budget_terms.some(b=>b.value===null)) ||
      !rows(r.effects,e=>label(e.name) && e.unit===unit && size(e.value)) || !label(r.no_claim))
    fail('Expected a wall or pipe report with face temperatures in K, heat in W and consistent uncertainty units.');
  return r;
}

// A single engineering report has scalar results and sampled extrema, not
// the mesh or the full time series. Only admit fields used for read-only display.
export function readEngineering(report) {
  const label = v => typeof v==='string' && v.trim().length>0;
  const finite = Number.isFinite, optional = v => v==null || finite(v);
  const rows = (a, valid) => Array.isArray(a) && a.length<=1024 && a.every(v=>v!=null && valid(v));
  if (report?.schema!=='frankensim.report.engineering.v1' ||
      !label(report.run_id) || !/^[0-9a-f]{64}$/.test(report.run_id) || !label(report.project_name) ||
      !rows(report.qois, q=>label(q.name) && label(q.unit) && finite(q.value) &&
        label(q.verdict) && label(q.color) && optional(q.known_half_width)) || !report.qois.length ||
      !rows(report.requirements, r=>label(r.qoi) && label(r.outcome) && label(r.unit) && label(r.region) &&
        finite(r.effective_limit) && finite(r.required_margin) && finite(r.nominal_margin) &&
        optional(r.decision_headroom) && rows(r.unmeasured_terms,label)) ||
      !rows(report.budget_attribution ?? [], b=>label(b.group) && label(b.state) &&
        optional(b.half_width) && optional(b.share_of_known) && (b.share_of_known==null || (b.share_of_known>=0 && b.share_of_known<=1)) &&
        typeof b.reason==='string') ||
      !rows(report.materials ?? [], m=>[m.region,m.card,m.thermal_conductivity,m.specific_heat,m.density,m.pack].every(label) &&
        rows(m.other_values ?? [],label)) ||
      !rows(report.no_claims ?? [], c=>[c.component,c.status,c.statement].every(label)))
    fail('Expected an engineering report with a run ID, finite readings and saved decisions (up to 1024 rows per section).');
  if (!rows(report.over_time ?? [], p=>{
    const points=[p.first,p.minimum,p.maximum,p.last];
    return label(p.name) && label(p.unit) && Number.isSafeInteger(p.count) && p.count>0 &&
      points.every(s=>finite(s?.time_s) && finite(s.value) && Number.isInteger(s.index)) &&
      points.every(s=>s.index>=0 && s.index<p.count && s.time_s>=p.first.time_s && s.time_s<=p.last.time_s &&
        s.value>=p.minimum.value && s.value<=p.maximum.value) &&
      p.first.index===0 && p.last.index===p.count-1;
  })) fail('Expected finite, in-range samples and times for each engineering probe.');
  return report;
}

export async function readImport(files, {lengthUnit,timeUnit,chooseChannels,onSystemReport,onProbability,onSensitivity,onStartup,onGalleryStudy,onDesignStudy,onFinStudy,onFanStudy,onGridStudy,onCoolingChanges,onSystemFinal,onEngineering}={}) {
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
  if (kind==='json-pair') {
    if (selected.some(file=>file.size>MAX_BYTES)) fail('Select two JSON files of at most 8 MiB each.');
    const pair=[];
    for (const file of selected) {
      const text=await read(file);
      if (new TextEncoder().encode(text).length>MAX_BYTES) fail('JSON pairs are limited to 8 MiB each.');
      pair.push({text,raw:JSON.parse(text)});
    }
    if (onSystemFinal && pair.every(f=>isSystemResultSchema(f.raw?.schema))) {
      const [first,second] = pair.map((f,i)=>finalReadings(f.text,selected[i].name));
      onSystemFinal(second,first);
      return null;
    }
    const report=pair.find(f=>f.raw?.schema==='frankensim.cooling-cht.study.v1');
    if (report && onFinStudy) {
      const input=pair.find(f=>f!==report);
      onFinStudy({source:input.text,report:report.text},readFinStudy(input.raw,report.text));
      return null;
    }
    if (!onStartup) fail('Select the matching pair of study files.');
    if (pair[0].raw?.qoi==='temperature-max') pair.reverse();
    const [peak,final]=pair;
    onStartup({peak:peak.text,final:final.text},readStartupPair(peak.raw,final.raw));
    return null;
  }
  if (kind==='cht') {
    if (lengthUnit!=='m') fail('Native CHT fields require coordinates in metres.');
    const [path,report]=[...paths].find(([,f])=>/\.json$/i.test(f.name));
    const field=selected.find(f=>f!==report);
    if (paths.get(path.slice(0,path.lastIndexOf('/')+1)+field.name)!==field)
      fail('Select the CHT report and VTR from the same directory.');
    if (report.size>MAX_BYTES) fail('CHT reports are limited to 8 MiB.');
    const text=await read(report);
    const xml=await read(field);
    return chtSnapshot(text,time=>parseVTK(xml,{lengthUnit,title:field.name,time}));
  }
  if (kind==='cooling') {
    const [path,report]=[...paths].find(([,f])=>f.name.endsWith('.report.json'));
    const field=paths.get(path.slice(0,-'.report.json'.length)+'.field.vtu');
    if (!field) fail('Select RUN.report.json and RUN.field.vtu from the same run and directory.');
    if (lengthUnit!=='m') fail('Native cooling fields require coordinates in metres.');
    const study=selected.find(f=>f!==report && f!==field);
    if (report.size>MAX_BYTES || study?.size>MAX_BYTES) fail('Cooling reports are limited to 8 MiB each.');
    const text=await read(report);
    const design=study ? await read(study) : undefined;
    const xml=await read(field);
    return coolingSnapshot(text,time=>parseVTK(xml,{lengthUnit,title:field.name,time}),design);
  }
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
    if (raw.schema===GRID_STUDY_SCHEMA && onGridStudy) {
      if (new TextEncoder().encode(text).length>MAX_BYTES) fail('CHT reports are limited to 8 MiB.');
      onGridStudy(text,readGridStudy(raw));
      return null;
    }
    if (raw.schema===FAN_STUDY && onFanStudy) {
      if (file.size>1024*1024) fail('Fan comparisons are limited to 1 MiB.');
      onFanStudy(raw,readFanStudy(raw));
      return null;
    }
    if (raw.schema===FIN_STUDY_SCHEMA && onFinStudy) {
      if (file.size>MAX_BYTES) fail('Fin study exports are limited to 8 MiB.');
      onFinStudy(raw,readFinBundle(raw));
      return null;
    }
    if (raw.schema==='frankensim.cooling-cht.study.v1')
      fail('Select the native fin study report and its input scene together, or open the full study download.');
    if (raw.schema===CHT_SCHEMA || raw.schema===GRID_STUDY_SCHEMA)
      fail('Select the cooling-cht JSON report and its original .vtr field together.');
    const measurement=raw.schema===FIT_RESULT || raw.schema===MODES_RESULT;
    if (raw.schema==='frankensim.report.engineering.v1' || raw.schema===LAYERS_RESULT || measurement) {
      if ((measurement || raw.schema===LAYERS_RESULT) && !onEngineering) fail('Open this saved report in Observatory.');
      if (!onEngineering) fail('Select the cooling RUN.report.json together with its original RUN.field.vtu.');
      if (file.size>MAX_BYTES || new TextEncoder().encode(text).length>MAX_BYTES)
        fail('Engineering reports are limited to 8 MiB.');
      const read=measurement ? readMeasurement : raw.schema===LAYERS_RESULT ? readLayerReport : readEngineering;
      onEngineering(read(raw));
      return null;
    }
    if (['fan-case','power','schedule-case'].some(kind => raw.schema==='frankensim.cli.native-'+kind+'-design-result.v1'))
      fail('Select the sizing JSON together with the selected RUN.report.json and RUN.field.vtu.');
    if (raw.schema===MESH_SCHEMA) return validateMeshSnapshot(raw);
    // Analysis snapshots retain the original JSON text; its escaped wrapper can
    // exceed 8 MiB. The aggregate limit still applies, and the inner report has
    // its own 8 MiB admission boundary.
    if (raw.schema === ANALYSIS_SCHEMA) return validateAnalysisSnapshot(raw);
    if (file.size>MAX_BYTES || new TextEncoder().encode(text).length>MAX_BYTES) fail('Signal and analysis JSON files remain limited to 8 MiB.');
    if (raw.schema === 'frankensim.cli.result.v1' && 'what_would_change' in raw) {
      if (!onCoolingChanges) fail('Open this cooling search in Observatory.');
      onCoolingChanges(text,coolingChanges(raw),raw.advice);
      return null;
    }
    if (raw.schema===PROBABILITY_SCHEMA && raw.method==='sobol-sensitivity') {
      if(!onSensitivity)fail('Open this sensitivity study in Observatory.');
      onSensitivity(text,readPlateSensitivity(raw));
      return null;
    }
    if (raw.schema === PROBABILITY_SCHEMA && onProbability) {
      if (raw.termination === 'fixed-sample-count' && !raw.compliance)
        fail('For a startup comparison, select the peak and final study JSON files together.');
      onProbability(text, readProbabilityStudy(raw));
      return null;
    }
    if (raw.driver === 'assembly-study-v1' && raw.receipt?.kind === 'design' && onDesignStudy) {
      onDesignStudy(text, designReceipt(raw));
      return null;
    }
    if (raw.driver === 'assembly-study-v1' && raw.receipt?.kind === 'uncertainty' && onGalleryStudy) {
      const study = galleryStudy(raw.receipt.name)?.[1];
      if (!study) fail('Only the slab and piston uncertainty receipts can be displayed.');
      const receipt = readGalleryUncertainty(raw, study, raw.receipt.requirement_limit);
      onGalleryStudy(text, study, receipt);
      return null;
    }
    if (raw.schema === PROBE_SCHEMA || raw.schema === 'frankensim.cli.result.v1') return readAnalysisReport(text, title);
    if (raw.schema===PIPE_WAVE && raw.command!=='system')
      fail('Open the pipe scene in Run system scene. Import a completed pipe report here.');
    if (isSystemResultSchema(raw.schema) || raw.schema===PIPE_WAVE) {
      if (onSystemFinal && raw.samples?.length < 2) {
        onSystemFinal(finalReadings(text,title));
        return null;
      }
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
