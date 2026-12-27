// Admission for the local, bounded native-system runner. Physics, units and
// connection laws are validated and executed by fs-cli, never by this module.
import {MAX_BYTES, MAX_POINTS} from './protocol.mjs';
export const SYSTEM_BUILD = 'cargo build --release -p fs-cli --bin frankensim';
export const SYSTEM_LIMITS = Object.freeze({bytes:1024*1024,elements:64,connections:256,
  steps:100000,samples:MAX_POINTS,sampledValues:200000,cells:32768,iterations:5000});
export const SECTION = 'frankensim.system.plane-section.v1';
export const PIPE_WAVE = 'frankensim.pipe-wave.v1';
export const PIPE_EXAMPLES = Object.freeze({
  water_hammer_pipe:'Water hammer · closing a valve',
  gas_shock_tube:'Gas shock tube · pressure across a diaphragm',
});
export const LAYERS = 'frankensim.electrothermal.layers.v1';
const cardPath = id=>'../assemblies/packs/'+id+'.fsmcdpk';
const solderChoices = [
  ['sac305','Indium · SAC305','solder-sac305-indium-2024'],
  ['sn63pb37','Array · Sn63Pb37','solder-sn63pb37-array-2023'],
].map(([id,label,slug])=>[id,label,[id,cardPath(slug),'source-alloy-'+id]]);
const boardPacks = new Set([
  cardPath('copper-annealed-iacs-conductor-hb100-tp3287'),
  cardPath('mg-chemicals-8329tcf-cured-2018'),
  cardPath('printed-wiring-board-graebner-1995'),
  ...solderChoices.map(([, ,values])=>values[1]),
]);
export const STEADY_EXAMPLES = Object.freeze({
  circuit_board:{title:'Circuit board · trace and solder heating', file:'electrothermal/circuit_board.json'},
  insulation_slab:{title:'Insulation specimen · compare materials', file:'system/steady/insulation_slab.json'},
  layered_wall:{title:'Steady wall · insulation and masonry', file:'system-study/wall.json'},
  thermal_bridge:{title:'Thermal bridge · ISO 10211 case 2', file:'system/steady/plane_section.json'},
});
// Tracked scenes with an authored or selectable recording interval.
export const SYSTEM_EXAMPLES = Object.freeze({
  copper_trace:'Circuit board · copper trace pulse and cooldown',
  phase_change_store:'Phase change · heated store',
  solder_reflow:'Solder · SAC305 and two Sn63Pb37 heat capacities',
  solder_solidification:'Solder · three molten samples cooling on one block',
  pvc_films:'Flexible PVC · pull and release five blends',
  phase_change_conduction:'Phase change · conduction through a wall',
  silicon_alumina:'Resistor on silicon and alumina · electrical heating',
  masonry_wall:'Brick and wallboard · five two-layer walls',
  building_wall:'Four-layer wall · unconditioned and dried gypsum',
  lumber_heating:'Graded lumber · Douglas-fir and Southern Pine at two humidities',
  nickel_wire_heater:'Nickel 200 wire · electrical heating',
  shell_s2_oil_line:'Shell S2 oil · pressure drop and heating',
  steel316_heated_bar:'316 steel · heated bar',
  steel316_enthalpy_bar:'316 steel · enthalpy in a bar',
  steel316_blocks_trace:'316 steel · two blocks in thermal contact',
  steel_flywheel:'1018 steel flywheel',
  glass_flywheel_hot:'Hot glass flywheel · NIST SRM 1826b',
  n2_stream_exchange:'Nitrogen exchange between tanks',
  adaptive_n2_stream_exchange:'Nitrogen exchange · adaptive stepping',
  modulated_n2_stream_exchange:'Nitrogen exchange · valve schedule',
  pressure_regulated_n2:'Nitrogen pressure control',
  n2_gas_spring:'Nitrogen gas spring',
  two_slabs:'Two slabs · area-averaged contact',
  two_slabs_trace:'Two slabs · face temperatures',
  two_slabs_mapped:'Two slabs · mapped contact',
  two_blocks_atkins:'Aluminum blocks · contact at fixed temperature',
  two_blocks_atkins_following:'Aluminum blocks · contact follows temperature',
  radiative_exchange:'Radiation between two bodies',
  heated_body:'Heated body with cooling',
  heated_plane:'Frictional heating between a pad and a disc',
  engine_one_cylinder:'Four-stroke engine driving a generator',
  engine_methane_nox:'Engine NOx · fixed speed and specified mixture',
  engine_methane_emissions:'Engine NOx · generator and heat-derived mixture',
  pneumatic_cylinder:'A compressed-air tank drives a piston',
  dc_motor:'DC motor and winding heat',
  motor_drive_buck:'Battery and buck converter · motor and switch heat',
  synchronous_drive_gears:'Synchronous motor · geared startup',
  battery_discharge:'Battery discharge and heating under load',
  gap_capacitor:'Attraction between capacitor plates',
  electric_fingertip:'Capacitive fingertip · two current pulses and contact',
  dielectric_fingertip:'Expanding dielectric fingertip · two current pulses and contact',
  gap_inductor:'Magnetic attraction across a moving gap',
  closed_loop_speed:'Motor speed control and reversal',
  parallel_rlc:'Parallel RLC circuit',
  rlc_loop:'RLC discharge and resistor heating',
  nonlinear_rlc:'Nonlinear RLC circuit',
  m19_discharge:'M19 coil · discharge and resistor heating',
  steel_loss_calorimeter:'Electrical steel · heat from measured core loss',
  thermal_coupon:'Heat flow · 2 mm coupon and solder states',
  refrigerated_pan:'Kitchen · refrigerator pan · 50 min',
  freezer_pan:'Kitchen · freezer pan · first 26 min 40 s',
  transformer_coupled_loops:'Transformer and two magnetically coupled loops',
  electrical_switching:'Capacitor charging through a switch and a diode',
  dirac_capacitors:'Charge exchange between three capacitors',
  signal_current_charge:'Charge from a current signal',
  controlled_sources:'Controlled electrical and mechanical sources',
  controlled_hydraulics:'Hydraulic accumulator and pump',
  hydraulic_accumulator:'Hydraulic accumulator draining through a restriction',
  carreau_pipe:'Oil thins as it flows through a pipe',
  runoff:'Roof drainage during and after rain',
  quarter_car:'Quarter-car suspension',
  projected_suspension:'Carriage on an oblique spring',
  adaptive_suspension:'Carriage suspension · adaptive stepping',
  anisotropic_damping:'A carriage slows under directional damping',
  damped_pair:'Two moving bodies heat a shell and oil',
  damped_pair_lining:'Two moving bodies heat a three-cell lining',
  self_heating_damper:'A damper thins as it warms',
  viscoelastic_mount:'Stored energy in a relaxing mount',
  adaptive_viscoelastic_mount:'Relaxing mount · adaptive stepping',
  lossy_impact:'Rebound and heat from a lossy impact',
  friction_belt:'Stick, slip and heating on a moving belt',
  stribeck_block:'A sliding block heats the lining and stops',
  dragged_lining:'A dragged lining heats a pad',
  sliding_work:'Sliding work · contact force and receiver heating',
  spun_puck:'Sliding and spinning puck · heat in the ice',
  bowed_mode:'A moving bow catches a vibrating string',
  string_bridge_contact:'Friction drives a string, bridge and body',
  struck_mode:'A stick strikes a vibrating surface',
  rack_and_pinion:'Rack and pinion',
  variable_transmission:'Variable transmission',
  thermally_softening_drag:'Temperature-dependent drag',
  driven_oscillator:'Driven oscillator',
  torsion_pendulum:'Wheel on a torsion spring',
  adaptive_oscillator:'Adaptive oscillator',
  port_hamiltonian_oscillator:'Port-Hamiltonian oscillator · force and heat',
  geared_oscillator:'Geared oscillator',
  feedback_position:'Position feedback',
  sampled_pi_velocity:'Sampled PI velocity control',
  sampled_two_axis:'Two-axis sampled control',
});
export const SYSTEM_KINDS = Object.freeze([
  'mass','spring','damper','force','inertia','torsion_spring','rotary_damper','torque','contact_interface',
  'velocity_source','slider','modal_structure','dirac_junction','rigid_network','viscoelastic_network',
  'voltage','inductor','resistor','capacitor','node_capacitor','resistor_branch','current_source',
  'ideal_diode','ideal_switch','battery','gap_inductor','gap_capacitor','dielectric_layer','friction_interface','carreau_pipe',
  'accumulator','hydraulic_resistor','flow_source','pressure','runoff','gyrator','modulated_transformer',
  'gas_volume','gas_cavity','restriction','modulated_restriction','engine_cylinder','heat_node',
  'resistance_matrix','thermal_timeline','sliding_interface','hertz_patch','port_hamiltonian',
  'kirchhoff_circuit','motor_drive','synchronous_drive','gear_pair',
  'conduction_body','trace_contact',
  'heat_capacity','heater','conductance','signal_source','affine_signal','signal_limiter',
  'controlled_effort','controlled_flow','sampled_controller',
  'enthalpy_body','layer_conductor','gray_radiation','nonlinear_capacitor','nonlinear_inductor','speed_controller',
]);
export const SYSTEM_V1 = 'frankensim.system.v1';
const RESULT_V1 = 'frankensim.system.result.v1';
export const isSystemResultSchema = schema => schema === 'frankensim.system.result.v0' || schema === RESULT_V1;
const fail=message=>{throw new Error(message);};
const object=value=>value!==null&&typeof value==='object'&&!Array.isArray(value);
const bytes=text=>new TextEncoder().encode(text).length;

// The companion copies these checkout-relative resources into each private
// scene directory. Keep file selection separate from the CLI's property checks.
const materials = [
  '../assemblies/packs/copper-annealed-iacs-conductor-hb100-tp3287.fsmcdpk',
  '../assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk',
  'nickel200/nickel-200-annealed.fsmcdpk', 'shell_s2/shell-heat-transfer-oil-s2-2011.fsmcdpk',
  'steel316/stainless-316-nasa.fsmcdpk', 'lumber/douglas-fir-msr-1800f-green-evans-2003.fsmcdpk',
  'lumber/southern-pine-msr-mix-green-evans-2003.fsmcdpk',
];
const solids = ['steel1018/steel-1018.fsmcdpk', 'glass1826b/glass-srm-1826b.fsmcdpk'];
const contacts = ['atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk'];
export const GEAR_PACK = '../assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk';
const nitrogen = {species:'n2/species.pack', nasa9:'n2/nasa9.pack', transport:'n2/transport.fsmcdpk'};
function positive(value,name){
  if(!Number.isFinite(value)||value<=0)fail(`${name} must be positive and finite.`);
  return value;
}
// Only normalize the clocks used to bound this process. All physical quantities
// and the unmodified v1 source are submitted to fs-cli for native validation.
const timeUnits = new Map([['s',1],['min',60],['h',3600]]);
const timePrefixes = new Map([['p',1e-12],['n',1e-9],['u',1e-6],['µ',1e-6],['m',1e-3],
  ['c',1e-2],['d',1e-1],['k',1e3],['M',1e6],['G',1e9],['T',1e12]]);
function clockSeconds(value, name) {
  let magnitude, unit;
  if (typeof value === 'string') {
    const match = /^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµ]+)$/.exec(value.trim());
    if (match) {magnitude = Number(match[1]); unit = match[2];}
  } else if (object(value) && Object.keys(value).length === 2) {
    magnitude = value.value; unit = value.unit;
  }
  let scale = timeUnits.get(unit);
  if (scale === undefined && typeof unit === 'string' && timePrefixes.has(unit[0]) && timeUnits.has(unit.slice(1)))
    scale = timePrefixes.get(unit[0]) * timeUnits.get(unit.slice(1));
  if (typeof magnitude !== 'number' || scale === undefined)
    fail(`${name} needs an explicit time in s, min or h, optionally with an SI prefix.`);
  return positive(magnitude * scale, name);
}

// JSON.parse has already checked the grammar. Reject repeated object members
// before passing the source bytes to a second parser or identifying it by digest.
function checkDistinctKeys(source) {
  const objects = [];
  for (const match of source.matchAll(/"(?:\\[\s\S]|[^"\\])*"\s*:?|[{}]/g)) {
    const token = match[0];
    if (token === '{') objects.push(new Set());
    else if (token === '}') objects.pop();
    else if (token.endsWith(':')) {
      const key = JSON.parse(token.slice(0, -1));
      const keys = objects.at(-1);
      if (keys.has(key)) fail(`Repeated JSON member: ${key}.`);
      keys.add(key);
    }
  }
}
// Only SI scalars with known units and v1 quantities with explicit units.
// Held inputs expose amplitudes. Timing and material tables stay in the JSON editor.
const inputUnits = new Map(Object.entries({
  current_a:'A', voltage_v:'V', resistance_ohm:'Ω', charge_c:'C', capacitance_f:'F', inductance_h:'H', flux_wb:'Wb',
  temperature_k:'K', capacity_j_k:'J/K', power_w:'W', heat_rate_w:'W', conductance_w_k:'W/K',
  contact_resistance_m2_k_w:'m² K/W', specific_enthalpy_j_kg:'J/kg', area_m2:'m²',
  mass_kg:'kg', force_n:'N', normal_n:'N', position_m:'m', extension_m:'m', velocity_m_s:'m/s',
  length_m:'m', radius_m:'m', stiffness_n_m:'N/m', damping_n_s_m:'N s/m', inertia_kg_m2:'kg m²',
  angular_velocity_rad_s:'rad/s', torque_n_m:'N m', pressure_pa:'Pa', volume_m3:'m³', flow_m3_s:'m³/s',
  capacity_c:'C', lead_resistance_ohm:'Ω', winding_resistance_ohm:'Ω', rotor_inertia_kg_m2:'kg m²',
  stator_inertia_kg_m2:'kg m²', coupling_nm_per_a:'N m/A', bearing_drag_nm_s_per_rad:'N m s/rad',
  soc:'1', motor_current_a:'A', converter_current_a:'A', bus_v:'V', polarization_v:'V',
  conductivity_w_m_k:'W/(m K)', resistance_m2_k_w:'m² K/W', coefficient_w_m2_k:'W/(m² K)',
  volumetric_heat_capacity_j_m3_k:'J/(m³ K)',
  bath_k:'K', spacing_m:'m',
}));
function scalarSpans(source) {
  // Parse the same tree with scalar tokens replaced by source spans. This
  // works for repeated values and escaped names without reformatting a draft.
  return JSON.parse(source.replace(/"(?:\\.|[^"\\])*"\s*:?|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g,
    (token, start) => token.endsWith(':') ? token : `[${start},${start+token.trimEnd().length}]`));
}
export function systemInputs(source) {
  const {scene} = readSystemScene(source, {draft:true});
  const explicit = scene.schema === SYSTEM_V1;
  if (scene.schema==='frankensim.system.v0') checkDistinctKeys(source);
  const spans = scalarSpans(source);
  const inputs = [];
  function scalar(label, key, value, location, unit=inputUnits.get(key)) {
    if (explicit && typeof value === 'string' && !['kind','id','prescribe'].includes(key)) {
      const [quote,endQuote] = location;
      const match = /^"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+([^"\\]+)"$/.exec(source.slice(quote,endQuote));
      if (match && Number.isFinite(+match[1])) inputs.push({
        label, unit:match[2], start:quote+1, end:quote+1+match[1].length, token:match[1],
      });
    } else if (explicit && object(value) && typeof value.unit === 'string' && Number.isFinite(value.value)) {
      const [start,end] = location.value;
      inputs.push({label, unit:value.unit, start, end, token:source.slice(start,end)});
    } else if (!explicit && Number.isFinite(value) && unit) {
      const [start,end] = location;
      inputs.push({label, unit, start, end, token:source.slice(start,end)});
    }
  }
  function collect(name, fields, locations) {
    for (const [key,value] of Object.entries(fields)) {
      // A massless thermal junction uses this only as a solver starting guess.
      if (fields.kind === 'heat_node' && key === 'temperature_k') continue;
      const label = `${name} · ${key}`;
      if (Array.isArray(value?.held_table) && value.held_table.length <= 64) {
        const start = inputs.length;
        value.held_table.forEach((pair,i) => {
          if (!Array.isArray(pair) || pair.length !== 2) return;
          const time = explicit ? pair[0] : pair[0]+' s';
          const at = typeof time === 'string' && time.length < 32 ? ' at '+time : '';
          scalar(`${label} [${i+1}]${at}`,key,pair[1],locations[key].held_table[i][1]);
        });
        // Change the drive without leaving residual charge by editing only
        // one half of a charge/discharge pair. Keep the original time grid.
        if ((key==='current' || key==='current_a') && inputs.length-start===value.held_table.length) {
          const targets = inputs.slice(start).filter(f=>Number(f.token)!==0);
          if (targets.length>1) inputs.splice(start,0,{
            label:'Scale all current holds · '+name,unit:'×',token:'1',targets,multiply:true,source,
          });
        }
      } else {
        scalar(label,key,value,locations[key]);
      }
    }
  }
  if (scene.schema===PIPE_WAVE) {
    for (const end of ['left','right']) {
      if (scene[end].kind==='valve' && Number.isFinite(scene[end].closing_time_s)) {
        const [start,endToken]=spans[end].closing_time_s;
        inputs.push({label:end+' valve · closing time',unit:'s',start,end:endToken,
          token:source.slice(start,endToken),valve:end});
      }
    }
    for (const side of ['left','right']) {
      if (object(scene.initial[side])) collect('Initial '+side,scene.initial[side],spans.initial[side]);
    }
    scalar('Pipe · pressure limit','pressure_pa',scene.pipe.pressure_limit_pa,spans.pipe.pressure_limit_pa);
    scalar('Pipe · bore','bore_m',scene.pipe.bore_m,spans.pipe.bore_m,'m');
    scalar('Observation time','duration_s',scene.duration_s,spans.duration_s,'s');
    return inputs;
  }
  if (scene.schema===LAYERS) {
    scalar('Series current','current_a',scene.current_a,spans.current_a);
    scalar('Sink temperature','temperature_k',scene.sink_temperature_k,spans.sink_temperature_k);
    scalar('Heat footprint','area_m2',scene.footprint_area_m2,spans.footprint_area_m2);
    scene.parts.forEach(({name,conductor,layer,pack,state},i)=>{
      const loc = spans.parts[i];
      const alloy = solderChoices.find(([id,,values])=>id===name && values[1]===pack);
      if (alloy && Array.isArray(state)) {
        const axis = state.findIndex(s=>s?.name===alloy[2][2] && s.value==='1');
        if (axis>=0) inputs.push({label:'Solder alloy',token:name,source,choices:solderChoices,
          positions:[loc.name,loc.pack,loc.state[axis].name]});
      }
      if (conductor) collect(name,conductor,loc.conductor);
      if (!layer) return;
      if (!pack.endsWith('/printed-wiring-board-graebner-1995.fsmcdpk'))
        return scalar(name+' · thickness','length_m',layer.thickness_m,loc.layer.thickness_m);
      // A measured board is one construction. Change its three coordinates
      // together and keep the actual conduction distance in step.
      const keys = ['continuous-copper-planes','copper-plane-thickness-total','board-thickness'];
      const positions = keys.map(key=>loc.state?.[state?.findIndex(axis=>axis?.name===key)]?.value);
      if (!positions.every(Array.isArray) || !Array.isArray(loc.layer.thickness_m)) return;
      const [start,end] = positions[0], token = JSON.parse(source.slice(start,end));
      if (token==='2' || token==='4') inputs.push({label:'Board construction',unit:'planes',token,source,
        positions:[...positions,loc.layer.thickness_m],choices:[
          ['2','PC1 · 2 planes · 1.66 mm',['2','132um','1.66mm',.00166]],
          ['4','PC2 · 4 planes · 1.68 mm',['4','264um','1.68mm',.00168]],
        ]});
    });
    return inputs;
  }
  if (scene.schema === SECTION) {
    for (const group of ['materials','segments']) {
      for (const [name,row] of Object.entries(scene[group])) {
        if (group==='materials' && Number.isFinite(row.conductivity_w_m_k)) {
          scalar(name+' · conductivity_w_m_k','conductivity_w_m_k',row.conductivity_w_m_k,spans[group][name].conductivity_w_m_k);
          inputs.at(-1).material = name;
        } else if (group==='segments') collect(name,row,spans[group][name]);
      }
    }
    scalar('Mesh · maximum spacing','spacing_m',scene.spacing_m,spans.spacing_m);
    return inputs;
  }
  // One editable room temperature across several faces. Keep the
  // individual boundaries and the initial temperatures independent.
  for (const [i,c] of scene.connections.entries()) {
    if (typeof c?.prescribe === 'string') collect(c.prescribe,c,spans.connections[i]);
  }
  if (!explicit && !scene.connections.some(c=>c?.temperature_k?.held_table)) {
    const baths = inputs.filter(f=>f.label.endsWith(' · temperature_k'));
    if (baths.length>1 && baths.every(f=>Number(f.token)===Number(baths[0].token)))
      inputs.unshift({...baths[0],label:'All '+baths.length+' prescribed temperatures',targets:baths});
  }
  for (const [key,part] of Object.entries(scene.elements)) {
    const name = Array.isArray(scene.elements) ? part.id : key;
    collect(name,part,spans.elements[key]);
    if (part.kind==='engine_cylinder') {
      const loc = spans.elements[key];
      const ratio = (where,row,field,at) => {
        if (!Number.isFinite(row[field])) return;
        const [start,end] = at[field];
        inputs.push({label:where+' · '+field,unit:'1',start,end,token:source.slice(start,end)});
      };
      ratio(name,part,'compression_ratio',loc);
      if (object(part.closed_cycle)) collect(name+'.closed_cycle',part.closed_cycle,loc.closed_cycle);
      const emissions = part.closed_cycle?.emissions;
      if (object(emissions)) {
        const spans = loc.closed_cycle.emissions, id = name+'.closed_cycle.emissions';
        for (const field of ['equivalence_ratio','egr_mass_fraction','zones']) ratio(id,emissions,field,spans);
        // The CLI requires all mole fractions to be explicit for a blend.
        // Only undo our own preset. A custom composition stays in the editor.
        const blend = ', "composition": '+JSON.stringify({methane:.935,ethane:.035,propane:.007,nitrogen:.015,carbon_dioxide:.008});
        if (typeof emissions.fuel==='string') {
          const [start,end] = spans.fuel;
          const pure = emissions.fuel==='methane' && !Object.hasOwn(emissions,'composition');
          if (pure || (emissions.fuel==='natural_gas' && source.startsWith(blend,end)))
            inputs.push({label:id+' · fuel',token:emissions.fuel,source,positions:[[start,pure?end:end+blend.length]],
              choices:[['methane','Methane',['methane']],['natural_gas','US pipeline blend',['natural_gas'],blend]]});
        }
      }
    }
    if (part.kind === 'motor_drive' || part.kind === 'synchronous_drive') {
      for (const field of ['battery','motor','converter','speed','current','start'])
        if (object(part[field])) collect(name+'.'+field,part[field],spans.elements[key][field]);
    }
    const list = {thermal_timeline:'cells', kirchhoff_circuit:'branches'}[part.kind];
    if (list) part[list].forEach((row,i) => {
      if (object(row)) collect(`${name}.${list}[${i}]`,row,spans.elements[key][list][i]);
    });
    if (object(part.geometry)) collect(name+'.geometry',part.geometry,spans.elements[key].geometry);
    if (!explicit && Array.isArray(part.bodies)) part.bodies.forEach((body,i) => {
      if (object(body?.solid)) collect(name+'.body'+i,body.solid,spans.elements[key].bodies[i].solid);
    });
  }
  return inputs;
}

export function changeSystemInput(source,field,number) {
  if (field.choices) {
    if (field.source!==source) fail('The input has changed. Select it again.');
    const option = field.choices.find(([key])=>key===String(number));
    if (!option) fail('Choose '+field.choices.map(c=>c[1]).join(' or ')+'.');
    const edits = field.positions.map(([start,end],i)=>[start,end,JSON.stringify(option[2][i])+(option[3]??'')]);
    for (const [a,b,text] of edits.sort((a,b)=>b[0]-a[0])) source = source.slice(0,a)+text+source.slice(b);
    return source;
  }
  if (!Number.isFinite(number)) fail('Supply a finite value.');
  if (field.multiply && field.source!==source) fail('The input has changed. Select it again.');
  if (field.material) return setSectionConductivity(source,field.material,number);
  for (const {start,end,token} of (field.targets ?? [field]).slice().reverse()) {
    if (source.slice(start,end)!==token) fail('The input has changed. Select it again.');
    const next = field.multiply ? Number(token)*number : number;
    if (!Number.isFinite(next)) fail('Use a smaller current multiplier.');
    source = source.slice(0,start) + String(next) + source.slice(end);
  }
  return source;
}

export function isInterfaceTarget(target) {
  const object = (value,size) => value && typeof value==='object' && !Array.isArray(value) &&
    Object.keys(value).length===size;
  const state = s => object(s,4) && ['chemistry','phase','process'].every(key=>
    typeof s[key]==='string' && s[key].trim()) && Number.isInteger(s.revision) &&
    s.revision>=0 && s.revision<=0xffffffff;
  return !!(object(target,2) && state(target.surface_a) && state(target.surface_b));
}

// Compare normal B on one source's descending branches. A missing H is a
// missing sample. The largest recorded −BH need not be the continuous peak.
export function magnetBranches(source, selected) {
  if (!['model-demagnetization-flux-density','derived-demagnetization-flux-density'].includes(selected.property) ||
      selected.unit!=='kg·s^-2·A^-1' || !selected.source || !selected.lookup) return [];
  const fixed = row=>JSON.stringify(row.lookup.axes.filter(a=>a.name!=='temperature' && a.name!=='magnetic-field-strength'));
  const signature = fixed(selected), branches = [];
  for (const row of source.properties) {
    const c = row.curve;
    if (row.property!==selected.property || row.source!==selected.source || row.unit!==selected.unit ||
        !row.lookup || fixed(row)!==signature || c?.axis!=='magnetic-field-strength' ||
        c.axis_unit!=='m^-1·A' || c.interpolation!=='tabulated') continue;
    const temp = row.lookup.axes.find(a=>a.name==='temperature' && a.unit==='K' && a.kind==='absolute-temperature');
    if (!temp || temp.lower_si!==temp.upper_si || !Number.isFinite(temp.lower_si)) continue;
    let peak = null;
    for (const [index,[h,b]] of c.points_si.entries()) {
      const kj = -h*b/1000;
      if (h<0 && b>=0 && Number.isFinite(kj) && (!peak || kj>peak.kj)) peak = {h,b,kj,index};
    }
    if (peak) branches.push({row,kelvin:temp.lower_si,peak});
  }
  return branches.sort((a,b)=>a.kelvin-b.kelvin);
}

// Prepare a native discovery request, never a computed value. A legacy axis
// stays untyped even when the source supplies the dimensions of a curve.
export function sourcePoint(source,row,index=0,paired=null) {
  const {lookup,curve} = row;
  if (!lookup || lookup.axes.length>64) return null;
  let target;
  if (source.family==='interface') {
    if (paired || !isInterfaceTarget(source.interface_target)) return null;
    target = source.interface_target;
  } else if (source.family==='material-card') target = 'materials';
  else if (source.family==='properties') target = 'properties';
  else return null;
  if (paired && (!paired.lookup || JSON.stringify(paired.lookup.axes)!==JSON.stringify(lookup.axes))) return null;
  if (curve && (!curve.points_si[index] || !lookup.axes.some(a=>a.name===curve.axis))) return null;
  const axes = [];
  for (const a of lookup.axes) {
    const x = a.name===curve?.axis;
    const raw = x ? curve.points_si[index][0] : a.sample_si ?? a.lower_si;
    if (!Number.isFinite(raw) || raw<a.lower_si || raw>a.upper_si) return null;
    const unit = a.unit ?? (x ? curve.axis_unit : null);
    const value = String(raw)+(unit && unit!=='1' ? ' '+unit : '');
    const rank = x ? 0 : a.lower_si!==a.upper_si ? 1 : /^source[-_]/.test(a.name) ? 3 : 2;
    axes.push({name:a.name,kind:a.kind,value,rank});
  }
  const properties = (paired ? [paired,row] : [row]).map(p=>({name:p.property,unit:p.unit,kind:p.lookup.kind}));
  return {schema:'frankensim.discovery.v1',target,properties,models:[],selection:'single-claim-only',
    domain:{mode:'local-state',axes:axes.sort((a,b)=>a.rank-b.rank).map(({rank,...a})=>a)}};
}

// A complete local-state answer can supply an explicitly constant estimate.
// An interval, nearby claim or unproven condition cannot choose that value.
function localScalar(report,request,source,name,kind,unit,pair=false) {
  if ((source.family==='interface')!==pair || isInterfaceTarget(request.target)!==pair) return null;
  const [pack] = report.candidates;
  if (report.domain!=='local-state' || report.candidates.length!==1 || pack.status!=='complete' ||
      pack.pack!==source.pack_id || pack.hash!==source.pack_hash || report.unknown_properties?.length ||
      request.selection!=='single-claim-only' || request.domain?.mode!=='local-state' ||
      !Array.isArray(request.domain.axes) || !request.properties?.some(p=>p.name===name && p.kind===kind)) return null;
  const matches = pack.properties.filter(p=>p.name===name);
  const p = matches[0];
  if (matches.length!==1 || p.status!=='supported' || p.upper_si!=null || p.undeclared_axes?.length ||
      !Number.isFinite(p.lower_si) || p.lower_si<=0 || !/^[0-9a-f]{64}$/.test(p.claim)) return null;
  const lines = source.properties.filter(row=>row.property===p.name);
  if (!lines.length || lines.some(row=>row.unit!==unit)) return null;
  const conditions = request.domain.axes.map(a=>a.name+'='+a.value).join(', ');
  return {p,pack,conditions,lines};
}

// The imposed motion never sticks. Only a scalar kinetic coefficient at a
// known load and nonzero speed can supply this constant-slip estimate.
export function slidingPoint(report,request,source) {
  const match = localScalar(report,request,source,'kinetic-friction-coefficient','dimensional','1',true);
  if (!match || match.pack.kind!=='interface') return null;
  const coordinate = (name,units) => {
    const axes = request.domain.axes.filter(a=>a.name===name);
    if (axes.length!==1 || typeof axes[0].value!=='string') return null;
    const parts = /^([+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(\S*)$/.exec(axes[0].value.trim());
    if (!parts || !(units.includes(parts[2]) || (!parts[2] && axes[0].kind==='legacy'))) return null;
    const value = Number(parts[1]);
    return Number.isFinite(value) && value>0 ? value : null;
  };
  const load = coordinate('normal_force',['N','kg·m·s^-2']);
  const speed = coordinate('sliding_speed',['m/s','m·s^-1']);
  if (!load || !speed) return null;
  const {p,pack,conditions} = match;
  return {load,speed,mu:p.lower_si,pack:pack.pack,hash:pack.hash,claim:p.claim,conditions};
}

export function setSlidingPoint(text,point) {
  const slide = readSystemScene(text).scene.elements?.slide;
  const law = slide?.law?.coulomb;
  if (slide?.kind!=='sliding_interface' || !Number.isFinite(slide.normal_n) ||
      !Number.isFinite(law?.kinetic_mu) || !Number.isFinite(law.static_mu) ||
      !Array.isArray(slide.slip_rate_m_s) || slide.slip_rate_m_s.length!==2 ||
      !Number.isFinite(slide.slip_rate_m_s[0]) || slide.slip_rate_m_s[1]!==0)
    fail('Use a Coulomb sliding interface named slide moving along the first axis.');
  checkDistinctKeys(text);
  const s = scalarSpans(text).elements.slide;
  const mu = positive(point.mu,'kinetic coefficient');
  const edits = [[...s.normal_n,positive(point.load,'normal force')],
    [...s.slip_rate_m_s[0],positive(point.speed,'slip speed')],
    [...s.law.coulomb.kinetic_mu,mu],[...s.law.coulomb.static_mu,mu]];
  for (const [start,end,value] of edits.sort((a,b)=>b[0]-a[0])) text = text.slice(0,start)+value+text.slice(end);
  return text;
}

// Pc is the power of this entire specimen. Neither Pcm nor Pcv is a watt value.
export function sampleCoreLoss(report,request,source) {
  const match = localScalar(report,request,source,'sample-core-loss','dimensional','kg·m^2·s^-3');
  if (!match) return null;
  const {p,pack,conditions} = match;
  const drive = request.domain.axes.filter(a=>['frequency','flux-density-setpoint'].includes(a.name))
    .map(a=>a.value.replace(/(Hz|T)$/, ' $1')).join(' · ');
  return {watts:p.lower_si, pack:pack.pack, drive, conditions, hash:pack.hash, claim:p.claim};
}

export function setSamplePower(text,watts) {
  const sample = readSystemScene(text).scene.elements?.sample;
  if (sample?.kind!=='heater' || !Number.isFinite(sample.power_w) || !Number.isFinite(watts) || watts<=0)
    fail('Use a constant heater named sample and a positive loss in watts.');
  checkDistinctKeys(text);
  const [start,end] = scalarSpans(text).elements.sample.power_w;
  return text.slice(0,start)+String(watts)+text.slice(end);
}

export function couponRequest(source,row) {
  if (row.curve || row.property!=='thermal-conductivity' ||
      !row.lookup?.axes.some(a=>a.name==='temperature' && a.kind==='absolute-temperature' && a.lower_si===a.upper_si))
    return null;
  const candidates = source.properties.filter(p=>p.property==='volumetric-heat-capacity' && !p.curve &&
    p.conditions===row.conditions);
  return candidates.length===1 ? sourcePoint(source,candidates[0],0,row) : null;
}

// Both constants must come from the same supported state. No density is
// needed or inferred. A mass-specific heat capacity is a different quantity.
export function couponProperties(report,request,source) {
  const k = localScalar(report,request,source,'thermal-conductivity','thermal-conductivity','kg·m·s^-3·K^-1');
  const cv = localScalar(report,request,source,'volumetric-heat-capacity','dimensional','kg·m^-1·s^-2·K^-1');
  if (!k || !cv) return null;
  const temp = request.domain.axes.find(a=>a.name==='temperature' && a.kind==='absolute-temperature');
  const parts = temp?.value?.trim().match(/^(.+?)\s*(K|degC)$/);
  if (!parts) return null;
  const kelvin = Number(parts[1]) + (parts[2]==='degC' ? 273.15 : 0);
  if (!Number.isFinite(kelvin) || kelvin<=0) return null;
  return {kelvin,conductivity:k.p.lower_si,capacity:cv.p.lower_si,conditions:k.conditions,
    pack:k.pack.pack,hash:k.pack.hash,claims:[k.p.claim,cv.p.claim]};
}

export function setCouponProperties(text,point) {
  const coupon = readSystemScene(text).scene.elements?.coupon;
  if (coupon?.kind!=='conduction_body' || coupon.material)
    fail('Use a conduction body named coupon with constant thermal properties.');
  checkDistinctKeys(text);
  const spans = scalarSpans(text).elements.coupon;
  const edits = Object.entries({conductivity_w_m_k:point.conductivity,
    volumetric_heat_capacity_j_m3_k:point.capacity,temperature_k:point.kelvin}).map(([key,value])=>{
      if (!Number.isFinite(coupon[key])) fail('Expected a number for '+key+'.');
      return [...spans[key],positive(value,key)];
    });
  for (const [start,end,value] of edits.sort((a,b)=>b[0]-a[0])) text = text.slice(0,start)+value+text.slice(end);
  return text;
}

export function sectionConductivity(report,request,source) {
  // The private compiler's documented supplier format names a dimensional
  // scalar thermal_conductivity and uses the legacy T coordinate in kelvin.
  const supplier = source.family==='material-card' && request.target==='materials' &&
    request.properties?.length===1 && request.properties[0].name==='thermal_conductivity';
  const match = supplier
    ? localScalar(report,request,source,'thermal_conductivity','dimensional','kg·m·s^-3·K^-1')
    : localScalar(report,request,source,'thermal-conductivity','thermal-conductivity','kg·m·s^-3·K^-1');
  if (!match) return null;
  const {p,pack,conditions,lines} = match;
  const axis = request.domain.axes[0];
  if (supplier && (lines.length!==1 || request.domain.axes.length!==1 || axis.name!=='T' ||
      axis.kind!=='legacy' || !/ K$/.test(axis.value))) return null;
  const note = supplier ? `${source.state}. ${lines[0].source}. ${lines[0].conditions} K. ` : '';
  const tolerance = p.product_variation?.tolerance_si;
  const spread = Number.isFinite(tolerance) ? `Supplier tolerance ±${tolerance} W/(m K). ` : '';
  const uncertainty = lines.length===1 && lines[0].uncertainty ? 'Source uncertainty '+lines[0].uncertainty+'. ' : '';
  return {value:p.lower_si, pack:pack.pack, conditions,
    source:`Constant estimate of ${p.lower_si} W/(m K) from ${pack.pack} at ${conditions}. `+note+uncertainty+spread+
      `Section conditions are not checked against the source. Pack ${pack.hash}, claim ${p.claim}.`};
}

// Change only the two scalar tokens, preserving coordinate precision, object
// order, whitespace and unrelated source notes in the submitted file.
export function setSectionConductivity(text,name,value,source) {
  const {scene} = readSystemScene(text);
  const row = scene.schema===SECTION && Object.hasOwn(scene.materials,name) && scene.materials[name];
  if (!Number.isFinite(row?.conductivity_w_m_k) || typeof row.source!=='string')
    fail('Choose a section material with a numeric conductivity and a source note.');
  const manual = 'Manual conductivity override. Previous reference only. ';
  const note = source ?? (row.source.startsWith(manual) ? row.source : manual+row.source);
  const spans = scalarSpans(text).materials[name];
  const edits = [[...spans.conductivity_w_m_k,String(positive(value,'Conductivity'))],
    [...spans.source,JSON.stringify(note)]];
  for (const [start,end,replacement] of edits.sort((a,b)=>b[0]-a[0]))
    text = text.slice(0,start)+replacement+text.slice(end);
  readSystemScene(text);
  return text;
}
// Only interval endpoints are editable. Paths, design, budgets and probe
// names stay with the trusted example, on both sides of the HTTP boundary.
export function wallStudyPlan(plan,ranges) {
  if (ranges===undefined) return plan;
  if (!Array.isArray(ranges) || ranges.length!==plan.inputs.length) fail('Supply one range per wall input.');
  return {...plan,inputs:plan.inputs.map((x,i)=>{
    const r = ranges[i];
    if (!Array.isArray(r) || r.length!==2 || !r.every(Number.isFinite) || !(r[0]<r[1]) ||
        !Number.isFinite(r[1]-r[0])) fail(`Choose a lower and a larger upper value for ${x.name}.`);
    if (x.name!=='position' && r[0]<=0) fail(`Both ${x.name} values must be positive.`);
    return {...x,uniform:r.slice()};
  })};
}

// A trial reuses the submitted scene. Replace just the three sampled numbers,
// keeping unrelated precision and distinguishing sampled k from a card value.
export function wallTrial(source, result, index) {
  const row = result.samples[index];
  if (!row) fail('Select a recorded trial.');
  const spans = scalarSpans(source);
  const edits = result.inputs.map(({path},i) => [...path.reduce((o,k)=>o[k],spans),String(row.inputs[i])]);
  const note = `Illustrative uniform study, seed ${result.seed}, trial ${index+1}.`;
  edits.push([...spans.materials.foam.source,JSON.stringify(note)]);
  for (const [start,end,replacement] of edits.sort((a,b)=>b[0]-a[0]))
    source = source.slice(0,start)+replacement+source.slice(end);
  readSystemScene(source);
  return source;
}

// Retain the first trial on ties. The Sobol design repeats some input
// combinations for probes that do not depend on all three parameters.
export function wallExtremes(result,probe) {
  const value = i => result.samples[i].values[probe];
  let low = 0, high = 0;
  for (let i=1;i<result.samples.length;i++) {
    if (value(i)<value(low)) low = i;
    if (value(i)>value(high)) high = i;
  }
  return [low,high];
}

export function wallReplayDifferences(result,index,section) {
  return result.probes.filter((path,j) => {
    const value = path.split('.').reduce((o,k)=>o?.[k],section);
    return !Object.is(value,result.samples[index].values[j]);
  });
}

export function readWallStudy(text,plan) {
  const {command,status,run,receipt,result:r} = JSON.parse(text);
  const total = plan.samples*plan.replicates*(2+plan.inputs.length);
  const vector = (values,n) => Array.isArray(values) && values.length===n && values.every(Number.isFinite);
  if (command!=='study' || status!=='completed' || !/^study-[a-f0-9]{64}$/.test(run) ||
      receipt?.driver!=='system-section-study-v1' || receipt.status!==status || receipt.samples_completed!==total ||
      r?.status!==status || r.method!=='sobol' || r.seed!==plan.seed || r.replicates!==plan.replicates ||
      r.samples_per_replicate!==plan.samples || r.samples_evaluated!==total || r.samples_planned!==total ||
      JSON.stringify(r.probes)!==JSON.stringify(plan.probes) || r.inputs?.length!==plan.inputs.length ||
      !plan.inputs.every((x,i)=>['name','unit','uniform','path'].every(k=>JSON.stringify(x[k])===JSON.stringify(r.inputs[i]?.[k]))) ||
      r.samples?.length!==total || !r.samples.every(s=>vector(s.inputs,r.inputs.length) && vector(s.values,r.probes.length)) ||
      r.statistics?.length!==r.probes.length || !r.statistics.every(({probe,effects},i)=>probe===r.probes[i] && (effects===null ||
        (effects?.length===r.inputs.length && effects.every((e,j)=>e.input===r.inputs[j].name &&
          [e.first_order,e.total_order,e.first_order_se,e.total_order_se].every(Number.isFinite)))))) {
    fail('The native study did not return a complete sensitivity result for this wall.');
  }
  return r;
}
function width(value,name){
  if(!Array.isArray(value)||value.length>64)fail(`${name} must be an array with at most 64 entries.`);
  return value.length;
}
export function readSystemScene(text,{draft=false}={}){
  if(typeof text!=='string'||bytes(text)>SYSTEM_LIMITS.bytes)fail('System scenes must be UTF-8 JSON of at most 1 MiB.');
  const scene=JSON.parse(text);
  if (scene?.schema===PIPE_WAVE) {
    checkDistinctKeys(text);
    const {pipe,fluid,left,right,initial,probes_m}=scene;
    if (![pipe,fluid,left,right,initial].every(object))
      fail('A pipe needs geometry, fluid, left and right ends and an initial state.');
    const length=positive(pipe.length_m,'Pipe length'), cells=pipe.cells??100;
    if (!Number.isInteger(cells) || cells<4 || cells>4096) fail('Choose 4–4096 pipe cells.');
    if (Object.hasOwn(pipe,'pressure_limit_pa')) positive(pipe.pressure_limit_pa,'Pressure limit');
    const stations=probes_m??[0,length/2,length];
    if (!width(stations,'probes_m') || stations.some(x=>!Number.isFinite(x) || x<0 || x>length))
      fail('Choose at least one probe position between zero and the pipe length in metres.');
    return {scene,packs:[],summary:{cells,stations,duration_s:positive(scene.duration_s,'Duration')}};
  }
  if (scene?.schema===LAYERS) {
    checkDistinctKeys(text);
    if (!Array.isArray(scene.parts) || !scene.parts.length || scene.parts.length>SYSTEM_LIMITS.elements)
      fail('Use 1 to 64 board parts.');
    const packs = new Set();
    for (const part of scene.parts) {
      if (!boardPacks.has(part?.pack)) fail('Choose a bundled circuit board pack. Use the CLI for other files.');
      packs.add(part.pack);
    }
    return {scene,packs:[...packs],summary:{parts:scene.parts.length}};
  }
  if (scene?.schema === SECTION) {
    checkDistinctKeys(text);
    const groups = {materials:64, regions:64, segments:256, probes:256};
    if (Object.keys(scene).some(k=>!Object.hasOwn(groups,k) && !['schema','spacing_m','budget'].includes(k)))
      fail('Only self-contained plane sections are supported.');
    for (const [key,limit] of Object.entries(groups)) {
      const entries = scene[key];
      if (!object(entries) || Object.keys(entries).length > limit ||
          Object.values(entries).some(row=>!object(row)))
        fail(`A section needs a ${key} object with at most ${limit} entries.`);
    }
    for (const key of ['cells','iterations']) {
      const value = scene.budget?.['max_'+key];
      if (!Number.isSafeInteger(value) || value < 1 || value > SYSTEM_LIMITS[key])
        fail(`Set max_${key} between 1 and ${SYSTEM_LIMITS[key]} for local sections.`);
    }
    positive(scene.spacing_m,'Maximum mesh spacing');
    return {scene,packs:[],summary:{regions:Object.keys(scene.regions).length,
      probes:Object.keys(scene.probes).length, spacing_m:scene.spacing_m}};
  }
  if(!object(scene)||(scene.schema!==SYSTEM_V1 && scene.schema!=='frankensim.system.v0'))
    fail('Choose a system v1, v0, plane-section.v1 or electrothermal.layers.v1 JSON scene.');
  const v1 = scene.schema === SYSTEM_V1;
  const allowed = ['schema','solver','adaptive','materials','elements','connections',
    ...(v1 ? ['units','duration','step','sample_every','card_catalog'] : ['duration_s','step_s','sample_every_s'])];
  if (v1) {
    checkDistinctKeys(text);
    if (Object.hasOwn(scene,'card_catalog')) {
      const catalog = scene.card_catalog;
      if (!object(catalog) || Object.entries(catalog).some(([key,items]) =>
        !['packs','stores'].includes(key) || !Array.isArray(items) || items.length))
        fail('External pack and store catalogs require the native CLI.');
    }
  }
  if(Object.keys(scene).some(key=>!allowed.includes(key)))fail('Unsupported system scene field. The local runner accepts self-contained system scenes only.');
  const files = new Set();
  function includePack(choices, file, name) {
    const tracked = choices.find(path => path === file);
    if (v1 || !tracked) fail(`${name} needs a bundled v0 pack. Use the native CLI for external files.`);
    files.add(tracked);
  }
  if (scene.materials != null) {
    if (!object(scene.materials) || Object.keys(scene.materials).length > SYSTEM_LIMITS.elements)
      fail('Supply up to 64 named material declarations.');
    for (const [id,material] of Object.entries(scene.materials))
      includePack(materials, material?.pack, id);
  }
  const duration=v1 ? clockSeconds(scene.duration,'duration') : positive(scene.duration_s,'duration_s');
  const step=v1 ? clockSeconds(scene.step,'step') : positive(scene.step_s,'step_s');
  const interval=v1?'sample_every':'sample_every_s';
  // Offer an edit only for an absent field. Preserve every original token,
  // including explicit v1 quantities, and validate the proposed recording
  // with the same limits as execution. The runner never enables draft mode.
  if(draft&&!Object.hasOwn(scene,interval)){
    const clock=JSON.stringify(v1?scene.step:scene.step_s);
    const recording=text.replace('{', start=>`${start}\n  "${interval}": ${clock},`);
    const {summary,packs}=readSystemScene(recording);
    return {scene,summary,packs,recording};
  }
  const sampling=v1 ? clockSeconds(scene.sample_every,'sample_every') : positive(scene.sample_every_s,'sample_every_s (required for recorded channels)');
  let plannedSteps = Math.ceil(duration/step);
  const samples=Math.ceil(duration/sampling)+2;
  if(samples>SYSTEM_LIMITS.samples)fail(`Scene exceeds the ${SYSTEM_LIMITS.samples.toLocaleString('en-US')}-sample budget. Increase the sample interval.`);
  const arrayIds = v1 && Array.isArray(scene.elements);
  if (!arrayIds && !object(scene.elements)) fail('Scene elements must be a named object or a v1 array with explicit IDs.');
  const elements = arrayIds ? scene.elements.map(element => [element?.id, element]) : Object.entries(scene.elements);
  if(!elements.length||elements.length>SYSTEM_LIMITS.elements)fail('Choose a scene with 1–64 elements.');
  if(!Array.isArray(scene.connections)||scene.connections.length>SYSTEM_LIMITS.connections)fail('Scene connections must be an array with at most 256 entries.');
  let channels=0;
  let workWidth=elements.length;
  let driveSteps=0;
  const ids = new Set();
  for(const [name,element] of elements){
    if(typeof name!=='string'||!name.trim()||name.length>64)fail('Element names must contain 1–64 characters.');
    if (v1) {
      if (ids.has(name) || (object(element) && Object.hasOwn(element,'id') && element.id !== name))
        fail(`Duplicate or inconsistent element ID: ${name}.`);
      ids.add(name);
    }
    if(!object(element)||!SYSTEM_KINDS.includes(element.kind))fail(`Element ${name}: ${element?.kind??'missing kind'} is not supported by this local runner. Use the native CLI for this model.`);
    const declared = id => typeof id === 'string' && Object.hasOwn(scene.materials ?? {}, id);
    if (Object.hasOwn(element,'solid') ||
        (Object.hasOwn(element,'material') && !declared(element.material)) ||
        (Object.hasOwn(element,'materials') && (!Array.isArray(element.materials) ||
          element.materials.length !== 2 || !element.materials.every(declared))))
      fail(`${name}: choose a material declared in the scene.`);
    if (Object.hasOwn(element,'pack')) {
      if (element.kind === 'gear_pair' && v1 && element.pack === GEAR_PACK) files.add(GEAR_PACK);
      else if (element.kind === 'trace_contact') includePack(contacts, element.pack, name);
      else fail(`${name}: unexpected pack reference.`);
    }
    if (element.kind === 'gas_cavity' || Object.hasOwn(element,'sources')) {
      const rows = element.sources;
      if (v1 || element.kind !== 'gas_cavity' || !Array.isArray(rows) || rows.length !== 1 ||
          !object(rows[0]) || Object.keys(rows[0]).length !== 3 ||
          !Object.entries(nitrogen).every(([key,path]) => rows[0][key] === path))
        fail(`${name}: use the bundled nitrogen species, NASA9 and transport files together.`);
      for (const path of Object.values(nitrogen)) files.add(path);
    }
    // A controller event splits a physical step even when the requested
    // recording interval is much longer. Count off-grid clocks conservatively.
    if (element.kind === 'speed_controller' || element.kind === 'sampled_controller') {
      const period = v1 ? clockSeconds(element.sample_period, name+'.sample_period')
        : positive(element.sample_period_s, name+'.sample_period_s');
      if (!Number.isInteger(period / step)) plannedSteps += Math.ceil(duration/period);
    }
    // These are bounds on retained native samples, not inferred physical data.
    // Most scalar kernels report at most eight values. Count the cylinder's
    // torque and seven cycle readings even while they are absent at start-up.
    let count=8;
    if(element.kind==='resistance_matrix'){
      const n=width(element.matrix,name+'.matrix');
      count=n+1; // Efforts and heat.
      workWidth+=n;
    }
    if(element.kind==='port_hamiltonian'){
      const n=width(element.energy,name+'.energy'), ports=width(element.ports,name+'.ports');
      count=n+ports+1;
      workWidth+=n+ports;
    }
    if(element.kind==='kirchhoff_circuit'){
      const n=element.node_count;
      if(!Number.isInteger(n)||n<1||n>64)fail(`${name}: use 1–64 circuit nodes.`);
      const branches=width(element.branches,name+'.branches');
      count=branches+1; // One flux, charge, source output or heat per branch, plus tolerance.
      workWidth+=n+branches+width(element.mutual??[],name+'.mutual')
        +width(element.transformers??[],name+'.transformers');
    }
    if(element.kind==='thermal_timeline'){
      const n=width(element.cells,name+'.cells');
      const limit=v1 ? clockSeconds(element.max_step,name+'.max_step')
        : positive(element.max_step_s,name+'.max_step_s');
      plannedSteps=Math.max(plannedSteps,Math.ceil(duration/limit))+width(element.events??[],name+'.events');
      count=2*n+1; // Temperature and enthalpy per cell, optional boundary rate.
      workWidth+=n+width(element.links??[],name+'.links');
    }
    if(element.kind==='motor_drive'){
      const program=element.program;
      const intervals=width(program?.intervals,name+'.program.intervals');
      if(!Number.isSafeInteger(program.substeps)||program.substeps<1||program.substeps>1024)
        fail(`${name}: use 1–1024 switching substeps per interval.`);
      workWidth+=intervals*program.substeps;
      count=40; // Includes the optional switch charges and solver settings.
    }
    if(element.kind==='synchronous_drive'){
      const period=v1 ? clockSeconds(element.speed?.sample_period,name+'.speed.sample_period')
        : positive(element.speed?.sample_period_s,name+'.speed.sample_period_s');
      driveSteps+=Math.ceil(duration/Math.min(step,period));
      // The full 3 s geared example takes longer than the companion deadline.
      // Offer a visible edit. Only the user can apply it to the draft.
      if(driveSteps>2000 && draft && v1 && typeof scene.duration==='string' && duration>.1 && sampling<=.1){
        const [start,end]=scalarSpans(text).duration;
        const recording=text.slice(0,start)+'"100 ms"'+text.slice(end);
        const {summary,packs}=readSystemScene(recording);
        return {scene,summary,packs,recording,startup:true};
      }
      if(driveSteps>2000)fail('Use up to 2,000 synchronous drive steps here. Run longer drives with the native CLI.');
      count=56; // Electrical state, controller, shaft work and per-device heat rates and integrals.
    }
    if(element.kind==='gear_pair')count=11;
    if(element.kind==='engine_cylinder')count=19;
    if(element.kind==='battery')count=15; // Three charges, seven observations and five solve settings.
    if(element.kind==='gas_cavity')count=9; // One bundled species.
    if(element.kind==='conduction_body'){
      const {cells,ports=[],traces=[]}=element;
      if(!Array.isArray(cells)||cells.length!==3||!cells.every(n=>Number.isInteger(n)&&n>0&&n<=64)||
        cells[0]*cells[1]*cells[2]>4096)
        fail(`${name}: use a three-dimensional grid with at most 64 cells per axis and 4096 cells total.`);
      workWidth+=cells[0]*cells[1]*cells[2]-1;
      // Field extrema, reference density for the enthalpy form and face readings.
      count=2+Number(element.volumetric_heat_capacity_j_m3_k==null)
        +width(ports,name+'.ports')+2*width(traces,name+'.traces');
    }
    if(element.kind==='gas_volume'){
      const {carried=[]}=element;
      if(!Array.isArray(carried)||carried.length>16)fail(`${name}: supply up to 16 carried mass fractions.`);
      count=4+carried.length;
    }
    if(element.kind==='rigid_network'||element.kind==='viscoelastic_network'){
      const bodies=width(element.bodies,`${name}.bodies`);
      if(!bodies)fail(`${name}: supply at least one body.`);
      for(const body of element.bodies){
        if(!object(body))fail(`${name}: supply a body definition.`);
        if(Object.hasOwn(body,'solid'))includePack(solids,body.solid?.pack,name);
      }
      if(!Array.isArray(element.connectors)||element.connectors.length>SYSTEM_LIMITS.connections)
        fail(`${name}: supply up to 256 connectors.`);
      let links=element.connectors.length;
      for(const [i,link] of element.connectors.entries()){
        if(!object(link))fail(`${name}.connectors[${i}] must be an object.`);
        if(Object.hasOwn(link,'branches'))links+=width(link.branches,`${name}.connectors[${i}].branches`);
      }
      // Three vectors and a quaternion per body, heat per connector, energy per branch.
      count=13*bodies+links;
      workWidth+=bodies-1+links;
    }
    if(element.kind==='runoff'){
      const {shape,cells,probes={}}=element;
      if(!Array.isArray(shape)||shape.length!==2||!shape.every(n=>Number.isSafeInteger(n)&&n>0)||
        !Array.isArray(cells)||cells.length>65536||cells.length!==shape[0]*shape[1])
        fail(`${name}: supply one runoff cell per grid position, up to 65,536 cells.`);
      if(!object(probes)||Object.keys(probes).length>16)fail(`${name}: name up to 16 runoff probes.`);
      // Charge every cell for the stencil, but only retain the seven surface
      // readings plus the depth and speed at each requested probe.
      workWidth+=cells.length-1;
      count=7+2*Object.keys(probes).length;
    }
    // The junction reports both effort and flow at each scalar port.
    if(element.kind==='dirac_junction')count=2*width(element.ports,`${name}.ports`);
    if(element.kind==='modal_structure'){
      // Two state coordinates per mode, one flow per attachment row, and heat.
      const modes=element.network ? width(element.network.stiffness,`${name}.network.stiffness`)
        : width(element.modes,`${name}.modes`);
      if(!object(element.attachments))fail(`${name}.attachments must be a named object.`);
      count=2*modes+1;
      for(const [id,port] of Object.entries(element.attachments))
        count+=width(port?.weights,`${name}.attachments.${id}.weights`);
    }
    if(element.kind==='signal_source')count=width(element.waveforms,`${name}.waveforms`)+1;
    if(element.kind==='affine_signal')count=width(element.matrix,`${name}.matrix`);
    if(element.kind==='signal_limiter')count=width(element.lower,`${name}.lower`);
    if(element.kind==='sampled_controller')count=width(element.initial,`${name}.initial`)+width(element.d,`${name}.d`)+2;
    channels+=count;
  }
  if(plannedSteps>SYSTEM_LIMITS.steps)fail('Scene exceeds the 100,000 planned-step budget. Use the native CLI for larger runs.');
  if(workWidth*plannedSteps>SYSTEM_LIMITS.elements*SYSTEM_LIMITS.steps)
    fail('Scene exceeds the planned network or grid work budget. Use the native CLI for larger models.');
  if(samples*channels>SYSTEM_LIMITS.sampledValues)fail('Scene exceeds the 200,000 recorded-value budget. Increase the sample interval or use the native CLI.');
  return {scene,packs:[...files],summary:{elements:elements.length,connections:scene.connections.length,
    duration_s:duration,step_s:step,sample_every_s:sampling}};
}
// The pipe solver reports one time series per station. Transpose only coincident
// samples, retaining the original report for export and the whole-pipe extrema.
function pipeReadings(r,scene) {
  const liquid=r?.phase==='liquid', mass=r?.mass_balance, energy=r?.energy_balance;
  const finite=Number.isFinite;
  if (r?.schema!==PIPE_WAVE || r.command!=='system' || r.status!=='ok' ||
      !(liquid || r.phase==='gas') || typeof r.fluid_card!=='string' || !r.fluid_card ||
      r.solver!==(liquid?'fs-flux::hydraulics::moc-water-hammer':'fs-gas::dynamics::euler1d-hllc-muscl') ||
      !Number.isSafeInteger(r.steps) || r.steps<1 || !(r.wave_speed_m_s>0) ||
      ![r.wave_speed_m_s,r.peak_pressure_pa,r.min_pressure_pa,r.peak_pressure_position_m,
        r.peak_pressure_time_s,mass?.residual_kg,energy?.residual_j].every(finite) ||
      r.peak_pressure_pa<r.min_pressure_pa || r.peak_pressure_position_m<0 || r.peak_pressure_time_s<0 ||
      (liquid && typeof r.cavitation_detected!=='boolean') ||
      (r.pressure_limit_pa===null ? r.within_pressure_limit!==null :
        !(finite(r.pressure_limit_pa) && r.pressure_limit_pa>0 && typeof r.within_pressure_limit==='boolean')))
    fail('Expected a completed native pipe-wave report with pressures and balances.');
  const count=width(r.probes,'Pipe probes'), times=r.probes[0]?.samples;
  if (!count || !Array.isArray(times) || times.length<2 || times.length>MAX_POINTS ||
      times.length*count>SYSTEM_LIMITS.sampledValues)
    fail('Choose a pipe report with at least two samples per probe within the recording budget.');
  // Long histories are thinned, but the solver retains the last sample. Time
  // coordinates have 9 significant digits, the summary has 13. The liquid
  // method completes a whole characteristic step, sometimes past duration_s.
  const end=liquid ? r.dt_s*r.steps : r.final_time_s;
  if (!(end>0 && finite(end)) || times.length>r.steps+1 || Math.abs(times.at(-1)?.[0]-end)>5.1e-9*end)
    fail('The pipe recording must include the final solver time.');
  if (r.pressure_limit_pa!=null && r.peak_pressure_pa!==r.pressure_limit_pa &&
      r.within_pressure_limit!==(r.peak_pressure_pa<r.pressure_limit_pa))
    fail('Reported pipe peak and pressure limit disagree with the comparison.');
  // Native positions are written in scientific notation with eight fractional digits.
  const stations=scene && (scene.probes_m??[0,scene.pipe.length_m/2,scene.pipe.length_m]);
  if (scene && ((scene.name??'pipe-wave')!==r.name || stations.length!==count ||
      (scene.fluid.card && scene.fluid.card!=='custom' && scene.fluid.card!==r.fluid_card) ||
      (scene.fluid.phase && scene.fluid.phase!==r.phase) ||
      (scene.pipe.pressure_limit_pa==null ? r.pressure_limit_pa!==null :
        Number(scene.pipe.pressure_limit_pa.toPrecision(13))!==r.pressure_limit_pa)))
    fail('The native pipe report does not match the submitted scene.');
  if (!liquid) {
    const cells=r.final_profile;
    if (!Array.isArray(cells) || cells.length<4 || cells.length>4096 ||
        (scene && cells.length!==(scene.pipe.cells??100)) ||
        cells.some((p,i)=>![p?.x_m,p?.pressure_pa,p?.density_kg_m3,p?.velocity_m_s,p?.temperature_k].every(finite)
          || p.x_m<0 || (i && p.x_m<=cells[i-1].x_m)))
      fail('Expected a final gas profile with one reading per cell in increasing position order.');
  }
  const samples=times.map(pair=>({time_s:pair?.[0],values:{}}));
  for (const [i,p] of r.probes.entries()) {
    if (![p?.requested_x_m,p?.actual_x_m].every(finite) || p.actual_x_m<0 || p.requested_x_m<0 ||
        (stations && Number(stations[i].toPrecision(9))!==p.requested_x_m) ||
        !Array.isArray(p.samples) || p.samples.length!==samples.length ||
        p.samples.at(-1)?.[1]!==p.final_pressure_pa)
      fail('Pipe probe positions or sample counts disagree.');
    const channel=`${r.phase} · ${i+1} · ${p.actual_x_m} m`;
    for (const [j,pair] of p.samples.entries()) {
      if (!Array.isArray(pair) || pair.length!==2 || pair[0]!==samples[j].time_s ||
          !finite(pair[0]) || !finite(pair[1]) || (j===0 ? pair[0]!==0 : pair[0]<=samples[j-1].time_s))
        fail('Pipe pressure probes need the same increasing sample times and finite pressures.');
      samples[j].values[channel]=pair[1];
    }
  }
  return {...r,samples,totals:{energy_residual_j:energy.residual_j}};
}

export function readSystemReport(text, scene = null, {finalState=false} = {}){
  if(typeof text!=='string'||bytes(text)>MAX_BYTES)fail('Native system report exceeds the 8 MiB budget. Increase sample_every_s.');
  const report=JSON.parse(text);
  if (scene?.schema===PIPE_WAVE || (!scene && report?.schema===PIPE_WAVE)) {
    checkDistinctKeys(text);
    return pipeReadings(report,scene);
  }
  if (scene?.schema===LAYERS) {
    checkDistinctKeys(text);
    function matches(rows, role, keys) {
      const parts = scene.parts.filter(p=>p[role]);
      return Array.isArray(rows) && rows.length===parts.length && rows.every((r,i)=>
        r?.name===parts[i].name && r.temperature===parts[i].temperature &&
        (role!=='layer' || r.thickness_m===parts[i].layer.thickness_m) &&
        /^[0-9a-f]{64}$/.test(r.receipt) && keys.every(k=>Number.isFinite(r[k])));
    }
    if (report?.schema!=='frankensim.electrothermal.layers.result.v1' ||
        report.current_a!==scene.current_a || report.sink_temperature_k!==scene.sink_temperature_k ||
        report.footprint_area_m2!==scene.footprint_area_m2 ||
        !['trace_temperature_k','resistance_ohm','voltage_v','joule_power_w','sink_heat_w','relative_balance_error']
          .every(k=>Number.isFinite(report[k])) ||
        !matches(report.segments,'conductor',['power_w','resistance_ohm']) ||
        !matches(report.layers,'layer',['hot_face_k','cold_face_k','conductivity_w_m_k']))
      fail('The native readings do not match the circuit board scene.');
    return report;
  }
  if (scene?.schema === SECTION) {
    checkDistinctKeys(text);
    if (report?.schema !== 'frankensim.system.plane-section.result.v1' || report.command !== 'system' ||
        report.status !== 'completed' || !/^[0-9a-f]{64}$/.test(report.input_hash) ||
        ![report.nodes,report.triangles,report.iterations].every(n=>Number.isSafeInteger(n) && n>=0) ||
        !report.nodes || !report.triangles || !Number.isFinite(report.relative_residual) ||
        report.relative_residual<0 || !Number.isFinite(report.balance_w_m))
      fail('Expected a completed native plane-section result.');
    const segments = contact => Object.keys(scene.segments).filter(k=>(scene.segments[k].kind==='contact')===contact);
    for (const [key,names] of [['temperatures_k',Object.keys(scene.probes)],
      ['outward_w_m',segments(false)],['contact_w_m',segments(true)]]) {
      const values=report[key];
      if (!object(values) || Object.keys(values).length!==names.length ||
          names.some(k=>!Object.hasOwn(values,k)||!Number.isFinite(values[k])))
        fail(`The native ${key} readings do not match the submitted section.`);
    }
    return report;
  }
  if(!object(report)||!isSystemResultSchema(report.schema))fail('Expected a native system result (v0 or v1).');
  const v1 = report.schema === RESULT_V1;
  if (scene && v1 !== (scene.schema === SYSTEM_V1)) fail('Native result schema differs from the submitted scene.');
  if (v1) {
    if (report.scene_schema !== SYSTEM_V1 || typeof report.scene_digest !== 'string' ||
        !/^[0-9a-f]{64}$/.test(report.scene_digest) || !Array.isArray(report.element_ids) || !report.element_ids.length ||
        report.element_ids.some(id => typeof id !== 'string' || !id.trim()) ||
        new Set(report.element_ids).size !== report.element_ids.length)
      fail('The v1 result is missing valid scene identity or element IDs.');
    if (scene) {
      const ids = new Set(Array.isArray(scene.elements) ? scene.elements.map(element => element.id) : Object.keys(scene.elements));
      if (ids.size !== report.element_ids.length || report.element_ids.some(id => !ids.has(id)))
        fail('Native result element IDs differ from the submitted scene.');
    }
  }
  if (finalState) checkDistinctKeys(text);
  if(!Array.isArray(report.samples)||(!finalState && report.samples.length<2)||report.samples.length>MAX_POINTS)
    fail(`Native report requires 2–${MAX_POINTS} recorded samples. Check sample_every_s.`);
  let previous=-1;
  for(const sample of report.samples){
    if(!Number.isFinite(sample?.time_s)||sample.time_s<0||sample.time_s<=previous)
      fail('System sample times must be finite, nonnegative and strictly increasing.');
    if(!object(sample.values)) fail('A system sample is missing its values object.');
    previous=sample.time_s;
  }
  return report;
}
