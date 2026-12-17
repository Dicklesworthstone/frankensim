// A visualization boundary, not a mesh repairer, physical solver or certificate.
export const MESH_SCHEMA = 'frankensim.observatory/mesh-v1';
export const MESH_LIMITS = Object.freeze({bytes: 32 * 1024 * 1024, points: 50000,
  cells: 50000, triangles: 100000, frames: 512, fields: 24, values: 2000000});
export const fail = message => {throw new Error(message);};
export function scalar(value, label = 'Value') {
  if (typeof value !== 'number' || !Number.isFinite(value) || Math.abs(value) > 1e100) fail(`${label} must be finite and at most 1e100 in magnitude.`);
  return value;
}
export function label(value, name = 'Label', limit = 200) {
  if (typeof value !== 'string' || !value.trim() || value.length > limit) fail(`Invalid ${name}.`);
  return value;
}
function array(value, name, min, max) {
  if (!Array.isArray(value) || value.length < min || value.length > max) fail(`${name}: expected ${min}–${max} entries.`);
  return value;
}
function integer(value, name, min, max) {
  if (!Number.isSafeInteger(value) || value < min || value > max) fail(`Invalid ${name}.`);
  return value;
}
export function boundsOf(points) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (const p of points) for (let k = 0; k < 3; k++) {min[k] = Math.min(min[k], p[k]); max[k] = Math.max(max[k], p[k]);}
  const center = min.map((x, k) => x + (max[k] - x) / 2);
  return {min, max, center, span: Math.max(...max.map((x, k) => x - min[k]))};
}
export function validateMeshSnapshot(raw) {
  if (!raw || raw.schema !== MESH_SCHEMA) fail(`Expected ${MESH_SCHEMA}.`);
  const source = raw.source;
  if (!source) fail('Source description is required.');
  const result = {schema: MESH_SCHEMA, title: label(raw.title, 'title'), source: {
    model: label(source.model, 'model'), material: label(source.material, 'material'),
    notes: array(source.notes, 'Source notes', 1, 16).map(n => label(n, 'source note', 1500))}};
  const m = raw.mesh; if (!m) fail('Mesh is required.');
  const positions_m = array(m.positions_m, 'Positions', 3, MESH_LIMITS.points).map(p =>
    array(p, 'XYZ coordinate', 3, 3).map(v => {
      scalar(v, 'Coordinate'); if (Math.abs(v) > 1e30) fail('Coordinate exceeds display range (1e30 m).'); return v;
    }));
  const bounds = boundsOf(positions_m);
  if (!(bounds.span > 0)) fail('Mesh has zero extent.');
  const cell_count = integer(m.cell_count, 'source cell count', 1, MESH_LIMITS.cells);
  const used = new Set();
  const triangles = array(m.triangles, 'Surface triangles', 1, MESH_LIMITS.triangles).map(t => {
    const tri = array(t, 'Triangle', 3, 3).map(i => integer(i, 'point index', 0, positions_m.length - 1));
    const key = [...tri].sort((a,b) => a-b).join(',');
    if (new Set(tri).size !== 3 || used.has(key)) fail('Repeated or duplicate surface triangle.');
    used.add(key);
    const a = positions_m[tri[0]], b = positions_m[tri[1]], c = positions_m[tri[2]];
    const u = b.map((x,k) => (x-a[k])/bounds.span), v = c.map((x,k) => (x-a[k])/bounds.span);
    if (Math.hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]) === 0) fail('Degenerate surface triangle.');
    return tri;
  });
  const triangle_cells = array(m.triangle_cells, 'Surface/source mapping', triangles.length, triangles.length)
    .map(i => integer(i, 'source cell index', 0, cell_count-1));
  const time_s = array(m.time_s, 'Recorded frames', 1, MESH_LIMITS.frames).map(v => scalar(v, 'Frame time'));
  if (time_s[0] < 0 || time_s.some((v,i) => i > 0 && v <= time_s[i-1])) fail('Recorded times must be nonnegative and strictly increasing.');
  let count = positions_m.length * 3 + triangles.length * 4;
  let source_cells, source_types;
  if (m.source_cells != null || m.source_types != null) {
    source_types = array(m.source_types, 'Original cell types', cell_count, cell_count).map(t => {
      if (![5,9,10,12].includes(t)) fail('Unsupported original cell type.'); return t;
    });
    source_cells = array(m.source_cells, 'Original cell connectivity', cell_count, cell_count).map((cell,i) => {
      const size = {5:3,9:4,10:4,12:8}[source_types[i]];
      const ids = array(cell, 'Original cell', size, size).map(v => integer(v, 'original cell point', 0, positions_m.length-1));
      if (new Set(ids).size !== size) fail('Repeated point in original cell.'); count += size+1; return ids;
    });
    triangles.forEach((tri,i) => {
      if (tri.some(p => !source_cells[triangle_cells[i]].includes(p))) fail('Surface face does not belong to its declared original cell.');
    });
  }
  if (count > MESH_LIMITS.values) fail('Mesh exceeds the 2,000,000-value working-set budget.');
  const names = new Set();
  const fields = array(m.fields, 'Fields', 0, MESH_LIMITS.fields).map(f => {
    const name = label(f.label, 'field label', 100), unit = label(f.unit, 'field unit', 32);
    if (!['point', 'cell'].includes(f.association) || ![1,3].includes(f.components)) fail('Fields require point/cell association and 1 or 3 components.');
    const key = `${f.association}:${name}`; if (names.has(key)) fail('Duplicate field name within one association.'); names.add(key);
    const n = (f.association === 'point' ? positions_m.length : cell_count) * f.components;
    count += n * time_s.length; if (count > MESH_LIMITS.values) fail('Mesh exceeds the 2,000,000-value working-set budget.');
    const values = array(f.values, 'Field frames', time_s.length, time_s.length)
      .map(row => array(row, 'Field values', n, n).map(v => scalar(v, name)));
    return {label: name, unit, association: f.association, components: f.components, values};
  });
  const mesh = {positions_m, triangles, triangle_cells, cell_count, time_s, fields};
  if (source_cells) {mesh.source_cells = source_cells; mesh.source_types = source_types;}
  if (m.displacement_field != null) {
    const index = integer(m.displacement_field, 'displacement field index', 0, fields.length-1), f = fields[index];
    if (f.association !== 'point' || f.components !== 3 || f.unit !== 'm') fail('Displacement must explicitly select a three-component point field in metres.');
    mesh.displacement_field = index;
  }
  result.mesh = mesh;
  if (raw.cht_frame_reports != null && raw.cht_report == null)
    fail('A CHT sequence requires the original full-run report.');
  if (raw.cht_report != null) {
    if (raw.duct_report != null || raw.cooling_report != null || raw.cooling_design != null)
      fail('A CHT field must have only one source report.');
    return raw.cht_frame_reports == null ? chtSnapshot(raw.cht_report, () => result)
      : chtPlayback(result,raw.cht_report,raw.cht_frame_reports);
  }
  if (raw.duct_report != null) {
    if (raw.cooling_report != null || raw.cooling_design != null)
      fail('A duct field cannot carry a ledger cooling verdict.');
    return ductSnapshot(result, raw.duct_report, raw.duct_inlet_m_s);
  }
  if (raw.cooling_report != null) return coolingSnapshot(raw.cooling_report, () => result, raw.cooling_design);
  if (raw.cooling_design != null) fail('Sizing requires the selected engineering report.');
  return result;
}

// The tracked 60 × 20 × 14 mm duct is a single-resolution, steady SIMPLEC
// calculation. Recompute the summary from the retained report and grid on
// every import. A saved display value is never evidence for a new solve.
export function ductSnapshot(snapshot, text, inlet) {
  const r = JSON.parse(label(text,'duct report',256*1024));
  const {mesh:m} = snapshot, {flow,energy} = r;
  const chip = r.sources?.[0], solid = r.materials?.[0];
  if (r.schema !== 'frankensim.cooling-cht.result.v1' || r.status !== 'completed' ||
      r.solver !== 'fv-simplec' || r.evidence !== 'Estimated' || r.vtk !== 'duct.vtr' ||
      r.graded !== false || r.voxel_m !== 0.001 || r.cells !== 16800 || r.fluid_cells !== 14100 ||
      solid?.name !== 'aluminium' || r.materials.length !== 1 || solid.cells !== 2700 ||
      chip?.name !== 'chip' || r.sources.length !== 1 || chip.cells !== 100 || ![1,2].includes(chip.power_w) ||
      ![0.25,0.375,0.5].includes(inlet) || flow?.turbulence !== 'laminar' ||
      !energy || m.cell_count !== r.cells || m.time_s.length !== 1 || m.time_s[0] !== 0 ||
      !m.source_types?.every(type => type === 12) || m.fields.length !== 4)
    fail('Expected the completed steady duct report and its original 1 mm volume grid.');
  const near = (a,b,tolerance) => Number.isFinite(a) && Math.abs(a-b) <= tolerance;
  // An opening may also admit a little air. Compare the total inflow and
  // outflow, allowing backflow at the outlet of this particular duct.
  if (!near(flow.inflow_m3_s, inlet*0.02*0.014, inlet*0.02*0.014*0.001) ||
      !near(flow.outflow_m3_s,flow.inflow_m3_s,1e-10) ||
      !near(energy.source_w,chip.power_w,1e-8) || !near(energy.boundary_outflow_w,chip.power_w,1e-6) ||
      ![flow.mass_residual,flow.momentum_residual,energy.relative_residual,energy.balance_relative_residual]
        .every(x => Number.isFinite(x) && x >= 0 && x <= 1e-6))
    fail('Duct flow, residuals or heat balance disagree with the operating point.');
  const grid = chtCells(m,r);
  if (grid.peakSpeed <= 0 || chip.max_temperature_k !== grid.peak || grid.materials[0].id !== 1)
    fail('Duct grid does not match the chip, aluminium or air speed.');
  return {...snapshot,duct_report:text,duct_inlet_m_s:inlet,
    duct:{...grid,inlet,heat:chip.power_w,flow:flow.inflow_m3_s,out:energy.boundary_outflow_w,balance:energy.balance_relative_residual}};
}

export function cellCentre(mesh,index) {
  const ids=mesh.source_cells[index];
  return [0,1,2].map(k=>ids.reduce((s,i)=>s+mesh.positions_m[i][k]/ids.length,0));
}

// The CLI writes SI arrays without Unit attributes. Only supply units to a
// paired report and field, never to a bare VTR. Match Rust's last maximum
// on temperature ties and the writer's material IDs (zero denotes fluid).
// All compact packages share the last material ID. The result omits
// their boxes, but every occupied cell carries its junction temperature.
// Tied temperatures cannot identify which package owns a particular cell.
function readJunctions(r,compact,ids,temperatures) {
  const sites=new Map();
  for (const [cell,id] of ids.entries()) if (id===compact.id) {
    const t=temperatures[cell];
    if (!sites.has(t)) sites.set(t,{cell,count:0,parts:[]});
    sites.get(t).count++;
  }
  const parts=array(r.components,'compact junctions',1,compact.cells).map(c=>{
    const temperature=scalar(c.junction_temperature_k,'junction temperature');
    const site=sites.get(temperature);
    if (!site) fail('Junction temperature missing from the compact cells.');
    const power=scalar(c.power_w,'component power'), board=scalar(c.board_w,'board heat'), casing=scalar(c.case_w,'case heat');
    const net=power-board-casing;
    if (power<0) fail('Invalid junction power.');
    if (!r.transient && Math.abs(net)>1e-8*Math.max(1,Math.abs(board),Math.abs(casing),power))
      fail('Inconsistent steady junction heat balance.');
    const part={name:label(c.name,'component name'),temperature,power,board,casing};
    if (r.transient) part.storage=net;
    site.parts.push(part);
    return part;
  });
  for (const {cell,count,parts:matches} of sites.values()) {
    if (!matches.length || matches.length>count) fail('Unmatched compact cells or junction count.');
    if (matches.length===1) matches[0].point=cell;
  }
  const sources=r.sources??[];
  if (!Array.isArray(sources)) fail('Expected a list of CHT sources.');
  const total=parts.reduce((sum,c)=>sum+c.power,0)+
    sources.reduce((sum,s)=>sum+scalar(s?.power_w,'source power'),0);
  if (Math.abs(total-scalar(r.energy.source_w,'source power'))>1e-8*Math.max(1,Math.abs(total)))
    fail('Junction and source power disagree with the CHT energy report.');
  return parts;
}

function chtCells(m,r,unsteady=false) {
  if (m.cell_count !== r.cells || !m.source_types?.every(t=>t===12) || ![4,6].includes(m.fields.length))
    fail('Expected the original CHT volume grid and its cell fields.');
  const read = (name,unit,n=1) => {
    const f = m.fields.find(f => f.label === name);
    if (f?.association !== 'cell' || f.components !== n || ![unit,'unspecified'].includes(f.unit))
      fail('Missing or mismatched CHT field '+name+'.');
    f.unit = unit;
    return f.values[0];
  };
  const t=read('temperature_k','K'), v=read('velocity_m_s','m/s',3), material=read('material','1');
  read('pressure_pa','Pa');
  const sgs=r.flow.sgs;
  if (unsteady && (Boolean(sgs)!==r.solver.includes('-sgs') ||
      m.fields.length!==(sgs?6:4) || (sgs && (sgs.model!==r.flow.turbulence || sgs.usage!=='exploration'))))
    fail('Expected the matching unsteady CHT closure and its original fields.');
  if (m.fields.length===6) {
    const viscosity=read('eddy_viscosity_m2_s','m²/s');
    const conductivity=read('turbulent_conductivity_w_m_k','W/(m·K)');
    if (sgs && (sgs.final_max_eddy_viscosity_m2_s!==Math.max(...viscosity) ||
        sgs.final_max_turbulent_conductivity_w_m_k!==Math.max(...conductivity)))
      fail('CHT eddy fields do not match the final report.');
  }
  const solids=new Map();
  let smallest=Infinity,largest=0;
  let point=-1, fluid=0, peakSpeed=-1, speedPoint=-1;
  for (let i=0;i<m.cell_count;i++) {
    const cell=m.source_cells[i],lo=m.positions_m[cell[0]],hi=m.positions_m[cell[6]];
    for (let k=0;k<3;k++) {
      const width=hi[k]-lo[k];
      smallest=Math.min(smallest,width);
      largest=Math.max(largest,width);
    }
    const speed=Math.hypot(v[3*i],v[3*i+1],v[3*i+2]);
    const id=integer(material[i],'CHT material ID',0,65536);
    if (id===0) {
      fluid++;
      if (speed>peakSpeed) {peakSpeed=speed; speedPoint=i;}
      continue;
    }
    if (speed !== 0) fail('The stationary duct or enclosure solid cannot carry air velocity.');
    if (!solids.has(id)) solids.set(id,{id,cells:0,sum:0,point:i});
    const group=solids.get(id);
    group.cells++;
    group.sum+=t[i];
    if (t[i]>=t[group.point]) group.point=i;
    if (point<0 || t[i]>=t[point]) point=i;
  }
  if (!(scalar(r.voxel_m,'CHT voxel width')>0) || typeof r.graded!=='boolean' ||
      Math.abs(smallest-r.voxel_m)>1e-9*r.voxel_m || (!r.graded && largest-smallest>1e-9*r.voxel_m))
    fail('CHT field spacing does not match the report in metres.');
  if (point<0 || speedPoint<0 || fluid!==r.fluid_cells || r.max_solid_temperature_k!==t[point])
    fail('Duct grid or enclosure field disagrees with the report on cell counts or temperature.');
  const at = cellCentre(m,point);
  const groups=[...solids.values()].sort((a,b)=>a.id-b.id);
  // The unsteady writer omits material names, peak speed and coordinates.
  // Read these extrema from the final cell arrays. Keep IDs as IDs.
  if (unsteady) return {point,at,peak:t[point],peakSpeed,speedPoint,
    materials:groups.map(({id,point})=>({id,name:'Solid',point,peak:t[point]}))};
  const compact=r.components?.length ? groups.pop() : null;
  if (!Number.isFinite(r.flow?.max_speed_m_s) || Math.abs(r.flow.max_speed_m_s-peakSpeed)>1e-10 ||
      !Array.isArray(r.materials) || groups.length!==r.materials.length)
    fail('Duct grid or enclosure field disagrees with the report on materials, peak speed or temperature.');
  // The report skips unused materials but preserves declaration order.
  const materials=groups.map(({id,cells,sum,point},i)=>{
    const row=r.materials[i];
    if (row?.cells!==cells || row.max_temperature_k!==t[point] ||
        !Number.isFinite(row.mean_temperature_k) || Math.abs(row.mean_temperature_k-sum/cells)>1e-8)
      fail('CHT material '+id+' disagrees with the cell counts or temperatures.');
    return {id,name:label(row.name,'material name'),point,peak:t[point]};
  });
  if (!at.every((x,k)=>Number.isFinite(r.max_solid_at_m?.[k]) && Math.abs(r.max_solid_at_m[k]-x)<=1e-12))
    fail('Duct or enclosure hotspot does not match the reported solid cell.');
  if (compact) materials.push({id:compact.id,name:'Compact junction',point:compact.point,peak:t[compact.point]});
  const junctions=compact ? readJunctions(r,compact,material,t) : undefined;
  return {point,at,peak:t[point],peakSpeed,speedPoint,materials,junctions};
}

export const CHT_SCHEMA='frankensim.cooling-cht.result.v1';
export const GRID_STUDY_SCHEMA='frankensim.cooling-cht.convergence.v1';

// The CLI stores three measurements per quantity, but only the fine field.
// Check the reported band against its inputs. Never extrapolate an absent one.
export function readGridStudy(report) {
  const {splits,levels,fine_result:fine}=report;
  if (report.schema!==GRID_STUDY_SCHEMA || report.status!=='completed' || report.evidence!=='Estimated' ||
      fine?.schema!==CHT_SCHEMA || fine.status!=='completed' || fine.evidence!=='Estimated')
    fail('Expected a completed three-grid CHT estimate.');
  array(splits,'grid splits',3,3);
  array(levels,'grid levels',3,3);
  const base=integer(fine.cells,'fine cell count',1,Number.MAX_SAFE_INTEGER)/splits[2]**3;
  for (const [i,k] of splits.entries()) {
    integer(k,'grid split',1,16);
    if (!(k>(splits[i-1]??0)) || !Number.isSafeInteger(base) || levels[i]?.split!==k || levels[i].cells!==base*k**3)
      fail('Grid splits and cell counts disagree.');
  }
  const expected=new Map([['max_solid_temperature_k',fine.max_solid_temperature_k]]);
  for (const [prefix,items,key] of [['source',fine.sources,'max_temperature_k'],
    ['component',fine.components,'junction_temperature_k'],['internal_fan',fine.flow?.internal_fans,'flow_m3_s']])
    for (const item of items??[]) expected.set(prefix+':'+item.name,item[key]);
  if (fine.flow?.fan_flow_m3_s!=null) expected.set('fan_flow_m3_s',fine.flow.fan_flow_m3_s);
  const close=(a,b)=>Math.abs(scalar(a,'grid estimate')-b)<=1e-10*Math.max(1e-20,Math.abs(b));
  const quantities=array(report.quantities,'grid measurements',1,1024).map(q=>{
    const name=label(q.name,'grid quantity');
    const [a,b,c]=array(q.values,'grid values',3,3).map(x=>scalar(x,'grid value'));
    if (c!==expected.get(name) ||
        !close(q.spread,Math.max(a,b,c)-Math.min(a,b,c)))
      fail('Grid quantity disagrees with the fine result or spread.');
    expected.delete(name);
    const eps=1e-12*Math.max(Math.abs(a),Math.abs(b),Math.abs(c));
    const ratio=(b-c)/(a-b), flat=Math.abs(b-c)<=eps, startFlat=Math.abs(a-b)<=eps;
    const behavior=flat?(startFlat?'converged':'indeterminate'):
      startFlat || ratio>=1?'divergent':ratio<0?'oscillatory':'monotone';
    // Celik iteration can also return no order for a decreasing change.
    if (q.convergence!==behavior && !(behavior==='monotone' && q.convergence==='indeterminate'))
      fail('Grid behavior disagrees with the changes between levels.');
    if (q.convergence==='monotone') {
      const order=scalar(q.observed_order,'observed order');
      const r21=splits[2]/splits[1], r32=splits[1]/splits[0];
      const correction=Math.log(Math.expm1(order*Math.log(r21))/Math.expm1(order*Math.log(r32)));
      const implied=Math.abs(-Math.log(ratio)+correction)/Math.log(r21);
      const growth=Math.pow(r21,Math.min(order,2))-1;
      const change=(c-b)/growth;
      if (!(growth>0) || !Number.isFinite(implied) || Math.abs(order-implied)>1e-7*Math.max(1,order) ||
          q.order_used!==Math.min(order,2) ||
          !close(q.extrapolated,c+change) || !close(q.gci,1.25*Math.abs(change)))
        fail('Inconsistent fine-grid extrapolation or GCI.');
    } else if (q.observed_order!==null || q.order_used!==null || (behavior==='converged'
      ? q.extrapolated!==c || q.gci!==0 : q.extrapolated!==null || q.gci!==null))
      fail('Unexpected order or band for this grid behavior.');
    return {...q,unit:name.startsWith('internal_fan:') || name==='fan_flow_m3_s'?'m³/s':'K'};
  });
  if (expected.has('max_solid_temperature_k') && fine.max_solid_temperature_k!=null)
    fail('Missing the three solid peak temperatures.');
  const width=scalar(fine.voxel_m,'fine voxel size');
  if (!(width>0) || typeof fine.graded!=='boolean') fail('Expected the finest grid spacing.');
  return {splits,levels,quantities,minWidths:splits.map(k=>width*splits[2]/k),graded:fine.graded};
}
export const FIN_STUDY_SCHEMA='frankensim.observatory/fin-study-v1';
export const FIN_LOADS=[0.1,0.2,0.3];
const finCounts=[2,3,4,5], inletSpeeds=[0.25,0.5,0.75];
export const FIN_DESIGNS=finCounts.flatMap(count=>inletSpeeds.map(inlet=>({count,inlet})));

// The native study lists measured constraints but omits their bounds.
// Always read the original request alongside it, including on offline replay.
export function readFinStudy(scene,text) {
  const heat=scene?.sources?.[0]?.power_w, study=scene?.study, limit=study?.constraints?.[0]?.max;
  const report=JSON.parse(label(text,'fin study report',256*1024));
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const [fins,speed]=study?.parameters??[];
  const sink=scene?.solids?.[0]?.heatsink;
  if (scene?.schema!=='frankensim.cooling-cht.v1' || !FIN_LOADS.includes(heat) || scene.sources.length!==1 ||
      scene.sources[0].name!=='chip' || !same(scene.size_m,[.016,.008,.006]) || scene.voxel_m!==.001 ||
      scene.solids?.length!==1 || scene.solids[0].stl!=null || sink?.fins_along!=='x' ||
      !same(sink.base_min_m,[.003,0,0]) || !same(sink.base_size_m,[.01,.008,.001]) ||
      sink.fin_thickness_m!==.001 || sink.fin_height_m!==.003 || scene.faces?.['x-']?.temperature_k!==300 ||
      study?.parallelism!==1 || study.parameters.length!==2 || fins.name!=='fins' || speed.name!=='inlet_m_s' ||
      !same(fins.path,['solids',0,'heatsink','fin_count']) || !same(fins.values,finCounts) ||
      !same(speed.path,['faces','x-','velocity_m_s',0]) || !same(speed.values,inletSpeeds) ||
      study.objective?.minimize!=='inflow_m3_s' || study.constraints?.length!==1 ||
      study.constraints[0].quantity!=='source:chip' || study.constraints[0].min!=null ||
      !Number.isFinite(limit) || limit<300 || limit>400)
    fail('Expected the original fin study scene, chip power and limit.');
  if (report.schema!=='frankensim.cooling-cht.study.v1' || report.status!=='completed' ||
      report.evidence!=='Estimated' || report.threads!==1 || report.objective?.minimize!=='inflow_m3_s' ||
      !same(report.parameters,['fins','inlet_m_s']) || report.evaluations?.length!==FIN_DESIGNS.length)
    fail('Expected all 12 native fin study evaluations.');
  let best=null;
  const rows=report.evaluations.map((r,i)=>{
    const {count,inlet}=FIN_DESIGNS[i];
    if (r.index!==i || !same(r.values,[count,inlet])) fail('Unexpected fin study design at index '+i+'.');
    const row={index:i,count,inlet};
    if (r.status==='refused' && r.feasible===false && r.objective==null && r.constraints==null)
      return {...row,reason:label(r.message,'fin refusal',4096)};
    const peak=r.constraints?.[0];
    if (r.status!=='completed' || !Array.isArray(r.constraints) || r.constraints.length!==1 ||
        !Number.isFinite(peak) || !Number.isFinite(r.objective) || r.objective<=0 || r.feasible!==(peak<=limit))
      fail('Fin study outcome disagrees with the chip limit at index '+i+'.');
    if (r.feasible && (best===null || r.objective<best.objective)) best=r;
    return {...row,flow:r.objective,peak,feasible:r.feasible};
  });
  if (best===null ? report.best!==null : report.best?.index!==best.index ||
      !same(report.best.values,best.values) || report.best.objective!==best.objective)
    fail('Fin study selection disagrees with the lowest feasible inflow.');
  return {heat,limit,rows,best:best?.index??null};
}

export function finVariant(scene,row,mode='base') {
  const {study,...variant}=structuredClone(scene);
  variant.solids[0].heatsink.fin_count=row.count;
  variant.faces['x-'].velocity_m_s[0]=row.inlet;
  if (mode!=='base') {
    // Refine a 2 mm parent, so the first and last solutions reproduce
    // the existing 1 mm and 0.5 mm designs. The parent itself is never run.
    variant.voxel_m=mode==='study' ? .002 : .0005;
    if (mode==='study') variant.grid_convergence={splits:[2,3,4],parallelism:1};
    variant.limits.wall_seconds=45;
  }
  variant.output={vtk:'sink-'+row.count+'f-'+row.inlet+'mps-'+variant.sources[0].power_w+'W'+(mode==='base'?'':'-0.5mm')+'.vtr'};
  return variant;
}

// Each record contains energy for one solver step, even when only a subset
// of steps was exported. Never integrate across gaps or invent a t=0 value.
function chtHistory(records,dt,unsteady) {
  const channels=[
    ['max_solid_temperature_k','Solid maximum','K'],
    ['source_energy_j','Source energy','J'],
    ['stored_energy_change_j','Change in stored energy','J'],
    ['boundary_outflow_j','Boundary outflow','J'],
    ['closure_j','Energy closure','J'],
    ['radiated_w','Radiated power','W'],
  ];
  if (unsteady) channels.push(['kinetic_energy_j','Fluid kinetic energy','J']);
  const series=channels.map(([key,label,unit])=>({label,unit,values:records.map(row=>scalar(row[key],key))}));
  let previous=0;
  for (const row of records) {
    const step=row.time_s/dt;
    if (!Number.isFinite(step) || Math.abs(step-Math.round(step))>1e-8 || Math.round(step)<=previous)
      fail('CHT record is off the solver clock.');
    previous=Math.round(step);
    const {source_energy_j:input,stored_energy_change_j:stored,boundary_outflow_j:out,closure_j:closure}=row;
    if (Math.abs(stored+out-input-closure)>1e-10*Math.max(1e-12,Math.abs(input),Math.abs(stored),Math.abs(out)))
      fail('CHT recorded energy change disagrees with its closure.');
  }
  return {time_s:records.map(row=>row.time_s),series};
}

export function chtSnapshot(text,readMesh,sequence=false) {
  if (typeof text!=='string' || new TextEncoder().encode(text).length>8*1024*1024)
    fail('CHT reports are limited to 8 MiB.');
  const original=JSON.parse(text);
  const study=original?.schema===GRID_STUDY_SCHEMA ? readGridStudy(original) : undefined;
  if (study && sequence) fail('A grid study cannot be a playback sequence.');
  const r=study?original.fine_result:original;
  const unsteady=['fv-simplec-unsteady','fv-simplec-unsteady-sgs','fv-simplec-unsteady-material',
    'fv-simplec-unsteady-material-sgs','fv-simplec-unsteady-boussinesq','fv-simplec-unsteady-sgs-boussinesq',
    'fv-simplec-unsteady-boussinesq-implicit','fv-simplec-unsteady-sgs-boussinesq-implicit'].includes(r?.solver);
  if (r?.schema!==CHT_SCHEMA || r.status!=='completed' || r.evidence!=='Estimated' ||
      !r.flow || (r.components!=null && (!Array.isArray(r.components) || (unsteady && r.components.length))) ||
      (!unsteady && (!r.energy ||
      !['fv-simplec','fv-simplec-boussinesq','fv-simplec-material','fv-simplec-unsteady-mean-flow',
        'fv-simplec-frozen-flow-transient'].includes(r.solver))))
    fail('Expected a completed CHT report with a supported solver. Open other VTR files alone.');
  const {flow,transient}=r;
  let energy=r.energy,endpoint,history;
  if (unsteady || r.solver==='fv-simplec-frozen-flow-transient') {
    const records=array(transient?.records,'CHT endpoint records',1,201);
    let time=0, high=records[0];
    for (const row of records) {
      if (!(scalar(row?.time_s,'CHT time')>time)) fail('CHT times must increase from zero.');
      time=row.time_s;
      if (scalar(row.max_solid_temperature_k,'CHT recorded peak')>high.max_solid_temperature_k) high=row;
    }
    const last=records.at(-1);
    if (last.max_solid_temperature_k!==r.max_solid_temperature_k ||
        transient.final_max_solid_temperature_k!==r.max_solid_temperature_k)
      fail('The last CHT record must describe the final field.');
    // Records can be decimated. Each energy entry covers just one step,
    // not the interval since the preceding published temperature.
    const dt=time/integer(transient.steps,'CHT steps',records.length,Number.MAX_SAFE_INTEGER);
    history=chtHistory(records,dt,unsteady);
    if (unsteady) {
      // Kinetic energy lives on staggered faces. The VTR contains only
      // cell-centred velocities, so compare the solver's two records.
      if (flow.steps!==transient.steps || !(transient.time_step_s>0) ||
          Math.abs(dt-scalar(transient.time_step_s,'CHT time step'))>1e-9*dt ||
          flow.final_kinetic_energy_j!==last.kinetic_energy_j ||
          records.some(row=>row.kinetic_energy_j<0))
        fail('CHT unsteady clock or kinetic energy disagrees with the endpoint.');
      // The full-run peak may fall between published records.
      const peak=scalar(transient.peak_solid_temperature_k,'CHT run peak');
      if (peak<high.max_solid_temperature_k || (records.length===transient.steps && peak!==high.max_solid_temperature_k))
        fail('CHT run peak disagrees with the recorded temperatures.');
      energy={source_w:last.source_energy_j/dt,physical_outflow_w:last.boundary_outflow_j/dt,
        storage_rate_w:last.stored_energy_change_j/dt,
        balance_relative_residual:Math.abs(last.closure_j)/Math.max(1e-30,Math.abs(last.source_energy_j),
          Math.abs(last.stored_energy_change_j),Math.abs(last.boundary_outflow_j))};
    }
    for (const [watts,joules] of [['source_w','source_energy_j'],['storage_rate_w','stored_energy_change_j'],['physical_outflow_w','boundary_outflow_j']]) {
      const change=scalar(last[joules],joules),rate=scalar(energy[watts],watts);
      if (Math.abs(change-rate*dt)>1e-9*Math.max(1e-12,Math.abs(change)))
        fail('CHT heat rates disagree with the final time step.');
    }
    endpoint={time,storage:scalar(energy.storage_rate_w,'CHT storage rate'),
      high:high.max_solid_temperature_k,highTime:high.time_s};
    if (unsteady && transient.peak_solid_temperature_k>endpoint.high)
      endpoint.unsampledPeak=transient.peak_solid_temperature_k;
  } else if (transient!=null) fail('Unexpected transient records for a steady CHT field.');
  const grid=readMesh(endpoint?.time??null);
  // The CLI prefixes the scene's directory. Only compare the filename
  // against the user-selected field, never resolve the report's path.
  const filename=label(r.vtk,'CHT VTR filename',4096).split(/[\\/]/).at(-1);
  if (filename!==grid.title || !/\.vtr$/i.test(grid.title) || grid.mesh.time_s.length!==1 || grid.mesh.time_s[0] !== (endpoint?.time??0))
    fail('Select the original VTR named in the CHT report, with its recorded time.');
  const cells=chtCells(grid.mesh,r,unsteady);
  const source={model:'cooling-cht · '+r.solver,material:'Material ID 0 is fluid. Solid IDs follow the exported cell field.',
    notes:['Coordinates are metres. Field units follow the native cooling-cht writer.',
      sequence?'Each grid comes from a solve stopped at the recorded time. The published thermal and kinetic energy histories agree with the full run.':
        endpoint?'Only the final field was saved. Earlier recorded maxima are scalar observations.':'One field, with no playback.',
      'Cell summaries agree with the report. This does not authenticate the files or establish mesh convergence.']};
  if(unsteady)source.notes.push('Solid labels are material IDs. Kinetic energy is recorded on staggered faces. Speed and hot cell location come from the final grid.');
  if(cells.junctions)source.notes.push('Compact cells show one temperature per junction. No internal package gradient is resolved. Heat flows are signed positive away from the junction.');
  if(flow.sgs)source.notes.push('Subgrid model '+label(flow.sgs.model,'subgrid model')+' for exploration only. No resolved turbulent spectrum or validation claim.');
  return {...grid,source,cht_report:text,cht:{...cells,endpoint,history,study,model:flow.sgs?.model,
    flow:scalar(flow.inflow_m3_s,'CHT inflow'),heat:scalar(energy.source_w,'CHT source'),
    out:scalar(endpoint?energy.physical_outflow_w:energy.boundary_outflow_w,'CHT outflow'),
    balance:scalar(energy.balance_relative_residual,'CHT balance')}};
}
// The writer saves one grid per solve. Keep the shorter solves' reports so
// that opening a saved sequence repeats the same cross-checks as a live run.
function chtPlayback(grid,report,earlier) {
  const {mesh}=grid, n=mesh.time_s.length;
  if (n<2 || n>201 || !Array.isArray(earlier) || earlier.length!==n-1)
    fail('Expected a CHT report for each frame.');
  const read=(text,i)=>chtSnapshot(text,()=>({...grid,mesh:{...mesh,time_s:[mesh.time_s[i]],
    fields:mesh.fields.map(f=>({...f,values:[f.values[i]]}))}}),true);
  const final=read(report,n-1), {history,model}=final.cht;
  if (!model || history?.time_s.length!==n || history.time_s.some((t,i)=>t!==mesh.time_s[i]))
    fail('Expected one wake field per recorded time.');
  const ids=mesh.fields.find(f=>f.label==='material').values;
  const frames=[];
  for (let i=0;i<n;i++) {
    const shot=i===n-1?final:read(earlier[i],i);
    const {history:prefix,...summary}=shot.cht;
    if (shot.source.model!==final.source.model || summary.model!==model ||
        prefix?.time_s.length!==i+1 || prefix.time_s.some((t,j)=>t!==history.time_s[j]) ||
        prefix.series.some((s,k)=>s.values.some((v,j)=>v!==history.series[k].values[j])) ||
        ids[i].some((v,j)=>v!==ids[0][j]))
      fail('Wake frame '+(i+1)+' disagrees with the full run or material grid.');
    frames.push(summary);
  }
  return {...final,mesh,cht_frame_reports:earlier,cht:{...final.cht,frames}};
}
// The CLI exports a separate solution artifact, so its lineage hash cannot
// authenticate VTU bytes. Cross-check the recorded quantities on every load.
export function coolingSnapshot(text, readMesh, design) {
  if (typeof text !== 'string' || new TextEncoder().encode(text).length > 8*1024*1024)
    fail('Cooling reports require JSON text up to 8 MiB.');
  const report = JSON.parse(text);
  if (report?.schema !== 'frankensim.report.engineering.v1' || typeof report.run_id !== 'string' ||
      !/^[0-9a-f]{64}$/.test(report.run_id)) fail('Expected a native engineering report and run ID.');
  const stages = array(report.stages,'Stages',1,64).filter(s => s?.stage === 'conduction');
  const summary = stages.length === 1 && stages[0].summary;
  if (!summary) fail('Expected one conduction stage.');
  const endpoint = coolingEndpoint(summary);
  const snapshot = readMesh(endpoint?.time ?? null);
  const {mesh,title} = snapshot;
  if (title !== report.run_id+'.field.vtu') fail('Engineering report and field must have the same native run ID.');
  if (mesh.time_s.length !== 1 || mesh.time_s[0] !== (endpoint?.time ?? 0))
    fail('Field time disagrees with the cooling report.');
  if (!mesh.source_types?.every(t => t === 10) ||
      (summary.temperature_unit != null && summary.temperature_unit !== 'K') ||
      summary.vertices !== String(mesh.positions_m.length) || summary.elements !== String(mesh.cell_count))
    fail('Expected conduction data matching the temperature unit and tetrahedral mesh counts.');
  const field = mesh.fields.findIndex(f => f.label === 'temperature' && f.association === 'point');
  const temperature = mesh.fields[field];
  if (temperature?.components !== 1 || temperature.unit !== 'K')
    fail('Expected scalar point temperature in K.');
  const {min,max} = fieldExtrema(temperature);
  const matches = (s,v) => typeof s === 'string' && s.trim() !== '' && Number(s) === v;
  if (min.value < 0 || !matches(summary.temperature_min,min.value) || !matches(summary.temperature_max,max.value))
    fail('Field extrema disagree with the conduction report.');
  const peaks = array(report.qois,'Quantities',1,256).filter(q => q?.name === 'temperature-max');
  const q = peaks.length === 1 && peaks[0];
  const [req] = array(report.requirements,'Cooling requirement',1,1);
  if (q?.unit !== 'kelvin' || q.color !== 'Estimated' || req?.qoi !== q.name || req.unit !== q.unit)
    fail('Expected one Estimated temperature-max requirement in kelvin.');
  // fs-report prints six decimals (round-trip exponential below 1e-3).
  if (Math.abs(scalar(q.value)-max.value) > (max.value < 1e-3 ? 0 : 0.5e-6))
    fail('Regional temperature-max differs from the field maximum. Open the VTU alone.');
  const limit = scalar(req.effective_limit), margin = scalar(req.nominal_margin), required = scalar(req.required_margin);
  if (limit < 0 || required < 0 || Math.abs(limit-max.value-margin) > 1.01e-6)
    fail('Temperature limit and nominal margin disagree.');
  checkCoolingBudget(report.budget_terms,q,req,margin-required);
  const cooling = {run:report.run_id, field, point:max.entity, peak:q.value, region:label(req.region,'region'), endpoint,
    // Use the retained nodal values. The rounded report peak can introduce or erase ties.
    peakCount:temperature.values[0].reduce((n,v) => n + Number(v === max.value), 0),
    total:q.total_budget,
    limit, margin, required, outcome:req.outcome, missing:req.unmeasured_terms, headroom:req.decision_headroom,
    terms:report.budget_terms.map(({kind,state,value,reason}) => ({kind,state,value,
      reason:typeof reason === 'string' ? reason : ''}))};
  if (Object.keys(summary).some(k => k.startsWith('adaptive_'))) {
    const term = cooling.terms.find(t => t.kind === 'discretization');
    cooling.adaptive = adaptiveComparison(summary,term,q.discretization_error);
  }
  // These are separate reported estimates. Never infer electrical input from
  // the pressure drop, or treat an omitted quantity as zero.
  const estimate = (name, unit) => {
    const rows = report.qois.filter(item => item?.name === name);
    const qoi = rows.length === 1 && rows[0];
    return qoi?.color === 'Estimated' && qoi.unit === unit && Number.isFinite(qoi.value) &&
      qoi.value >= 0 && qoi.value <= 1e100 ? qoi.value : null;
  };
  const power = estimate('fan-power','watt'), pressure = estimate('pressure-drop','pascal');
  if (power != null && pressure != null) cooling.fan = {power, pressure};
  if (summary.radiation_model === 'area-mean-gray-surface-to-black-reservoir') {
    // These are signed rates at the retained state. The magnitude share
    // excludes storage and stays meaningful even when one flux reverses.
    const rate = key => {
      const s = summary[key];
      if (typeof s !== 'string' || !/^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(s))
        fail('Invalid radiation report value for '+key+'.');
      return scalar(Number(s),key);
    };
    const out = rate('radiative_out_w'), convection = rate('convective_out_w');
    const total = Math.abs(out)+Math.abs(convection);
    const share = total ? rate('radiative_magnitude_share') : null;
    if (total ? share < 0 || share > 1 || Math.abs(share-Math.abs(out)/total) > 1e-12
              : summary.radiative_magnitude_share != null)
      fail('Radiation share disagrees with the outward heat rates.');
    cooling.radiation = {out,convection,share,storage:endpoint ? rate('energy_storage_w') : null};
  }
  if (design != null) {
    cooling.design = sizingStudy(design, report, cooling);
    return {...snapshot,cooling_report:text,cooling_design:design,cooling};
  }
  return {...snapshot,cooling_report:text,cooling};
}

// A pulse may peak before the final VTU was written. Compare the field
// against the endpoint and bind it to the solve, even for equal temperatures.
export function matchesCoolingSample(report, cooling, s, final) {
  return s?.run === cooling.run && Number.isFinite(final) && Math.abs(final-cooling.peak) <= 0.5e-6 &&
    Array.isArray(report.lineage) && /^[a-f0-9]{64}$/.test(s.project_hash) &&
    report.lineage.find(item => item?.label === 'project canonical source')?.hash === s.project_hash &&
    /^[a-f0-9]{64}$/.test(s.qoi_receipt) &&
    report.stages.find(stage => stage?.stage === 'qoi')?.receipt_hash === s.qoi_receipt;
}

export function matchesSizingObservation(report, cooling, s) {
  const final = cooling.endpoint ? s?.final_temperature_k : s?.temperature_k;
  return matchesCoolingSample(report,cooling,s,final) && /^[a-f0-9]{64}$/.test(s.conduction_receipt) &&
    report.stages.find(stage => stage?.stage === 'conduction')?.receipt_hash === s.conduction_receipt;
}

// Bind the nominal search to the separate solve of its selected project.
// Rebuild the table on import too. These checks do not authenticate a file.
function sizingStudy(text, report, cooling) {
  if (typeof text !== 'string' || new TextEncoder().encode(text).length > 8*1024*1024)
    fail('Sizing requires JSON text up to 8 MiB.');
  const r = JSON.parse(text), fan = r?.driver === 'native-cooling-fan-case-design-v1';
  const pulse = r?.driver === 'native-cooling-schedule-case-design-v1';
  const kind = pulse ? 'schedule-case' : fan ? 'fan-case' : 'power';
  const key = pulse ? 'power_schedule_scale' : fan ? 'fan_speed_ratio' : 'power_w';
  const s = r?.selected, limit = r?.temperature_limit_k;
  // The VTU contains only the final field. The search tests all fine-grid
  // states, including the initial state, against the nominal limit.
  if (r?.schema !== 'frankensim.cli.native-'+kind+'-design-result.v1' ||
      r.driver !== 'native-cooling-'+kind+'-design-v1' || typeof r.study_id !== 'string' || !/^[a-f0-9]{64}$/.test(r.study_id) ||
      r.authority !== 'Estimated' || r.status !== 'completed' || r.failure !== null ||
      r.temperature_observation !== (pulse ? 'fine-grid-sampled-peak-including-initial' : 'steady') ||
      pulse !== Boolean(cooling.endpoint) || r.temperature_region !== cooling.region ||
      !Number.isFinite(limit) || Math.abs(limit-(cooling.limit-cooling.required)) > 1.01e-6 ||
      !Number.isFinite(s?.temperature_k) || s.temperature_k > limit || (fan || pulse) !== Boolean(cooling.fan) ||
      !matchesSizingObservation(report,cooling,s))
    fail('Sizing selection and replayed engineering report disagree.');
  const history = array(r.history,'Sizing history',2,32), rows = [];
  const fields = [key,'run','temperature_k','qoi_receipt','conduction_receipt','project_hash'];
  if (pulse) fields.push('time_s','state','final_temperature_k');
  const same = (a,b) => a && fields.every(k => a[k] === b[k]);
  const add = (x,caseName,inlet) => {
    if (!Number.isFinite(x?.[key]) || x[key] < (fan ? 0.6 : 0) || x[key] > (pulse ? 3 : fan ? 0.8 : 1500) ||
        !Number.isFinite(x.temperature_k) || x.temperature_k < 0 || !/^[a-f0-9]{64}$/.test(x.run))
      fail('Invalid sizing observation.');
    const row = {run:x.run,value:x[key],temperature:x.temperature_k,caseName,selected:Boolean(same(x,s))};
    if (pulse) {
      // The tracked 0.25 s on and 1.75 s off spans have 1 and 4 coarse
      // intervals respectively. Each is bisected on the fine grid.
      const time = x.state <= 2 ? x.state * 0.125 : 0.25 + (x.state - 2) * 1.75 / 8;
      if (!Number.isInteger(x.state) || x.state < 0 || x.state > 10 || x.time_s !== time ||
          !Number.isFinite(x.final_temperature_k) || x.final_temperature_k < 0 ||
          x.final_temperature_k > x.temperature_k || (x.state === 10 && x.final_temperature_k !== x.temperature_k))
        fail('Invalid sizing pulse peak or final temperature.');
      row.inlet = inlet;
      row.time = time;
      row.final = x.final_temperature_k;
    }
    rows.push(row);
  };
  if (fan || pulse) {
    const cases = pulse ? ['cool-intake','warm-intake'] : ['cool-light-load','warm-rated-load'];
    if (r.robustness_scope !== 'authored-finite-cases-only' ||
        r.cases_per_candidate !== 2 || r.pending_candidate !== null || r.candidates_completed !== history.length ||
        !Array.isArray(r.operating_cases) || r.operating_cases.length !== 2 ||
        !Array.isArray(r.case_evaluations) || r.case_evaluations.length !== history.length*2)
      fail('Incomplete sizing study.');
    const conditions = pulse ? [[293.15],[303.15]] : [[293.15,2],[303.15,3]];
    for (const [i, inputs] of conditions.entries()) {
      const actual = r.operating_cases[i]?.inputs;
      if (!Array.isArray(actual) || actual.length !== inputs.length || actual.some((x,j) =>
          x?.entity !== 'metal' || x.unit !== ['K','W'][j] || x.value !== inputs[j]))
        fail('Unexpected sizing inputs.');
    }
    history.forEach((worst,i) => {
      let hottest;
      cases.forEach((name,j) => {
        const c = r.case_evaluations[2*i+j];
        if (!worst || r.operating_cases[j]?.name !== name || c?.candidate !== i || c.operating_case !== name ||
            c.observation?.[key] !== worst[key]) fail('Missing sizing case or mismatched control.');
        add(c.observation,name,conditions[j][0]);
        if (!hottest || c.observation.temperature_k > hottest.observation.temperature_k) hottest = c;
      });
      if (!same(hottest.observation,worst) || (same(worst,s) && hottest.operating_case !== r.selected_operating_case))
        fail('Sizing does not identify the governing case.');
    });
    if (fan && (r.termination !== 'minimum-feasible' || s[key] !== 0.6))
      fail('Incomplete fan sizing study.');
    if (pulse) {
      if (r.schedule_region !== 'metal' || r.objective !== 'maximize-regional-power-schedule-scale' ||
          cooling.endpoint.time !== 2 || report.stages.find(x => x.stage === 'conduction').summary.transient_fine_steps !== '10' ||
          history[0][key] !== 0 || history[1][key] !== 3 || r.schedule_scale_tolerance !== 0.001 ||
          r.temperature_tolerance_k !== 0.01 || r.evaluations_planned !== 64)
        fail('Expected the tracked pulse sizing conditions.');
      if (r.termination === 'maximum-feasible') {
        if (s[key] !== 3 || r.bracket_width_scale !== null || history.length !== 2)
          fail('Inconsistent pulse sizing upper bound.');
      } else {
        const high = Math.min(...history.filter(x => x.temperature_k > limit).map(x => x[key]));
        if (r.termination !== 'target-bracketed' || !(high > s[key]) || high-s[key] !== r.bracket_width_scale ||
            r.bracket_width_scale > r.schedule_scale_tolerance || limit-s.temperature_k > r.temperature_tolerance_k)
          fail('Pulse sizing bracket does not bound the nominal limit.');
      }
    }
  } else {
    history.forEach(x => add(x));
    const high = Math.min(...history.filter(x => x.temperature_k > limit).map(x => x.power_w));
    if (r.termination !== 'target-bracketed' || !(high > s.power_w) || high-s.power_w !== r.bracket_width_w ||
        r.bracket_width_w > 0.5 || limit-s.temperature_k > 0.1)
      fail('Power sizing bracket does not bound the nominal limit.');
  }
  const best = history.filter(x => x.temperature_k <= limit).sort((a,b) => fan ? a[key]-b[key] : b[key]-a[key])[0];
  if (!same(best,s) || rows.length !== r.evaluations_completed || rows.filter(x => x.selected).length !== 1)
    fail('Sizing history disagrees with the selection.');
  return {fan,id:r.study_id,limit,value:s[key],caseName:r.selected_operating_case,width:r.bracket_width_w,rows,
    ...(pulse ? {pulse:true,peak:s.temperature_k,time:s.time_s} : {})};
}

// The native solver reports the field it compared against an enrichment.
// The change estimate and the budget half-width are different quantities.
function adaptiveComparison(summary, term, error) {
  const {adaptive_status:status, adaptive_stop:stop, adaptive_solved_meshes:count} = summary;
  const observed = status === 'observed-tolerance-met';
  if (typeof count !== 'string' || !/^[1-9]\d*$/.test(count) || !Number.isSafeInteger(Number(count)) ||
      typeof stop !== 'string' || !stop || stop.length > 100)
    fail('Invalid adaptive mesh count or stop reason.');
  const meshes = Number(count);
  if (!observed) {
    if (status !== 'unresolved' || stop === 'enriched-maximum-comparison' || term.state !== 'no-data' || error != null)
      fail('Unresolved adaptive mesh comparison conflicts with its discretization term.');
    return {meshes,stop,halfWidth:null};
  }
  const number = key => {
    const value = summary['adaptive_' + key];
    if (typeof value !== 'string' || !/^[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?$/.test(value))
      fail('Invalid adaptive ' + key + '.');
    return scalar(Number(value),'Adaptive ' + key);
  };
  const change = number('estimated_change_k'), tolerance = number('tolerance_k');
  // Richardson with assumed order one uses twice the larger of estimated
  // and observed changes. Only the former is in the stage summary.
  if (meshes < 2 || stop !== 'enriched-maximum-comparison' || change > tolerance ||
      term.state !== 'interval' || term.value !== error ||
      error < 2*change - 0.5e-6 || error > 2*tolerance + 0.5e-6)
    fail('Inconsistent adaptive mesh comparison or discretization error.');
  return {meshes,stop,change,tolerance,halfWidth:error};
}

// One retained endpoint, never a series of fields at solver step times.
function coolingEndpoint(summary) {
  if (!Object.keys(summary).some(k => k.startsWith('transient_'))) return null;
  const number = key => {
    const s = summary['transient_'+key];
    if (typeof s !== 'string' || !/^[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?$/.test(s) || !(Number(s)>0))
      fail('Expected positive transient '+key+'.');
    return scalar(Number(s),key);
  };
  const time = number('final_time_s');
  const status = summary.transient_temporal_error_status;
  if (status === 'estimated-order-one') return {time,halfWidth:number('temporal_half_width_k')};
  if (status === 'no-resolved-time-difference' && summary.transient_temporal_half_width_k == null)
    return {time,halfWidth:null};
  fail('Incomplete or inconsistent transient temporal estimate.');
}

function checkCoolingBudget(terms,q,req,available) {
  const missing = array(req.unmeasured_terms,'Unmeasured terms',0,8);
  const unknown = new Set(missing);
  const kinds = new Set(['roundoff','solver-algebraic','discretization','geometry','parameters',
    'boundary-conditions','model-form','measurement']);
  let measured = 0;
  for (const term of array(terms,'Temperature budget',8,8)) {
    if (term?.qoi !== q.name || !kinds.delete(term.kind)) fail('Unexpected or duplicate temperature budget term.');
    if (term.state === 'no-data') {
      if (term.value !== null || !unknown.delete(term.kind)) fail('Inconsistent unmeasured term.');
    } else if (term.state === 'interval' && scalar(term.value) >= 0) {
      measured += term.value;
    } else if (term.state !== 'negligible' || term.value !== 0) fail('Invalid temperature budget magnitude.');
  }
  if (unknown.size || new Set(missing).size !== missing.length) fail('Inconsistent unmeasured terms.');
  const headroom = req.decision_headroom;
  // Each printed operand may carry half a unit in its last decimal place.
  const tolerance = (8-missing.length+3)*0.5e-6;
  if (missing.length) {
    if (req.outcome !== 'indeterminate' || q.total_budget !== null ||
        Math.abs(scalar(headroom)-(available-measured)) > tolerance)
      fail('Reported decision conflicts with unmeasured terms or headroom.');
    return;
  }
  if (headroom !== null || scalar(q.total_budget) < 0 || Math.abs(q.total_budget-measured) > tolerance ||
      !['satisfied','violated','indeterminate'].includes(req.outcome) ||
      (req.outcome === 'satisfied' && available < measured-tolerance) ||
      (req.outcome === 'violated' && available > -measured+tolerance) ||
      (req.outcome === 'indeterminate' && Math.abs(available) > measured+tolerance))
    fail('Reported decision conflicts with the temperature budget.');
}
// A recorded-frame hold, not interpolation or a new integration scheme.
export function frameAt(times, time) {
  let lo = 0, hi = times.length;
  while (lo < hi) {const mid = (lo+hi) >>> 1; if (times[mid] <= time) lo = mid+1; else hi = mid;}
  return Math.max(0, lo-1);
}
export function fieldValue(field, frame, entity, component = 'magnitude') {
  const row = field.values[frame], i = entity * field.components;
  return field.components === 1 ? row[i] : component === 'magnitude'
    ? Math.hypot(row[i], row[i+1], row[i+2]) : row[i + Number(component)];
}
// Strict comparisons preserve the first recorded occurrence, then source index.
export function fieldExtrema(field, component = 'magnitude', onlyFrame) {
  const min = {value:Infinity}, max = {value:-Infinity};
  const end = onlyFrame === undefined ? field.values.length : onlyFrame + 1;
  for (let frame = onlyFrame ?? 0; frame < end; frame++) {
    for (let entity = 0; entity < field.values[frame].length / field.components; entity++) {
      const value = fieldValue(field, frame, entity, component);
      if (value < min.value) {min.value = value; min.frame = frame; min.entity = entity;}
      if (value > max.value) {max.value = value; max.frame = frame; max.entity = entity;}
    }
  }
  return {min,max};
}
export function fieldRange(field, component = 'magnitude') {
  const {min,max} = fieldExtrema(field, component);
  return [min.value,max.value];
}
export function probe(mesh, fieldIndex, entity, component = 'magnitude') {
  const f = mesh.fields[fieldIndex]; if (!f) return null;
  integer(entity, 'probe entity', 0, (f.association === 'point' ? mesh.positions_m.length : mesh.cell_count)-1);
  return {time_s: mesh.time_s, series: [{id:'probe', label:`${f.label} · ${f.association} ${entity}${f.components===3 ? ' · '+(component==='magnitude'?'magnitude':'xyz'[Number(component)]) : ''}`,
    unit: f.unit, values: mesh.time_s.map((_,i) => fieldValue(f,i,entity,component))}]};
}
// Compare like source entities only. Keep overlays available on different
// recorded clocks, but never subtract by frame index in that case.
export function compareMeshField(mesh, other, index, component = 'magnitude') {
  const f = mesh.fields[index];
  if (!other || !f || /^(unknown|unspecified)$/i.test(f.unit.trim())) return null;
  const pinned = other.fields.findIndex(g => g.label === f.label && g.unit === f.unit &&
    g.association === f.association && g.components === f.components);
  if (pinned < 0 || (f.association === 'cell' && !(mesh.source_cells && other.source_cells))) return null;
  const topology = m => JSON.stringify([m.positions_m,m.triangles,m.triangle_cells,m.cell_count,m.source_cells,m.source_types]);
  if (topology(mesh) !== topology(other)) return null;
  if (mesh.time_s.length !== other.time_s.length || mesh.time_s.some((t,i) => t !== other.time_s[i]))
    return {pinned, peak:null};

  const g = other.fields[pinned];
  const peak = {frame:0,entity:0,delta:0};
  for (let frame = 0; frame < mesh.time_s.length; frame++) {
    for (let entity = 0; entity < f.values[frame].length / f.components; entity++) {
      const delta = fieldValue(f,frame,entity,component) - fieldValue(g,frame,entity,component);
      if (Math.abs(delta) > Math.abs(peak.delta)) {
        peak.frame = frame; peak.entity = entity; peak.delta = delta;
      }
    }
  }
  return {pinned,peak};
}

// No topology resampling: a sequence must retain exactly the same entity identities.
export function joinFrames(snapshots, times) {
  if (snapshots.length !== times.length || snapshots.length < 1 || snapshots.length > MESH_LIMITS.frames) fail('One explicit time is required per snapshot.');
  const base = validateMeshSnapshot(snapshots[0]);
  const topology = m => JSON.stringify([m.positions_m,m.triangles,m.triangle_cells,m.cell_count,m.displacement_field,m.source_cells,m.source_types]);
  const shape = m => JSON.stringify(m.fields.map(f => [f.label,f.unit,f.association,f.components]));
  const signature = topology(base.mesh), fields = shape(base.mesh);
  if (base.mesh.fields.some(f => f.association === 'cell') && !base.mesh.source_cells) fail('Cell-valued sequences require original source-cell connectivity.');
  for (let i=0;i<snapshots.length;i++) {
    const s = i===0 ? base : validateMeshSnapshot(snapshots[i]);
    if (s.cooling) fail('Open paired cooling results separately. A single report cannot describe a sequence.');
    if (!!s.cht!==!!base.cht || (s.cht && s.mesh.time_s[0]!==times[i]))
      fail('CHT frames require a matching report and solver time for every grid.');
    if (s.mesh.time_s.length!==1 || topology(s.mesh)!==signature || shape(s.mesh)!==fields
      || JSON.stringify(s.source)!==JSON.stringify(base.source)) fail('Sequence changed geometry, field layout or source; import these as separate runs.');
  }
  base.mesh.time_s = [...times];
  base.mesh.fields = base.mesh.fields.map((f,j) => ({...f,values:snapshots.map(s => s.mesh.fields[j].values[0])}));
  if (base.cht && snapshots.length>1) {
    base.cht_frame_reports=snapshots.slice(0,-1).map(s=>s.cht_report);
    base.cht_report=snapshots.at(-1).cht_report;
  }
  return validateMeshSnapshot(base);
}
