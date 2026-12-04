// Allow-listed catalog and admission validator for tracked canonical `.fsim`
// assemblies (`examples/assemblies/*.fsim`).
//
// Browser requests select an entry by static `id`, an allowed `analysis` mode,
// and optional bounded `.fsim` source text for local counterfactual edits.
// Filesystem and material-pack paths are owned exclusively by this static table
// and are never accepted from browser input.

export const ASSEMBLY_LIMITS = Object.freeze({bytes: 256 * 1024});
export const ASSEMBLY_ANALYSES = Object.freeze(['transient', 'modal', 'harmonic', 'stationary']);

const PACKS = Object.freeze({
  steel: 'examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk',
  alum: 'examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk',
  sens: 'examples/assemblies/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk',
  pg50: 'examples/assemblies/packs/dowfrost-pg50-40-60c.fsmcdpk',
  srm: 'examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk',
  n2: 'examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk',
  a36: 'examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk',
  rope: 'examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk',
  oil: 'examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk',
  steel316: 'examples/system/steel316/stainless-316-nasa.fsmcdpk',
  mylar: 'crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk',
  hickory: 'crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk',
  atkins: 'examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk',
  kats: 'examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk',
  rubber: 'examples/assemblies/packs/rouleau-2015-self-adhesive-rubber-shear.fsintpk',
  bougoffa: 'examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk',
});

const item = (id, title, {materials = [], interfaces = [], analyses = ['transient'], defaultAnalysis = analyses[0], summary}) =>
  Object.freeze({
    id,
    title,
    file: `examples/assemblies/${id}.fsim`,
    materials: Object.freeze([...materials]),
    interfaces: Object.freeze([...interfaces]),
    analyses: Object.freeze([...analyses]),
    defaultAnalysis,
    summary,
  });

export const ASSEMBLY_GALLERY = Object.freeze([
  item('forced_oscillator', 'Forced damped oscillator', {
    materials: [PACKS.steel],
    analyses: ['transient', 'modal', 'harmonic', 'stationary'],
    summary: '1-DOF steel oscillator (k=200 N/m, c=4 N·s/m, F=10 N) supporting all four analysis modes.',
  }),
  item('srm1453_slab', 'NIST SRM 1453 insulation slab', {
    materials: [PACKS.srm],
    analyses: ['stationary'],
    defaultAnalysis: 'stationary',
    summary: '1-D steady conduction with certified conductivity uncertainty and an 8-term QoI requirement verdict.',
  }),
  item('elevator', 'Otis pawl-and-rack safety catch', {
    materials: [PACKS.a36, PACKS.rope],
    interfaces: [PACKS.kats],
    summary: 'Rope cut releases leaf-sprung pawl into steel tooth rack; Hertz contact arrests fall under 1.9 mm.',
  }),
  item('pocket_watch_escapement', 'Pocket-watch Swiss-lever escapement', {
    materials: [PACKS.steel, PACKS.oil],
    interfaces: [PACKS.bougoffa],
    summary: 'Self-sustaining balance + Shell S2 pivot film + Bougoffa pallet friction showing emergent amplitude and Airy drift.',
  }),
  item('drum_strike', 'Two-head Mylar drum strike', {
    materials: [PACKS.mylar, PACKS.hickory, PACKS.n2],
    summary: 'Hickory tip Hertz strike on Mylar heads coupled across sealed N₂ cavity with baffled-pressure microphones.',
  }),
  item('gas_piston', 'Single-acting N₂ gas piston', {
    materials: [PACKS.steel, PACKS.n2],
    analyses: ['transient', 'modal'],
    summary: 'Adiabatic closed N₂ cavity coupled to a steel piston; Rüchardt modal frequency and 8-term verdicts.',
  }),
  item('gas_piston_double_acting', 'Double-acting N₂ gas piston', {
    materials: [PACKS.steel, PACKS.n2],
    analyses: ['transient', 'modal'],
    summary: 'Steel piston between opposing adiabatic N₂ chambers; √2 Rüchardt frequency and antiphase heating/cooling.',
  }),
  item('block_on_belt', 'Coulomb stick-slip block on belt', {
    materials: [PACKS.steel],
    interfaces: [PACKS.kats],
    summary: 'Non-smooth PLA-on-metal dry friction oscillator (Katsivardi 2025) exhibiting periodic stick-slip cycles.',
  }),
  item('two_body_conduction', 'Two-body aluminum thermal contact', {
    materials: [PACKS.alum],
    interfaces: [PACKS.atkins],
    summary: 'Heated pure-Al blocks coupled through Atkins 1964 vacuum contact resistance with enthalpy closure.',
  }),
  item('nonmatching_thermal_pair', 'Non-matching FE thermal contact pair', {
    materials: [PACKS.alum],
    interfaces: [PACKS.atkins],
    summary: 'Two P1 FE aluminum slabs on distinct cross grids (Bi=14.23) joined by mapped quadrature contact.',
  }),
  item('thermo_mech_slider', 'Thermo-mechanical damped slider', {
    materials: [PACKS.steel],
    summary: 'Forced damped slider where viscous dissipation heats the body behind a lagged thermocouple probe.',
  }),
  item('shear_film_pair', 'Counter-rotating PG50 shear-film discs', {
    materials: [PACKS.sens, PACKS.pg50],
    summary: 'Two pure-Al discs braked by a PG50 shear film partitioning dissipated heat across insulated thermal cells.',
  }),
  item('two_mass_chain', 'Two-mass steel chain', {
    materials: [PACKS.steel],
    analyses: ['transient', 'modal', 'stationary'],
    summary: 'Stiffness-proportional 2-DOF steel chain supporting modal, stationary equilibrium, and transient checks.',
  }),
  item('balance_hairspring', 'Free balance on spiral hairspring', {
    materials: [PACKS.steel],
    summary: 'Square steel balance on a flat music-wire spiral hairspring swinging freely at ~3.38 Hz.',
  }),
  item('servo_mass', 'PID-controlled steel mass servo', {
    materials: [PACKS.steel],
    summary: 'Free steel cube under constant disturbance held at 0.05 m by a 16 Hz discrete PID position controller.',
  }),
  item('thermostat_pair', 'PI-thermostatted aluminum pair', {
    materials: [PACKS.alum],
    interfaces: [PACKS.atkins],
    summary: 'One-sided 16 Hz PI heater driving the Atkins-coupled aluminum pair toward a 303.15 K setpoint.',
  }),
  item('gas_pressure_regulator', 'Proportional N₂ pressure regulator', {
    materials: [PACKS.n2],
    summary: '256 Hz proportional volume-rate controller compressing an insulated N₂ cylinder toward 93 kPa.',
  }),
  item('steel316_heated_bar', 'Heated 316 stainless steel FE bar', {
    materials: [PACKS.steel316],
    summary: '20 W heater warming an insulated P1 finite-element 316 stainless bar (NASA TP-2010-216435).',
  }),
  item('rubber_mount_creep_288k', 'Viscoelastic rubber mount creep (288 K)', {
    materials: [PACKS.steel, PACKS.sens],
    interfaces: [PACKS.rubber],
    summary: '12-branch Prony/Maxwell rubber mount (Rouleau 2015) with WLF time-temperature shift at 288.15 K.',
  }),
  item('rubber_mount_creep_298k', 'Viscoelastic rubber mount creep (298 K)', {
    materials: [PACKS.steel, PACKS.sens],
    interfaces: [PACKS.rubber],
    summary: '12-branch Prony/Maxwell rubber mount (Rouleau 2015) with faster WLF relaxation at 298.0 K.',
  }),
]);

const byId = new Map(ASSEMBLY_GALLERY.map(entry => [entry.id, entry]));

export function galleryEntry(id) {
  return typeof id === 'string' && byId.has(id) ? byId.get(id) : null;
}

export function galleryCatalog() {
  return ASSEMBLY_GALLERY.map(({id, title, file, materials, interfaces, analyses, defaultAnalysis, summary}) => ({
    id,
    title,
    file,
    analyses: [...analyses],
    defaultAnalysis,
    summary,
    packCount: materials.length + interfaces.length,
  }));
}

export function readAssemblyRequest(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('Expected one gallery assembly request object.');
  }
  for (const key of Object.keys(raw)) {
    if (!['id', 'analysis', 'source'].includes(key)) {
      throw new Error(`Unsupported assembly request field "${key}". File paths and process options are not accepted.`);
    }
  }
  const entry = galleryEntry(raw.id);
  if (!entry) {
    throw new Error('Select a tracked gallery assembly by id.');
  }
  const analysis = raw.analysis == null ? entry.defaultAnalysis : raw.analysis;
  if (typeof analysis !== 'string' || !ASSEMBLY_ANALYSES.includes(analysis)) {
    throw new Error(`Unsupported analysis mode "${String(analysis)}". Choose transient, modal, harmonic or stationary.`);
  }
  if (!entry.analyses.includes(analysis)) {
    throw new Error(`Assembly "${entry.id}" supports ${entry.analyses.join(', ')} analysis (not ${analysis}).`);
  }
  let source = null;
  if (raw.source != null) {
    if (typeof raw.source !== 'string' || !raw.source.trim()) {
      throw new Error('Assembly source must be non-empty UTF-8 text.');
    }
    if (raw.source.includes('\0')) {
      throw new Error('Assembly source must not contain NUL bytes.');
    }
    if (new TextEncoder().encode(raw.source).length > ASSEMBLY_LIMITS.bytes) {
      throw new Error(`Assembly source exceeds the ${ASSEMBLY_LIMITS.bytes / 1024} KiB limit.`);
    }
    source = raw.source;
  }
  return {entry, analysis, source};
}
