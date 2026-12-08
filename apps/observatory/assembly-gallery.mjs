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
  nickel200: 'examples/system/nickel200/nickel-200-annealed.fsmcdpk',
  water: 'examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk',
  al2024: 'examples/assemblies/packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk',
  uo2: 'examples/assemblies/packs/uo2-solid-fink2000-iaea1496.fsmcdpk',
  spert3: 'examples/assemblies/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk',
  pwrCool: 'examples/assemblies/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk',
  basswood: 'examples/assemblies/packs/basswood-american-fpl-gtr282.fsmcdpk',
  balsa: 'examples/assemblies/packs/balsa-fpl-gtr282.fsmcdpk',
  naca0012: 'examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk',
  gearIso: 'examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk',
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
  item('joule_heated_wire', 'Joule-heated Nickel 200 wire with live R(T)', {
    materials: [PACKS.nickel200],
    summary: 'Electro-thermal OhmicResistor with live Nickel 200 ρ(T) refresh reducing power as the wire heats.',
  }),
  item('sommerfeld_journal_bearing', 'Sommerfeld thermo-hydrodynamic journal bearing', {
    materials: [PACKS.alum, PACKS.oil],
    summary: 'Exact Sommerfeld (1904) cylindrical journal bearing with live Shell S2 μ(T) viscous thinning into an Al housing.',
  }),
  item('eddy_current_brake', '2-D FEEC motional eddy-current brake rail', {
    materials: [PACKS.nickel200],
    summary: 'PlanarConduction FEEC return-path eddy-current brake with live Nickel 200 σ(T) thermal fade.',
  }),
  item('luikov_conjugate_plate', '1-D Luikov heat-and-moisture porous slab', {
    materials: [PACKS.steel316],
    summary: 'Crank-Nicolson PorousBody1d slab with Soret thermodiffusion moisture migration and enthalpy/mass closure.',
  }),
  item('neumann_stefan_melting_front', '1-D Neumann–Stefan freezing front', {
    materials: [PACKS.water],
    summary: '64-cell IAPWS SR6-08 liquid-water latent-fusion freezing front with conservative convective baths.',
  }),
  item('zener_thermoelastic_beam', 'Zener thermoelastic bending cantilever', {
    materials: [PACKS.al2024],
    summary: 'Lifshitz-Roukes Debye-peak Al 2024-T3 cantilever converting bending energy strictly into beam heating.',
  }),
  item('pires_fonseca_laminar_fin_cht', 'L4 laminar flat-strip fin conjugate heat transfer', {
    materials: [PACKS.alum],
    summary: 'Pires-Fonseca (2024) Model 2 aluminum fin channel (Re=1200) lowered onto VoxelChtDomain (SIMPLEC + energy).',
  }),
  item('turek_hron_fsi', 'Turek–Hron 2-D D2Q9 channel fluid-structure interaction', {
    materials: [PACKS.water],
    summary: '2-D D2Q9 Noble-Torczynski channel flow over an off-center cylinder bidirectionally coupled to an elastic cantilever flag.',
  }),
  item('double_pendulum', 'Compound planar steel double pendulum', {
    materials: [PACKS.steel],
    summary: '2-DOF articulated steel pendulum lowered whole onto ArticulatedTreeComponent (RKMK4) under Earth gravity.',
  }),
  item('articulated_arm_7dof', '7-DOF articulated steel manipulator arm', {
    materials: [PACKS.steel],
    summary: 'Alternating Z/Y/Z/Y/Z/Y/Z revolute steel manipulator with viscous joint damping and elastic travel stops.',
  }),
  item('fuel_pin_reactivity_step', 'UO₂ nuclear fuel pin reactivity step and scram', {
    materials: [PACKS.uo2, PACKS.spert3],
    interfaces: [PACKS.pwrCool],
    summary: 'SPERT-III 6-group point kinetics + ANS-5.1 decay heat + Doppler feedback coupled to Fink 2000 UO₂ fuel pin.',
  }),
  item('fuel_pin_fe_centreline', '3-D P1 FE UO₂ fuel pin radial centreline rise', {
    materials: [PACKS.uo2, PACKS.spert3],
    interfaces: [PACKS.pwrCool],
    summary: 'VERA 17×17 P1 finite-element UO₂ segment with nonlinear Fink 2000 k(T) driven by volumetric fission power.',
  }),
  item('rotor_spinup_bearing', 'Basswood rotor spin-up in hydrodynamic journal bearing', {
    materials: [PACKS.basswood, PACKS.naca0012, PACKS.alum, PACKS.oil],
    summary: '2-blade NACA 0012 basswood rotor (SAND80-2114) coupled to a Shell S2 eccentric journal bearing and Al housing.',
  }),
  item('glider_phugoid', 'Free-flight ballasted balsa glider phugoid', {
    materials: [PACKS.balsa, PACKS.alum, PACKS.naca0012],
    summary: '6-DOF ballasted balsa glider with tapered NACA 0012 wing and tailplane exhibiting emergent phugoid oscillation.',
  }),
  item('involute_gear_pair', '20T/40T steel involute spur gear pair', {
    materials: [PACKS.a36],
    interfaces: [PACKS.gearIso],
    summary: 'External A36 steel 20T/40T spur pair coupled by ISO 6336:1996 Method C mesh stiffness (k_t = 105.96 kN·m/rad).',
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
