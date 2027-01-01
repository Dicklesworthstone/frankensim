// Allow-listed catalog and admission validator for tracked canonical `.fsim`
// assemblies in examples/assemblies and data/kitchens/descriptions.
//
// Browser requests select an entry by static `id`, an allowed `analysis` mode,
// and optional bounded `.fsim` source text for local counterfactual edits.
// Filesystem and material-pack paths are owned exclusively by this static table
// and are never accepted from browser input.

export const ASSEMBLY_LIMITS = Object.freeze({bytes: 256 * 1024});
export const ASSEMBLY_ANALYSES = Object.freeze(['transient', 'modal', 'harmonic', 'stationary']);
export const BLOCK_PRECISIONS = Object.freeze(['f64', 'f32', 'mixed']);

const PACKS = Object.freeze({
  steel: 'examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk',
  alum: 'examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk',
  sens: 'examples/assemblies/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk',
  pg50: 'examples/assemblies/packs/dowfrost-pg50-40-60c.fsmcdpk',
  srm: 'examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk',
  n2: 'examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk',
  a36: 'examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk',
  a500: 'examples/assemblies/packs/steel-a500-grade-c-chs-yang-tousignant-2022.fsmcdpk',
  a572: 'examples/assemblies/packs/steel-a572-grade50-lee-choi-2021.fsmcdpk',
  a615: 'examples/assemblies/packs/rebar-a615-grade60-gerdau-jenkins-2015.fsmcdpk',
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
  film: 'examples/contact-pair/cold-hot.fsintpk',
  pa6: 'examples/assemblies/packs/basf-ultramid-b3s.fsmcdpk',
  pa66: 'examples/assemblies/packs/basf-ultramid-a3k.fsmcdpk',
  pom: 'examples/assemblies/packs/ensinger-tecaform-ah-natural.fsmcdpk',
  pet: 'examples/assemblies/packs/ensinger-tecapet-white.fsmcdpk',
  pmma: 'examples/assemblies/packs/plexiglas-gs-clear-reference.fsmcdpk',
  kraft: 'examples/assemblies/packs/gray-stuart-2019-140ktl.fsmcdpk',
  bFlute: 'examples/assemblies/packs/gray-stuart-2019-b-flute-140ktl-150rfm-140ktl.fsmcdpk',
  nac: 'examples/assemblies/packs/concrete-nac-wc045-moreno2019.fsmcdpk',
  ca25: 'examples/assemblies/packs/concrete-ca25-wc045-moreno2019.fsmcdpk',
  argex: 'examples/assemblies/packs/concrete-argex-wc045-moreno2019.fsmcdpk',
  pasteA0: 'examples/assemblies/packs/abd-elrahman-2020-paste-a0.fsmcdpk',
  brickPpw0: 'examples/assemblies/packs/ahmed-2023-brick-ppw0.fsmcdpk',
  brickPpw10: 'examples/assemblies/packs/ahmed-2023-brick-ppw10.fsmcdpk',
  mortar: 'examples/assemblies/packs/cement-mortar-wc045-moreno2019.fsmcdpk',
  gypsum: 'examples/assemblies/packs/gypsum-board-5-8-cfast.fsmcdpk',
  gypsumX: 'examples/assemblies/packs/gypsum-board-type-x-5-8-cfast.fsmcdpk',
  firepanel: 'examples/assemblies/packs/fermacell-firepanel-a1-125.fsmcdpk',
  siliconP41: 'examples/assemblies/packs/silicon-p41-jaakkola-2014.fsmcdpk',
  clt3: 'examples/assemblies/packs/stora-enso-clt-100-l3s-bsl02-2026.fsmcdpk',
  clt5: 'examples/assemblies/packs/stora-enso-clt-100-l5s-bsl02-2026.fsmcdpk',
  redPine: 'examples/assemblies/packs/red-pine-ethanolamine-copper-lebow-2010.fsmcdpk',
  oak: 'examples/assemblies/packs/oak-pressure-treatment-sahin-kol-2010.fsmcdpk',
  epoxy2216: 'examples/assemblies/packs/3m-2216-gray-cured-2024.fsmcdpk',
  rtv167: 'examples/assemblies/packs/momentive-rtv167-seven-day-cure-2021.fsmcdpk',
  epoxy8329: 'examples/assemblies/packs/mg-chemicals-8329tcf-cured-2018.fsmcdpk',
  ti64: 'examples/assemblies/packs/titanium-ti6al4v-mil-hdbk-5j.fsmcdpk',
  az31b: 'examples/assemblies/packs/magnesium-az31b-mil-hdbk-5j.fsmcdpk',
  tungsten: 'examples/assemblies/packs/tungsten-pure-ho-1972.fsmcdpk',
  denseW: 'examples/assemblies/packs/tungsten-fully-dense-nasa-snp-2024.fsmcdpk',
  limestone: 'examples/assemblies/packs/limestone-madera-vc1-usgs-1987.fsmcdpk',
  coarseSand: 'examples/assemblies/packs/coarse-sand-pns3-lukawska-2020.fsmcdpk',
  gravel: 'examples/assemblies/packs/gravel-pns4-lukawska-2020.fsmcdpk',
  clay: 'examples/assemblies/packs/clay-ps6-lukawska-2020.fsmcdpk',
  bitumen: 'examples/assemblies/packs/asphalt-binder-petroleum-nbs-mp97-thermal.fsmcdpk',
  hotMix: 'examples/assemblies/packs/asphalt-mixture-hma-neat-doruk2026.fsmcdpk',
  silver: 'examples/assemblies/packs/silver-pure-ho-1972.fsmcdpk',
  gold: 'examples/assemblies/packs/gold-pure-ho-1972.fsmcdpk',
  wisaBirch: 'examples/assemblies/packs/wisa-birch-plywood-18mm-upm007-2026.fsmcdpk',
  wisaSpruce: 'examples/assemblies/packs/wisa-spruce-plywood-18mm-upm001-2026.fsmcdpk',
  smartply: 'examples/assemblies/packs/smartply-strongdeck-osb4-30mm-reference.fsmcdpk',
  egger18: 'examples/assemblies/packs/egger-p5-particleboard-18mm-2026.fsmcdpk',
  egger22: 'examples/assemblies/packs/egger-p5-particleboard-22mm-2026.fsmcdpk',
  dryPly: 'examples/assemblies/packs/plywood-dry-nist-srd81.fsmcdpk',
  conditionedPly: 'examples/assemblies/packs/plywood-10-percent-water-nist-srd81.fsmcdpk',
  pur40: 'examples/assemblies/packs/kairyte-2020-pur40-2p1-20.fsmcdpk',
  xps4: 'examples/assemblies/packs/francke-2025-xps4.fsmcdpk',
  cellulose: 'examples/assemblies/packs/petcu-2023-cellulose-p4.fsmcdpk',
  glassBoard: 'examples/assemblies/packs/glass-fiber-board-nist-srm1450e.fsmcdpk',
  mineralWool: 'examples/assemblies/packs/mineral-wool-nist-srd81.fsmcdpk',
});

const item = (id, title, {materials = [], interfaces = [], analyses = ['transient'], defaultAnalysis = analyses[0],
  summary, directory = 'examples/assemblies', nativeReason = ''}) =>
  Object.freeze({
    id,
    title,
    file: `${directory}/${id}.fsim`,
    nativeReason,
    materials: Object.freeze([...materials]),
    interfaces: Object.freeze([...interfaces]),
    analyses: Object.freeze([...analyses]),
    defaultAnalysis,
    summary,
  });

const coldRoom = 'cold-chain-walkins-blast-chillers-and-ice-machines';
const plateSolve = 'Use native analysis for the finite-element temperature field.';
const kitchen = (family, id, title, options) => item(id, 'Kitchen · ' + title, {
  directory: 'data/kitchens/descriptions/' + family, interfaces: [PACKS.film], ...options,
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
    summary: 'Steady heat flow. Independent face tolerances take the temperature difference outside the 20 K condition. Compare with fixed face temperatures.',
  }),
  item('insulation_panels', 'Insulation before and after conditioning', {
    materials: [PACKS.pur40, PACKS.xps4, PACKS.cellulose, PACKS.glassBoard, PACKS.srm, PACKS.mineralWool],
    analyses: ['stationary'],
    summary: 'Run and pin the original, then apply the exposure tests. Compare each panel to itself. Sizes and face temperatures differ between panels.',
  }),
  item('silicon_cantilevers', 'Silicon cantilevers · two crystal directions', {
    materials: [PACKS.siliconP41],
    nativeReason: 'Use native analysis for the planar frame solver.',
    summary: 'Compare two 1 mm beams under the same 5 µN tip load. The crystal cut changes the axial stiffness. Each beam uses one element, lumped mass and reference density. The measured stiffnesses describe wafer P4.1.',
  }),
  item('timber_strips', 'Cross-laminated timber · three or five layers', {
    materials: [PACKS.clt3, PACKS.clt5],
    nativeReason: 'Use native analysis for the planar frame solver.',
    summary: 'Bend four 5 m strips under the same 10 N tip load. Compare cuts along and across the face grain of two 100 mm Stora Enso panels. The one-element model uses bonded layers and reference mass. It omits shear flexibility and cannot predict failure.',
  }),
  item('red_pine_bending', 'Red pine · pressure treatment and bending', {
    materials: [PACKS.redPine],
    nativeReason: 'Use native analysis for the planar frame solver.',
    summary: 'Compare a control and three copper treatments at 100 N. Two elements span 356 mm of clear sapwood. The model uses group bending means and estimated inertia. Differences are small relative to sample scatter. The experiment did not establish a stiffness trend with pressure.',
  }),
  item('oak_heat', 'Oak · heat flow after pressure treatment', {
    materials: [PACKS.oak],
    analyses: ['stationary'],
    summary: 'Compare uncoated oak with borax or boric acid treatment and an untreated control. Heat crosses 20 mm under a 1 K difference. This estimate uses a scalar hot-wire measurement for each group.',
  }),
  item('adhesive_heat', 'Adhesives · epoxy and silicone heat flow', {
    materials: [PACKS.epoxy2216, PACKS.rtv167, PACKS.epoxy8329],
    analyses: ['stationary'],
    summary: 'Compare 2216 Gray epoxy, RTV167 silicone and 8329TCF filled epoxy. A 1 K difference drives heat through each 0.5 mm layer. Double one thickness to see its effect. These are bulk estimates without interface resistance.',
  }),
  item('limestone_heat', 'Limestone · heat flow at four core depths', {
    materials: [PACKS.limestone],
    analyses: ['stationary'],
    summary: 'Use the measured vertical conductivity of four preserved Madera Limestone cores in equal 50 mm samples. Compare heat rates under an 8 K drop. Each depth has a measured porosity. Saturation is unknown.',
  }),
  item('soil_heat', 'Soil · moisture and heat flow', {
    materials: [PACKS.coarseSand, PACKS.gravel, PACKS.clay],
    analyses: ['stationary'],
    summary: 'Compare dry and saturated sand and gravel, then dry and naturally moist clay. Each 100 mm layer has a 1 m² face and a 1 K drop. Double the saturated gravel thickness. The measured conductivities stay fixed. Water does not move.',
  }),
  item('pavement_heat', 'Asphalt · binder and compacted hot mix', {
    materials: [PACKS.bitumen, PACKS.hotMix],
    analyses: ['stationary'],
    summary: 'Compare pure bitumen and a hot mix with 6% binder and 4.44% air voids. Each sample is 50 mm thick with a 10 K drop. Double the hot mix thickness and check the two heat rates. Each averages its own conductivity from 25 to 35 °C.',
  }),
  item('metal_heat', 'Metals · heat flow through five cubes', {
    materials: [PACKS.ti64, PACKS.az31b, PACKS.tungsten, PACKS.silver, PACKS.gold],
    analyses: ['stationary'],
    summary: 'Compare Ti-6Al-4V, AZ31B, tungsten, silver and gold at 300 K. Hold opposite faces of each 10 mm cube 1 K apart. Double the length of one heat path to see how much its heat flow changes. The model neglects contact resistance.',
  }),
  item('wood_panels', 'Plywood, OSB and particleboard', {
    materials: [PACKS.wisaBirch, PACKS.wisaSpruce, PACKS.smartply, PACKS.egger18, PACKS.egger22, PACKS.dryPly, PACKS.conditionedPly],
    analyses: ['stationary'],
    summary: 'Compare heat flow per square metre at a 1 K difference. Look for the effect of board thickness in the 18 and 22 mm P5 pair. The dry and conditioned plywood fits describe different specimens.',
  }),
  item('firepanel_motion', 'Firepanel A1 · density tolerance and travel', {
    materials:[PACKS.firepanel],
    summary:'Push a 12.5 mm board for half a second. Compare final speed against 0.41 m/s. Open the parameter term to see how much the stated density tolerance can move the result. Measurement uncertainty is unknown. No fire or structural performance is modeled.',
  }),
  item('masonry_panels', 'Cement paste, mortar, brick and wallboard', {
    materials: [PACKS.pasteA0, PACKS.brickPpw0, PACKS.brickPpw10, PACKS.mortar, PACKS.gypsum, PACKS.gypsumX],
    analyses: ['stationary'],
    summary: 'Compare separate 1 m² panels across 1 K. Pin a run, then double the first brick thickness. The wallboards use CFAST model inputs. For two layers in series, open Run system scene and choose Brick and wallboard.',
  }),
  item('concrete_panels', 'Normal and lightweight concrete panels', {
    materials: [PACKS.nac, PACKS.ca25, PACKS.argex], analyses: ['stationary'],
    summary: 'Compare steady heat flow through 200 mm of three oven-dried mixes at a 1 K difference. Pin a run, then change the first box dimension of one panel to test another thickness.',
  }),
  item('nylon_acetal_slabs', 'Nylon and acetal slabs', {
    materials: [PACKS.pa6, PACKS.pa66, PACKS.pom], analyses: ['stationary'],
    summary: 'Compare heat flow through 5 mm of PA6, PA66 and POM-C with a 1 K difference across each slab. Moisture conditions are unspecified.',
  }),
  item('pet_pmma_slabs', 'PET and cast acrylic slabs', {
    materials: [PACKS.pet, PACKS.pmma], analyses: ['stationary'],
    summary: 'Compare heat flow through 5 mm of PET and PMMA at the same 1 K difference. Each conductivity is held at its card value.',
  }),
  item('paper_and_b_flute', 'Kraft liner and corrugated board', {
    materials: [PACKS.kraft, PACKS.bFlute], analyses: ['stationary'],
    summary: 'Compare heat flow through a 0.174 mm liner and a 2.90 mm B-flute board at the same area and 1 K difference. The board uses its measured through-face resistance.',
  }),
  item('elevator', 'Otis pawl-and-rack safety catch', {
    materials: [PACKS.a36, PACKS.rope],
    interfaces: [PACKS.kats],
    summary: 'Cut the rope and compare maximum fall against the 1.9 mm limit. Reset between experiments.',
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
  item('diaphragm_pressure_step', 'Pressure step on a taut diaphragm', {
    materials: [PACKS.mylar],
    summary: 'Compare arrivals at 0.75 m and 1.5 m after a 1 Pa pressure step excites the fundamental mode of a PET film.',
  }),
  item('diaphragm_pickups', 'Directional diaphragm pickups', {
    materials: [PACKS.mylar],
    summary: 'Compare five microphone responses at one point, including cardioids facing toward and away from the film.',
  }),
  item('diaphragm_gas_spring', 'Diaphragm over sealed nitrogen', {
    materials: [PACKS.mylar, PACKS.n2],
    summary: 'Track chamber pressure and volume alongside the near and far microphones as the diaphragm compresses the gas.',
  }),
  item('pneumatic_coupling', 'Two diaphragms coupled through nitrogen', {
    materials: [PACKS.mylar, PACKS.n2],
    summary: 'Drive opposite ends of a sealed cell and compare the two acoustic signals with the gas pressure and volume.',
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
  item('a500_tubes', 'A500 steel · bending two round tubes', {
    materials: [PACKS.a500],
    nativeReason: 'Use native analysis for the planar frame solver.',
    summary: 'Apply 250 N to the tip of each 6 m cantilever. Compare motion, stress and strain energy in two measured Grade C sections. Each has one elastic element with reference density. The model omits the weld and joint.',
  }),
  item('a572_stiffness', 'A572 steel · stiffness at two temperatures', {
    materials: [PACKS.a572, PACKS.a36],
    summary: 'Compare Grade 50 steel at 25 and 600 °C. Each 50 mm gauge section acts as an axial spring carrying the same slider. Give both sliders an initial speed of 5 mm/s. Change 873.15K to 473.15K to try the measured modulus at 200 °C. Each temperature stays fixed.',
  }),
  item('a615_tension', 'A615 rebar · two sizes from one heat', {
    materials: [PACKS.a615, PACKS.a36],
    summary: 'Give two identical sliders the same speed and compare the first 3 ms of extension. The #3 and #5 bars use Gerdau coupon stiffnesses and nominal bar areas. Change both speeds from 0.24m/s to 0.12m/s to halve the displacement. This is an elastic model of the bars alone.',
  }),
  item('tungsten_beam', 'Tungsten · bending and heating', {
    materials: [PACKS.denseW],
    summary: 'Start a 100 mm cantilever with a tip speed of 1 m/s. Watch it warm as it bends. Change all three temperatures from 300 K to 500 K to compare two states of NASA’s fully dense reference.',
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
  item('planar_four_bar_linkage', 'Grashof planar four-bar crank-rocker linkage', {
    materials: [PACKS.steel, PACKS.alum],
    interfaces: [PACKS.gearIso, PACKS.bougoffa],
    summary: 'Grashof crank-rocker four-bar transmission (l1=0.24 m, l2=0.08 m, l3=0.20 m, l4=0.18 m) with fail-closed rotating-machine monitor.',
  }),
  kitchen('commercial-deep-fryers', 'f1361_electric_fryer_17kw_50lb', 'Electric fryer', {
    materials: [PACKS.oil, PACKS.alum, PACKS.water],
    summary: 'Full vat with 25.58 kg of reference oil, an aluminum block and a large water reservoir. Compare 400 s at 17,400 W with a lower power. For the rated fill, choose the 50 lb charge.',
  }),
  item('fryer_charge', 'Kitchen · Electric fryer · 50 lb charge', {
    materials: [PACKS.oil, PACKS.steel316, PACKS.a36], interfaces: [PACKS.film],
    summary: 'Heat 22.68 kg of reference oil against a 2 mm stainless liner and a fixed room temperature. Compare 17,400 W with half power. The grade, thickness and contact films are assumptions. No thermostat or food load.',
  }),
  kitchen('combi-ovens', 'f1496_convection_oven_15kw_5pan', 'Five-pan convection oven', {
    materials: [PACKS.alum, PACKS.water],
    summary: 'Compare the oven cavity and five-pan load temperatures over 2,300 s.',
  }),
  kitchen('gas-ranges-and-woks', 'f1521_gas_open_top_28k', 'Gas range and pot', {
    materials: [PACKS.alum, PACKS.water], interfaces: [PACKS.film, PACKS.atkins],
    summary: 'Compare the pot and water temperatures with 3,850 W of heat delivered to the pot.',
  }),
  kitchen('hot-holding-cabinets-and-cambros', 'f2140_electric_cabinet_1650w_22ft3', 'Holding cabinet', {
    materials: [PACKS.alum, PACKS.water],
    summary: 'Compare liner and skin over 20 minutes. Aluminum represents the steel liner’s heat capacity. A large water mass holds the room temperature nearly steady.',
  }),
  kitchen('electric-and-induction-ranges', 'f1521_induction_hob_2p6kw', 'Induction hob', {
    materials: [PACKS.water], interfaces: [], nativeReason: 'The hob supply and vessel inputs require native analysis.',
    summary: 'Track water temperature under a 2,710 W power command at 25 kHz.',
  }),
  kitchen('griddles-charbroilers-and-salamanders', 'f1275_electric_griddle_11kw_36in', 'Griddle', {
    materials: [PACKS.a36], nativeReason: plateSolve,
    summary: 'Inspect the centre surface of the steel plate as the element bank heats it from below.',
  }),
  kitchen('exhaust-hoods-makeup-air-and-hvac', 'f1704_electric_hot_top_22kw_idle', 'Hot top at idle', {
    materials: [PACKS.a36], nativeReason: plateSolve,
    summary: 'Track the hot plate surface as it transfers heat to the canopy air.',
  }),
  kitchen(coldRoom, 'fpt2013_tomato_sauce_3in_walkin_freezer', 'Pan in a walk-in freezer', {
    materials: [PACKS.water], nativeReason: plateSolve,
    summary: 'Initial 1,600 s of cooling for a 3-inch pan. The centre probe uses a water model. No freezing or food safety prediction.',
  }),
  kitchen(coldRoom, 'fpt2013_tomato_sauce_3in_walkin_refrigerator', 'Pan in a walk-in refrigerator', {
    materials: [PACKS.water], nativeReason: plateSolve,
    summary: 'Initial 3,000 s of cooling for a 3-inch pan using water. A debug solve can exceed the time budget. No food safety prediction.',
  }),
]);

const byId = new Map(ASSEMBLY_GALLERY.map(entry => [entry.id, entry]));

export function galleryEntry(id) {
  return typeof id === 'string' && byId.has(id) ? byId.get(id) : null;
}

// The marker selects a single local reference to fetch. Only the complete
// study can select its preset. Names and paths in the upload are never used.
export const COOLING_STUDIES = Object.freeze({
  'pulse-amplitude': ':target power-schedule-scale',
  'pulse-peak': ':target fan-speed-ratio',
  'pulse-design': ':control (power-schedule-scale',
  'fan-case-design': ':control (fan-speed-ratio',
  'power-design': ':control (regional-power',
});

// These declarations also need the gray-surface material pack. Vary the
// boundary law, keeping the sink and the fixed-convection cases at 293.15 K.
export const RADIATING_PLATES = Object.freeze({
  'cooling-radiation':'Steady 5 W. Fixed convection at 10 W/(m²·K).',
  'cooling-radiation-only':'Steady 5 W. No convection.',
  'cooling-natural-radiation':'Steady 5 W. Natural convection, adaptive mesh comparison.',
  'cooling-radiative-pulse':'20 W for 0.25 s, then off. Fixed convection at 10 W/(m²·K). Synthetic storage.',
  'cooling-passive-pulse':'20 W for 0.25 s, then off. Natural convection. Synthetic storage.',
});

// An fsim-project is a complete solver input. Recover only the controls we
// can reproduce from a tracked template, never an uploaded path or program.
export const COOLING_PROJECTS = Object.freeze({
  'cooling-reference':'solve-reference',
  'cooling-transient':'cooling-transient-reference',
  'cooling-pulsed':'cooling-pulsed-reference',
  ...Object.fromEntries(Object.keys(RADIATING_PLATES).map(id => [id,id+'-reference'])),
  'heatsink-natural':'heatsink-natural',
  'heatsink-fan':'heatsink-fan-reference',
  'heatsink-fan-chip':'heatsink-fan-chip',
  'heatsink-fan-pulse':'heatsink-fan-pulse-reference',
  'heatsink-fan-enthalpy':'heatsink-fan-enthalpy-reference',
});

function placeHeat(source, placement) {
  // Both footprints follow existing facet edges. Keep the same triangulation
  // for the volumetric control so subtracting nodal temperatures is meaningful.
  const box = '(box :min (vec3 0.03 0.02 -1e-6) :max (vec3 0.05 0.04 1e-6) :tolerance 1e-6)';
  const power = '(dissipation :region "chip" :watts 3.0kg·m^2·s^-3 :duty 1.0)';
  if (!source.includes(box) || !source.includes(power) ||
      source.split('(box ').length !== 2 || source.split('(dissipation ').length !== 2)
    throw new Error('Review the changed footprint and heat source before comparing placements.');
  if (placement === 'distributed') return source.replace(power, power.replace('"chip"','"metal"'));
  if (placement === 'edge')
    return source.replace(box,'(box :min (vec3 0.03 0.0 -1e-6) :max (vec3 0.05 0.02 1e-6) :tolerance 1e-6)');
  return source;
}

// The union of the fan sizing cases and the declared probability study
// bounds this editor. Both use the same steady, uniformly heated body.
export function steadyFanInputs({heatW = 3, inletK = 293.15, projectVersion = 9}) {
  if (!Number.isFinite(heatW) || heatW < 2 || heatW > 3.5 ||
      !Number.isFinite(inletK) || inletK < 293.15 || inletK > 313.15)
    throw new Error('Enter 2–3.5 W of heat and an inlet temperature of 293.15–313.15 K.');
  if (projectVersion !== 9 && projectVersion !== 18 && projectVersion !== 19)
    throw new Error('Expected the tracked cooling project or its native sizing export.');
  return {heatW, inletK, projectVersion};
}

const decimal = n => Number.isInteger(n) ? n.toFixed(1) : String(n);

// Both the companion and the viewer name a solve from the admitted controls.
// Preserve existing download names at the reference operating point.
export function coolingProjectName(input) {
  const {id, placement, reservoirK, speedPercent, trialRun, fidelity} = input;
  let name = id;
  if (placement) name += '-' + placement;
  if (reservoirK != null && reservoirK !== 293.15) name += '-' + reservoirK + 'K';
  if (speedPercent != null) name += '-' + speedPercent + 'pct';
  if (id === 'heatsink-fan') {
    const {heatW,inletK} = steadyFanInputs(input);
    if (heatW !== 3 || inletK !== 293.15) name += '-' + heatW + 'W-' + inletK + 'K';
  }
  if (trialRun) name += '-trial-' + trialRun.slice(0,8);
  if (fidelity === 'adaptive') name += '-adaptive';
  return name + '.fsim';
}

export function coolingProjectSource(source, controls) {
  const {id, speedPercent, placement, fidelity, reservoirK} = controls;
  if (id === 'heatsink-fan') {
    const {heatW, inletK, projectVersion} = steadyFanInputs(controls);
    const load = '(dissipation :region "metal" :watts 3.0kg·m^2·s^-3 :duty 1.0)';
    const air = ':inlet-temperature 293.15K';
    if (!source.startsWith('(fsim-project :version 9 ') || !source.includes('(versions :schema 9 ') ||
        source.split('(dissipation ').length !== 2 || !source.includes(load) ||
        source.split(':inlet-temperature ').length !== 2 || !source.includes(air))
      throw new Error('Review the changed steady heatsink project before editing its operating point.');
    source = source.replace(load,load.replace('3.0kg', decimal(heatW)+'kg'))
      .replace(air,':inlet-temperature '+decimal(inletK)+'K');
    // The native sizing export serializes this same model at its own schema:
    // 18 before tube banks entered the project format, 19 since.
    if (projectVersion !== 9)
      source = source.replace('(fsim-project :version 9 ', `(fsim-project :version ${projectVersion} `)
        .replace('(versions :schema 9 ', `(versions :schema ${projectVersion} `);
  }
  if (reservoirK != null) {
    const boundary = ':reservoir-temperature 293.15K';
    if (!Number.isFinite(reservoirK) || reservoirK < 270 || reservoirK > 350 ||
        Math.round(reservoirK*100)/100 !== reservoirK || source.split(boundary).length !== 2)
      throw new Error('Expected one radiation reservoir from 270 to 350 K with at most two decimal places.');
    source = source.replace(boundary,':reservoir-temperature '+decimal(reservoirK)+'K');
  }
  if (speedPercent != null) {
    const bank = ':speed-ratio 0.7 :speed-domain-lo 0.5 :speed-domain-hi 2.0';
    if (source.split(':speed-ratio').length !== 2 || !source.includes(bank))
      throw new Error('The tracked fan bank has changed. Review its speed range before running.');
    // Canonical .fsim scalars keep a decimal point even at 1.0 and 2.0.
    source = source.replace(bank, bank.replace('0.7', decimal(speedPercent / 100)));
  }
  if (placement) source = placeHeat(source,placement);
  if (fidelity === 'adaptive') {
    const solver = '(solver :fidelity "auto"';
    if (source.split(':fidelity').length !== 2 || !source.includes(solver))
      throw new Error('Review the changed heatsink solver before requesting refinement.');
    source = source.replace(solver, '(solver :fidelity "adaptive"');
  }
  return source;
}

async function openCoolingProject(source, origin) {
  const name = source.match(/^\(fsim-project :version \d+ \(metadata :name "([^"]+)"/)?.[1];
  const id = Object.keys(COOLING_PROJECTS).find(key => COOLING_PROJECTS[key] === name);
  if (!id) throw new Error('Open a tracked cooling project. Use the CLI for other projects.');
  const response = await fetch(origin + '/runtime/project/' + id);
  if (!response.ok) throw new Error('The tracked cooling project is unavailable.');
  const original = await response.text();
  const controls = {id};
  if (Object.hasOwn(RADIATING_PLATES,id))
    controls.reservoirK = Number(source.match(/:reservoir-temperature ([\d.]+)K/)?.[1]);
  if (id.startsWith('heatsink-fan')) {
    const speed = Number(source.match(/:speed-ratio ([\d.]+) /)?.[1]);
    if (!(speed >= 0.5 && speed <= 2)) throw new Error('Expected a cooling fan speed from 50% to 200%.');
    controls.speedPercent = Math.round(speed * 100);
  }
  if (id === 'heatsink-fan' || id === 'heatsink-natural')
    controls.fidelity = source.includes('(solver :fidelity "adaptive"') ? 'adaptive' : 'auto';
  if (id === 'heatsink-fan') {
    controls.heatW = Number(source.match(/\(dissipation :region "metal" :watts ([\d.]+)kg/)?.[1]);
    controls.inletK = Number(source.match(/:inlet-temperature ([\d.]+)K/)?.[1]);
    controls.projectVersion = Number(source.match(/^\(fsim-project :version (\d+) /)?.[1]);
  }
  // Candidate values are hints only. A rounded speed or edited box cannot
  // silently change the run because the reconstructed project must match.
  const placements = id === 'heatsink-fan-chip' ? ['center','edge','distributed'] : [null];
  for (const placement of placements) {
    if (placement) controls.placement = placement;
    if (coolingProjectSource(original,controls) === source) return {coolingProject:controls};
  }
  throw new Error('These inputs differ from the available cooling controls. Use the CLI for a custom or sizing-selected project.');
}

// Keep the original physical model, sampling law, seed and time limit.
// A four-row design is fixed before the first solve. A truncated 64-solve
// study cannot be reinterpreted as a completed shorter experiment.
export function plateSensitivityStudy(original) {
  const body=original.slice(original.indexOf('(fsim-uncertainty-study'));
  if (!body.startsWith('(fsim-uncertainty-study') || !body.includes(':method sobol-sensitivity') ||
      !body.includes(':samples 64\n') || !body.includes(':wall-time 120s') ||
      !body.includes(':low 4W :high 6W') || !body.includes(':low 294K :high 300K'))
    throw new Error('Review the changed plate sensitivity study before running it.');
  return '; Observatory · four rows of four solves. Run beside cooling-reference.fsim.\n'+
    body.replace(':samples 64\n',':samples 16\n');
}

export function quickHeatsinkStudy(original, probability) {
  if (!original.includes(':samples 32') || !original.includes(':wall-time 600s') ||
      !original.includes(':required-probability 0.8'))
    throw new Error('Review the changed heatsink sampling policy before running.');
  return original.replace(':samples 32', ':samples 8').replace(':wall-time 600s', ':wall-time 50s')
    .replace(':required-probability 0.8', ':required-probability ' + probability);
}

// A download may have been renamed. The declaration chooses a known pack
// set, never a path. Full syntax and physical validation belong to the solver.
export async function readAssemblyFile(file, origin = '') {
  if (file.size > ASSEMBLY_LIMITS.bytes)
    throw new Error(`Assembly source exceeds the ${ASSEMBLY_LIMITS.bytes / 1024} KiB limit.`);
  const bytes = await file.arrayBuffer();
  let source;
  try { source = new TextDecoder('utf-8', {fatal:true}).decode(bytes); }
  catch { throw new Error('Assembly source must be valid UTF-8.'); }
  const header = source.replace(/^[ \t]*;[^\r\n]*/gm, '').trimStart();
  if (header.startsWith('(fsim-project ')) return openCoolingProject(source,origin);
  if (header.startsWith('(fsim-native-design-study') || header.startsWith('(fsim-uncertainty-study')) {
    if(header.includes(':method sobol-sensitivity')){
      const res=await fetch(origin+'/runtime/study/cooling-sensitivity');
      if(!res.ok || source!==plateSensitivityStudy(await res.text()))
        throw new Error('Reopen the 16-solve Observatory study here. Run other designs in the CLI and open their result JSON.');
      return {coolingPreset:'cooling-sensitivity'};
    }
    const preset = Object.keys(COOLING_STUDIES).find(id => header.includes(COOLING_STUDIES[id]));
    if (preset) {
      const adjoint = ['pulse-peak','pulse-amplitude'].includes(preset) && header.includes(':mean-control');
      const res = await fetch(origin + '/runtime/study/' + preset + (adjoint ? '-adjoint' : ''));
      if (!res.ok || source !== await res.text())
        throw new Error('This file must match the original cooling study. Open the unedited .fsim to restore its preset.');
      return {coolingPreset:preset,...(adjoint ? {adjoint:true} : {})};
    }
    if (header.startsWith('(fsim-native-design-study')) throw new Error('Open a tracked cooling sizing study.');
    const res = await fetch(origin + '/runtime/study/heatsink-compliance');
    if (!res.ok) throw new Error('The tracked heatsink study is unavailable.');
    const original = await res.text();
    if (source === original) return {coolingTarget:80,limit:32};
    for (const coolingTarget of [50, 80])
      if (source === quickHeatsinkStudy(original, coolingTarget / 100)) return {coolingTarget};
    throw new Error('Open an unedited heatsink study with a 50% or 80% target.');
  }
  const studyName = header.match(/^\(\s*assembly-study\s+"([^"\r\n]+)"/)?.[1];
  if (studyName) {
    const match = galleryStudy(studyName) ?? [...GEOMETRY_STUDIES].find(([, study]) => study.name === studyName)
      ?? (studyName === finSpacing.name && [finSpacing.model, finSpacing]);
    if (!match) throw new Error('Open a downloaded gallery design or uncertainty study.');
    const [id, study] = match;
    const res = await fetch(origin + '/runtime/study/' + (study.limit != null ? id : study.name));
    if (!res.ok) throw new Error('The tracked study is unavailable.');
    // A saved study is a preset selection, never executable input. Reconstruct
    // the entire download to check the model, inputs, packs, seed and budget.
    const original = await res.text(), draft = readAssemblyRequest({id, analysis:study.analysis});
    if (study === finSpacing) {
      for (const [studyObjective, preset] of FIN_STUDIES)
        if (galleryStudySource(original, preset) === source) return {...draft, studyObjective};
      throw new Error('This study differs from both tracked fin objectives.');
    }
    const design = study.target != null;
    const quantity = source.match(design ? /:sense target :target ([^\s()]+)/ : /:limit ([^\s()]+)/)?.[1];
    const value = Number(quantity?.slice(0, -study.unit.length));
    if (!(value > 0) || !Number.isFinite(value) || galleryStudySource(original, study, value) !== source)
      throw new Error(`This study differs from the gallery download. Only a positive ${design ? 'target' : 'upper limit'} can change.`);
    return design ? {...draft, studyTarget:value} : {...draft, studyLimit:value};
  }
  const id = header.match(/^\(\s*assembly\s+"([^"\r\n]+)"/)?.[1];
  if (!galleryEntry(id))
    throw new Error('Use a gallery assembly ID in the opening (assembly "…") declaration to select its pinned card packs.');
  return readAssemblyRequest({id, source});
}

// Rust decides which sources are live. Locate just their constant SI histories
// in the gallery spelling. Skip comments and quoted text, and leave unfamiliar
// or ambiguous declarations to the full editor.
export function sourceInputs(source, descriptors) {
  const declarations = new Map();
  const tokens = /;[^\r\n]*|"(?:\\.|[^"\\])*"|\(\s*source\s+"([^"\\]+)"\s+:part\s+"([^"\\]+)"\s+:port\s+"([^"\\]+)"\s+:history\s+(\(\s*constant\s+([^\s()]+)\s*\))\s*\)/gd;
  for (const match of source.matchAll(tokens)) {
    const name = match[1];
    if (name) declarations.set(name, declarations.has(name) ? null : match);
  }
  const controls = [];
  for (const {name, target, port, width, unit, default_value} of descriptors) {
    const decl = declarations.get(name);
    if (!decl || decl[2] !== target || decl[3] !== port || width !== 1 || !unit) continue;
    const before = decl[5];
    if (!before.endsWith(unit) || Number(before.slice(0, -unit.length)) !== default_value) continue;
    const [start, end] = decl.indices[4];
    controls.push({name, target, unit, value:default_value, before, start, end});
  }
  return controls;
}

// The current run is always the first point. Leave space for it in the
// eight-run library and bound work before starting the first solver.
export function trialValues(text, original) {
  const fields = text.split(',').map(s => s.trim());
  if (fields.length > 5 || fields.some(s => !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(s) || !Number.isFinite(Number(s))))
    throw new Error('Enter one to five finite numbers separated by commas.');
  const values = fields.map(Number);
  if (new Set([original, ...values]).size !== values.length + 1)
    throw new Error('Use distinct values. The original value is already included.');
  return values;
}

// The existing assembly studies bind their variables and packs to these exact gallery models.
export const UNCERTAINTY_STUDIES = new Map([
  ['gas_piston', {name:'gas_piston_temperature_uq', analysis:'transient', probe:'gas_temp',
    unit:'K', limit:310, title:'Gas temperature at 20 ms',
    inputs:'Uniform external force tolerance of ±60 N. Gas mass and material properties stay fixed.'}],
  ['srm1453_slab', {name:'srm1453_slab_uq', analysis:'stationary', probe:'slab_heat_rate',
    unit:'W', limit:3.35, title:'Steady heat flow',
    inputs:'The original board is 13.43 mm thick. Sampling varies thickness by ±0.25 mm, both face temperatures by ±0.05 K and conductivity according to the card.'}],
]);

export function galleryStudy(name) {
  return [...UNCERTAINTY_STUDIES].find(([, study]) => study.name === name);
}

const finSpacing = {
  model:'pires_fonseca_laminar_fin_cht', name:'heatsink_fin_spacing_study', analysis:'transient',
  stat:'final', owner:'channel_half_width', field:'constant', variable:'source',
  lower:0.0007, upper:0.0011, evaluations:10, solver:'fs-dfo-nelder-mead',
  part:'(source "channel_half_width" :part "fin_channel" :port "channel-half-width" :history (constant 0.00093m))',
  initial:'0.00093m',
};
export const FIN_STUDIES = new Map([
  ['fin_peak_temp', {...finSpacing, probe:'fin_peak_temp', sense:'minimize', unit:'K', title:'Minimize hottest cell temperature'}],
  ['base_power', {...finSpacing, probe:'base_power', sense:'maximize', unit:'W', title:'Maximize heat drawn from the base'}],
]);

export const GEOMETRY_STUDIES = new Map([
  ['forced_oscillator', {name:'spring_two_loads', analysis:'transient', probe:'mass_pos',
    title:'Spring stiffness', objective:'Position at 50 ms', stat:'final', unit:'m', target:0.005,
    variable:'joint', owner:'spring_damper', field:'stiffness', lower:100, upper:12000,
    loads:{light:10, heavy:25}, evaluations:16, solver:'fs-uq-lhs-doe'}],
  ['balance_hairspring', {name:'hairspring_rate_study', analysis:'transient', probe:'turn',
    title:'Blade thickness', objective:'Balance frequency', stat:'beat-frequency', unit:'Hz', target:'4.0',
    owner:'hairspring', field:'blade-thickness', lower:0.00004, upper:0.000065, evaluations:24, solver:'fs-dfo-nelder-mead',
    part:':blade-thickness 0.00005m', initial:'0.00005m'}],
  ['srm1453_slab', {name:'srm1453_slab_adjoint', analysis:'stationary', probe:'slab_heat_rate',
    title:'Slab thickness', objective:'Steady heat flow', stat:'final', unit:'W', target:3.16,
    owner:'slab', field:'lx', lower:0.01286, upper:0.01388, evaluations:40, solver:'adjoint-projected-al',
    part:'(part "slab" :kind solid :geometry (box 0.01343m 0.25m 0.25m)', initial:'0.01343m'}],
  ['gas_piston', {name:'gas_cavity_modal_tuning', analysis:'modal', probe:'modal.frequency_hz',
    title:'Cavity height', objective:'Maximum modal frequency', stat:'peak', unit:'Hz', target:13.5,
    owner:'gas', field:'height', lower:0.12, upper:0.30, evaluations:20, solver:'fs-dfo-nelder-mead',
    part:'(part "gas" :kind cavity :geometry (cylinder 0.15m 0.20m)', initial:'0.20m'}],
]);

export function galleryStudySource(original, study, value) {
  if (study.name === finSpacing.name) {
    const clause = '(objective :probe "fin_peak_temp" :stat final :sense minimize)';
    if (original.split(clause).length !== 2) throw new Error('The tracked fin objective has changed.');
    return original.replace(clause, `(objective :probe "${study.probe}" :stat final :sense ${study.sense})`);
  }
  const prefix = study.target != null ? ':sense target :target ' : ':limit ';
  const clause = prefix + (study.target ?? study.limit) + study.unit;
  if (original.split(clause).length !== 2) throw new Error('The tracked study objective or limit has changed.');
  return original.replace(clause, prefix + value + study.unit);
}

// The native beat-frequency objective counts half cycles between bracketed
// crossings. An exact zero plateau contributes once, only across a sign change.
export function balanceFrequency(angle, clock, ledger) {
  const {dt, steps, stride} = clock;
  if (angle.unit !== 'rad' || angle.kind !== 'field-quantity' || stride !== 1
      || ledger?.steps !== steps || ledger.duration_s !== steps * dt || angle.values.length !== steps + 1)
    throw new Error('Expected a complete angle trace at every time step of the balance replay.');
  const crossings = [];
  let previous;
  for (const [i, value] of angle.values.entries()) {
    if (value === 0) continue;
    if (previous !== undefined && (angle.values[previous] < 0) !== (value < 0)) {
      const left = Math.abs(angle.values[previous]);
      crossings.push(i === previous + 1 ? previous + left / (left + Math.abs(value)) : (previous + i) / 2);
    }
    previous = i;
  }
  if (crossings.length < 2) throw new Error('Too few balance crossings to measure the rate.');
  return (crossings.length - 1) / (2 * dt * (crossings.at(-1) - crossings[0]));
}

function checkObjectiveGradient(r, probe) {
  if (r.solver_used !== 'adjoint-projected-al') return;
  const check = r.probe_gradient_verifications?.find(p => p.role === 'objective');
  if (!r.gradient_verification?.pass || check?.probe !== probe || check.stat !== 'final' || !check.verification?.pass)
    throw new Error('The study lacks a verified gradient for the selected final probe.');
}

// Rebuild the accepted incumbent from the tracked part, even when the solver
// exhausted its evaluations away from the best point.
export function selectedGeometry(original, report, study, target) {
  const result = JSON.parse(report), r = result?.receipt;
  const v = r?.variables?.[0], best = r?.best_design, x = best?.x?.[0];
  if (result?.command !== 'study' || result.status !== 'ok' || result.study_status !== 'completed'
      || result.driver !== 'assembly-study-v1' || r?.schema !== 'frankensim.cli.study-run-receipt.v1'
      || r.driver !== result.driver || r.authority !== 'Estimated' || r.status !== 'completed'
      || r.kind !== 'design' || r.name !== study.name || r.analysis !== study.analysis
      || r.solver_used !== study.solver || !r.stop_reason || !Number.isSafeInteger(r.evaluations_used)
      || r.evaluations_used < 1 || r.evaluations_used > study.evaluations
      || r.objective_sense !== (study.sense ?? 'target') || r.objective_target !== target
      || r.variables?.length !== 1 || v?.kind !== (study.variable ?? 'geometry') || v.owner !== study.owner || v.field !== study.field
      || v.lower !== study.lower || v.upper !== study.upper || !Number.isFinite(x) || x < v.lower || x > v.upper
      || best.x.length !== 1 || x !== v.selected || best.feasible !== true
      || best.objective_unit !== study.unit || !Number.isFinite(best.raw_objective_qoi)
      || r.optimum_budget_target !== 'accepted-incumbent' || r.optimum_budget_design_x?.[0] !== x)
    throw new Error('No matching feasible geometry for this target and assembly.');
  checkObjectiveGradient(r, study.probe);
  if (study.loads) {
    const rows = designRanking(r);
    if (rows.length !== 8 || r.evaluations_used !== 16 || r.stop_reason !== 'doe-sweep-complete'
        || best.scenario_results?.length !== 2
        || Object.keys(study.loads).some(name => !best.scenario_results.some(s => s.name === name
          && s.feasible && Number.isFinite(s.raw_objective_qoi) && s.steps === 50))
        || !rows.every(row => Object.hasOwn(study.loads, row.worst_scenario))
        || !best.scenario_results.some(s => s.name === best.worst_scenario && s.raw_objective_qoi === best.raw_objective_qoi)
        || r.constraints?.length !== 1 || r.constraints[0].probe !== 'mass_vel' || r.constraints[0].unit !== 'm/s'
        || r.constraints[0].stat !== 'max' || r.constraints[0].relation !== 'at-most' || r.constraints[0].limit !== 0.4)
      throw new Error('Expected eight springs at both loads with a peak velocity limit.');
    return springTrial(original, x, best.worst_scenario);
  }
  return resizedPart(original, study, x);
}

// Keep the CLI's feasible-first order. Each row reports the worst objective
// value, which can come from a different case than a violated constraint.
export function designRanking(r) {
  const rows = r.doe_ranking, best = r.best_design;
  if (rows == null) return [];
  const same = (a,b) => a.length === b.length && a.every((x,i) => x === b[i]);
  if (r.solver_used !== 'fs-uq-lhs-doe' || !Array.isArray(rows) || !rows.length
      || rows.length !== r.iterations_completed || new Set(rows.map(p => p?.iter)).size !== rows.length
      || rows.some((p,i) => {
        const prev = rows[i - 1];
        return p?.rank !== i + 1 || !Number.isSafeInteger(p.iter) || p.iter < 1 || p.iter > rows.length
          || ![p.raw_objective_qoi, p.scalar_objective, p.max_violation].every(Number.isFinite)
          || p.max_violation < 0 || p.feasible !== (p.max_violation === 0)
          || !Array.isArray(p.x) || p.x.length !== r.variables.length
          || p.x.some((v,j) => !Number.isFinite(v) || v < r.variables[j].lower || v > r.variables[j].upper)
          || !Array.isArray(p.discrete) || p.discrete.length !== r.card_variables.length
          || p.discrete.some(n => !Number.isSafeInteger(n) || n < 0)
          || (best.scenario_results ? !best.scenario_results.some(s => s.name === p.worst_scenario) : p.worst_scenario != null)
          || (prev && (prev.max_violation > p.max_violation
            || (prev.max_violation === p.max_violation && prev.scalar_objective > p.scalar_objective)));
      })
      || !same(rows[0].x, best.x) || !same(rows[0].discrete, best.discrete)
      || ['raw_objective_qoi','scalar_objective','max_violation','worst_scenario'].some(k => rows[0][k] !== best[k]))
    throw new Error('The design ranking disagrees with its sampled points or selected design.');
  return rows;
}

export function springTrial(original, stiffness, scenario) {
  const study = GEOMETRY_STUDIES.get('forced_oscillator');
  const spring = ':stiffness 200N/m', force = ':history (constant 10N)';
  if (!Object.hasOwn(study.loads, scenario) || !Number.isFinite(stiffness)
      || stiffness < study.lower || stiffness > study.upper
      || original.split(spring).length !== 2 || original.split(force).length !== 2)
    throw new Error('Choose a sampled spring and a load on the original oscillator.');
  return original.replace(spring, ':stiffness ' + stiffness + 'N/m')
    .replace(force, ':history (constant ' + study.loads[scenario] + 'N)');
}

function resizedPart(original, study, x) {
  if (original.split(study.part).length !== 2) throw new Error('The tracked geometry has changed.');
  return original.replace(study.part, study.part.replace(study.initial, x + 'm'));
}

const slabRange = GEOMETRY_STUDIES.get('srm1453_slab'), halfWidth = 0.00025;
export const SELECTED_SLAB_UQ = {...UNCERTAINTY_STUDIES.get('srm1453_slab'), name:'srm1453_slab_selected_uq'};

// Match the full production-run range check in fs-cli/assembly_run/budget.rs.
// Clipping the distribution at either end would change the probability.
export function coveredSlab(x) {
  return Number.isFinite(x) && x - halfWidth >= slabRange.lower && x + halfWidth <= slabRange.upper;
}

export function slabComparison(assembly, study, x) {
  if (!coveredSlab(x)) throw new Error('Slab tolerance leaves the SRM 1453 thickness range.');
  const clause = ':initial 0.01343m :bounds (0.01318m 0.01368m)';
  if (study.split(clause).length !== 2 || study.split('../assemblies/srm1453_slab.fsim').length !== 2)
    throw new Error('The tracked slab study has changed.');
  return {
    assembly:resizedPart(assembly, slabRange, x),
    study:study.replace('"srm1453_slab_uq"', '"' + SELECTED_SLAB_UQ.name + '"')
      .replace('../assemblies/srm1453_slab.fsim', '../assemblies/selected.fsim')
      .replace(clause, `:initial ${x}m :bounds (${x-halfWidth}m ${x+halfWidth}m)`),
  };
}

export function readGalleryUncertainty(report, study, limit) {
  const result = typeof report === 'string' ? JSON.parse(report) : report, r = result?.receipt;
  const sampled = study.analysis === 'stationary';
  if (result?.command !== 'study' || result.status !== 'ok' || result.study_status !== 'completed'
      || result.driver !== 'assembly-study-v1' || r?.schema !== 'frankensim.cli.study-run-receipt.v1'
      || r.driver !== result.driver || r.authority !== 'Estimated' || r.status !== 'completed'
      || r.kind !== 'uncertainty' || r.name !== study.name || r.analysis !== study.analysis
      || r.probe !== study.probe || r.stat !== 'final' || r.unit !== study.unit
      || !Number.isFinite(limit) || limit <= 0 || r.requirement_limit !== limit
      || r.requirement_relation !== 'at-most' || r.requirement_unit !== study.unit
      || r.propagate_cards !== sampled || !Number.isSafeInteger(r.evaluations_used)
      || r.evaluations_used < 1 || r.evaluations_used > (sampled ? 128 : 8)
      || ![r.mean, r.std_dev, r.q05, r.q50, r.q95, r.compliance_prob].every(Number.isFinite)
      || r.q05 > r.q50 || r.q50 > r.q95 || r.std_dev < 0 || r.compliance_prob < 0 || r.compliance_prob > 1)
    throw new Error('Incomplete uncertainty result or wrong model, probe, units or limit.');
  if (sampled) {
    const cs = r.anytime_cs;
    if (r.method !== 'anytime-pass-prob' || r.compliance_prob_model !== 'anytime-valid-cs'
        || r.stop_reason !== 'anytime-converged' || cs?.converged !== true || r.alpha !== 0.05
        || !Number.isSafeInteger(cs.n) || cs.n < 1 || cs.n !== r.samples_completed
        || cs.n > r.samples_planned || r.samples_planned !== 128 || cs.mean !== r.compliance_prob
        || Math.abs(cs.n * cs.mean - Math.round(cs.n * cs.mean)) > Number.EPSILON * cs.n
        || r.half_width !== 0.15 || cs.hi - cs.lo > 2 * r.half_width
        || !Number.isFinite(cs.lo) || !Number.isFinite(cs.hi) || cs.lo < 0 || cs.lo > cs.mean || cs.hi < cs.mean || cs.hi > 1)
      throw new Error('Missing or inconsistent heat-flow confidence sequence.');
  } else if (r.method !== 'tangent' || r.compliance_prob_model !== 'linearized-uniform-tangent'
      || r.stop_reason !== 'tangent-complete' || r.tangent_verification?.pass !== true
      || r.anytime_cs !== null || !Number.isFinite(r.nominal_value)) {
    throw new Error('Missing verified temperature tangent.');
  }
  return r;
}

// The CLI can stop away from its best point. Only replay the chosen design,
// never the last iterate or a partial checkpoint.
export function readSourceDesign(report, design) {
  const result = JSON.parse(report), r = result?.receipt;
  if (result?.command !== 'study' || result.status !== 'ok' || result.study_status !== 'completed'
      || result.driver !== 'assembly-study-v1' || r?.schema !== 'frankensim.cli.study-run-receipt.v1'
      || r.status !== 'completed' || r.kind !== 'design' || r.analysis !== 'transient'
      || r.authority !== 'Estimated' || !r.solver_used || !r.stop_reason
      || !Number.isSafeInteger(r.evaluations_used) || r.evaluations_used < 1 || r.evaluations_used > 60)
    throw new Error('The native study did not return a completed transient design.');
  checkObjectiveGradient(r, design.probe);
  const v = r.variables?.[0], best = r.best_design, x = best?.x?.[0];
  if (r.variables?.length !== 1 || v?.kind !== 'source' || v.owner !== design.input || v.field !== 'constant'
      || v.lower !== design.lower || v.upper !== design.upper || !Number.isFinite(x)
      || best.x.length !== 1 || x !== v.selected || x < v.lower || x > v.upper
      || r.objective_sense !== 'target' || r.objective_target !== design.target
      || best.objective_unit !== design.unit || !Number.isFinite(best.raw_objective_qoi))
    throw new Error('The selected point does not match the requested source, range and objective.');
  const c = r.constraints?.[0], capped = design.capProbe != null;
  if (!Array.isArray(r.constraints) || r.constraints.length !== (capped ? 1 : 0)
      || (capped && (c?.probe !== design.capProbe || c.stat !== 'final' || c.relation !== 'at-most'
        || c.limit !== design.cap || c.unit !== design.capUnit || !Number.isFinite(c.value)
        || c.value !== best.constraint_values?.[0] || c.nominal_compliant !== (c.value <= c.limit)
        || !['pass','fail','indeterminate','unassessed'].includes(c.robust_status))))
    throw new Error('The study did not assess the requested final limit.');
  return r;
}

export function changeInput(source, input, time, value) {
  if (!Number.isFinite(value) || !Number.isFinite(time) || time < 0)
    throw new Error('Enter a finite input and select a nonnegative time.');
  if (value === input.value) throw new Error('Enter a different input value.');
  const after = String(value) + input.unit;
  const history = time === 0 ? '(constant ' + after + ')'
    : '(step :t ' + time + 's :before ' + input.before + ' :after ' + after + ')';
  return source.slice(0, input.start) + history + source.slice(input.end);
}

// Edit only a direct child of a solved assembly. Mask comments and strings
// without moving offsets into the original source, including its line endings.
export function changePrecision(source, mode) {
  if (!BLOCK_PRECISIONS.includes(mode)) throw new Error('Unsupported block precision.');
  const masked = source.replace(/;[^\r\n]*|"(?:\\.|[^"\\])*"/g, s => ' '.repeat(s.length));
  let depth = 0, start, versionEnd, range;
  for (const {0:paren, index} of masked.matchAll(/[()]/g)) {
    if (paren === '(') {
      if (++depth === 2) start = index;
    } else if (depth-- === 2) {
      const clause = masked.slice(start, index + 1);
      if (/^\(\s*version\s+1\s*\)$/.test(clause)) versionEnd = index + 1;
      if (!/^\(\s*precision\b/.test(clause)) continue;
      const match = /^\(\s*precision\s+(f64|f32|mixed)\s*\)$/d.exec(clause);
      if (range || !match) throw new Error('Expected one valid precision clause.');
      range = match.indices[1].map(offset => start + offset);
    }
  }
  if (range) return source.slice(0, range[0]) + mode + source.slice(range[1]);
  if (!versionEnd) throw new Error('Use the editor to add a precision clause to this assembly.');
  return source.slice(0, versionEnd) + ' (precision ' + mode + ')' + source.slice(versionEnd);
}

// Keep the load, mesh, probes and sampling clock identical for a pinned overlay.
export function staticTubes(source) {
  const mode = ':mode (dynamic)';
  if (!source.includes('(assembly "a500_tubes"') || source.split(mode).length!==3)
    throw new Error('Expected the two dynamic cantilevers in the A500 example.');
  return source.replaceAll(mode,':mode (static :load-steps 1)');
}

// The three literature endpoints are separate experiments. Each replacement
// keeps the source's joint conditions together, including P4 packing density.
export function conditionInsulation(source) {
  const edits = [
    ['aging-duration-at-70c 0s', 'aging-duration-at-70c 1814400s'],
    ['immersion-duration 0s freeze-thaw-cycles 0', 'immersion-duration 2419200s freeze-thaw-cycles 300'],
    ['bulk-density 49.7kg/m^3 source-moisture-protocol 0', 'bulk-density 62kg/m^3 source-moisture-protocol 1'],
  ];
  if (!source.startsWith('(assembly "insulation_panels"') || edits.some(([before]) => source.split(before).length !== 2))
    throw new Error('The tracked insulation layout changed. Check the exposure conditions in the source.');
  return edits.reduce((draft, [before, after]) => draft.replace(before, after), source);
}

// Match the fixed-face control in fs-cli/tests/assembly_run.rs. The prescribed
// temperatures stay put. Only the input carrying the boundary uncertainty changes.
export function fixedFaceSlab(source) {
  const faces = ['hot_face', 'cold_face'].map(target =>
    `  (envelope boundary-conditions :target "${target}" :half-width 0.05K :source "declared apparatus tolerance (not measured)")`
  ).join('\n');
  if (!source.startsWith('(assembly "srm1453_slab"') || !source.includes(faces)
      || source.match(/\(envelope boundary-conditions\b/g)?.length !== 2) {
    throw new Error('The tracked slab layout changed. Edit the source manually.');
  }
  return source.replace(faces, '  (envelope boundary-conditions :target "environment.ambient-temp" :half-width 0.05K :source "fixed faces, varying ambient")');
}

// Mirror the two edits in fs-runtime/tests/elevator.rs on the tracked example only.
export function elevatorVariant(source, variant) {
  const drift = new Error('The tracked elevator layout changed. Edit the source manually.');
  const unique = clause => {
    const at = source.indexOf(clause);
    if (at < 0 || at !== source.lastIndexOf(clause)) throw drift;
    return at;
  };
  const start = unique('  (part "pawl"');
  const end = unique('  (interface "rope" :kind rope :a "pawl"');
  const leaf = ' :stiffness 0.05N*m/rad :rest 0rad';
  const spring = unique(leaf);
  if (spring <= start || spring >= end) throw drift;
  if (variant === 'no-leaf') return source.replace(leaf, '');
  if (variant !== 'no-pawl') throw new Error('Unknown elevator edit.');

  // The two bodies start at the origin. Rotate the tie about the pin into
  // the initially unrotated platform frame so the rope keeps its preload.
  const platform = source.slice(0, unique('  (part "fitting"'));
  const pawl = source.slice(start, unique('  (joint "pin"'));
  const rope = source.slice(end);
  const q = pawl.match(/:position \(0m 0m 0m\) :orientation \((\S+) (\S+) 0 0\)/);
  const tie = rope.match(/:point \(0m (\S+)m (\S+)m\)/);
  if (!platform.includes(':position (0m 0m 0m) :orientation (1 0 0 0)') || !q || !tie) throw drift;
  const turn = 2 * Math.atan2(Number(q[2]), Number(q[1]));
  const y = Number(tie[1]) * Math.cos(turn) - Number(tie[2]) * Math.sin(turn);
  const z = Number(tie[1]) * Math.sin(turn) + Number(tie[2]) * Math.cos(turn);
  if (!Number.isFinite(y) || !Number.isFinite(z)) throw drift;
  return source.slice(0, start) + rope.replace(':a "pawl"', ':a "platform"')
    .replace(tie[0], `:point (0m ${y}m ${z}m)`);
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
