// Editorial links are to actual owners, not claims that a complete instrument
// already composes them. Module availability and instrument validation differ.
export type Family = 'piano' | 'percussion' | 'reeds' | 'brass' | 'jets' | 'bowed' | 'plucked' | 'bars' | 'voice';
export type Study = {
  family: Family; title: string; insight: string; question: string;
  physics: string; coupling: string; geometry: string; source: [string, string];
  modules: { name: string; role: string; path: string; status?: string }[];
  materials: { name: string; property: string; why: string; pack?: string }[];
  build: { title: string; text: string; id: string }[];
};
const pack = (id: string): string => `data/matdb/seed-v1/${id}`;
const spruce = { name: 'Sitka spruce', property: 'Grain frame · stiffness tensor · moisture', why: 'The top is much stiffer along the grain. A scalar “wood stiffness” loses the very directions that shape its modes.', pack: pack('spruce-sitka-fpl-gtr282') };
const wire = { name: 'Music wire', property: 'Elastic moduli · density · section', why: 'Tension sets the main pitch; bending stiffness spreads the upper partials. Core and winding need distinct descriptions.', pack: pack('music-wire-spring-moduli-fuchs-1968') };
const cane = { name: 'Arundo donax cane', property: 'Anisotropy · wet state · thickness map', why: 'A scraped reed is not an isotropic spring. Wetness, fibre direction and local thickness change its compliance and loss.', pack: pack('cane-arundo-reedblank-mdpi-ma18122759') };
const tissue = { name: 'Living tissue', property: 'Layers · prestress · rate dependence', why: 'An indentation stiffness is an apparatus response, not a complete lip law. Layered dynamic properties and playing posture remain acquisition work.', pack: pack('lip-perioral-invivo-mdpi-ma17153654') };
const air = { name: 'The air is a material, too', property: 'Temperature · humidity · CO₂', why: 'The player breathes warm, wet air into the bore. Sound speed and loss vary with the mixture and its position along the instrument.' };
const port = { name: 'fs-ports · fs-phs · fs-couple', role: 'fs-ports supplies typed effort/flow schemas; fs-phs supplies energy-system primitives; fs-couple owns the planned generic graph solver. Existing instrument paths still need consolidation into that graph.', path: 'crates/fs-ports/CONTRACT.md', status: 'Schema and energy core exist · generic graph planned' };
const radiation = { name: 'fs-bem', role: 'Exterior radiation loads the vibrating system and predicts pressure at a declared receiver.', path: 'crates/fs-bem/src/near_field.rs' };
const shells = { name: 'fs-plate + fs-solid', role: 'Orthotropic plates, shell fixtures and solid mechanics are the starting point for bodies, bridges and supports.', path: 'crates/fs-plate/CONTRACT.md' };
const strings = { name: 'grand_piano → fs-string', role: 'Lift the piano’s reciprocal, polarized stiff-string mechanics into an exciter-independent owner.', path: 'crates/fs-couple/examples/grand_piano/linear.rs', status: 'Piano implementation exists · fs-string is planned' };
const ducts = { name: 'fs-duct', role: 'Transfer matrices and viscothermal losses provide existing bore operators; moving DG ducts and nonlinear propagation extend them.', path: 'crates/fs-duct/CONTRACT.md', status: 'Existing TMM · planned DG extensions' };
const flow = { name: 'fs-lbm', role: 'The flow foundation for resolved jets and thin gaps; compressible playing-regime flow and acoustic coupling still need qualification.', path: 'crates/fs-lbm/CONTRACT.md', status: 'Existing foundation · resolved instrument flow planned' };

export function familyFor(id: string): Family {
  if (id === 'piano') return 'piano';
  if (id === 'drums') return 'percussion';
  if (['clarinet', 'saxophone', 'double-reed', 'duduk'].includes(id)) return 'reeds';
  if (['trumpet', 'horn', 'tuba'].includes(id)) return 'brass';
  if (['flute', 'recorder', 'whistle', 'panpipes'].includes(id)) return 'jets';
  if (['violin', 'viola', 'cello', 'bass'].includes(id)) return 'bowed';
  if (['guitar', 'steel-guitar'].includes(id)) return 'plucked';
  if (['bars', 'vibraphone'].includes(id)) return 'bars';
  return 'voice';
}

export const studies: Record<Family, Study> = {
  piano: {
    family: 'piano', title: 'One key. A whole instrument.', insight: 'The bridge is a conversation, not an output cable.', question: 'What happens after the hammer leaves?',
    physics: 'A hammer transfers energy into several stiff strings. Both transverse polarizations and longitudinal motion feed the bridge. The soundboard pushes back, so the strings and board must advance together.',
    coupling: 'Hammer force ↔ string velocity ↔ bridge force ↔ board velocity ↔ air pressure. Each return arrow matters: the load changes the motion that produced it.',
    geometry: 'The board outline and bridge curves reproduce the existing source-derived Model D fixture. The flat crown and parallel ribs remain that fixture’s stated reductions. Sections and string guides are enlarged for display; this is not a complete measured piano or a solver mesh.',
    source: ['Model D source geometry', 'crates/fs-couple/examples/grand_piano/steinway_d.rs'],
    modules: [strings, { name: 'fs-material::WoolFelt', role: 'The shared hysteretic felt law supplies contact forces; measured coupon data and rate dependence must replace authored settings.', path: 'crates/fs-material/CONTRACT.md' }, shells, port, radiation],
    materials: [spruce, wire, { name: 'Hammer felt', property: 'Compression · hysteresis · relaxation', why: 'The force history creates the attack. The plan unifies felt adapters around one law and adds measured rate-dependent material data.' }],
    build: [
      { title: 'Free the string mechanics', text: 'Move the modal core below the coupling host, then lift the existing string physics with byte-identical reference fixtures.', id: 'M1.1-W1c' },
      { title: 'Derive the bridge transfer', text: 'Compute the axial projection from the actual bridge geometry rather than retaining an authored coefficient.', id: 'M1.1-W7' },
      { title: 'Resolve the material cards', text: 'Use query-backed material receipts on the render path, with the state and applicability domain carried into the solve.', id: 'M0.5-W1' },
    ],
  },
  percussion: {
    family: 'percussion', title: 'A strike sets several worlds moving.', insight: 'The head, shell, cavity and contact cannot be tuned in isolation.', question: 'Which part is actually ringing?',
    physics: 'A drum head stretches while it bends. The enclosed air pushes on both heads; snare wires repeatedly touch and leave the surface. A cymbal adds curvature and geometrically nonlinear plate motion.',
    coupling: 'Stick or wire force ↔ surface velocity ↔ cavity pressure and exterior radiation. The same energy must not disappear into two different damping terms.',
    geometry: 'The bronze surface follows the repository’s eight-station estimated splash height profile. This is a surface view; finite wall thickness is not reconstructed here. It is explicitly an estimated reference, not a measured cymbal. The membrane lesson is a separate ideal circular head.',
    source: ['Estimated splash profile', 'crates/fs-couple/examples/percussion/estimated-splash.profile'],
    modules: [{ name: 'fs-vkplate', role: 'The existing drum-kit solver supplies geometrically nonlinear plate and membrane dynamics.', path: 'crates/fs-vkplate/README.md' }, { name: 'fs-contact + fs-dcontact', role: 'Contact potentials exchange work between sticks, wires and surfaces; contact validity and material data stay explicit.', path: 'crates/fs-dcontact/CONTRACT.md' }, port, radiation],
    materials: [{ name: 'Bronze', property: 'Alloy · temper · thickness · loss', why: 'A generic bronze label does not identify a cymbal. The specimen’s alloy, formed shape and material loss have to be acquired together.', pack: pack('phosphor-bronze-c51000-mil-hdbk-698a') }, { name: 'Head and wires', property: 'Areal mass · measured tension · contact', why: 'The plan records the current kit’s recording-tuned tensions and decay as a breach to replace, not a reference-quality material identification.' }],
    build: [
      { title: 'A shared membrane owner', text: 'Consolidate the existing membrane paths into the shell formulation’s zero-bending limit.', id: 'M1.2-W8' },
      { title: 'Count material loss once', text: 'Extend the shared tensor projection and separate intrinsic, contact, support and radiation loss.', id: 'M0.2-W3' },
      { title: 'Preserve the actual surface', text: 'Import the specimen’s source geometry, reference state and material map before simplifying anything.', id: 'M6.3-W1' },
    ],
  },
  reeds: {
    family: 'reeds', title: 'The reed is a moving valve.', insight: 'The returning pressure wave helps decide how the next cycle begins.', question: 'Why does the air column push back?',
    physics: 'Pressure bends a cane blade and changes the channel opening. The flow drives the bore; the returning pressure alters the blade motion. In double reeds, both blades move and can collide.',
    coupling: 'Player airway ↔ reed mechanics and contact ↔ gap flow ↔ bore and tone holes ↔ multi-aperture radiation. The acceptance model must include the actual mouthpiece, wet reed, pads and playing anatomy.',
    geometry: 'This assembly study shows a cylindrical bore and an enlarged reed mechanism. The bore reference is the plan’s 0.57 m × 7.3 mm-radius diagnostic tube. Mouthpiece, keys and reed details are explanatory, not acquired R13, saxophone, oboe or duduk meshes.',
    source: ['Reed / bore diagnostic and limitations', 'COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md'],
    modules: [{ name: 'fs-couple::bernoulli_aperture', role: 'Existing single, paired and modal aperture owners are the starting point; the plan consolidates them into one valve pattern.', path: 'crates/fs-couple/src/bernoulli_aperture.rs' }, ducts, flow, port, radiation],
    materials: [cane, tissue, air],
    build: [
      { title: 'Acquire the whole mouthpiece', text: 'Measure bore, chimneys, undercuts, pads, lay and reed thickness; no attractive exterior mesh can stand in for these.', id: 'M8-W3a' },
      { title: 'Resolve the closing gap', text: 'Replace the singular inviscid closure with a finite-gap, viscous and inertial flow law, then qualify resolved channel flow.', id: 'M3.1-W3' },
      { title: 'Win the passive test first', text: 'Predict the same specimen’s complex input impedance before judging its played notes.', id: 'X-Cl-R0' },
    ],
  },
  brass: {
    family: 'brass', title: 'The player supplies the valve.', insight: 'The lips are active tissue. The bell is a load.', question: 'Where does “brassy” come from?',
    physics: 'Lip motion modulates the channel into the mouthpiece. At high amplitude, pressure waves steepen in the bore. The bell, bends, valves and—in the horn—the hand all change the feedback.',
    coupling: 'Active lips and rim contact ↔ airflow ↔ nonlinear bore propagation ↔ vibrating bell wall and radiating exterior. A brightness knob cannot replace that chain.',
    geometry: 'A cutaway assembly schematic shows the lip–mouthpiece–bore–bell chain. It is not a Bach 180S37 scan. The separate ideal tube experiment below isolates a boundary-condition lesson, not brass pitch prediction.',
    source: ['Brass composition and acquisition plan', 'COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md'],
    modules: [{ name: 'fs-solid + fs-material', role: 'Existing solid and hyperelastic foundations must be extended to layered, nearly incompressible active lip tissue.', path: 'crates/fs-solid/CONTRACT.md', status: 'Existing foundations · lip continuum planned' }, ducts, { name: 'fs-couple::brass_loop', role: 'Current reduced lip-loop mechanics are a starting fixture, not the final active continuum.', path: 'crates/fs-couple/src/brass_loop.rs' }, port, radiation],
    materials: [tissue, { name: 'Brass wall', property: 'Alloy · temper · formed wall thickness', why: 'Wall vibration and bell geometry enter together. The seed database has brass data; it does not identify the chosen instrument’s temper or wall map.', pack: pack('brass-cartridge-c26000-mil-hdbk-698a') }, air],
    build: [
      { title: 'Acquire a declared instrument', text: 'For the Bach 180S37: cup, throat, backbore, valves, bends, bell flare and wall—not just its exterior.', id: 'M8-W3b' },
      { title: 'Compute lip contact', text: 'Extend the unified valve pattern to lip collision, mouthpiece-rim contact and independently specified active prestress.', id: 'M3.1-W2' },
      { title: 'Propagate the steepening wave', text: 'Qualify nonlinear propagation against the declared amplitude and frequency domain.', id: 'M2.3-W1' },
    ],
  },
  jets: {
    family: 'jets', title: 'An edge turns breath into feedback.', insight: 'The jet is steered by the sound it creates.', question: 'How does a breath choose a register?',
    physics: 'A sheet of air travels to an edge and alternately enters and leaves the opening. Flutes form the jet with lips; recorders and whistles use a windway. A pan pipe adds a closed tube end and a moving embouchure.',
    coupling: 'Breath and lip/windway geometry ↔ convecting jet ↔ edge interaction ↔ bore pressure ↔ exterior. Resolved flow must recover onset, register changes and the associated noise.',
    geometry: 'The tube and edge are a dimensioned explanatory fixture; the organ/recorder windway, lip opening and pan-pipe rims still need specimen acquisition. The open/closed toggle changes the ideal tube’s boundary, not a real fingering.',
    source: ['Jet families and geometry work', 'COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md'],
    modules: [flow, { name: 'fs-couple::flue_loop', role: 'Existing reduced jet/edge loops give diagnostic fixtures. The plan replaces empirical acceptance excitation with resolved flow.', path: 'crates/fs-couple/src/flue_loop.rs', status: 'Existing reduced loop · resolved excitation planned' }, ducts, port, radiation],
    materials: [air, tissue, { name: 'Rim and windway', property: 'Edge radius · surface · wall condition', why: 'A seemingly tiny edge or windway change can alter separation and onset. Keep it until an acoustic equivalence experiment permits its removal.' }],
    build: [
      { title: 'Keep the actual edge', text: 'Measure windway, window, labium, bore and wall—or the lips and embouchure of an open flute.', id: 'M8-W3h' },
      { title: 'Resolve the excitation', text: 'Run the windway/edge family with resolved flow and its acoustic feedback, not output-added breath noise.', id: 'M3.3-W2a' },
      { title: 'Test a register transition', text: 'Freeze the playing inputs and test the Boehm flute’s onset and register selection.', id: 'X-Fl1' },
    ],
  },
  bowed: {
    family: 'bowed', title: 'Friction plays the string.', insight: 'A violin is not a string followed by a body filter.', question: 'What has to stick—and what has to slip?',
    physics: 'The bow ribbon grips and releases the string. The bridge transfers forces and torques into arched plates, ribs, bass bar and soundpost; body and cavity motion feed back into the strings.',
    coupling: 'Bow hair and rosin ↔ distributed string contact ↔ six-degree bridge ports ↔ prestressed body ↔ interior/exterior air. Pizzicato and arco must pass on their own held-out sets.',
    geometry: 'The violin-shaped assembly is an explanatory reconstruction guided by the Library of Congress’s Castelbarco dimensions (355.5 mm back; 159.0/104.0/197.8 mm bouts). Arching, thickness and internal parts shown here are schematic—not a qualified specimen or scaled viola/cello model.',
    source: ['Castelbarco dimensions · Library of Congress', 'https://www.loc.gov/collections/musical-instruments-at-the-library-of-congress/articles-and-essays/stringed-instrument-collection/violins/castelbarco/'],
    modules: [strings, { name: 'fs-tribo + fs-contact', role: 'Friction and normal contact are existing owners; compliant bow-hair ribbon contact and a temperature-dependent rosin layer are planned.', path: 'crates/fs-tribo/CONTRACT.md' }, shells, port, radiation],
    materials: [spruce, { name: 'Maple', property: 'Grain orientation · plate thickness · loss', why: 'Back, ribs and bridge have distinct geometry and state. Each part needs its own material mapping and uncertainty.', pack: pack('maple-sugar-fpl-gtr282') }, { name: 'Hair and rosin', property: 'Ribbon compliance · third-body friction', why: 'The rosin layer changes with temperature and sliding history. The plan treats it as a material law, not a fitted capture threshold.' }],
    build: [
      { title: 'Acquire the entire body', text: 'Capture arching, thickness, bass bar, soundpost, bridge and the player’s supporting contacts.', id: 'M8-W3c' },
      { title: 'Give the bow a width', text: 'Resolve ribbon–rod contact with hair compliance and a refinement ladder across the ribbon.', id: 'M4.4-W2' },
      { title: 'Make the bridge reciprocal', text: 'Transfer force, moment, velocity and rotation through geometric termination ports.', id: 'M1.1-W6' },
    ],
  },
  plucked: {
    family: 'plucked', title: 'The release writes the attack.', insight: 'The body changes the string’s decay, not just its tone.', question: 'What does the fingertip leave behind?',
    physics: 'A finger, nail or pick loads and then releases a string. Two polarizations exchange energy through a bridge attached to a braced top, back and air cavity. The neck, frets and holding contacts belong to the assembly.',
    coupling: 'Finger contact ↔ string tension and bending ↔ bridge ports ↔ braced wooden body ↔ cavity and exterior. A steel-string specimen is a different assembly from a classical guitar.',
    geometry: 'The braced body is a component-location schematic. It is not acquired guitar geometry. The ideal string has declared fixture values and pinned ends; no calculated curve is presented as the response of this guitar body.',
    source: ['Guitar composition and same-specimen tests', 'COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md'],
    modules: [strings, { name: 'fs-couple + fs-contact', role: 'Driven-body contact must describe the actual fingertip, nail or pick and its release.', path: 'crates/fs-couple/CONTRACT.md', status: 'Contact foundation exists · release model planned' }, shells, port, radiation],
    materials: [spruce, wire, { name: 'Nylon / winding / glue', property: 'Humidity · viscoelastic loss · joints', why: 'String polymers and adhesive joints have their own laws. Missing source data stay missing; the waveform is not used to invent them.' }],
    build: [
      { title: 'Predict a measured body', text: 'Start with force-driven bridge admittance and body modes on the same physical specimen.', id: 'M8-W8f' },
      { title: 'Resolve the pluck', text: 'Give the finger, plectrum or nail a contact geometry and release trajectory.', id: 'M4.4-W3b' },
      { title: 'Keep two distinct guitars', text: 'Acquire the steel-string body and its loaded state rather than putting steel strings on the classical model.', id: 'M8-W3d2' },
    ],
  },
  bars: {
    family: 'bars', title: 'A bar and a column of air.', insight: 'The resonator can change the bar that excites it.', question: 'What changes when the tube is removed?',
    physics: 'A mallet bends the bar. Its undercut shifts the bending-mode ratios; nodal supports and the resonator gap alter the coupled response. Vibraphone discs modulate the tube opening, and the pedal adds contact.',
    coupling: 'Layered mallet ↔ three-dimensional bar ↔ supports ↔ tube and gap ↔ exterior air. The bar’s mechanical poles and decay must change correctly when the tube is tuned, detuned or removed.',
    geometry: 'The undercut assembly is schematic. The numerical lesson is a separate uniform, free–free rectangular aluminium beam (350 × 50 × 12 mm), not an undercut-bar prediction. Actual bar profiles and gaps require caliper measurements.',
    source: ['Bare-bar and assembled bar–tube experiments', 'COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md'],
    modules: [{ name: 'fs-solid + fs-modal', role: 'Existing volumetric mechanics and eigensolvers; higher-order bending elements and larger eigenproblems are planned extensions.', path: 'crates/fs-solid/CONTRACT.md' }, ducts, { name: 'fs-feec + fs-bem', role: 'Resolve the interior, finite tube walls, gap and unbaffled exterior; solver-route qualification is part of the plan.', path: 'crates/fs-feec/CONTRACT.md', status: 'Foundations exist · bar–tube route planned' }, port],
    materials: [{ name: 'Wood or aluminium', property: 'Undercut · anisotropy · material loss', why: 'The uniform aluminium fixture uses E = 69 GPa and ρ = 2700 kg/m³ as authored teaching values. The real bar requires a material query matched to its alloy or wood state.' }, { name: 'Mallet layers', property: 'Rubber / yarn · contact rate', why: 'Layers set the contact duration and transmitted force. Their measured constitutive laws must drive the same contact model.' }],
    build: [
      { title: 'The bare bar first', text: 'Predict modes, shapes and decay under a measured force, without claiming a mallet or resonator model.', id: 'X-Bar1' },
      { title: 'The tube on its own', text: 'Qualify the tube, its finite wall and opening before composing the assembly.', id: 'M2.5-W10' },
      { title: 'Make coupling falsifiable', text: 'Predict mechanical and radiated changes for tuned, detuned and removed resonators.', id: 'X-Bar2' },
    ],
  },
  voice: {
    family: 'voice', title: 'The musician is the instrument.', insight: 'A tongue posture is geometry, not an equalizer preset.', question: 'How does an airway become a vowel?',
    physics: 'Air from the lungs drives layered vocal folds. Their contact and flow excite an airway whose shape depends on the tongue, palate, lips and jaw. The tract also loads the source that drives it.',
    coupling: 'Lung flow ↔ active layered folds and collision ↔ moving airway ↔ mouth radiation. Speech MRI does not silently become singing anatomy.',
    geometry: 'The ten cylinders reproduce the /a/ and /u/ area-function fixtures in tract.rs, from Assaneo et al. (2011), Table 2, CC BY. These are acoustically inverted, anatomically non-unique shapes—not MRI anatomy. Fold-location markers are schematic. The lossless transfer-matrix lesson uses the same ten sections.',
    source: ['Assaneo et al. · Table 2 · CC BY', 'https://doi.org/10.1371/journal.pone.0028317'],
    modules: [{ name: 'fs-couple::tract + fs-duct', role: 'Existing area-function charts, transfer matrices and characteristic-line realizations provide current tract fixtures.', path: 'crates/fs-couple/src/tract.rs' }, { name: 'fs-couple::glottis', role: 'Current reduced glottal mechanics must become a unified valve instance with layered active tissue.', path: 'crates/fs-couple/src/glottis.rs', status: 'Existing reduced source · continuum planned' }, { name: 'fs-solid + fs-material', role: 'Finite-strain layered tissue, active stress and near incompressibility build on existing constitutive and solid foundations.', path: 'crates/fs-material/CONTRACT.md' }, port, radiation],
    materials: [tissue, { name: 'Vocal-fold tissue', property: 'Cover / ligament / muscle · dynamic loss', why: 'The database contains indentation observations; a validated singing law requires layers, loading conditions and dynamic evidence.', pack: pack('vocalfold-human-indentation-jvoice-pmc12180296') }, air],
    build: [
      { title: 'Acquire playing anatomy', text: 'Keep scale, segmentation uncertainty and posture, then check the resulting airway impedance.', id: 'M6.4-W2' },
      { title: 'Separate law from apparatus', text: 'Use intrinsic tissue data separately from indentation responses that require their own forward apparatus model.', id: 'M8-W2d' },
      { title: 'Keep the articulators', text: 'Represent lips, tongue, teeth, palate and contacts as parts of the coupled assembly.', id: 'M6.4-W1' },
    ],
  },
};

export const sourceUrl = (path: string): string => path === 'COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md' ? '/music-plan/technical-plan.md' : path.startsWith('https://') ? path : `https://github.com/Dicklesworthstone/frankensim/blob/main/${path}`;
