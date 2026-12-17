import type {Family} from './studies';

export type Anatomy = {name:string;matter:string;role:string;port:string;owner:string};
// These are assembly roles, not acquired specimen properties. Source geometry
// and the material database's applicability limits are disclosed separately.
export const anatomy:Record<Family,Anatomy[]> = {
  bowed:[
    {name:'Back, ribs & supports',matter:'Maple / spruce / joints',role:'The back and ribs close the cavity. The bass bar and soundpost make the two bridge feet mechanically different.',port:'Force ↔ velocity',owner:'fs-solid · fs-plate · fs-contact'},
    {name:'Arched top & f-holes',matter:'Orthotropic spruce',role:'An arched, perforated plate bends in grain-dependent directions. Thickness and arching must come from the actual specimen.',port:'Surface velocity ↔ pressure',owner:'fs-plate · fs-bem'},
    {name:'Strings & bow',matter:'String construction / rosin / hair',role:'Hair grips and slips on the string. The bridge loads the string continuously; it cannot be reduced to a one-way output.',port:'Friction force ↔ slip velocity',owner:'fs-string (planned) · fs-contact'},
    {name:'Enclosed air',matter:'Air at a declared state',role:'Moving walls and the f-hole openings exchange work with the cavity and the exterior. This volume guide is schematic.',port:'Pressure ↔ volume flow',owner:'fs-feec · fs-bem · fs-couple'},
  ],
  plucked:[
    {name:'Back, braces & neck',matter:'Wood / adhesive / joints',role:'Braces carry load and redistribute bending stiffness. Classical fan bracing and steel-string X-bracing are different structures.',port:'Force ↔ velocity',owner:'fs-solid · fs-plate'},
    {name:'Soundboard',matter:'Orthotropic spruce',role:'The bridge drives a thin wooden plate. Grain direction and local thickness control its response.',port:'Bridge force ↔ plate velocity',owner:'fs-plate · fs-material'},
    {name:'Six strings',matter:'Nylon or steel / winding',role:'The release launches traveling waves. The bridge returns a load to the strings, changing their motion and decay.',port:'String force ↔ bridge velocity',owner:'fs-string (planned) · fs-contact'},
    {name:'Body cavity',matter:'Air / sound-hole boundary',role:'The cavity participates in the instrument. A sound hole is an opening with a radiation load, not an arbitrary bass control.',port:'Pressure ↔ volume flow',owner:'fs-feec · fs-bem'},
  ],
  piano:[
    {name:'Soundboard & bridge',matter:'Spruce / bridge wood',role:'The source-derived Model D board and bridge transfer string forces to a radiating surface. This view keeps the existing fixture’s approximate outline.',port:'Bridge force ↔ board velocity',owner:'fs-plate · grand_piano'},
    {name:'Underside ribs',matter:'Wood with oriented grain',role:'Parallel ribs stiffen the board unequally by direction. Their intersections follow the same source outline.',port:'Structural force ↔ velocity',owner:'fs-plate · fs-material'},
    {name:'Strings & felt guides',matter:'Music wire / wool felt',role:'Several strings share a bridge and soundboard. The enlarged guides identify component roles rather than a measured string scale.',port:'Contact force ↔ string velocity',owner:'grand_piano → fs-string'},
  ],
  percussion:[
    {name:'Shell & bronze surface',matter:'Wood / bronze alloy',role:'The cymbal follows the source’s estimated radial height stations. Curvature, finite thickness and alloy must be acquired together for a real specimen.',port:'Surface force ↔ velocity',owner:'fs-vkplate · fs-material'},
    {name:'Tensioned head',matter:'Membrane / measured tension',role:'A stretched head supports transverse modes. The assembled drum also loads it through the shell, opposite head and air.',port:'Membrane velocity ↔ pressure',owner:'fs-vkplate · fs-couple'},
    {name:'Stick contact',matter:'Wood / contact law',role:'Contact compresses, exchanges energy and separates. The force history creates the attack.',port:'Contact force ↔ relative velocity',owner:'fs-contact · fs-dcontact'},
    {name:'Cavity air',matter:'Air / moving boundaries',role:'The cavity pushes on the heads while sound escapes into the exterior. Loss mechanisms must be counted once.',port:'Pressure ↔ volume flow',owner:'fs-feec · fs-bem'},
  ],
  reeds:[
    {name:'Body, holes & keys',matter:'Wood or brass / pads',role:'Hole chimneys, undercuts and pad openings form an acoustic network. Keywork here is a visual reconstruction, not an acquired hole map.',port:'Bore pressure ↔ aperture flow',owner:'fs-duct · fs-bem'},
    {name:'Reed & mouthpiece',matter:'Wet cane / contact / lips',role:'The pressure difference bends the reed. Closing contact and thin-gap flow return a load to the blade and the player.',port:'Pressure ↔ flow / force ↔ velocity',owner:'bernoulli_aperture · fs-lbm'},
    {name:'The air column',matter:'Warm, humid air',role:'A returning pressure wave changes the next reed cycle. The ideal tube in the mode lab isolates this feedback’s boundary conditions.',port:'Pressure ↔ volume flow',owner:'fs-duct · fs-couple'},
  ],
  brass:[
    {name:'Bore, valves & bell',matter:'Formed brass / wall map',role:'The routed tubing and bell load the player’s lips. Valves change the path; loud waves can steepen as they propagate.',port:'Pressure ↔ volume flow',owner:'fs-duct · fs-solid · fs-bem'},
    {name:'Lips & mouthpiece',matter:'Active layered tissue',role:'The player supplies the moving valve. The small tissue markers identify the interface; they are not a measured lip continuum.',port:'Contact force ↔ lip velocity',owner:'fs-material · fs-solid · brass_loop'},
    {name:'Internal air',matter:'Compressible air',role:'The pressure wave travels back toward the lips and outward through the bell. Nonlinear propagation needs its own qualification.',port:'Pressure ↔ volume flow',owner:'fs-duct · fs-couple'},
  ],
  jets:[
    {name:'Tube & openings',matter:'Metal or wood / bore walls',role:'The open holes and pipe ends determine acoustic loading. A pan pipe closes at its lower end; a flute does not.',port:'Pressure ↔ volume flow',owner:'fs-duct · fs-bem'},
    {name:'Jet & edge',matter:'Breath / lip or windway geometry',role:'Air crosses an edge and alternates into and out of the opening. The acoustic field steers the jet that drives it.',port:'Jet flow ↔ acoustic pressure',owner:'fs-lbm · fs-couple'},
    {name:'Bore air',matter:'Air at a declared state',role:'Standing waves emerge from propagation and reflection. The mode lab deliberately leaves out the resolved jet and tone holes.',port:'Pressure ↔ volume flow',owner:'fs-duct · fs-feec'},
  ],
  bars:[
    {name:'Undercut bars',matter:'Wood or aluminium',role:'The underside carving redistributes bending stiffness. These display profiles are explanatory, not measured bar tuning.',port:'Mallet force ↔ bar velocity',owner:'fs-solid · fs-material'},
    {name:'Tube resonators',matter:'Air / tube walls',role:'A bar drives the air above its resonator. The pair must be tested after the bar and tube have each passed separately.',port:'Pressure ↔ volume flow',owner:'fs-duct · fs-bem'},
    {name:'Mallet',matter:'Layered compliant head',role:'Contact stiffness, head shape and impact position determine which modes receive energy.',port:'Contact force ↔ relative velocity',owner:'fs-contact · fs-material'},
  ],
  voice:[
    {name:'Ten-section tract',matter:'Source tabulated diameters',role:'This is the published ten-tube /a/ or /u/ reference, not a human head or an MRI reconstruction. Change its vowel in the mode lab.',port:'Pressure ↔ volume flow',owner:'fs-couple::tract · fs-duct'},
    {name:'Fold interface markers',matter:'Layered living tissue',role:'These small markers locate the source interface. Real vocal-fold layers, tongue, lips and active posture remain anatomy and material acquisition work.',port:'Tissue velocity ↔ air pressure',owner:'fs-solid · fs-lbm · fs-material'},
  ],
};

export const visualReferences:Partial<Record<Family,[string,string]>>={
  bowed:['Yamaha · violin front, side & part references','https://www.yamaha.com/en/musical_instrument_guide/violin/mechanism/'],
  reeds:['Yamaha · clarinet construction & mechanism','https://www.yamaha.com/en/musical_instrument_guide/clarinet/mechanism/'],
  brass:['Yamaha · trumpet parts & tubing layout','https://www.yamaha.com/en/musical_instrument_guide/trumpet/mechanism/'],
  jets:['Yamaha · flute anatomy','https://www.yamaha.com/en/musical_instrument_guide/flute/mechanism/'],
  plucked:['Yamaha · classical guitar structure','https://www.yamaha.com/en/musical_instrument_guide/classical_guitar/mechanism/'],
};
