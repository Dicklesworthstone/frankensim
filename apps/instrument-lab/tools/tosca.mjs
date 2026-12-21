// One continuously integrated wind voice, including page turns and breaths.
// Node drives the same sample-clock spans as the laboratory AudioWorklet.
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createHash } from "node:crypto";

const app = fileURLToPath(new URL("../", import.meta.url));
const data = resolve(app, "../../data/instruments");
const read = path => readFileSync(join(data, path), "utf8").trim().split(/\r?\n/);
const names = "C C# D D# E F F# G G# A A# B".split(" ");
const fingerings = [
  "geometry/clarinet-buffet-prestige-1981-taillard2016/fingerings.tsv",
  "descriptions/clarinet/performances/chromatic-fingerings.tsv",
].flatMap(path => read(path).slice(2).map(line => line.split("\t")[2]));
export const score = read("phrases/tosca.tsv").slice(1).map(line => {
  const [ms, written, attack] = line.split("\t");
  const pitch = "C D EF G A B".indexOf(written[0]) + Number(written.includes("#")) -
    Number(written.includes("b")) + 12 * Number(written.at(-1)) - 3;
  const concert = names[pitch % 12] + Math.floor(pitch / 12);
  const index = fingerings.indexOf(concert);
  if (index < 0) throw Error("No fingering for " + concert);
  return { frame: Number(ms) * 48, written, concert, index, attack };
});

const wasm = readFileSync(join(app, "src/clarinet/wind.wasm"));
const module = new WebAssembly.Module(wasm);
const metal = readFileSync(join(app,"src/clarinet/wind-alloy.wasm"));
const alloyModule = new WebAssembly.Module(metal);
export const hash = bytes => createHash("sha256").update(bytes).digest("hex");
export const engineHash = hash(wasm), alloyHash = hash(metal);
export const rate = 48000, frames = 82400 * 48, width = 495;
const block = 128, stride = 8, side = block + 16 * width;
// 4C section, separated jet, mutual radiation, Aw tract, Forestone beam.
const aw=1024, ee=2048, high=32;
export const warm = (1<<25) | 262144 | 32768 | 2097152 | aw | (1<<26) | 8192;
export const ambient = warm | 8;
export const solid = warm + 2**30, thin = warm + 2**31, gold = warm + 3*2**30;

// Phrase arcs in ms and Pa. The score supplies the dynamics. The pressure
// range and pickup/release times are based on MIPCAT clarinet gestures.
// The long line and the individual breaths are separate decisions. These
// pressure knots express the singer's accents, preparation and withdrawals.
// The tongue and pads have their own clocks below.
const breath = [
  // Dolcissimo. Lean into the end of the first C sharp, withdraw on D,
  // then carry the slurred turn through the high F sharp into E.
  [0,0],[2210,0],[2510,1710],[2760,1870],[3160,1990],[3270,1770],
  [3380,2400],[3730,2460],[4080,3030],[4230,2370],[4300,2050],[4440,1940],[4990,1770],[5420,1630],
  [5510,1830],[5800,2060],[6240,2390],[6380,1900],[6580,2110],[6840,2420],
  [6910,2210],[7220,2680],[7340,2020],[7500,1810],[7900,1690],[8070,2370],
  // Ritardando. Release late and keep enough air for the low pickup.
  [8510,2480],[9380,3060],[9990,2910],[10290,2700],[10465,1640],[10580,1720],
  [10800,1870],[11160,2180],[11400,2160],[11850,2350],[12520,2650],
  [13280,1910],[13570,1790],[13850,2190],[14440,2420],[15170,2700],
  [15850,2360],[16500,2440],[17000,2260],[17330,1790],[17500,0],[17600,0],[17930,1880],
  // Let the short D recede before the E. Keep air behind the tongue
  // through the change of fingering, then build into the high A.
  [18170,2140],[18360,2130],[18460,2270],[18950,2720],[19220,2550],[19420,1860],[19690,1480],
  [19810,2200],[20130,2900],[20320,2600],[20615,3090],[20990,2370],
  [21250,3340],[21500,2840],[21960,2680],[22210,3140],[22580,3630],[22990,3080],[23250,2810],
  [23710,3110],[24220,3100],[24850,2710],[25350,2300],[25690,2220],[26200,1880],
  [26600,2860],[27350,2680],[27740,2280],[28100,2600],[28450,2380],[29100,2060],[29700,1940],[30100,1830],[30370,1690],[30580,0],
  [30960,0],[31360,1780],[31610,2240],[31860,2470],[31980,2180],[32250,2630],[32500,2270],
  [32750,2000],[33250,1650],[33600,2340],[34020,2360],[34320,3050],
  [34740,2750],[35100,2210],[35450,2020],[35850,2280],[36550,2950],[37430,2350],[38100,1730],[38440,2030],
  [38900,2180],[39600,2610],[40600,2000],[40940,2440],[41450,2770],
  [42000,2270],[42430,2040],
  // Sustain the written tie into bar 9. Take air only after the
  // second swell, then play the three stentate notes in one breath.
  [42800,3040],[43230,3350],[43660,2760],[43900,2520],[44800,1940],[45250,2080],[45680,2900],
  [45880,3590],[45990,2300],[46120,0],[46370,0],[46560,2400],
  [46750,3270],[47000,2720],[47230,2780],[47560,2580],
  [47840,3450],[48150,3710],[48330,2820],[48500,2660],
  [49100,2650],[49520,2840],[50000,2180],[50370,3190],[51200,2870],[52060,2400],
  [52900,2120],[53500,1920],[53770,1740],[53860,1680],[54050,0],[54580,0],[54890,1890],[55080,2350],[55510,2110],
  [55780,2390],[56030,2070],[56450,2470],[56710,1940],[57000,2510],[57340,2480],
  [57760,2130],[58170,2040],[58580,1880],[58950,2080],[59660,2450],[59950,2710],
  [60500,2500],[61300,2220],[62000,1910],[62500,1740],[62800,0],[62990,0],[63345,2240],[63560,2410],
  [64100,2950],[64600,2830],[65150,3270],[65500,2670],[65950,2670],
  [66290,2900],[66800,3370],[67280,3510],[67560,3080],[68170,2860],[68640,2600],[68745,2780],[68850,2340],[69050,2200],[69330,2360],
  [69800,2010],[70320,2450],[70940,2610],[71600,2330],[72000,2140],[72650,2410],
  [73520,2110],[74200,1900],[74540,1830],[74830,1750],[75060,1900],[75650,2090],
  [76350,2060],[76800,2020],[77400,1900],[78000,1820],[78400,1690],[78600,1570],[79000,0],[82400,0],
];
// Keep small, fast fluctuations from real blowing at their recorded
// cadence. Exclude attacks and releases. Never wrap a gesture in a note.
const gestures = read("descriptions/clarinet/performances/mozart-blowing.tsv")
  .filter(line => /^[0-9]/.test(line)).map(line => {
    const p = line.split("\t")[4].split(" ").map(Number);
    return p.map((v,i) => {
      // A half-second baseline also carries accents and withdrawals
      // from the other piece. Keep its breath test, then take only
      // the fine movement within ±75 ms of this sample.
      if(i<10 || i+10>=p.length || Math.min(...p.slice(i-10,i+11))<=1800)return 0;
      const mean=p.slice(i-3,i+4).reduce((s,x)=>s+x,0)/7;
      return v-mean;
    });
  }).flat();

function pressure(ms,air) {
  const j = air.findIndex(([t]) => t >= ms);
  if (j <= 0) return 0;
  const [a,p] = air[j-1], [b,q] = air[j];
  const u = (ms-a)/(b-a);
  const arc=p+(q-p)*u*u*(3-2*u);
  // On sustained notes let the breath pulse with the jaw (4 Pa per
  // micrometre of the planned excursion). Never modulate the audio.
  const ripple=Math.min(1,Math.max(0,(arc-1800)/500))*gestures[ms/25 % gestures.length];
  return arc + 4*inflection(ms) + ripple;
}

// Borrow only the fast within-note embouchure motions, relative to each
// player's local setting. Salient breaths and embouchure resets stay ours.
const movement=read("descriptions/clarinet/performances/mozart-blowing.tsv")
  .filter(line=>/^[0-9]/.test(line)).flatMap(line=>{
    const [, , , ,levels,offsets]=line.split("\t");
    const u=offsets.split(" ").map(Number), p=levels.split(" ").map(Number);
    return u.map((x,i)=>{
      if(i<8 || i+8>=u.length || Math.min(...p.slice(i-8,i+9))<1800)return 0;
      const mean=u.slice(i-8,i+9).reduce((s,v)=>s+v,0)/17;
      return x-mean;
    });
  });
// A player can carry the jaw into a high note before starting the
// crescendo and let the lower lip support its exit. Additional unloaded
// tip opening (micrometres), independent of lung pressure.
const give=[
  [0,0],[3350,0],[3730,46],[4220,0],
  [5400,0],[5970,30],[6400,58],[6920,14],[7450,0],
  [8170,0],[8810,45],[9100,28],[9490,0],[9950,15],[10450,0],
  [13950,0],[14600,42],[15000,10],[15480,0],
  [20900,0],[21880,22],[22480,76],[23080,0],[23600,37],[25100,0],
  [26200,0],[26950,39],[27550,0],[28370,22],[29300,0],
  [33100,0],[34060,49],[34570,0],[36080,0],[36600,46],[37750,0],
  [42300,0],[42980,32],[43580,0],[44220,42],[44980,12],[45750,57],
  [46020,0],[46520,1],[46800,40],[47050,15],[47350,72],
  [47750,18],[48080,0],[49950,0],[50700,57],[51500,0],
  [56300,0],[56660,15],[57170,0],[58200,0],[58950,36],[59550,0],
  [64100,0],[65150,27],[65610,0],[66240,10],[66850,27],[67340,12],
  [67700,0],[69400,0],[70500,35],[71700,0],[75200,0],[75700,31],
  [76950,0],[82400,0],
];
// Deliberate jaw undulations only where the phrase leans on a note.
// Start and stop with no velocity. Each row gives the span, initial
// rate in Hz, change of rate over that span and tip travel in µm.
const inflect=[
  [8160,9900,4.6,.52,21], [14450,15400,4.7,.15,16],
  [22010,23280,4.15,.81,20],[23900,25200,4.8,-.45,21],
  [26520,27620,4.42,.21,14],[36150,37650,4.6,-.28,18],
  [43650,45400,4.38,.62,29],[46300,48210,4.9,-.21,18],
  [50200,51850,4.1,.37,22],[58800,59600,4.63,-.14,14],
  [65650,67650,4.42,.65,14],[70000,71400,4.57,-.22,18],
  [75180,77850,4.24,-.41,14],
];
function inflection(ms){
  for(const [start,end,rate,change,depth] of inflect)if(ms>start && ms<end){
    const t=(ms-start)/1000, u=(ms-start)/(end-start);
    return depth*Math.sin(Math.PI*u)**2*Math.sin(2*Math.PI*t*(rate+change*u/2));
  }
  return 0;
}
// Rehearsed unloaded tip openings (µm). Isolated reed exercises include
// quiet releases and the changing response around mezzo forte. Smooth
// across neighbouring settings and leave room for the player's motion.
// These are player inputs, shared by all the counterfactual instruments.
export const support = [1650,1850,2050,2300,2600,3000,3250];
export const seats = new Map(Object.entries({
  "F#4":[475,450,435,405,400,400,400],
  G4:   [475,460,445,420,410,410,410],
  A4:   [420,430,440,450,450,450,450],
  "A#4":[530,550,580,610,585,605,615],
  B4:   [525,550,570,610,580,605,615],
  "C#5":[540,565,600,630,625,635,640],
  D5:   [485,515,545,580,535,550,565],
  E5:   [420,425,435,440,425,435,445],
  F5:   [465,485,505,545,505,520,535],
  "F#5":[405,405,405,405,400,400,400],
  G5:   [405,410,410,415,410,405,415],
  A5:   [400,400,400,400,400,400,400],
}));
// Two written E tenuti use the Kaburagi A short-tube mid posture.
// Prepare the new vocal load before the pads arrive. Its 35 ms transition
// crosses half weight before the 3.320 s pressure sweep begins.
const midPhrases = new Map([[3320,[3295,4230]], [8025,[8000,10555]]]);
const midGesture = n => fingerings[n.index]==="C#5" && midPhrases.get(n.frame/48);
function posture(notes,ms,p){
  function seat(n){
    // Rehearsed jaw support in µm for the mid posture. Let the lip
    // yield with the swell, retaining the expressive motion in opening().
    if(midGesture(n))return 530+Math.max(0,p-2100)*.131;
    const setting=seats.get(fingerings[n.index]);
    if(!setting)return 400;
    const i=support.findIndex(level=>level>=p);
    if(i<0)return setting.at(-1);
    if(!i)return setting[0];
    const u=(p-support[i-1])/(support[i]-support[i-1]);
    return setting[i-1]+u*(setting[i]-setting[i-1]);
  }
  // Keep the old note supported up to the change of fingering. Span
  // one control interval either side, easing into and out of the slur.
  let rest=seat(notes[0]);
  for(let i=1;i<notes.length;i++){
    const dt=ms-notes[i].frame/48;
    if(dt<=-25)break;
    if(dt<25)return rest+(seat(notes[i])-rest)*(.5+.5*Math.sin(Math.PI*dt/50));
    rest=seat(notes[i]);
  }
  return rest;
}
function opening(ms,notes,p) {
  const j=Math.max(1,give.findIndex(([t])=>t>=ms));
  const [a,x]=give[j-1],[b,y]=give[j];
  const arc=x+(y-x)*(.5-.5*Math.cos(Math.PI*(ms-a)/(b-a)));
  const load=movement[ms/25%movement.length];
  // From no pressure to a supported phrase the jaw yields only while
  // blowing. Resist biting through a crescendo. The lip yields part
  // of the static closure above mezzo forte (12.4 MPa/m reference).
  const engaged=Math.min(1,p/1500);
  const relief=Math.max(0,p-2500)/12.4;
  // The longer posture already carries part of the yielding movement.
  // Keep a quarter of the excursion about one 25 µm step, with
  // additional jaw motion on the long undulating notes.
  const lean=inflection(ms);
  const gesture=load+relief+arc+lean;
  // Resist the pressure-induced opening under a lifted tongue.
  // Prepare the lip over two control intervals either side.
  let jaw=posture(notes,ms,p)+.25*(gesture-25)+.35*lean;
  for(const [start,end] of lift){
    const u=Math.min(1,(ms-start+50)/50,(end+50-ms)/50);
    if(u>0)jaw+=(400-jaw)*(.5-.5*Math.cos(Math.PI*u));
  }
  return Math.min(650,400+Math.max(0,jaw-400)*engaged)/1e6;
}
// Voiced accents in ms. High is the 40-cell Kaburagi A high
// posture. Ee is the 44-cell estimate used on breath attacks.
// Keep one posture across the three Gs, including the two brushes.
const lift=[
  [22030,22870,high],[42690,43640,ee],[45690,45870,ee],
  [46650,48290,ee],[65820,67640,high],
];
// Preparation times are separate from tongue clearance. P5 and P6 in
// MIPCAT inform the repeated notes. On changes of fingering a portato
// brush lets one pitch go without taking a breath before the next.
// Keep a breath under each group. Give the sustained G a passing touch,
// then lean on the first of the three stentate notes. Times in ms,
// duration in ms and peak force in mN. Ties never get a tongue stroke.
const touches=new Map([
  [3320,[27,11]], [4250,[25,11]], [5490,[32,10]], [8025,[27,8]],
  [13615,[29,10]], [15575,[30,11]], [21975,[38,18]], [27885,[34,16]],
  [40720,[36,10]], [42510,[30,12]],
  [43775,[22,5]], [47065,[24,6]], [47595,[22,5.5]],
  [55575,[32,11]], [56090,[29,9]], [60000,[32,11]],
  [63940,[33,15]], [64940,[31,13]], [65655,[28,12]], [69905,[32,12]],
]);
export function controls(notes, release, phrases=[], motorLead=0) {
  // Substitute whole breath gestures before sampling, so the lip yields
  // to the same pressure the reed sees. Keep the concert reading intact.
  const air=breath.slice();
  for(const [first,last,...knots] of phrases){
    const i=air.findIndex(([t])=>t===first), j=air.findIndex(([t])=>t===last);
    if(i<0 || j<i)throw Error(`Missing breath gesture ${first}–${last} ms`);
    air.splice(i,j-i+1,...knots);
  }
  if(air.some(([t],i)=>i && t<=air[i-1][0]))throw Error("Overlapping breath gestures");
  const events = [];
  for(const note of notes){
    const span=midGesture(note);
    if(span)events.push({at:span[0]*48,tract:1072},{at:span[1]*48,tract:aw});
  }
  let previous;
  for (const {frame, index, attack, stroke} of notes) {
    const onset = attack === "breath", same=previous===index;
    const strong=onset || (attack==="tongue" && !same);
    if (onset || attack === "tenuto" || attack === "tongue" || attack === "portato") {
      const touch=onset ? undefined : stroke??touches.get(frame/48);
      const duration=onset ? 180 : touch ? touch[0] : attack==="tongue"?35:17;
      // Separate only the accented notes. In portato, feather the blade
      // and keep blowing through the touch. The attacks share a breath.
      const breathStart=onset && [19810,46560,54890].includes(frame/48);
      // Prepare the upper attacks with the tongue high. The reed is free
      // for 50 ms against Ee before the 35 ms transition back to Aw.
      // The wind engine carries both duct states through the transition.
      if(breathStart)events.push({at:frame-duration*48,tract:ee},{at:frame-40*48,tract:aw});
      // Only a light seal on the quiet A after the long D diminuendo.
      const force=breathStart ? .014 : frame===63345*48 ? .012 : onset ? .2 :
        touch ? touch[1]/1000 : strong ? .007 : .004;
      // Model a passing tongue contact over the gesture,
      // with only a brief maximum. Preparation seats the tongue fully.
      if(strong){
        events.push({at:frame-duration*48,tongue:force},
          {at:frame-(breathStart?90*48:release),tongue:0});
      }else{
        // Bring the free blade up to the reed before a light brush.
        // This is the live player's approach, not extra contact time
        // prescribed to the concert renderer.
        // A rehearsed stroke can finish ahead of the nominal onset so
        // that the tongue has time to clear and the reed can speak.
        const end=frame-(stroke?.[2]??0)*48;
        const approach=stroke?.[3]??(motorLead>0 && attack==="portato" && !touch?12:0);
        if(approach)events.push({at:end-(duration+approach)*48,tongue:.0001});
        for(let step=approach?1:0;step<=duration;step++){
          const fraction=Math.sin(Math.PI*step/duration);
          events.push({at:end+(step-duration)*48, tongue:step===duration?0:
            force*fraction*fraction});
        }
      }
    }
    const lead=onset?100:attack==="tenuto" || attack==="tongue"?12:5;
    events.push({at:frame-(lead+motorLead)*48, index});
    previous=index;
  }
  for(const [start,end,tract] of lift){
    events.push({at:start*48,tract},{at:end*48,tract:aw});
  }
  // Prepare the long tube with a high tongue (participant
  // A, short tube). The three entries to concert A4 have very
  // different histories but the same target fingering.
  for(const ms of [18380,63345,68760]){
    events.push({at:(ms-(ms===18380?120:140))*48,tract:2064},{at:(ms+120)*48,tract:aw});
  }
  // On the descent let the right fingers lead the little finger
  // by 11 ms. Split the span at both key commands.
  events.push({at:(68744-motorLead)*48});
  const period = rate/40;
  for (let at = 0; at < frames; at += period) events.push({at});
  const keys = events.sort((a,b) => a.at-b.at);
  let index = notes[0].index, tongue = 0, tract = aw;
  return keys.map(e => {
    tract = e.tract ?? tract;
    index = e.index ?? index;
    tongue = e.tongue ?? tongue;
    const ms = Math.floor(e.at/period)*25;
    const p=pressure(ms,air), q=pressure(ms+25,air);
    const command=e.at+motorLead*48;
    return { at:e.at, index, close:command>=68744*48 && command<68755*48 ? 0b10010100 : 0, tongue, tract, p, q, a:opening(ms,notes,p), b:opening(ms+25,notes,q) };
  });
}

// MIPCAT P6 stand trajectory, in the moving frame of the instrument.
// Join different performances over a second and traverse the composite
// backwards on the return. Cubic interpolation lives in the receiver.
const path=[];
for(const line of read("descriptions/clarinet/performances/mozart-stand.tsv")){
  if(!/^6[A-Z0-9]*\t/.test(line))continue;
  const [, ,xs,zs]=line.split("\t");
  const z=zs.split(" ").map(x=>Number(x)/10000);
  const points=xs.split(" ").map((x,i)=>[Number(x)/10000,z[i]]);
  const previous=path.at(-1);
  if(previous)for(let i=1;i<40;i++){
    const t=(1-Math.cos(Math.PI*i/40))/2;
    path.push(previous.map((x,k)=>x+(points[0][k]-x)*t));
  }
  path.push(...points);
}
function stand(k) {
  const end=path.length-1;
  const i=k%(2*end);
  return path[i<0?-i:i<=end?i:2*end-i];
}

function checkFlags(flags) {
  // WebAssembly converts NaN, fractions and overflows to other valve words.
  if (!Number.isInteger(flags) || flags<0 || flags>0xffffffff)
    throw RangeError("Expected an unsigned 32-bit wind configuration");
}
export function solve({flags=warm, sealed=false, length=frames, notes=score, alloyControl=false, geometry=()=>{}, observe=()=>{}, sample}={}) {
  checkFlags(flags);
  if (!Number.isInteger(length) || length<block || length>frames || length%block)
    throw RangeError("Expected whole 128-frame blocks within the performance");
  if (!notes.length) throw Error("Empty score");
  const api = new WebAssembly.Instance(flags>=2**30 || alloyControl?alloyModule:module,{}).exports;
  const ptr = api.wind_init(flags,.5);
  const header = new Float32Array(api.memory.buffer,ptr,10);
  if (!ptr || ![19,rate,block,stride,width,152,24].every((x,i)=>header[i]===x))
    throw Error("Wind layout mismatch");
  const count=10+(header[7]+24)*4+2+136*13+5*24+6;
  geometry(new Float32Array(api.memory.buffer,ptr,count+(flags>=2**30?161:0)).slice());
  // Same angle at the bell for both capsules of the spaced pair.
  if(!api.wind_spot(-.30, Math.hypot(.29,.09))) throw Error("Spot outside receiver support");
  const events = commands(notes,api.wind_release_frames(),flags);
  const pads = fingerings.map((_,i) => api.wind_fingering(i) & (sealed ? 0x7fffff : 0xffffff));
  const period = rate/40;
  let j = 0, voicing = aw;
  for (let t=0; t<length; t+=block) {
    let pos = 0, start = 0;
    while (start < block) {
      const frame = t+start;
      while (events[j+1]?.at <= frame) j++;
      const {index,tongue,p,q,a,b,tract} = events[j];
      if(tract!==voicing){
        if(!api.wind_voice(tract))throw Error("Wind tract refused at " + frame);
        voicing=tract;
      }
      const end = sample ? start+1 : Math.min(block, (events[j+1]?.at ?? Infinity)-t);
      if (Math.min(a,b) < api.wind_minimum_rest()) throw Error("Unreachable lip setting");
      if(frame%period===0){
        const k=frame/period;
        if(!api.wind_stand(...stand(k-1),...stand(k),...stand(k+1),...stand(k+2),0))
          throw Error("Invalid stand trajectory at "+frame);
      }
      pos = api.wind_span(sample?0:start,sample?1:end,pads[index]&~events[j].close,tongue,frame%period,period,p,q,a,b);
      if (!pos) throw Error("Wind span refused at " + frame);
      // The engine probes slot zero on every span. Move only the
      // destination, never the absolute gesture, key or receiver clock.
      if(sample)sample(frame,new Float32Array(api.memory.buffer,pos,side+36*block));
      start=end;
    }
    if(!sample)observe(t,new Float32Array(api.memory.buffer,pos,side+36*block));
  }
}

// Regular display frames plus six contiguous 30 ms sweeps at full probe
// rate. All offsets are audio frames from the first solver step.
export const interval=1000, burst=180;
export const starts=[2670,3320,22080,47040,58000,76000].map(ms=>ms*48);
// On the uncut 14K blade the equilibrium branch folds before the
// original minimum. Back off the lip to the last reachable grid point.
function commands(notes,release,flags){
  const events=controls(notes,release);
  return flags===solid?events.map(e=>({...e,a:Math.max(e.a,.000425),b:Math.max(e.b,.000425)})):events;
}
export function parentFor(flags){
  return hash(JSON.stringify({engineHash:flags>=2**30?alloyHash:engineHash,path,score,
    player:commands(score,240,flags),interval,burst,starts,rate,frames,width}));
}
export const signature = parentFor(warm);

// Freeze the flexing blade on either side of a stroke, including the
// approach to a repeat. Preserve the original 6 kHz wave sweeps as well.
export const captures=[2510,2670,3320,22080,27885,46560,47065,58000,66500,76000].map(ms=>(ms-45)*48);
export const exposure=90*48, strip=13+1+68;

function audition(dir, flags, sealed) {
  mkdirSync(dir);
  const moving=new Float32Array(frames);
  const spot = new Float32Array(frames), flare=new Float32Array(frames);
  const incident=new Float32Array(frames), bell=new Float32Array(frames);
  const axis = new Float32Array(frames), broad = new Float32Array(frames);
  const trace = new Float32Array(frames/stride*5), ports=new Float32Array(frames*25);
  const sweep = new Float32Array(frames/stride*3);
  // Fine clock for work and closure. Keep the signed swept volume flux.
  const action = new Float32Array(frames/stride*5);
  const rows = Math.ceil(frames/interval);
  const field = new Float32Array((rows+starts.length*burst)*width);
  const film=new Float32Array(captures.length*exposure*strip);
  // Mean port powers over each group of eight samples, watts. Never
  // multiply means or estimate work from a decimated pressure trace.
  const power=new Float32Array(frames/stride*4), sum=new Float64Array(4);
  let layout, k=0, window=0;
  solve({flags,sealed,geometry: profile=>{ layout=profile; },sample(f,row) {
    const mic=side+29*block, r=block, base=side+3*block;
    axis[f]=row[0];
    broad[f]=row[side];
    bell[f]=row[side+2*block];
    spot[f]=row[mic];
    flare[f]=row[mic+block];
    moving[f]=row[mic+5*block];
    incident[f]=row[base+25];
    ports.set(row.subarray(base,base+25),f*25);
    const m=row[r+214], b=row[r+1], jet=row[r+4], v=row[r+5];
    sum[0]+=m*(jet+v); sum[1]+=b*(jet+v);
    sum[2]+=(m-b)*jet; sum[3]+=(m-b)*v;
    if((f+1)%stride===0){
      const pos=Math.floor(f/stride)*4;
      for(let j=0;j<4;j++)power[pos+j]=sum[j]/stride;
      sum.fill(0);
    }
    if(f>=captures[window]){
      const j=f-captures[window], pos=(window*exposure+j)*strip;
      film.set(row.subarray(r,r+13),pos);
      film[pos+13]=m;
      film.set(row.subarray(r+333,r+401),pos+14);
      if(j===exposure-1)window++;
    }
    if(f%stride===0){
      trace.set([row[r],b,row[r+2],jet,row[r+9]],f/stride*5);
      action.set([m,v,row[r+9],row[r+10],row[r+3]],f/stride*5);
      sweep.set([m-b,jet,row[r+2]],f/stride*3);
      if(f%interval===0) field.set(row.subarray(r,r+width),f/interval*width);
      if(f>=starts[k]) {
        const sample=(f-starts[k])/stride;
        field.set(row.subarray(r,r+width),(rows+k*burst+sample)*width);
        if(sample===burst-1) k++;
      }
    }
  }});
  if(k!==starts.length || window!==captures.length) throw Error("Incomplete sweeps");
  const take={flags,sealed,signature:parentFor(flags),engineHash:flags>=2**30?alloyHash:engineHash,frames,rate,files:{}};
  for(const [name,buffer] of Object.entries({layout,axis,broad,trace,ports,field,sweep,action,incident,spot,flare,bell,moving,film,power})) {
    take.files[name]=hash(buffer);
    writeFileSync(join(dir,name+".f32"),buffer,{flag:"wx"});
  }
  writeFileSync(join(dir,"take.json"),JSON.stringify(take),{flag:"wx"});
  console.log(take);
}
if (process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url) {
  const [dir,word,vent,...extra]=process.argv.slice(2);
  if (!dir || word?.trim()==="" || (vent!==undefined && vent!=="sealed") || extra.length)
    throw Error("Usage: node tools/tosca.mjs directory [flags [sealed]]");
  const flags=Number(word??warm);
  checkFlags(flags);
  audition(dir,flags,vent==="sealed");
}
