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
const aw=1024, ee=2048;
export const warm = (1<<25) | 262144 | 32768 | 2097152 | aw | (1<<26) | 8192;
export const ambient = warm | 8;
export const solid = warm + 2**30, thin = warm + 2**31, gold = warm + 3*2**30;

// Phrase arcs in ms and Pa. The score supplies the dynamics. The pressure
// range and pickup/release times are based on MIPCAT clarinet gestures.
// The long line and the individual breaths are separate decisions. These
// pressure knots express the singer's accents, preparation and withdrawals.
// The tongue and pads have their own clocks below.
const breath = [
  [0,0],[1930,0],[2300,1790],[2580,1910],[3030,2140],[3230,1990],
  [3490,2100],[3810,2460],[4170,2200],[4450,2350],[4810,2220],[5250,1970],
  [5690,2550],[6210,2480],[6540,3110],[7040,2750],[7480,2540],[7900,2180],
  [8230,2280],[8730,2700],[9470,2030],[9940,1910],[10430,1780],[10770,1920],[11100,1850],[11500,2080],
  [12080,2510],[12600,2200],[13540,1780],[13790,2310],[14440,2510],[15170,2840],
  [15850,2480],[16700,2070],[17200,1820],[17400,0],[17600,0],[17950,2180],
  [18170,2440],[18400,2390],[19000,2860],[19385,2470],[19530,0],
  [19750,2200],[20070,2630],[20300,2300],[20600,2740],[20970,2370],
  [21250,2940],[21700,2640],[21960,2540],[22160,3200],[22630,2970],[22990,2530],[23250,2780],
  [23710,3060],[24220,2610],[25050,2370],[25590,2620],[26200,2040],
  [26810,2530],[27740,2220],[28100,2460],[28550,2360],[29200,2180],[29700,1910],[30000,0],
  [30900,0],[31300,1980],[31660,2270],[31900,2040],[32220,2560],[32500,2260],
  [32950,2420],[33350,2160],[33600,2690],[34020,2570],[34320,3050],
  [35450,2590],[35850,2500],[36550,2760],[37430,2020],[38100,1820],[38440,1980],
  [38900,2150],[39500,2490],[40600,1820],[40940,2440],[41450,2680],
  [42000,2950],[42480,2270],[42850,2790],[43530,2380],[43900,2790],
  [44050,2390],[44850,3160],[45480,2240],[45660,0],[45860,0],
  [46050,2400],[46220,2650],[46440,2160],[46720,2960],[46990,2380],
  [47320,3160],[47570,2660],[47880,3030],[48210,2620],[48500,2860],
  [49100,2390],[49520,2840],[50000,2320],[50750,2640],[51400,2090],[52060,2250],
  [52900,1700],[53600,0],[54460,0],[54850,1870],[55120,2240],[55490,2060],
  [55800,2280],[56090,2040],[56450,2390],[56710,1950],[57000,2510],[57340,2690],
  [57760,2130],[58170,2650],[58850,2860],[59700,2200],[60170,2360],
  [61600,1710],[62450,0],[62950,0],[63300,2120],[63560,2510],
  [64100,2670],[64600,2870],[65150,3000],[65500,2640],[65950,3000],
  [66290,3220],[66800,2840],[67280,2250],[67560,2590],[68170,2810],[68640,2630],[68930,2300],[69330,2800],
  [69800,2230],[70270,2640],[71300,2110],[72000,1820],[72650,2490],
  [73520,2010],[74200,1700],[74540,1930],[74830,1810],[75060,2020],[75550,2080],
  [76050,2350],[76600,2080],[77700,1830],[78100,1840],[78600,1630],[79200,0],[82400,0],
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

function pressure(ms) {
  const j = breath.findIndex(([t]) => t >= ms);
  if (j <= 0) return 0;
  const [a,p] = breath[j-1], [b,q] = breath[j];
  const u = (ms-a)/(b-a);
  const arc=p+(q-p)*u*u*(3-2*u);
  return arc + (Math.min(1,Math.max(0,(arc-1800)/500))*gestures[ms/25 % gestures.length]);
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
  [42300,0],[42980,32],[43580,0],[44220,42],[44980,67],[45550,0],
  [46100,0],[46330,34],[46520,1],[46800,40],[47050,15],[47350,72],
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
const support = [1650,1850,2050,2300,2600,3000,3250];
const seats = new Map(Object.entries({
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
function posture(notes,ms,p){
  function seat(n){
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
function opening(ms,notes) {
  const j=Math.max(1,give.findIndex(([t])=>t>=ms));
  const [a,x]=give[j-1],[b,y]=give[j];
  const arc=x+(y-x)*(.5-.5*Math.cos(Math.PI*(ms-a)/(b-a)));
  const load=movement[ms/25%movement.length];
  // From no pressure to a supported phrase the jaw yields only while
  // blowing. Resist biting through a crescendo. The lip yields part
  // of the static closure above mezzo forte (12.4 MPa/m reference).
  const p=pressure(ms), engaged=Math.min(1,p/1500);
  const relief=Math.max(0,p-2500)/12.4;
  // The longer posture already carries part of the yielding movement.
  // Keep a quarter of the expressive excursion around one 25 µm step.
  const gesture=load+relief+arc+inflection(ms);
  const jaw=posture(notes,ms,p)+.25*(gesture-25);
  return Math.min(650,400+Math.max(0,jaw-400)*engaged)/1e6;
}
// Preparation times are separate from tongue clearance. The repeated notes
// use successive MIPCAT tongue-contact lengths read on P5 and P6. The brush
// forces are performance estimates. No reset between notes.
const touches=[37,30,42,26,40,31,36,27,44,31,23,29];
export function controls(notes, release) {
  const events = [];
  let previous, repeated=0;
  for (const {frame, index, attack} of notes) {
    const onset = attack === "breath", same=previous===index;
    const strong=onset || attack==="tongue";
    if (onset || attack === "tenuto" || attack === "tongue") {
      const duration=onset ? 180 : same ? touches[repeated++%touches.length] : attack==="tongue"?35:17;
      // Separate only the accented notes. In portato, feather the blade
      // and keep blowing through the touch. The attacks share a breath.
      const breathStart=onset && [19750,46050,54850].includes(frame/48);
      // Prepare the upper attacks with the tongue high. The reed is free
      // for 50 ms against Ee before the 35 ms transition back to Aw.
      // The wind engine carries both duct states through the transition.
      if(breathStart)events.push({at:frame-duration*48,tract:ee},{at:frame-40*48,tract:aw});
      const force=breathStart ? .014 : onset ? .2 : strong ? .018 : same ? .008 : .009;
      // Model a passing tongue contact over the gesture,
      // with only a brief maximum. Preparation seats the tongue fully.
      if(strong){
        events.push({at:frame-duration*48,tongue:force},
          {at:frame-(breathStart?90*48:release),tongue:0});
      }else{
        for(let step=0;step<=duration;step++){
          const fraction=Math.sin(Math.PI*step/duration);
          events.push({at:frame+(step-duration)*48, tongue:step===duration?0:
            force*fraction*fraction});
        }
      }
    }
    const lead=onset?100:attack==="tenuto" || attack==="tongue"?12:5;
    events.push({at:frame-lead*48, index});
    previous=index;
  }
  const period = rate/40;
  for (let at = 0; at < frames; at += period) events.push({at});
  const keys = events.sort((a,b) => a.at-b.at);
  let index = notes[0].index, tongue = 0, tract = aw;
  return keys.map(e => {
    tract = e.tract ?? tract;
    index = e.index ?? index;
    tongue = e.tongue ?? tongue;
    const ms = Math.floor(e.at/period)*25;
    const p=pressure(ms), q=pressure(ms+25);
    return { at:e.at, index, tongue, tract, p, q, a:opening(ms,notes), b:opening(ms+25,notes) };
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
      pos = api.wind_span(sample?0:start,sample?1:end,pads[index],tongue,frame%period,period,p,q,a,b);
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
export const starts=[2670,3320,22080,46490,58000,76000].map(ms=>ms*48);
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
export const captures=[2300,2670,3320,22080,27900,46050,46500,58000,66500,76000].map(ms=>(ms-45)*48);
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
