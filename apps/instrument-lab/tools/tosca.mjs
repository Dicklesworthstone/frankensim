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
export const warm = (1<<25) | 262144 | 32768 | 2097152 | 1024 | (1<<26) | 8192;
export const ambient = warm | 8;
export const solid = warm + 2**30, thin = warm + 2**31, gold = warm + 3*2**30;

// Phrase arcs in ms and Pa. The score supplies the dynamics. The pressure
// range and pickup/release times are based on MIPCAT clarinet gestures.
// The long line and the individual breaths are separate decisions. These
// pressure knots express the singer's accents, preparation and withdrawals.
// The tongue and pads have their own clocks below.
const breath = [
  [0,0],[1930,0],[2300,1920],[2480,2140],[2920,1990],[3230,1810],
  [3460,2350],[3810,2570],[4200,2120],[4490,2460],[5270,2000],
  [5690,2680],[6210,2480],[6540,3110],[7040,2750],[7480,2540],[7900,2180],
  [8200,2650],[9280,2110],[10430,1730],[10770,1920],[11100,1850],[11500,2230],
  [12590,2100],[13540,1780],[13790,2310],[14440,2510],[15170,2840],
  [15850,2480],[16700,2070],[17200,1820],[17400,0],[17600,0],[17950,2180],
  [18170,2440],[18400,2220],[19000,2860],[19385,2470],[19530,0],
  [19750,2340],[19970,2630],[20300,2300],[20600,2740],[20970,2370],
  [21250,2940],[21700,2640],[21960,2870],[22610,3350],[23250,2770],
  [23710,3060],[24220,2610],[25050,2370],[25590,2620],[26200,2040],
  [26710,2370],[27740,1910],[28100,2080],[29500,1690],[30100,0],
  [30900,0],[31300,1980],[31580,2250],[31900,1890],[32220,2570],[32500,2220],
  [32950,2420],[33350,2160],[33600,2690],[34020,2570],[34320,3050],
  [35450,2220],[35850,2420],[36600,2130],[38100,1790],[38440,1980],
  [38900,2350],[39500,2220],[40570,1870],[40940,2470],[41450,2680],
  [42000,2950],[42480,2270],[42850,2790],[43530,2380],[43900,2790],
  [44400,3070],[45150,3400],[45590,2790],[45750,0],[45840,0],
  [46050,2410],[46250,2870],[46440,2710],[46670,3200],[46990,2980],
  [47240,3360],[47570,2810],[47880,3120],[48210,2510],[48500,2980],
  [49100,2390],[49520,2840],[50000,2250],[50300,2770],[51600,2220],
  [52900,1700],[53600,0],[54460,0],[54850,1870],[55120,2240],[55490,2060],
  [55750,2390],[56090,2150],[56350,2720],[56710,2110],[57090,2630],
  [57760,2230],[58170,2650],[58850,2860],[59700,2200],[60170,2360],
  [61600,1710],[62450,0],[62950,0],[63300,2120],[63560,2510],
  [64100,2670],[64600,2870],[65150,3000],[65500,2640],[65950,3000],
  [66680,3380],[67560,2640],[68170,3020],[68820,2380],[69330,2800],
  [69800,2230],[70270,2640],[71300,2110],[72000,1820],[72520,2300],
  [73600,1950],[74200,1700],[74540,1930],[74830,1810],[75060,2200],[75450,2040],
  [76700,1850],[78100,1730],[78600,1550],[79200,0],[82400,0],
];
// Keep small, fast fluctuations from real blowing at their recorded
// cadence. Exclude attacks and releases. Never wrap a gesture in a note.
const gestures = read("descriptions/clarinet/performances/mozart-blowing.tsv")
  .filter(line => /^[0-9]/.test(line)).map(line => {
    const p = line.split("\t")[4].split(" ").map(Number);
    return p.map((v,i) => {
      const local=p.slice(i-10,i+11);
      return local.length===21 && Math.min(...local)>1800
        ? v-local.reduce((s,x)=>s+x,0)/21 : 0;
    });
  }).flat();

function pressure(ms) {
  const j = breath.findIndex(([t]) => t >= ms);
  if (j <= 0) return 0;
  const [a,p] = breath[j-1], [b,q] = breath[j];
  const u = (ms-a)/(b-a);
  const arc=p+(q-p)*u*u*(3-2*u);
  return arc + (arc>=2000 ? gestures[ms/25 % gestures.length] : 0);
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
function opening(ms) {
  const load=movement[ms/25%movement.length];
  // From no pressure to a supported phrase the jaw yields only while
  // blowing. Resist biting through a crescendo. The lip yields part
  // of the static closure above mezzo forte (12.4 MPa/m reference).
  const p=pressure(ms), engaged=Math.min(1,p/1800);
  const relief=Math.max(0,p-2500)/12.4;
  return Math.min(650,400+Math.max(0,10+load+relief)*engaged)/1e6;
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
      const force=strong ? .2 : same ? .010 : .015;
      // Model a passing tongue contact over the gesture,
      // with only a brief maximum. Preparation seats the tongue fully.
      if(strong){
        events.push({at:frame-duration*48,tongue:force},
          {at:frame-release,tongue:0});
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
  let index = notes[0].index, tongue = 0;
  return keys.map(e => {
    index = e.index ?? index;
    tongue = e.tongue ?? tongue;
    const ms = Math.floor(e.at/period)*25;
    const p=pressure(ms), q=pressure(ms+25);
    return { at:e.at, index, tongue, p, q, a:opening(ms), b:opening(ms+25) };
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
export function solve({flags=warm, sealed=false, length=frames, notes=score, alloyControl=false, geometry=()=>{}, observe=()=>{}}={}) {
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
  let j = 0;
  for (let t=0; t<length; t+=block) {
    let pos = 0, start = 0;
    while (start < block) {
      const frame = t+start;
      while (events[j+1]?.at <= frame) j++;
      const {index,tongue,p,q,a,b} = events[j];
      const end = Math.min(block, (events[j+1]?.at ?? Infinity)-t);
      if (Math.min(a,b) < api.wind_minimum_rest()) throw Error("Unreachable lip setting");
      if(frame%period===0){
        const k=frame/period;
        if(!api.wind_stand(...stand(k-1),...stand(k),...stand(k+1),...stand(k+2),0))
          throw Error("Invalid stand trajectory at "+frame);
      }
      pos = api.wind_span(start,end,pads[index],tongue,frame%period,period,p,q,a,b);
      if (!pos) throw Error("Wind span refused at " + frame);
      start=end;
    }
    observe(t,new Float32Array(api.memory.buffer,pos,side+36*block));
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
  let layout, k=0;
  solve({flags,sealed,geometry: profile=>{ layout=profile; },observe(t,row) {
    // Full directional direct pressures at the spot, and the separated
    // bell component for the side and spot receivers. No feedback.
    const mic=side+29*block;
    moving.set(row.subarray(mic+5*block,mic+6*block),t);
    spot.set(row.subarray(mic,mic+block),t);
    flare.set(row.subarray(mic+block,mic+2*block),t);
    bell.set(row.subarray(side+2*block,side+3*block),t);
    axis.set(row.subarray(0,block),t);
    broad.set(row.subarray(side,side+block),t);
    for(let i=0;i<block;i++) {
      const base=side+3*block+26*i;
      incident[t+i]=row[base+25];
      ports.set(row.subarray(base,base+25),(t+i)*25);
    }
    for(let i=0;i<block;i+=stride) {
      const r=block+i/stride*width, f=t+i;
      trace.set([row[r],row[r+1],row[r+2],row[r+4],row[r+9]],f/stride*5);
      action.set([row[r+214],row[r+5],row[r+9],row[r+10],row[r+3]],f/stride*5);
      sweep.set([row[r+214]-row[r+1],row[r+4],row[r+2]],f/stride*3);
      if(f%interval===0) field.set(row.subarray(r,r+width),f/interval*width);
      if(f>=starts[k]) {
        const sample=(f-starts[k])/stride;
        field.set(row.subarray(r,r+width),(rows+k*burst+sample)*width);
        if(sample===burst-1) k++;
      }
    }
  }});
  if(k!==starts.length) throw Error("Incomplete sweeps");
  const take={flags,sealed,signature:parentFor(flags),engineHash:flags>=2**30?alloyHash:engineHash,frames,rate,files:{}};
  for(const [name,buffer] of Object.entries({layout,axis,broad,trace,ports,field,sweep,action,incident,spot,flare,bell,moving})) {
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
