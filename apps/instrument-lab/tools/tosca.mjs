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
export const hash = bytes => createHash("sha256").update(bytes).digest("hex");
export const engineHash = hash(wasm);
export const rate = 48000, frames = 82400 * 48, width = 495;
const block = 128, stride = 8, side = block + 16 * width;
// 4C section, separated jet, mutual radiation, Aw tract, Forestone beam.
export const warm = (1<<25) | 262144 | 32768 | 2097152 | 1024 | (1<<26) | 8192;
export const ambient = warm | 8;

// Phrase arcs in ms and Pa. The score supplies the dynamics. The pressure
// range and pickup/release times are based on MIPCAT clarinet gestures.
const breath = [
  [0,0],[2000,0],[2300,1780],[2880,1990],[3300,1920],[5100,2280],[6500,2970],
  [8000,2500],[10450,1810],[11400,2050],[14200,2760],[15600,2160],
  [16900,1920],[17150,1830],[17500,0],[17700,0],[17950,2030],[19200,2770],
  [19350,2410],[19540,0],[19750,2580],[21960,3370],
  [23100,3500],[24100,2900],[26300,2420],[27900,2100],[29400,1730],
  [30200,0],[30900,0],[31300,1840],[32500,2210],[34200,2800],
  [36100,2510],[38300,1820],[40100,2290],[42480,3180],[44500,3400],
  [45600,3100],[45850,0],[46050,2980],[47500,3220],[48300,2950],
  [50000,2620],[52500,1840],[53900,0],[54500,0],[54850,1960],
  [56100,2230],[57900,2740],[58900,2850],[60200,2290],[61600,1720],
  [62500,0],[63000,0],[63300,1990],[65000,2850],[66900,3360],
  [67900,3450],[69200,3080],[70200,2810],[72400,2160],[75000,1940],
  [76500,1880],[78500,1780],[79200,0],[82400,0],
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

// Hold the lip setting at the geometry's first admissible 10 µm step.
export function controls(notes, release) {
  const events = [];
  for (const {frame, index, attack} of notes) {
    const onset = attack === "breath";
    events.push({at:frame-(onset ? 100 : 5)*48, index});
    if (onset || attack === "tenuto" || attack === "tongue") {
      events.push({at:frame-(onset ? 180 : 26)*48, tongue:.2}, {at:frame-release, tongue:0});
    }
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
    return { at:e.at, index, tongue, p, q, a:.0004, b:.0004 };
  });
}

export function solve({flags=warm, length=frames, notes=score, geometry=()=>{}, observe=()=>{}}={}) {
  const api = new WebAssembly.Instance(module,{}).exports;
  const ptr = api.wind_init(flags,.5);
  const header = new Float32Array(api.memory.buffer,ptr,10);
  if (!ptr || ![19,rate,block,stride,width,152,24].every((x,i)=>header[i]===x))
    throw Error("Wind layout mismatch");
  const count=10+(header[7]+24)*4+2+136*13+5*24+6;
  geometry(new Float32Array(api.memory.buffer,ptr,count).slice());
  const events = controls(notes,api.wind_release_frames());
  const pads = fingerings.map((_,i) => api.wind_fingering(i));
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
export const signature = hash(JSON.stringify({engineHash,score,player:controls(score,240),
  interval,burst,starts,rate,frames,width}));

function audition(dir, flags) {
  mkdirSync(dir);
  const axis = new Float32Array(frames), broad = new Float32Array(frames);
  const trace = new Float32Array(frames/stride*5), ports=new Float32Array(frames*25);
  const sweep = new Float32Array(frames/stride*3);
  const rows = Math.ceil(frames/interval);
  const field = new Float32Array((rows+starts.length*burst)*width);
  let layout, k=0;
  solve({flags,geometry: profile=>{ layout=profile; },observe(t,row) {
    axis.set(row.subarray(0,block),t);
    broad.set(row.subarray(side,side+block),t);
    for(let i=0;i<block;i++) {
      const base=side+3*block+26*i;
      ports.set(row.subarray(base,base+25),(t+i)*25);
    }
    for(let i=0;i<block;i+=stride) {
      const r=block+i/stride*width, f=t+i;
      trace.set([row[r],row[r+1],row[r+2],row[r+4],row[r+9]],f/stride*5);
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
  const take={flags,signature,engineHash,frames,rate,files:{}};
  for(const [name,buffer] of Object.entries({layout,axis,broad,trace,ports,field,sweep})) {
    take.files[name]=hash(buffer);
    writeFileSync(join(dir,name+".f32"),buffer,{flag:"wx"});
  }
  writeFileSync(join(dir,"take.json"),JSON.stringify(take),{flag:"wx"});
  console.log(take);
}
if (process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url) {
  audition(process.argv[2],Number(process.argv[3]??warm));
}
