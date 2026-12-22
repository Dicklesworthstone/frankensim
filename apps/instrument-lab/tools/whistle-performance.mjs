// Solve in a fresh directory. The receiver bank is a one-way coupling:
// each direction sees all openings at their own retarded times. An angular
// sample is never a time-shifted or filtered copy of another microphone.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {createHash} from "node:crypto";
import {instrument,columns} from "../src/tin-whistle/take.ts";
import {plan,observe,ratio,specimen,centre} from "../src/tin-whistle/concert.ts";
import {tick,ticksPerSecond} from "../src/tin-whistle/jig.ts";
import {playingDevice} from "./whistle-microscope.mjs";
import {playingCard} from "../src/tin-whistle/liveFingers.ts";

const [dir,id,command="probes"]=process.argv.slice(2);
import {assembly,inventory,loadWall} from "./whistle-wall.mjs";
const edition="25";
const types=["concert","clare","cool","sweep"];
const gold=id?.startsWith("gold-"),body=gold?id.slice(5):id;
if(!dir||!types.includes(body))throw Error("Give an output directory and one of "+types);
const count=17;
const start=Number(command),end=Number(process.argv[5]??count+2);
if(command==="probes"?process.argv.length>5:
    process.argv.length>6||!command.trim()||!Number.isInteger(start)||!Number.isInteger(end)||
    start<0||start>=end||end>count+2)throw Error("Invalid range");
const root=fileURLToPath(new URL("../",import.meta.url));
const read=s=>readFileSync(resolve(root,s));
const dest=resolve(dir,id);
const scale=body==="clare"?1:ratio;
const template=playingCard(specimen(read("../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim").toString(),scale,true));
const wasm=playingDevice();
const module=new WebAssembly.Module(wasm);
const original=instrument(module,template,"breath");
const wall=assembly(original.geometry,inventory(template,original.geometry),gold);
const card=loadWall(template,wall.area,body==="cool",wall);
const voice=point=>instrument(module,observe(card,point),"breath");
const v=voice(centre);
const {notes,controls}=plan(v.keys,body==="sweep"?"climb":"jig",scale,true);
const hash=b=>createHash("sha256").update(b).digest("hex");
const write=(f,b)=>writeFileSync(resolve(dest,f),b,{flag:"wx"});
const load=f=>readFileSync(resolve(dest,f));
const samples=controls.length*tick;
const rays=Array.from({length:count},(_,i)=>{
  const x=2*i/(count-1)-1;
  return [x*1000,1000*Math.sqrt(1-x*x),0];
});
// The instrument points 24 degrees below the room horizontal. Centre
// the horizontal 17 cm omni pair on the near observation position.
// This lets the free-field path and room pair compare the same seat.
const theta=24*Math.PI/180;
const pair=[-85,85].map(x=>[centre[0]+x*Math.cos(theta),centre[1],centre[2]+x*Math.sin(theta)]);
const identity={id,edition,scale,rate:48000,steps:controls.length,card:hash(card),
  commands:hash(JSON.stringify(controls)),solver:hash(wasm),rays,pair,wall};
const key=hash(JSON.stringify(identity));
function mic(at){
  const d=voice(at);
  const h=createHash("sha256");
  const sound=new Float32Array(samples);
  for(let j=0;j<controls.length;j++){
    const b=d.step(controls[j]);
    sound.set(b.subarray(0,tick),j*tick);
    fold(h,b);
  }
  if(h.digest("hex")!==source.fields)throw Error("Receiver feedback");
  if(!sound.every(Number.isFinite))throw Error("Bad wavefront");
  return sound;
}
function fold(h,b){
  // Exclude only the microphone in every telemetry row.
  for(let j=tick+164;j<b.length;j+=columns)b[j]=0;
  h.update(b.subarray(tick));
}
let source;
if(command==="probes"){
  mkdirSync(dest);
  const fields=createHash("sha256"),motion=createHash("sha256"),live=new Float32Array(controls.length*columns);
  const direct=new Float32Array(samples);
  const rows=16*ticksPerSecond;
  const page=new Float32Array(rows*columns);
  const envelope=new Float32Array(controls.length*111);
  let first=0;
  write("commands.json",JSON.stringify(controls));
  write("near.fsim",observe(card,centre));
  for(const [i,c] of controls.entries()){
    if(i===first)write("state"+first/ticksPerSecond,v.snapshot());
    const b=v.step(c);
    const pose=v.body.pose;
    if(!pose.every(Number.isFinite))throw Error("Invalid player state");
    motion.update(pose);
    if(!b.every(Number.isFinite)||b[0]!==b[tick+164])throw Error("Broken solver packet");
    direct.set(b.subarray(0,tick),i*tick);
    live.set(b.subarray(tick,tick+columns),i*columns);
    page.set(b.subarray(tick),(i-first)*columns*16);
    for(let k=0;k<=110;k++){
      let sum=0;
      for(let n=0;n<16;n++)sum+=b[tick+columns*n+16+k]**2;
      envelope[i*111+k]=Math.sqrt(sum/16);
    }
    fold(fields,b);
    if(i+1===controls.length || i-first+1===ticksPerSecond){
      write("page"+first/ticksPerSecond,page.subarray(0,(i-first+1)*16*columns));
      first=i+1;
    }
  }
  if(!direct.every(x=>Math.abs(x)<2.5))throw Error("Direct microphone headroom");
  write("notes.json",JSON.stringify(notes));
  write("body.fsim",card);
  write("geometry",v.geometry);
  write("direct",direct);
  write("frames",live);
  write("envelope",envelope);
  write("source.json",JSON.stringify({...identity,key,fields:fields.digest("hex"),motion:motion.digest("hex"),
    pcm:hash(direct),frames:hash(live),envelope:hash(envelope),geometry:hash(v.geometry),score:hash(JSON.stringify(notes))}));
  console.log(id,key,controls.length,"steps");
}else{
  source=JSON.parse(load("source.json"));
  if(source.key!==key)throw Error("Mixed cards, player or device");
  const list=[...pair,...rays];
  for(let k=start;k<end;k++){
    const wave=mic(list[k]);
    write("ray"+k,wave);
    write("ray"+k+".id",key+" "+hash(wave));
    console.log(id,k,list[k],hash(wave));
  }
}
