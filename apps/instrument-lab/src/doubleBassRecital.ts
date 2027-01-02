import type { Assembly } from "./celloLiveStage";
import type { Gesture } from "./celloPlayer";

export type XYZ=[number, number, number];
export type Pass=[onset:number,lane:number,digit:number,gesture:"!"|"*",station:number];
export type Note=[start:number, end:number, phrase:number, mark:string, stops:[lane:number, fret:number][]];
export type Body=Pick<Assembly,"posture"|"nut"|"bridge"|"radii"|"hair"|"spacing"|"slope"|"board"|"hall"|"tuning"> & {
  wires:{length:number;tension:number;density:number;rigidity:number}[];
  sections:[y:number,width:number,face:number,flat:number,crown:number[]][];
  after:number; tailpiece:number; heel:number; radius:number; ribbon:number;
  head:XYZ[]; pin:[number,number]; blocks:XYZ[]; corners:[number,number][][];
  cards:{pluck:number;finger:number[];travel:XYZ;effusivity:number;grip:number[]};
  free?:Pass[];
  notes?:Note[];
};
export type Observations={
  plates:[number,number]; hz:number[]; nodes:number; modes:number;
  airRate:number; plateRate:number; flexRate:number; c:number; angles:number[];
  tiles:[number,number][]; contacts:number[][]; origin:XYZ;
};
export type Take=Body & {
  gold:boolean; seconds:number; rate:number; scalePa:number; page:number;
  modes:number; peaks:number[]; phrases:[number,string,number][]; notes:Note[];
  plucks:[number,number][]; seats:string[]; files:Record<string,string[]>;
  fields?:Observations;
};
declare const __DB_RECITAL__:{takes:Record<string,string>; shell:string};
export const catalogue=__DB_RECITAL__;
export const names=["E₁","B₁","E₂","A₂"];
export const seatNames:Record<string,string>={
  pair:"Front row · stereo", wing:"Audience left", desk:"Audience right", ear:"At the shoulder", stalls:"Stalls · 10.5 m"
};
export const materialNames:Record<string,string>={wood:"Spruce & maple",gold:"14K gold",quiet:"Damped opens"};

export function timeLabel(sec:number) {
  const second=Math.floor(sec);
  return Math.floor(second/60)+":"+String(second%60).padStart(2,"0");
}

export function pitch(note:number) {
  const key=Math.round(note),cents=Math.round((note-key)*100);
  const name=["C","C♯","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][key%12]!+(Math.floor(key/12)-1);
  return cents?name+(cents<0?" −":" +")+Math.abs(cents)+"¢":name;
}

export function findAt<T>(list:T[],time:number,start:(entry:T)=>number) {
  let lo=0,hi=list.length;
  while(lo<hi){
    const k=(lo+hi)>>>1;
    if(start(list[k]!)<=time)lo=k+1;
    else hi=k;
  }
  return Math.max(0,lo-1);
}

export async function bytes(url:string) {
  // Retry one interrupted body or transient server error. Missing assets
  // and explicit refusals must be reported immediately.
  for(let pass=0;;pass++){
    let response:Response|undefined;
    try{
      response=await fetch(url,{signal:AbortSignal.timeout(12000)});
      if(response.ok)return await response.arrayBuffer();
    }catch(e){if(pass)throw e;continue;}
    if(pass||response.status<500)throw Error("Cannot load "+url+" ("+response.status+")");
  }
}

export async function unpack(url:string) {
  const data=await bytes(url),v=new Uint8Array(data);
  if(v[0]!==31||v[1]!==139)return data;
  const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

export async function readTake(key:string):Promise<Take> {
  const t:Take=await new Response(await bytes(catalogue.takes[key]!)).json();
  if(t.rate!==48000||!t.files.pair||!t.files.hand||!t.files.edge||!t.seconds)
    throw Error("Missing recital channels");
  return t;
}

/** Evict complete pages only. A slow request for a preceding seat can
 * finish but cannot replace the one under the playhead. */
export class Pages<T>{
  private items=new Map<string,T>();
  private pending=new Map<string,Promise<T>>();
  constructor(private limit:number,private read:(url:string)=>Promise<T>){}
  get(url:string){
    const value=this.items.get(url);
    if(value!==undefined){
      this.items.delete(url);
      this.items.set(url,value);
    }
    return value;
  }
  remember(url:string,v:T){
    this.items.delete(url);
    this.items.set(url,v);
    if(this.items.size>this.limit)this.items.delete(this.items.keys().next().value!);
    return v;
  }
  load(url:string){
    const ready=this.get(url);
    if(ready!==undefined)return Promise.resolve(ready);
    const existing=this.pending.get(url);
    if(existing)return existing;
    const p=this.read(url).then(v=>this.remember(url,v)).finally(()=>this.pending.delete(url));
    this.pending.set(url,p);
    return p;
  }
}

// Native records use [posture (48), limbs (84), pad (24), loads (80)].
// Pose and gauges are at 200 Hz. The two-bit contact state of every
// strip travels on its own 96 kHz clock, including in a pause.
const width=236;
const records=new Pages(6,async url=>{
  const raw=new Float32Array(await unpack(url));
  const count=raw.length/width, data=new Float32Array(raw.length);
  if(!Number.isInteger(count))throw Error("Truncated movement page");
  for(let k=0;k<width;k++)for(let j=0;j<count;j++)data[j*width+k]=raw[k*count+j]!;
  return data;
});
const edges=new Pages(6,async url=>new Uint16Array(await unpack(url)));
export function pageAt(t:Take,sec:number) {
  return Math.max(0,Math.min(t.files.pair!.length-1,Math.floor(sec/t.page)));
}

export function movement(t:Take,i:number) {
  const a=t.files.hand![i]!,b=t.files.edge![i]!;
  return Promise.all([records.load(a),edges.load(b)]).then(([body,bits])=>{
    records.remember(a,body);
    edges.remember(b,bits);
    return [body,bits] as const;
  });
}

export function contactPage(t:Take,i:number){return edges.load(t.files.edge![i]!);}

/** The history and edge strip straddle page boundaries. Request only
 * the adjacent channel actually visible, including after a random seek. */
export function margin(t:Take,s:number,refresh:()=>void,report:(e:unknown)=>void){
  const i=pageAt(t,s), u=s-i*t.page;
  function request<T>(cache:Pages<T>,url?:string){
    if(url&&!cache.get(url))void cache.load(url).then(refresh,report);
  }
  if(u<1)request(records,t.files.hand![i-1]);
  if(u<.012)request(edges,t.files.edge![i-1]);
  if(u>t.page-.012)request(edges,t.files.edge![i+1]);
}

export type Frame={
  time:number; hand:Float32Array; pose:Float32Array; meter:Float32Array;
  bits:number; edges:Uint16Array; step:number; primary:number; page:number;
  record:Float32Array; gesture?:Gesture; transfer?:number;
  preceding?:Float32Array; left?:Uint16Array; right?:Uint16Array;
};

/** Convert a native host record to the joint and wire layout used by
 * liveHands. Keep the 16 tensions separate from the passing digit. */
export function toHand(p:Float32Array,m:Float32Array){
  const hand=new Float32Array(192);
  for(let i=0;i<4;i++){
    const k=i*16;
    hand.set([m[k+11]!,m[k+13]!,m[k+15]!,m[k+14]!,m[k+12]!,m[k+10]!,m[64+i]!],7*i);
    hand.set(m.subarray(k,k+2),76+2*i);
  }
  hand.set(p.subarray(0,48),28);
  hand.set(p.subarray(48,116),84);
  hand[152]=-1;
  hand.set(p.subarray(132,156),156);
  return hand;
}

export function frame(t:Take,time:number):Frame|undefined{
  const page=pageAt(t,time),local=time-page*t.page;
  const record=records.get(t.files.hand![page]!),states=edges.get(t.files.edge![page]!);
  if(!record||!states)return;
  const step=Math.max(0,Math.min(Math.floor(local*96000+1e-6),states.length-1));
  const at=Math.floor(step/480)*width;
  const pose=record.subarray(at,at+156),meter=record.subarray(at+156,at+width);
  let primary=Math.min(3,Math.max(0,Math.round(pose[5]!))),peak=0;
  for(let i=0;i<4;i++){
    const k=16*i,load=meter[k]!+meter[k+1]!+Math.hypot(meter[k+6]!,meter[k+7]!);
    if(load>peak){primary=i;peak=load;}
  }
  const preceding=local<1&&page>0?records.get(t.files.hand![page-1]!):undefined;
  const left=local<.012&&page>0?edges.get(t.files.edge![page-1]!):undefined;
  const right=local>t.page-.012&&t.files.edge![page+1]?edges.get(t.files.edge![page+1]!):undefined;
  return {time,hand:toHand(pose,meter),pose,meter,bits:states[step]!,edges:states,step,primary,page,record,preceding,left,right};
}
