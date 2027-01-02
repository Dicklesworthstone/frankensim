import {digestOf, fetched, gunzip, named} from "../arrivingParts";
import {readPlayer, type Gesture, type Player} from "../celloPlayer";
import type {Meta as Bowed} from "../violinReplay";

export type Version = "wood" | "gold" | "damped";
type Catalog = {takes:Partial<Record<Version,string>>; pages:string[]; shell:string; live:boolean};
declare const __VIOLA__:Catalog;
export const catalog=__VIOLA__;
export type Triple=[number,number,number];
export type Head=[ms:number,bar:number,page:number,y:number,left:number,right:number,x:number,
  sounding:string,end:number,strings:number[],printed:string];
export type Setup={bridge:Triple[];nut:Triple[];wires:number[][];radii:number[];tuning:number[];gold:boolean};
export type Take=Setup & {
  rate:number;seconds:number;chunk:number;levels:number;step:number;stride:number;
  bars:number[];heads:Head[];notes:[number,number,number,number][];
  mics:string[];player:string[];motion:string[];traces:string[];scales:number[][];modes:string;
  sites:number;nBridge:number;frequencies:number[];rates:number[];volume:Bowed["volume"];
  work:number[];peaks:number[];envelope:number[];
  room:{room:Triple;source:Triple;platform:[number,number,number,number];panelling:number;seats:Triple[]};
  bands:string[];files:{player:string[];motion:string[];traces:string[];modes:string;bands:string[]}
};
export const clamp=(x:number,lo:number,hi:number)=>Math.min(hi,Math.max(lo,x));
export const names=(m:Setup)=>m.tuning.map(k=>["C","C♯","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][k%12]!);
export const colors=["#f5a76e","#65dfc6","#98bfff","#f0acda"];
export const positions=["Stereo pair · 2.4 m","Stalls · 10.3 m","Gallery · 19.2 m"];
export const timecode=(seconds:number)=>Math.floor(seconds/60)+":"+String(Math.floor(seconds%60)).padStart(2,"0");
export const accidentals=(s:string)=>s.replaceAll("#","♯").replaceAll("b","♭").replace(/\+(?! )/g," + ");
export function headAt(take:Take,t:number){
  const a=take.heads;
  let i=0,j=a.length;
  while(i+1<j){
    const mid=(i+j)>>1;
    if(a[mid]![0]<=1000*t)i=mid; else j=mid;
  }
  return i;
}
export async function metadata(version:Version):Promise<Take>{
  const url=catalog.takes[version];
  if(!url)throw Error("This material isn't installed");
  const take:Take=JSON.parse(new TextDecoder().decode(await named(url)));
  const n=Math.ceil(take.seconds/take.chunk);
  if(take.rate!==96000||take.step!==16||take.stride!==48||take.heads.length!==895||
     take.motion.length!==n||take.traces.length!==n||take.player.length!==n||take.bars.length!==237||
     take.gold!==(version==="gold"))throw Error("The score and the performance clock disagree");
  return take;
}

async function read(file:string,hash:string,signal:AbortSignal,urgent:boolean){
  for(let i=0;i<2;i++){
    const data=await gunzip(await fetched(file,{signal,cache:i?"reload":"default",priority:urgent?"high":"low"}));
    if(await digestOf(data.buffer as ArrayBuffer)===hash)return data.buffer as ArrayBuffer;
  }
  throw Error("Mismatched recording of "+file);
}
export type Basis={skin:Float32Array;bridge:Float32Array};
export type Frame={ms:number; row:Float32Array; gesture:Gesture; distance?:number};
type Motion={positions:Float32Array;player:Player};
export class Trace {
  readonly flags:Uint8Array;
  readonly signals:Int16Array;
  readonly frames:number;
  constructor(data:ArrayBuffer,readonly start:number,readonly count:number,
              readonly scale:number[],readonly step:number){
    this.frames=count/step;
    if(data.byteLength!==count+2*this.frames*scale.length)throw Error("Truncated contact strip");
    this.flags=new Uint8Array(data,0,count);
    this.signals=new Int16Array(data,count);
  }
  contains(sample:number){return sample>=this.start&&sample<this.start+this.count}
  code(sample:number){return this.flags[sample-this.start]??0}
  at(sample:number,channel:number){
    if(!this.contains(sample))return 0;
    return this.signals[channel*this.frames+Math.floor((sample-this.start)/this.step)]!*this.scale[channel]!;
  }
}

// One contiguous sound file owns the transport. Display data can be
// discarded or loaded in any order without pausing or seeking that file.
export function archive(take:Take,ready:()=>void,problem:(e:unknown)=>void){
  const frames=new Map<number,Motion>(),traces=new Map<number,Trace>();
  const spectra=new Map<number,Uint8Array>(),loading=new Map<string,AbortController>();
  const retry=new Map<string,number>();
  let basis:Basis|undefined,closed=false;
  function request<T>(key:string,load:(s:AbortSignal)=>Promise<T>,use:(t:T)=>void){
    if(closed||loading.has(key)||(retry.get(key)??0)>performance.now())return;
    const controller=new AbortController();
    loading.set(key,controller);
    void load(controller.signal).then(result=>{
      if(controller.signal.aborted)return;
      use(result);
      retry.delete(key);
      ready();
    }).catch(e=>{
      if(controller.signal.aborted)return;
      retry.set(key,performance.now()+2200);
      problem(e);
      setTimeout(()=>{if(!closed)ready()},2250);
    }).finally(()=>{if(loading.get(key)===controller)loading.delete(key)});
  }
  const n=take.motion.length,per=take.chunk*take.rate;
  const samples=(i:number)=>Math.min(per,take.seconds*take.rate-i*per);
  const page=(t:number)=>clamp(Math.floor(t/take.chunk),0,n-1);
  function window(t:number,scopes:boolean,shape:boolean,playing:boolean,spectrum=false){
    const index=page(t);
    for(const cache of [frames,traces,spectra])for(const i of cache.keys())if(Math.abs(i-index)>1)cache.delete(i);
    for(const [k,c] of loading)if(k!=="basis"&&Math.abs(Number(k.slice(1))-index)>1){
      c.abort();loading.delete(k);
    }
    const files=take.files;
    if(shape&&!basis)request("basis",s=>read(files.modes,take.modes,s,true),data=>{
      const size=take.sites*12;
      if(data.byteLength!==4*(size+take.nBridge*36))throw Error("Incompatible shell basis");
      basis={skin:new Float32Array(data,0,size),bridge:new Float32Array(data,4*size)};
    });
    for(const i of [index,index+1,index-1]){
      if(i<0||i>=n)continue;
      const now=i===index;
      if(spectrum&&!spectra.has(i))request("s"+i,
        s=>read(files.bands[i]!,take.bands[i]!,s,now),bytes=>{
          if(bytes.byteLength!==take.mics.length*samples(i)*50/take.rate*1024)throw Error("Wrong spectrum clock");
          spectra.set(i,new Uint8Array(bytes));
        });
      if(!now&&!(playing&&i>index)&&!(scopes&&Math.abs(t-i*take.chunk-(i<index?take.chunk:0))<.18))continue;
      if(!frames.has(i))request("m"+i,async s=>{
        const [motion,gesture]=await Promise.all([
          read(files.motion[i]!,take.motion[i]!,s,now),
          read(files.player[i]!,take.player[i]!,s,now)
        ]);
        const positions=new Float32Array(motion);
        if(positions.length!==samples(i)*100/take.rate*take.stride)throw Error("Truncated motion");
        const player=await readPlayer(gesture,{player:take.player[i],count:3*samples(i)*1000/take.rate});
        return {positions,player};
      },m=>frames.set(i,m));
      if(scopes&&!traces.has(i))request("t"+i,
        s=>read(files.traces[i]!,take.traces[i]!,s,now),
        bytes=>traces.set(i,new Trace(bytes,i*per,samples(i),take.scales[i]!,take.step)));
    }
  }
  const row=(t:number)=>{
    const i=page(t),data=frames.get(i);
    if(!data)return;
    const k=clamp(Math.floor((t-i*take.chunk)*100+.000001),0,data.positions.length/take.stride-1);
    return data.positions.subarray(k*take.stride,(k+1)*take.stride);
  };
  return {take,window,row,
    frame(t:number):Frame|undefined{
      const i=page(t),data=row(t);
      if(data)return {ms:1000*t,row:data,gesture:frames.get(i)!.player.at(1000*(t-i*take.chunk))};
    },
    basis:()=>basis,
    trace:(sample:number)=>traces.get(Math.floor(sample/per)),
    spectrum(t:number,seat:number){
      if(t<0||t>=take.seconds)return;
      const i=page(t),bands=spectra.get(i);
      if(!bands)return;
      const frame=clamp(Math.floor((t-i*take.chunk)*50+.0001),0,samples(i)*50/take.rate-1);
      const a=seat*bands.length/take.mics.length+1024*frame;
      return bands.subarray(a,a+1024);
    },
    dispose(){closed=true;for(const c of loading.values())c.abort();frames.clear();traces.clear();spectra.clear();basis=undefined}
  };
}
export type Archive=ReturnType<typeof archive>;
