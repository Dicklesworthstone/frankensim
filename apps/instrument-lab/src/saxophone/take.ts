import {clamp,score} from "./card";
export const SR=48000,duration=44,samples=duration*SR;

// Split a short rest at its midpoint. A slur across a figure boundary
// has no rest to borrow. Use the same sample for both sides of the join.
export const figures=score.filter((n,i)=>score[i-1]?.group!==n.group).map((first,i,starts)=>{
  const following=starts[i+1];
  const previous=score[first.index-1];
  const last=score[(following?.index??score.length)-1]!;
  const from=Math.max(first.start-.085,previous?(previous.end+first.start)/2:0);
  const to=Math.min(last.end+.100,following?(last.end+following.start)/2:duration);
  return {group:first.group,start:first.start,from:Math.round(from*SR)/SR,to:Math.round(to*SR)/SR};
});
export function figureAt(t:number){
  for(let i=figures.length-1;i>0;i--)if(t>=figures[i]!.from)return figures[i]!;
  return figures[0]!;
}
function bounds(t:number):[number,number]{
  const {from,to}=figureAt(t);
  return [from,to];
}
export type Kind="brass"|"gold"|"shut";
export type Seat="front"|"bell"|"keys"|"house"|"direct";
export const versions=import.meta.env.SAX_TAKES as Record<Kind,string>&{wasm?:string;room?:string};
type Format={files:string[];rows:number;step:number;scale:number[];delta:0|2;lead?:number};
export type Page={data:Int16Array;rows:number;scale:number[];first:number};
export type Trace=Page|{rows:number;first:number;sample:(k:number,i:number)=>number};
type Manifest={
  kind:Kind;audio:Record<Seat,string>;peaks:number[];pa:number;
  overview:Format;tip:Format;air:Format;column:Format;
  tongue:number[];lay:number[];closures?:number[];fronts:number[];
};
export type Take={manifest:Manifest;overview:Page};
const sets=new Map<Kind,Promise<Take>>();
const manifests=new Map<Kind,Promise<Manifest>>();

export async function check(file:string,name:string,signal?:AbortSignal){
  const url="./takes/"+file+"."+name;
  let response=await fetch(url,{signal});
  if(response.status>=500)response=await fetch(url,{signal,cache:"reload"});
  if(!response.ok)throw Error("Could not load the "+name+" recording data");
  const bytes=await response.arrayBuffer();
  const sum=new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
  if(Array.from(sum,b=>b.toString(16).padStart(2,"0")).join("")!==file)
    throw Error("The performance changed while loading. Reload the studio.");
  return bytes;
}
async function page(f:Format,i:number,signal?:AbortSignal){
  const bytes=await check(f.files[i]!,"gzbin",signal);
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const planes=new Uint8Array(await new Response(stream).arrayBuffer());
  const n=f.rows*f.scale.length;
  if(planes.length!==2*n||(f.delta!==0&&f.delta!==2))throw Error("Incomplete physical probe data");
  const data=new Int16Array(n);
  for(let i=0;i<n;i++)data[i]=planes[i]!|(planes[i+n]!<<8);
  // Invert the modular differences for each column independently.
  for(let d=0;d<f.delta;d++){
    for(let i=0;i<n;i+=f.rows){
      for(let j=i+1;j<i+f.rows;j++)data[j]=data[j-1]!+data[j]!;
    }
  }
  // Early outlet packs carry one sample ahead and the rest behind.
  const lead=f.lead??Math.max(0,f.rows-f.step-1);
  return {data,scale:f.scale,first:i*f.step-lead,rows:f.rows};
}

// Fetch the next page while this one is still on screen. A fast
// scrub may outpace the network. Drop displaced requests and never
// let late arrivals replace the currently visible data.
export function probes(name:"tip"|"air"|"column",wake:()=>void,error:(e:unknown)=>void){
  type Entry={request:AbortController;page?:Page;failed?:boolean};
  const recent=new Map<string,Entry>();
  let current="";
  function get(data:Take,t:number,preview?:number){
    const {kind,[name]:format}=data.manifest;
    const index=(u:number)=>clamp(
      name==="column"?Math.floor(Math.round(u*SR)/format.step):Math.floor(u),0,format.files.length-1);
    const i=index(t),key=kind+i;
    if(current!==key&&recent.get(key)?.failed)recent.delete(key);
    current=key;
    function load(j:number){
      const id=kind+j;
      const entry=recent.get(id);
      if(entry){
        recent.delete(id);recent.set(id,entry);
        return entry.page;
      }
      if(recent.size>=4){
        const oldest=recent.keys().next().value!;
        recent.get(oldest)!.request.abort();
        recent.delete(oldest);
      }
      const request=new AbortController();
      const slot:Entry={request};
      recent.set(id,slot);
      void page(format,j,request.signal).then(p=>{
        if(request.signal.aborted)return;
        slot.page=p;if(current===id)wake();
      },e=>{
        if(request.signal.aborted)return;
        slot.failed=true;
        if(current===id)error(e);
      });
    }
    const visible=load(i);
    if(visible&&preview!==undefined&&index(preview)!==i)load(index(preview));
    return visible;
  }
  function retry(){if(recent.get(current)?.failed)recent.delete(current);}
  return {get,retry};
}

function describe(kind:Kind){
  if(!manifests.has(kind)){
    const loading=check(versions[kind],"json").then(bytes=>{
      const manifest=JSON.parse(new TextDecoder().decode(bytes)) as Manifest;
      if(manifest.kind!==kind)throw Error("Wrong physical model");
      return manifest;
    });
    manifests.set(kind,loading);loading.catch(()=>manifests.delete(kind));
  }
  return manifests.get(kind)!;
}

function take(manifest:Manifest){
  const {kind}=manifest;
  if(!sets.has(kind)){
    const loading=page(manifest.overview,0).then(overview=>({manifest,overview}));
    sets.set(kind,loading);loading.catch(()=>sets.delete(kind));
  }
  return sets.get(kind)!;
}

export const read=(p:Trace,k:number,i:number)=>{
  const n=clamp(i-p.first,0,p.rows-1);
  return "sample" in p?p.sample(k,p.first+n):p.data[p.rows*k+n]!*p.scale[k]!;
};

export function at(out:Float32Array,p:Page,t:number){
  const x=clamp(t*125,0,p.rows-1),i=Math.floor(x),a=x-i;
  for(let k=0;k<out.length;k++){
    const first=read(p,k,i);
    out[k]=k>=89&&k<318?first:first+a*(read(p,k,i+1)-first);
  }
  return out;
}

export function playhead(changed:()=>void,error:(e:unknown)=>void){
  let engine:AudioContext|undefined;
  let source:AudioBufferSourceNode|undefined;
  let target:AudioBuffer|undefined;
  const cache=new Map<string,Promise<AudioBuffer>>();
  let index=0,started=0,speed=1,repeat=false,waiting=false,want=false,serial=0;
  let selected:Take|undefined,seat:Seat="front";
  let region:[number,number]=[0,duration];
  const context=()=>engine??=new AudioContext({sampleRate:SR,latencyHint:"interactive"});
  function now(){
    if(!source)return index;
    const t=index+Math.max(0,engine!.currentTime-started)*speed;
    if(!repeat||t<region[1])return Math.min(duration,t);
    return region[0]+(t-region[0])%(region[1]-region[0]);
  }
  function stop(){
    index=now();
    if(source){source.onended=null;source.stop();source.disconnect();source=undefined;}
  }
  function begin(){
    if(!want||!target)return;
    stop();
    if(index>=duration)index=0;
    if(repeat&&(index<region[0]||index>=region[1]))index=region[0];
    const c=context();
    const node=source=c.createBufferSource();
    node.buffer=target;node.loop=repeat;node.loopStart=region[0];node.loopEnd=region[1];
    node.playbackRate.value=speed;
    node.connect(c.destination);
    started=c.currentTime;
    node.onended=()=>{
      if(source!==node)return;
      node.disconnect();source=undefined;want=false;index=duration;changed();
    };
    node.start(started,index);changed();
  }
  async function select(kind:Kind,next:Seat){
    const id=++serial;
    waiting=true;changed();
    try{
      const manifest=await describe(kind);
      if(serial!==id)return;
      const sha=manifest.audio[next];
      if(!cache.has(sha)){
        const c=context();
        const recording=check(sha,"flac").then(bytes=>c.decodeAudioData(bytes)).then(decoded=>{
          if(Math.abs(decoded.duration-duration)>1/SR||decoded.numberOfChannels!==2)
            throw Error("Incomplete stereo recording");
          return decoded;
        });
        cache.set(sha,recording);
        recording.catch(()=>cache.delete(sha));
      }
      const [buffer,data]=await Promise.all([cache.get(sha)!,take(manifest)]);
      if(id!==serial)return;
      stop();seat=next;target=buffer;selected=data;
      waiting=false;
      for(const key of cache.keys())if(cache.size>4&&key!==sha)cache.delete(key);
      if(want)begin();
    }catch(e){if(id===serial){waiting=false;if(!target)want=false;error(e);}}
    finally{changed();}
  }
  function seek(t:number,followFigure=false){
    stop();
    index=clamp(Math.round(t*SR),0,samples)/SR;
    if(followFigure)region=bounds(index);
    if(repeat&&(index<region[0]||index>=region[1]))repeat=false;
    if(want)begin();changed();
  }
  function play(next=!want){
    want=next;
    if(want){
      const c=context();
      void c.resume().catch(e=>{stop();want=false;error(e);changed();});
      begin();
    }else stop();
    changed();
  }
  function loop(selection:"off"|"all"|"figure"){
    stop();
    repeat=selection!=="off";
    region=selection==="figure"?bounds(index):[0,duration];
    if(repeat&&(index<region[0]||index>=region[1]))index=region[0];
    if(want)begin();changed();
  }
  return {select,context,now,seek,play,loop,
    rate(r:number){stop();speed=r;if(want)begin();changed();},
    get buffer(){return target;},get seat(){return seat;},get set(){return selected;},
    get wanted(){return want;},get playing(){return !!source;},get loading(){return waiting;},
    get looping(){return repeat?region:null;}};
}
