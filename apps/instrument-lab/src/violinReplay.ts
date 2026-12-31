// Read-only views of a paired mechanical and acoustic solve.
import {readPlayer,type Gesture} from "./celloPlayer.ts";
import {insist,insistOn,LineError} from "./insist.ts";
// length: bytes after decompression. size: bytes of an uncompressed part.
type Asset={url:string;sha:string;length?:number;size?:number};
type Source={field:Asset;detail:Asset[];blocks:Asset[][];audio:string;gallery:string;box:string;cycles:Asset[];pages:Asset[];
  cavityHz?:number;plates?:"Betts"|"Guarneri";
  hands?:{hash:string;ms:number;parts:(Asset & {player:string})[]};
  seek:{skip:number;header:Asset}[];lowest:number;joules:number;peaks:number[];energy:number[]};
declare const __VIOLIN__:Source[];
export const catalog:Source[]=typeof __VIOLIN__==="undefined"?[]:__VIOLIN__;
export const names=["G","D","A","E"];
export const open=[55,62,69,76];
export const palette=["#f4af6d","#86dccc","#91baff","#e4a3cf"];
// Modal surface integrals times signed velocities, in mL/s.
// Use the same modal selection for both aperture and wall terms.
export function volumeFlow(m:Meta,row:Float32Array,mode:number){
  const integrate=(v:number[])=>mode<0?v.reduce((s,x,i)=>s+1e6*x*row[18+i]!,0):1e6*v[mode]!*row[18+mode]!;
  const {holes,top,back,rib}=m.volume;
  const flows=holes.map(h=>integrate(h.flow));
  const air=flows[0]!+flows[1]!, wood=integrate(top)+integrate(back)+integrate(rib);
  return {flows,air,wood,total:air+wood};
}
export type Note=[number,number,number,number];
type Flow={holes:{point:number[];flow:number[]}[];top:number[];back:number[];rib:number[]};
type Unison={index:number;load:number[];rms:number[];envelope:[number,number][][]};
export type Meta={material?:"gold-14k-px0314";tuning?:number[];density?:number;plateKg?:number;proofMPa?:number;stressMPa?:number[];volume:Flow;nut:number[][];bridge:number[][];station:number[];radii:number[];hair:number;
  samples:number;rate:number;vertices:number;bars:number[];hz:number[];slipPeak:number;audio:string;unisons?:Unison[];
  gallery:string;box:string;cycles:[number,number][];notes:Note[];modes:number;nodes:number;limits:number[];qscale:number[];room:[number,number,number];
  directions:number[][];hull:number[][];watts:number[];frequencies:number[];radiated:number;work:number;
  source:[number,number,number];seats:number[][];steel:boolean;scale:number;concert?:boolean;player?:string;
  graduation?:{scan:string;nodes:Record<string,number[]>;bridgeDepth?:number[]};
  sleeve?:{string:number;distance:number;mass:number};
  // Two cardioids at an angle in the first room, or the pair of the recital's
  // hall, which also has a platform and seats.
  front?:"ortf"|"pair";capsules?:{point:number[];axis?:number[]}[];
  platform?:[x0:number,x1:number,z0:number,z1:number];panelling?:number};
type Detail={first:number;frames:Float32Array;slip:Int8Array;q:Int8Array;levels:Uint8Array};
export type Field=Detail & {meta:Meta;shape:Float32Array;envelope:Float32Array;detail:PageWindow<Detail>;
  hands?:{at:(ms:number)=>Gesture|undefined;dispose:()=>void};
  bridge:Float32Array;scope:Probes;directivity:Float32Array;carry:Uint8Array};
export const noteName=(midi:number)=>["C","C♯","D","E♭","E","F","F♯","G","G♯","A","B♭","B"][midi%12]!+(Math.floor(midi/12)-1);
export const decode=(code:number,scale:number)=>code*Math.abs(code)*scale/16129;
// The common upper tangent to two cylindrical strings. Project their
// centres into the bow plane, then account for unequal wire radii.
export function pairAngle(dx:number,dz:number,left:number,right:number){
  return Math.atan2(dz,dx)+Math.asin((right-left)/Math.hypot(dx,dz));
}
// Keep the free response on the final bar's timelines. Its notated
// endpoint remains in bars for locating the actual lift.
export const barEnd=(m:Meta,bar:number)=>bar===m.bars.length-1?1000*m.samples/m.rate:m.bars[bar]!;
// The controlled experiments share one exact sample clock. Concert uses
// a different pulse. Preserve the fraction of the written measure or the
// time since lift. In a study preserve the offset into its selected window.
export function transferTime(from:Meta,to:Meta,t:number,window?:number){
  if(from.concert===to.concert)return t;
  if(window!==undefined){
    const offset=Math.round(t*from.rate)-from.cycles[window]![1];
    return (to.cycles[window]![1]+Math.max(0,Math.min(3839,offset)))/to.rate;
  }
  const ms=1000*t, j=from.bars.findIndex(n=>n>ms);
  if(j<0)return (to.bars.at(-1)!+(ms-from.bars.at(-1)!))/1000;
  if(!j)return 0;
  const u=(ms-from.bars[j-1]!)/(from.bars[j]!-from.bars[j-1]!);
  return (to.bars[j-1]!+u*(to.bars[j]!-to.bars[j-1]!))/1000;
}
async function sha(data:ArrayBuffer){
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",data)),v=>v.toString(16).padStart(2,"0")).join("");
}
async function localPart(url:string){
  const script=document.createElement("script") as HTMLScriptElement & {payload?:string};
  try{
    return await new Promise<string>((resolve,reject)=>{
      const missing=()=>reject(Error("Missing local data. Keep the assets folder beside Chaconne.html."));
      script.onload=()=>script.payload?resolve(script.payload):missing();
      script.onerror=missing;
      script.src=url;
      document.head.append(script);
    });
  }finally{script.remove()}
}
async function unpack(data:ArrayBuffer,asset:Asset){
  if(await sha(data)!==asset.sha)throw Error("Performance checksum mismatch");
  if(!asset.length)return data;
  const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"));
  const plain=await new Response(stream).arrayBuffer();
  if(plain.byteLength!==asset.length)throw Error("Incomplete probe page");
  return plain;
}
async function bytes(asset:Asset,retain=false,signal?:AbortSignal){
  const inline=document.getElementById(asset.sha);
  let data:ArrayBuffer;
  if(inline||asset.url.endsWith(".js")){
    const encoded=inline?inline.textContent!:await localPart(asset.url);
    signal?.throwIfAborted();
    const native=(Uint8Array as typeof Uint8Array & {fromBase64?:(s:string)=>Uint8Array}).fromBase64;
    if(native)data=native(encoded).buffer as ArrayBuffer;
    else{
      const raw=atob(encoded);
      const u=new Uint8Array(raw.length);
      for(let i=0;i<raw.length;i++)u[i]=raw.charCodeAt(i);
      data=u.buffer;
    }
    if(inline&&!retain)inline.textContent="";
    return unpack(data,asset);
  }
  return insistOn(asset.url,file=>unpack(file,asset),signal);
}

// Eight-second pages, with one on each side for centred scopes. Never
// show data from a previous seek while the page under the cursor loads.
export type Contact={owner:number;near:number;far:number};
export function unpackContact(tag:number):Contact{
  return {owner:(tag>>4)-1,near:tag&3,far:(tag>>2)&3};
}
export function releases(a:Contact,b:Contact){
  return a.owner===b.owner&&b.owner>=0&&(
    (a.near===1&&b.near===2)||(a.far===1&&b.far===2));
}
// Each close-up contains 40 ms of simultaneous force, port velocity,
// signed slip, acoustic pressure, contact state and modal motion. One
// index always means one solver sample while the close-up is active.
export class Cycle{
  readonly index:number;
  readonly stride:number;
  readonly start:number;
  readonly end:number;
  private data:Float32Array;
  private spectra=new Map<number,Float64Array>();
  constructor(meta:Meta,index:number,data:Float32Array){
    this.index=index;
    this.start=meta.cycles[index]![1];this.end=this.start+3840;
    this.stride=44+meta.modes;
    if(data.length!==3840*this.stride+4608*48||!data.every(Number.isFinite))throw Error("Invalid cycle window");
    this.data=data;
  }
  read(n:number,c:number){
    return n<this.start||n>=this.end?NaN:this.data[(n-this.start)*this.stride+c]!;
  }
  // The whole 40 ms window is invariant while the cursor steps. Compute
  // only the requested force or pressure channel, from raw solver samples.
  spectrum(channel:number){
    let bands=this.spectra.get(channel);
    if(bands)return bands;
    const n=this.end-this.start,step=2*Math.PI/n;
    const x=new Float64Array(n);
    let mean=0;
    for(let i=0;i<n;i++)mean+=this.data[i*this.stride+channel]!;
    mean/=n;
    for(let i=0;i<n;i++)
      x[i]=(this.data[i*this.stride+channel]!-mean)*(.5-.5*Math.cos(step*i));
    // Goertzel at each 25 Hz bin through 5 kHz. Double the one-sided
    // amplitudes and divide by the periodic Hann coherent sum n/2.
    bands=new Float64Array(200);
    for(let k=1;k<=bands.length;k++){
      const c=2*Math.cos(step*k);
      let a=0,b=0;
      for(let i=0;i<n;i++){
        const y=x[i]!+c*a-b;
        b=a;a=y;
      }
      bands[k-1]=4/n*Math.sqrt(Math.max(0,a*a+b*b-c*a*b));
    }
    this.spectra.set(channel,bands);
    return bands;
  }
  pressure(n:number,ray:number,radius:number){
    // 48 one-metre far-field rays. Propagate radially in free air,
    // delaying before division by r. No wall returns in this view.
    const t=768+n-this.start-(radius-1)*96000/343;
    const i=Math.floor(t),j=this.stride*3840+48*i+ray;
    const a=this.data[j]!;
    return (a+(t-i)*((this.data[j+48]??a)-a))/radius;
  }
  pose(n:number,r:Float32Array){
    const at=(n-this.start)*this.stride;
    const a=this.data.subarray(at,at+this.stride);
    // Leave the 10 ms hand position intact. The normal loads hold the
    // last 6 kHz reading. Work rate uses both simultaneous port pairs.
    const row=r.slice();
    row.set(a.subarray(40,44),6);
    for(let k=0;k<4;k++)row[10+k]=a[1+k]!*a[16+k]!+a[5+k]!*a[20+k]!;
    row.set(a.subarray(24,40),14);
    return {row,q:a.subarray(44)};
  }
}
// A fast drag can traverse the entire movement in one network round
// trip. Never enqueue the intervening bars. Two reads can be in flight
// per stream, with the current page first at every completion.
export class PageWindow<T>{
  private current=-1;
  private cache=new Map<number,T>();
  private pending=new Set<number>();
  private failed=new Set<number>();
  private count:number;
  private load:(index:number)=>Promise<T>;
  private ready:(index:number,current:number)=>void;
  private error:(e:unknown)=>void;
  constructor(count:number,load:(index:number)=>Promise<T>,ready:(index:number,current:number)=>void,error:(e:unknown)=>void){
    this.count=count;this.load=load;this.ready=ready;this.error=error;
  }
  get(index:number){return this.cache.get(index)}
  async prime(index:number){
    const value=await this.load(index);
    this.cache.set(index,value);this.focus(index);
    return value;
  }
  focus(index:number){
    if(this.current!==index){
      this.current=index;
      for(const k of this.cache.keys())if(Math.abs(k-index)>1)this.cache.delete(k);
      this.failed.clear();
      this.fill();
    }
    return this.get(index);
  }
  private fill(){
    if(this.current<0)return;
    for(const k of [this.current,this.current+1,this.current-1]){
      if(this.pending.size>=2)break;
      if(k<0||k>=this.count||this.pending.has(k)||this.cache.has(k)||this.failed.has(k))continue;
      this.pending.add(k);
      void this.load(k).then(value=>{
        if(this.current>=0&&Math.abs(k-this.current)<=1){
          this.cache.set(k,value);
          this.ready(k,this.current);
        }
      }).catch(e=>{
        if(this.current>=0&&Math.abs(k-this.current)<=1){
          this.failed.add(k);this.error(e);
        }
      }).finally(()=>{this.pending.delete(k);this.fill()});
    }
  }
  dispose(){this.current=-1;this.cache.clear()}
}
export class Probes{
  cycle?:Cycle;
  get rate(){return this.cycle?96000:6000}
  async magnify(index:number){
    const data=await bytes(this.source.cycles[index]!,true);
    return new Cycle(this.meta,index,new Float32Array(data));
  }
  private loaded:PageWindow<Int8Array>;
  private source:Source;
  private meta:Meta;
  constructor(source:Source,meta:Meta,ready:()=>void,error:(e:unknown)=>void){
    this.source=source;this.meta=meta;
    this.loaded=new PageWindow(source.pages.length,
      async index=>new Int8Array(await bytes(source.pages[index]!,true)),ready,error);
  }
  focus(time:number){
    this.loaded.focus(Math.min(this.source.pages.length-1,Math.floor(time/8)));
  }
  read(sample:number,channel:number){
    if(this.cycle)return this.cycle.read(sample,channel);
    if(sample<0||sample>=this.meta.samples/16)return NaN;
    const p=this.loaded.get(Math.floor(sample/48000));
    return p?decode(p[16*(sample%48000)+channel]!,this.meta.limits[channel]!):NaN;
  }
  contact(sample:number){
    if(this.cycle){
      const tag=this.cycle.read(sample,15);
      return Number.isFinite(tag)?unpackContact(tag):undefined;
    }
    const page=this.loaded.get(Math.floor(sample/48000));
    const code=page?.[16*(sample%48000)+15];
    return code===undefined?undefined:unpackContact(code);
  }
  nextRelease(sample:number){
    let a=this.contact(sample);
    for(let i=sample+1;a&&i<=sample+6000;i++){
      const b=this.contact(i);
      if(!b)return;
      if(releases(a,b))return i;
      a=b;
    }
  }
  nextCrossing(sample:number){
    let from=this.contact(sample)?.owner??-1;
    // Ignore a lift and re-attack on the same string. An empty probe
    // page is a hard boundary, never an inferred change of bearing.
    const limit=this.cycle?.end??sample+4*this.rate+1;
    for(let i=sample+1;i<limit;i++){
      const state=this.contact(i);
      if(!state)return;
      if(state.owner<0)continue;
      if(from>=0&&state.owner!==from)return {from,to:state.owner,at:i};
      from=state.owner;
    }
  }
  dispose(){this.loaded.dispose()}
}

// The two-bar pages contain every 100 Hz pose, 9.6 kHz slip extrema
// (96 values per pose) and all modal coordinates and energies. Keep the
// two neighbours for reverse steps, loops and uninterrupted playback.
export function detailPage(m:Meta,index:number,data:ArrayBuffer):Detail{
  const first=Math.floor(m.bars[index*2]!/10);
  const end=index*2+2>=m.bars.length-1?Math.ceil(m.samples/960):Math.ceil(m.bars[index*2+2]!/10);
  const n=end-first;
  if(!(n>0)||data.byteLength!==n*(216+2*m.modes))throw Error("Invalid two-bar page");
  const frames=new Float32Array(data,0,n*30);
  const q=new Int8Array(data,frames.byteLength,n*m.modes);
  const slip=new Int8Array(data,q.byteOffset+q.byteLength,96*n);
  const levels=new Uint8Array(data,slip.byteOffset+slip.byteLength,n*m.modes);
  if(!frames.every(Number.isFinite))throw Error("Invalid hand position");
  return {first,frames,q,slip,levels};
}
function hands(m:Meta,source:Source["hands"],ready:()=>void,error:(e:unknown)=>void){
  if(!source&&!m.player)return;
  const duration=m.samples*1000/m.rate;
  if(!source||source.hash!==m.player||source.parts.length!==Math.ceil(duration/source.ms))
    throw Error("Missing or mismatched player motion");
  const {ms,parts}=source;
  const pages=new PageWindow(parts.length,async k=>{
    const part=parts[k]!;
    return readPlayer(await bytes(part,true),{player:part.player,count:3*Math.min(ms,duration-k*ms)});
  },(k,current)=>{if(k===current)ready()},error);
  return {
    at(t:number){
      const k=Math.min(parts.length-1,Math.floor(t/ms));
      return pages.focus(k)?.at(t-k*ms);
    },
    dispose:()=>pages.dispose()
  };
}
export async function field(index:number,ready:()=>void,error:(e:unknown)=>void,bar=1):Promise<Field>{
  const src=catalog[index]!;
  const data=await bytes(src.field),offset=8+new DataView(data).getUint32(4,true);
  const m:Meta=JSON.parse(new TextDecoder().decode(new Uint8Array(data,8,offset-8)));
  if(m.audio!==src.audio||m.gallery!==src.gallery||m.box!==src.box)throw Error("These probes belong to another take");
  const shape=new Float32Array(data,offset,12*m.vertices);
  const bridge=new Float32Array(data,shape.byteOffset+shape.byteLength,m.modes*m.nodes*3);
  const directivity=new Float32Array(data,bridge.byteOffset+bridge.byteLength,m.modes*m.directions.length);
  const envelope=new Float32Array(data,directivity.byteOffset+directivity.byteLength,475);
  const carry=new Uint8Array(data,envelope.byteOffset+envelope.byteLength);
  if(carry.length!==2*Math.ceil(m.samples/960)||!bridge.every(Number.isFinite)||!directivity.every(Number.isFinite))
    throw Error("Invalid static geometry");
  const detail=new PageWindow(src.detail.length,
    async k=>detailPage(m,k,await bytes(src.detail[k]!,true)),
    (k,current)=>{if(k===current)ready()},error);
  const scope=new Probes(src,m,ready,error);
  const page=await detail.prime((bar-1)>>1);
  return {meta:m,shape,bridge,directivity,envelope,carry,scope,detail,hands:hands(m,src.hands,ready,error),...page};
}
export function checkRecording(header:DataView,m:Meta,seat:number){
  // FLAC STREAMINFO packs sample rate, channels-1, bits-1 and sample count.
  // WebKit may round the reported duration to the end of the last frame.
  const info=header.getBigUint64(18);
  const stereo=seat===0&&!!m.front;
  if(header.getUint32(0)!==0x664c6143||(header.getUint8(4)&127)!==0||
    Number(info>>44n)!==m.rate||Number(info&0xfffffffffn)!==m.samples||
    Number((info>>41n)&7n)!==Number(stereo)||Number((info>>36n)&31n)!==15)
    throw Error("FLAC sample clock or channel mismatch");
}
// The 71 MB recording is stored in parts. Where the server joins them into
// one seekable file (cloudflare/studios.mjs), the browser can start at once.
// The names are digests, so the address says which recording it is.
async function streamed(blocks:Asset[],m:Meta,seat:number,signal:AbortSignal){
  if(!location.protocol.startsWith("http")||!blocks.every(b=>b.size&&b.url.endsWith(".bin")))return;
  const url=joined(blocks,"flac");
  const start=await insist(async()=>{
    const answer=await fetch(url,{headers:{Range:"bytes=0-41"},signal:AbortSignal.any([signal,AbortSignal.timeout(8000)])})
      .catch(cause=>{signal.throwIfAborted();throw new LineError("The connection was lost",{cause})});
    if(answer.status===429||answer.status>=500)throw new LineError("HTTP "+answer.status);
    return answer;
  },signal);
  if(!start.ok&&start.status!==404)throw Error("Audio stream unavailable");
  if(start.status!==206){await start.body?.cancel();return}
  checkRecording(new DataView(await start.arrayBuffer()),m,seat);
  return url;
}
const joined=(blocks:Asset[],type:string,header?:Asset,skip=0)=>"./assets/joined/"+
  [...(header?[header.sha+"-0-"+header.size]:[]),
    ...blocks.map((b,i)=>b.sha+"-"+(i?0:skip)+"-"+b.size)].join()+"."+type;
// Use byte ranges on the hosted studio. Local bundles can assemble a Blob.
export async function recording(index:number,seat:number,m:Meta,player:HTMLAudioElement,signal:AbortSignal,
  onSource?:()=>void){
  const blocks=catalog[index]!.blocks[seat]!,{header,skip}=catalog[index]!.seek[seat]!;
  // AVFoundation can report the seek target itself as the new duration
  // in the last bars of a long raw FLAC. Keep one shared copy of the frames.
  const timed=navigator.vendor.startsWith("Apple")&&player.canPlayType('audio/mp4; codecs="flac"');
  const file=await streamed(blocks,m,seat,signal);
  let source=file&&timed?joined(blocks,"mp4",header,skip):file;
  if(!file){
    const chunks:Blob[]=[];
    for(const block of blocks){
      signal.throwIfAborted();
      const data=await bytes(block,true,signal);
      if(!chunks.length)checkRecording(new DataView(data),m,seat);
      chunks.push(new Blob([data]));
    }
    const prefix=timed?await bytes(header,true,signal):undefined;
    signal.throwIfAborted();
    const flac=new Blob(chunks,{type:"audio/flac"});
    source=URL.createObjectURL(prefix?new Blob([prefix,flac.slice(skip)],{type:"audio/mp4"}):flac);
  }
  signal.throwIfAborted();
  player.preload=matchMedia("(pointer: coarse)").matches?"metadata":"auto";
  let tries=0;
  await insist(()=>new Promise<void>((resolve,reject)=>{
    const at=player.currentTime;
    signal.addEventListener("abort",()=>reject(signal.reason),{once:true});
    player.onloadedmetadata=()=>Number.isFinite(player.duration)&&player.duration>0?
      resolve():reject(Error("Unavailable audio clock"));
    // The element does not say whether the line or the format is at fault.
    // The start of the stream has just arrived, so ask a few times.
    player.onerror=()=>reject(file&&++tries<4?new LineError("The connection was lost"):Error("FLAC playback unavailable"));
    player.src=source!;
    if(at)player.currentTime=at;
    // The source and FLAC clock are verified. A phone in Low Data Mode
    // can defer even metadata until play() runs inside a tap.
    onSource?.();
  }),signal);
  player.onerror=player.onloadedmetadata=null;
}
