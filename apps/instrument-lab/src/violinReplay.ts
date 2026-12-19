// Read-only views of a paired mechanical and acoustic solve.
type Asset={url:string;sha:string;length?:number};
type Source={field:Asset[];hash:string;blocks:Asset[][];audio:string;gallery:string;pages:Asset[]};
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
export type Meta={volume:Flow;nut:number[][];bridge:number[][];station:number[];radii:number[];hair:number;
  samples:number;rate:number;vertices:number;bars:number[];hz:number[];slipPeak:number;audio:string;
  gallery:string;notes:Note[];modes:number;nodes:number;limits:number[];qscale:number[];room:[number,number,number];
  directions:number[][];hull:number[][];watts:number[];frequencies:number[];radiated:number;work:number;
  source:[number,number,number];seats:number[][];steel:boolean;scale:number};
export type Field={meta:Meta;shape:Float32Array;frames:Float32Array;slip:Int8Array;
  bridge:Float32Array;q:Int8Array;scope:Probes;directivity:Float32Array;levels:Uint8Array};
export const noteName=(midi:number)=>["C","C♯","D","E♭","E","F","F♯","G","G♯","A","B♭","B"][midi%12]!+(Math.floor(midi/12)-1);
export const decode=(code:number,scale:number)=>code*Math.abs(code)*scale/16129;
function buffer(view:Uint8Array){return view.buffer as ArrayBuffer}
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
async function bytes(asset:Asset,retain=false){
  const inline=document.getElementById(asset.sha);
  let data:ArrayBuffer;
  if(inline||asset.url.endsWith(".js")){
    const raw=atob(inline?inline.textContent!:await localPart(asset.url));
    const u=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++)u[i]=raw.charCodeAt(i);
    data=u.buffer;
    if(inline&&!retain)inline.textContent="";
  }else{
    const response=await fetch(asset.url);
    if(!response.ok)throw Error("Missing performance data");
    data=await response.arrayBuffer();
  }
  if(await sha(data)!==asset.sha)throw Error("Performance checksum mismatch");
  if(!asset.length)return data;
  const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"));
  const plain=await new Response(stream).arrayBuffer();
  if(plain.byteLength!==asset.length)throw Error("Incomplete probe page");
  return plain;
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
export class Probes{
  private loaded=new Map<number,Int8Array>();
  private pending=new Set<number>();
  private page=0;
  private active=true;
  private source:Source;
  private meta:Meta;
  private ready:()=>void;
  private error:(e:unknown)=>void;
  constructor(source:Source,meta:Meta,ready:()=>void,error:(e:unknown)=>void){
    this.source=source;this.meta=meta;this.ready=ready;this.error=error;
  }
  focus(time:number){
    this.page=Math.min(this.source.pages.length-1,Math.floor(time/8));
    for(const k of this.loaded.keys())if(Math.abs(k-this.page)>1)this.loaded.delete(k);
    for(const index of [this.page,this.page+1,this.page-1]){
      const page=this.source.pages[index];
      if(!page||this.loaded.has(index)||this.pending.has(index))continue;
      this.pending.add(index);
      void bytes(page,true).then(data=>{
        if(this.active&&Math.abs(index-this.page)<=1){
          this.loaded.set(index,new Int8Array(data));
          this.ready();
        }
      }).catch(this.error).finally(()=>this.pending.delete(index));
    }
  }
  read(sample:number,channel:number){
    if(sample<0||sample>=this.meta.samples/16)return NaN;
    const p=this.loaded.get(Math.floor(sample/48000));
    return p?decode(p[15*(sample%48000)+channel]!,this.meta.limits[channel]!):NaN;
  }
  contact(sample:number){
    const page=this.loaded.get(Math.floor(sample/48000));
    const code=page?.[15*(sample%48000)+14];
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
  dispose(){this.active=false;this.loaded.clear()}
}

export async function field(index:number,ready:()=>void,error:(e:unknown)=>void):Promise<Field>{
  const src=catalog[index]!;
  const all=new Uint8Array(src.field.reduce((n,p)=>n+p.length!,0));
  let at=0;
  for(const block of src.field){all.set(new Uint8Array(await bytes(block)),at);at+=block.length!}
  const data=buffer(all),offset=8+new DataView(data).getUint32(4,true);
  if(await sha(data)!==src.hash)throw Error("Mixed scene and probe pages");
  const m:Meta=JSON.parse(new TextDecoder().decode(new Uint8Array(data,8,offset-8)));
  if(m.audio!==src.audio||m.gallery!==src.gallery)throw Error("These probes belong to another take");
  const n=Math.ceil(m.samples/960);
  const shape=new Float32Array(data,offset,12*m.vertices);
  const frames=new Float32Array(data,shape.byteOffset+shape.byteLength,n*30);
  const bridge=new Float32Array(data,frames.byteOffset+frames.byteLength,m.modes*m.nodes*3);
  const q=new Int8Array(data,bridge.byteOffset+bridge.byteLength,n*m.modes);
  const slip=new Int8Array(data,q.byteOffset+q.byteLength,96*n);
  // The preceding signed-byte modal array need not be word-aligned.
  const start=slip.byteOffset+slip.byteLength, end=start+4*m.modes*m.directions.length;
  const directivity=new Float32Array(data.slice(start,end));
  const levels=new Uint8Array(data,end);
  if(levels.length!==m.modes*n||!frames.every(Number.isFinite)||!bridge.every(Number.isFinite)||
    !directivity.every(Number.isFinite))throw Error("Invalid probe clock");
  return {meta:m,shape,frames,bridge,q,slip,directivity,levels,scope:new Probes(src,m,ready,error)};
}
export async function recording(index:number,seat:number,m:Meta){
  const chunks:Blob[]=[];
  for(const block of catalog[index]!.blocks[seat]!){
    const data=await bytes(block);
    if(!chunks.length){
      // WebKit can round the apparent duration up to the final frame
      // after metadata loads. STREAMINFO is the exact solver clock.
      const header=new DataView(data),info=header.getBigUint64(18);
      if(header.getUint32(0)!==0x664c6143||(header.getUint8(4)&127)!==0||
        Number(info>>44n)!==m.rate||Number(info&0xfffffffffn)!==m.samples||
        Number((info>>36n)&255n)!==15)throw Error("FLAC sample clock mismatch");
    }
    chunks.push(new Blob([data]));
  }
  const player=new Audio();
  player.preload="auto";
  await new Promise<void>((resolve,reject)=>{
    player.onloadedmetadata=()=>Number.isFinite(player.duration)&&player.duration>0?
      resolve():reject(Error("Unavailable audio clock"));
    player.onerror=()=>reject(Error("FLAC playback unavailable"));
    player.src=URL.createObjectURL(new Blob(chunks,{type:"audio/flac"}));
  });
  return player;
}
