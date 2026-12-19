type Mic = {name:string;audio:string;pcm:string;angle:number;angles:number[]};
type Page = {name:string;sha:string;count:number};
export type Binding = {audio:string; data:string; pcm:string; controls:string;mics:Mic[];pages:Page[]};
export type Gas = 'warm' | 'cold' | 'study';
declare const __FLUTE__: Record<Gas,Binding>;
export type Event = [number,number,number,number];
export type Metadata = Binding & {
  notes:Event[]; length:number; stub:number; holes:number[][]; bore:number[];
  cells:number; frames:number; samples:number; rate:number; hz:number;
  gas:number[]; scale:number[]; cold:boolean; room:string; study:boolean;
  windows:number[]; pitch?:number[]; fullScale:number;
};

async function asset(gas:Gas, filename:string, expected:string) {
  const key = gas + '/' + filename;
  const inline = document.getElementById(key);
  let bytes:ArrayBuffer;
  if (inline) {
    const s=atob(inline.textContent!);
    const a=new Uint8Array(s.length);
    for(let i=0;i<a.length;i++) a[i]=s.charCodeAt(i);
    bytes=a.buffer;
  } else {
    const response=await fetch('./'+key);
    if(!response.ok) throw Error('Missing '+key);
    bytes=await response.arrayBuffer();
  }
  await verify(bytes,expected,key);
  return bytes;
}

export async function verify(bytes:ArrayBuffer,expected:string,key:string) {
  const sha=await crypto.subtle.digest('SHA-256',bytes);
  if (Array.from(new Uint8Array(sha),x=>x.toString(16).padStart(2,'0')).join('')!==expected)
    throw Error('Wrong performance file — '+key);
}

export function loadTrace(data:ArrayBuffer,gas:Gas,binding:Binding) {
  const reader=new DataView(data);
  const start=8+reader.getUint32(4,true);
  const meta=JSON.parse(new TextDecoder().decode(data.slice(8,start))) as Metadata;
  const width=meta.scale.length;
  if (reader.getUint32(0)!==0x4a455432 || meta.pcm!==binding.pcm || meta.controls!==binding.controls ||
      meta.audio!==binding.audio || meta.cold!==(gas==='cold') || meta.holes.length!==16 ||
      meta.study!==(gas==='study') || meta.notes.length!==(meta.study?0:1022) ||
      meta.windows.length!==(meta.study?130:2044) || meta.hz!==120 || meta.rate!==48000 ||
      JSON.stringify(meta.mics)!==JSON.stringify(binding.mics) || meta.mics[0]?.pcm!==binding.pcm ||
      meta.mics[0]?.audio!==binding.audio || meta.room!=='salon' ||
      JSON.stringify(meta.mics.map(m=>m.angles))!=='[[-5,5],[-45],[45]]' ||
      JSON.stringify(meta.pages)!==JSON.stringify(binding.pages) ||
      width!==21+2*meta.bore.length+18+240 || data.byteLength!==start+2*width*meta.frames ||
      meta.frames!==Math.floor(meta.samples/400))
    throw Error('Mismatched air column and sound');
  const frame=(seconds:number)=>{
    const index=Math.min(meta.frames-1,Math.max(0,Math.floor(seconds*meta.hz)));
    const v=meta.scale.map((s,j)=>s*reader.getInt16(start+2*(index*width+j),true));
    const m=21+meta.bore.length;
    return {index, pressure:v[0]!, reach:v[1]!, height:v[2]!, span:v[3]!, offset:v[4]!,
      speed:Math.sqrt(2*v[0]!/meta.gas[0]!), keys:v.slice(5,21), wave:v.slice(21,m),
      rms:v.slice(m,m+meta.bore.length), flow:v.slice(-258,-240), eta:v.slice(-240,-160),
      q:v.slice(-160,-80),drive:v.slice(-80),jet:null as number[]|null};
  };
  return {meta,frame};
}
export type Exposure=ReturnType<ReturnType<typeof loadTrace>['frame']>;
export const rate=24000, count=576;
export type Lens=ReturnType<typeof unpack>;
export function unpack(bytes:ArrayBuffer,page:Page,slot:number,startMs:number){
  const n=page.count;
  if(bytes.byteLength!==n*(4*(71+25*21)+71*count)||slot<0||slot>=n)
    throw Error('Truncated microscope page');
  const scale=new Float32Array(bytes,slot*4*71,71);
  const controls=new Float32Array(bytes,(n*71+slot*525)*4,525);
  const series=new Int8Array(bytes,(71+525)*4*n+slot*71*count,71*count);
  const channels=Array.from(scale,(unit,j)=>Float32Array.from(
    series.subarray(j*count,(j+1)*count),v=>unit*v*Math.abs(v)/(127*127)));
  function at(j:number,i:number){return channels[j]![i]!;}
  const control=(k:number,i:number)=>{
    const p=Math.floor(i/24)*21+k;
    return controls[p]!+(controls[p+21]!-controls[p]!)*(i%24)/24;
  };
  const samples=(j:number,length:number,i:number)=>Array.from({length},(_,k)=>at(j+k,i));
  function inspect(frame:Exposure,i:number,meta:Metadata){
    const jet=samples(33,13,i);
    const pressure=control(0,i);
    const wave=meta.bore.map((_,k)=>{
      const s=k*32/meta.cells;
      return at(Math.floor(s),i)+(at(Math.ceil(s),i)-at(Math.floor(s),i))*(s%1);
    });
    return {...frame,pressure,reach:control(1,i),height:control(2,i),span:control(3,i),
      offset:control(4,i),speed:Math.sqrt(2*pressure/meta.gas[0]!),
      keys:Array.from({length:16},(_,j)=>control(j+5,i)),jet,wave,flow:samples(51,18,i)};
  }
  return {at,control,inspect,channels,startMs};
}

export async function performanceFor(gas:Gas) {
  const binding=__FLUTE__[gas];
  const data=await asset(gas,'air.bin',binding.data);
  const {meta,frame}=loadTrace(data,gas,binding);
  const buffers=new Map<number,AudioBuffer>();
  async function microphone(m:number){
    const cached=buffers.get(m);
    if(cached)return cached;
    const mic=meta.mics[m]!;
    const bytes=await asset(gas,mic.name,mic.audio);
    const decoder=new OfflineAudioContext(1,1,48000);
    const sound=await decoder.decodeAudioData(bytes);
    if(sound.sampleRate!==48000||sound.numberOfChannels!==mic.angles.length||sound.length!==meta.samples)
      throw Error('Incorrect decoded sound dimensions');
    buffers.set(m,sound);
    return sound;
  }
  let last=-1;
  let block:ArrayBuffer;
  async function microscope(index:number){
    const p=Math.floor(index/128);
    const page=binding.pages[p]!;
    if(last!==p){
      const encoded=await asset(gas,page.name,page.sha);
      const decoded=new Blob([encoded]).stream().pipeThrough(new DecompressionStream('gzip'));
      block=await new Response(decoded).arrayBuffer();
      last=p;
    }
    return unpack(block,page,index%128,meta.windows[index]!);
  }
  return {meta,frame,microphone,microscope,gas};
}
export type Take=Awaited<ReturnType<typeof performanceFor>>;
