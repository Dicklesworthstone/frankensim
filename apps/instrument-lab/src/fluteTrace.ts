export type Binding = {audio:string; data:string; pcm:string; controls:string};
export type Gas = 'warm' | 'cold';
declare const __FLUTE__: Record<Gas,Binding>;
export type Event = [number,number,number,number];
export type Metadata = Binding & {
  notes:Event[]; length:number; stub:number; holes:number[][]; bore:number[];
  cells:number; frames:number; samples:number; rate:number; hz:number;
  gas:number[]; scale:number[]; cold:boolean; room:string;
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
  if (reader.getUint32(0)!==0x4a455431 || meta.pcm!==binding.pcm || meta.controls!==binding.controls ||
      meta.audio!==binding.audio || meta.cold!==(gas==='cold') || meta.holes.length!==16 ||
      meta.notes.length!==1022 || meta.hz!==120 || meta.rate!==48000 ||
      width!==21+2*meta.bore.length+18+80 || data.byteLength!==start+2*width*meta.frames ||
      meta.frames!==Math.floor(meta.samples/400))
    throw Error('Mismatched air column and sound');
  const frame=(seconds:number)=>{
    const index=Math.min(meta.frames-1,Math.max(0,Math.floor(seconds*meta.hz)));
    const v=meta.scale.map((s,j)=>s*reader.getInt16(start+2*(index*width+j),true));
    const m=21+meta.bore.length;
    return {index, pressure:v[0]!, reach:v[1]!, height:v[2]!, span:v[3]!, offset:v[4]!,
      speed:Math.sqrt(2*v[0]!/meta.gas[0]!), keys:v.slice(5,21), wave:v.slice(21,m),
      rms:v.slice(m,m+meta.bore.length), flow:v.slice(-98,-80), eta:v.slice(-80)};
  };
  return {meta,frame};
}

export async function performanceFor(gas:Gas) {
  const binding=__FLUTE__[gas];
  const [data,sound]=await Promise.all([asset(gas,'air.bin',binding.data),asset(gas,'air.flac',binding.audio)]);
  const {meta,frame}=loadTrace(data,gas,binding);
  const audio=new Audio();
  audio.preload='auto';
  await new Promise<void>((resolve,reject)=>{
    audio.onloadedmetadata=()=>resolve();
    audio.onerror=()=>reject(Error('The browser could not decode the FLAC.'));
    audio.src=URL.createObjectURL(new Blob([sound],{type:'audio/flac'}));
  });
  if (Math.abs(audio.duration-meta.samples/meta.rate)>.001) throw Error('Incorrect playback duration');
  return {meta,audio,frame};
}
export type Take=Awaited<ReturnType<typeof performanceFor>>;
export type Exposure=ReturnType<Take['frame']>;
