type Mic = {name:string;audio:string;pcm:string;angle:number;angles:number[]};
type Page = {name:string;sha:string;count:number};
export type Binding = {audio:string; data:string; pcm:string; controls:string;mics:Mic[];pages:Page[];
  card:string;sheet:string;motion:string;parts:number[]};
export type Gas = 'warm' | 'cold' | 'study';
export type Edition = Gas | 'gold' | 'ice' | 'sweep';
export const gasOf=(id:Edition):Gas=>id==='gold'?'warm':id==='ice'?'cold':id==='sweep'?'study':id;
export const editionFor=(gas:Gas,gold:boolean):Edition=>gold?({warm:'gold',cold:'ice',study:'sweep'} as const)[gas]:gas;
declare const __FLUTE__: Record<Edition,Binding>;
export type Event = [number,number,number,number];
export type Metadata = Omit<Binding,'data'|'parts'|'card'> & {
  notes:Event[]; length:number; stub:number; holes:number[][]; bore:number[];
  cells:number; frames:number; samples:number; rate:number; hz:number;
  gas:number[]; scale:number[]; cold:boolean; room:string; study:boolean;
  windows:number[]; pitch?:number[]; fullScale:number;
  metal:{card:string;density:number;young:number;poisson:number;gauge:number;ringHz:number;
    blankKg:number;tubePeak:number;coverPeak:number;stressPa:number};
};

// The sweep has one 24 ms capture per 100 ms, including the one at zero.
// Advance by slot, avoiding cumulative 0.1 s rounding at capture boundaries.
export const studySlot=(seconds:number,delta=0)=>
  Math.max(0,Math.min(129,Math.floor(seconds*10+1e-8)+delta));
export const exposureAt=(seconds:number)=>Math.floor(seconds*120+1e-8);

// Apply the same comparison before writing the bundle and before switching
// a live source. Only the study has a separate performance clock.
export function compatible(x:Metadata,y:Metadata){
  if(x.room!==y.room||x.length!==y.length||x.stub!==y.stub||x.metal.gauge!==y.metal.gauge||
     x.fullScale!==y.fullScale||JSON.stringify([x.holes,x.bore])!==JSON.stringify([y.holes,y.bore])||
     (x.study===y.study&&(x.controls!==y.controls||x.samples!==y.samples||
       JSON.stringify(x.notes)!==JSON.stringify(y.notes)||JSON.stringify(x.windows)!==JSON.stringify(y.windows)))||
     (x.cold===y.cold&&JSON.stringify(x.gas)!==JSON.stringify(y.gas)))
    throw Error('Unpaired flute data');
}

function decode(s:string,dest?:Uint8Array<ArrayBuffer>):ArrayBuffer{
  const into=dest as (Uint8Array & {setFromBase64?:(s:string)=>{read:number;written:number}})|undefined;
  if(into?.setFromBase64){
    const {read,written}=into.setFromBase64(s);
    if(read!==s.length||written!==into.byteLength)throw Error('Incomplete local trace');
    return dest!.buffer;
  }
  const native=(Uint8Array as typeof Uint8Array & {fromBase64?:(s:string)=>Uint8Array<ArrayBuffer>}).fromBase64;
  if(native)return native(s).buffer;
  const raw=atob(s),a=new Uint8Array(raw.length);
  for(let i=0;i<a.length;i++)a[i]=raw.charCodeAt(i);
  return a.buffer;
}
async function read(key:string,dest?:Uint8Array<ArrayBuffer>):Promise<ArrayBuffer>{
  const inline=document.getElementById(key);
  if(inline)return decode(inline.textContent!,dest);
  if(location.protocol==='file:'){
    return new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      let received=false;
      const fail=()=>reject(Error('Missing local data — '+key));
      Object.assign(script,{receive:(encoded:string)=>{
        received=true;
        try{resolve(decode(encoded,dest));}catch(e){reject(e);}
      }});
      script.src='./local/'+key+'.js';
      script.onerror=()=>{script.remove();fail();};
      script.onload=()=>{script.remove();if(!received)fail();};
      document.head.append(script);
    });
  }
  const response=await fetch('./'+key);
  if(!response.ok) throw Error('Missing '+key);
  if(dest&&response.body){
    const reader=response.body.getReader();
    let at=0;
    for(;;){
      const part=await reader.read();
      if(part.done)break;
      if(at+part.value.length>dest.length){await reader.cancel();throw Error('Oversize trace');}
      dest.set(part.value,at);at+=part.value.length;
    }
    if(at!==dest.length)throw Error('Incomplete trace');
    return dest.buffer;
  }
  return response.arrayBuffer();
}
async function asset(id:Edition, filename:string, expected:string) {
  const key=id+'/'+filename;
  const bytes=await read(key);
  await verify(bytes,expected,key);
  return bytes;
}

export async function verify(bytes:ArrayBuffer,expected:string,key:string) {
  const sha=await crypto.subtle.digest('SHA-256',bytes);
  if (Array.from(new Uint8Array(sha),x=>x.toString(16).padStart(2,'0')).join('')!==expected)
    throw Error('Wrong performance file — '+key);
}

export function loadTrace(data:ArrayBuffer,id:Edition,binding:Binding) {
  const gas=gasOf(id), gold=id!==gas;
  const reader=new DataView(data);
  const start=8+reader.getUint32(4,true);
  const meta=JSON.parse(new TextDecoder().decode(data.slice(8,start))) as Metadata;
  const width=meta.scale.length;
  if (reader.getUint32(0)!==0x4a455433 || meta.pcm!==binding.pcm || meta.controls!==binding.controls ||
      !binding.sheet || !binding.motion || meta.sheet!==binding.sheet || meta.motion!==binding.motion ||
      meta.metal?.card!==binding.card || binding.card!==(gold?'gold-14k-px0314':'silver-pure-smith-fickett-nist1995') ||
      meta.audio!==binding.audio || meta.cold!==(gas==='cold') || meta.holes.length!==16 ||
      meta.study!==(gas==='study') || meta.notes.length!==(meta.study?0:1022) ||
      meta.samples!==(meta.study?13000:meta.notes.at(-1)![1]+800)*48 ||
      (meta.study&&meta.pitch?.length!==130) ||
      meta.windows.length!==(meta.study?130:2044) || meta.hz!==120 || meta.rate!==48000 ||
      meta.windows.some((ms,i)=>{
        if(meta.study)return ms!==i*100;
        const [a,b]=meta.notes[i>>1]!;
        return ms!==(i%2===0?a:Math.floor((a+b)/2)-12);
      }) ||
      JSON.stringify(meta.mics)!==JSON.stringify(binding.mics) || meta.mics[0]?.pcm!==binding.pcm ||
      meta.mics[0]?.audio!==binding.audio || meta.room!=='salon' ||
      JSON.stringify(meta.mics.map(m=>m.angles))!=='[[-5,5],[-45],[45],[-5,5]]' ||
      meta.mics.map(m=>m.name).join()!=='air.flac,head.flac,foot.flac,direct.flac' ||
      JSON.stringify(meta.pages)!==JSON.stringify(binding.pages) ||
      meta.pages.length!==Math.ceil(meta.windows.length/128) ||
      meta.pages.some((p,i)=>p.count!==Math.min(128,meta.windows.length-i*128)) ||
      meta.cells!==128 || meta.bore.length!==meta.cells+1 ||
      width!==21+2*meta.bore.length+18+240+49 || data.byteLength!==start+2*width*meta.frames ||
      meta.frames!==Math.floor(meta.samples/400))
    throw Error('Mismatched air column and sound');
  const shell=(index:number)=>{
    const from=(index+1)*width-49;
    return Array.from({length:49},(_,j)=>reader.getInt16(start+2*(from+j),true)*meta.scale[width-49+j]!);
  };
  const peaks=new Map<number,number|null>();
  function peak(vent:number){
    if(peaks.has(vent))return peaks.get(vent)!;
    let largest=0,at=0;
    for(let i=0;i<meta.frames;i++){
      const value=Math.abs(reader.getInt16(start+2*((i+1)*width-16+vent),true));
      if(value>largest){largest=value;at=i;}
    }
    const time=largest?at/meta.hz:null;
    peaks.set(vent,time);
    return time;
  }
  const frame=(seconds:number)=>{
    const index=Math.min(meta.frames-1,Math.max(0,exposureAt(seconds)));
    const v=new Array<number>(width-49);
    const at=start+index*width*2;
    for(let j=0;j<v.length;j++)v[j]=meta.scale[j]!*reader.getInt16(at+2*j,true);
    const m=21+meta.bore.length;
    return {index, pressure:v[0]!, reach:v[1]!, height:v[2]!, span:v[3]!, offset:v[4]!,
      speed:Math.sqrt(2*v[0]!/meta.gas[0]!), keys:v.slice(5,21), wave:v.slice(21,m),
      rms:v.slice(m,m+meta.bore.length), flow:v.slice(-258,-240), eta:v.slice(-240,-160),
      q:v.slice(-160,-80),drive:v.slice(-80),jet:null as number[]|null};
  };
  return {meta,frame,shell,peak};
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
  const channels=Array.from(scale,(unit,j)=>{
    const values=new Float32Array(count);
    for(let i=0;i<count;i++){
      const v=series[j*count+i]!;
      values[i]=unit*v*Math.abs(v)/(127*127);
    }
    return values;
  });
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

// Bound whole-performance storage even after visiting all 24 recordings.
// A request shares its in-flight promise, but a failed load is retryable.
function cache<K,V>(limit:number,load:(key:K)=>Promise<V>){
  const map=new Map<K,Promise<V>>();
  return (key:K)=>{
    let task=map.get(key);
    if(task)map.delete(key);
    else{
      task=load(key);
      task.catch(()=>{if(map.get(key)===task)map.delete(key);});
    }
    map.set(key,task);
    if(map.size>limit)map.delete(map.keys().next().value!);
    return task;
  };
}
const recording=cache(2,async(key:number)=>{
  const id=editions[Math.floor(key/4)]!,mic=__FLUTE__[id].mics[key%4]!;
  const bytes=await asset(id,mic.name,mic.audio);
  const sound=await new OfflineAudioContext(1,1,48000).decodeAudioData(bytes);
  if(sound.sampleRate!==48000||sound.numberOfChannels!==mic.angles.length)
    throw Error('Incorrect decoded sound dimensions');
  return sound;
});
const editions:Edition[]=['warm','cold','study','gold','ice','sweep'];
const prepared=cache(3,async(id:Edition)=>{
  const binding=__FLUTE__[id];
  const data=new Uint8Array(binding.parts.reduce((a,b)=>a+b,0));
  await Promise.all(binding.parts.map(async(size,i)=>{
    const at=binding.parts.slice(0,i).reduce((a,b)=>a+b,0);
    const part=await read(id+'/air-'+i+'.bin',data.subarray(at,at+size));
    if(part===data.buffer)return;
    if(part.byteLength!==size)throw Error('Incomplete trace');
    data.set(new Uint8Array(part),at);
  }));
  await verify(data.buffer,binding.data,id);
  const trace=loadTrace(data.buffer,id,binding);
  const pages=cache(2,async(p:number)=>{
    const page=binding.pages[p]!;
    const encoded=await asset(id,page.name,page.sha);
    const input=new Blob([encoded]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    const block=new Uint8Array(page.count*(4*(71+525)+71*count));
    let offset=0;
    for(;;){
      const {value,done}=await input.read();
      if(done)break;
      if(offset+value.length>block.length){await input.cancel();throw Error('Oversize capture');}
      block.set(value,offset);offset+=value.length;
    }
    if(offset!==block.length)throw Error('Truncated capture');
    return block.buffer;
  });
  async function microscope(index:number){
    const p=Math.floor(index/128);
    return unpack(await pages(p),binding.pages[p]!,index%128,trace.meta.windows[index]!);
  }
  return {...trace,microscope,id,gas:gasOf(id),gold:id!==gasOf(id)};
});
export function performanceFor(id:Edition){return prepared(id);}
export async function listen(id:Edition,m:number){
  const [take,sound]=await Promise.all([prepared(id),recording(4*editions.indexOf(id)+m)]);
  if(sound.length!==take.meta.samples)throw Error('Wrong duration');
  return {take,sound};
}
export type Take=Awaited<ReturnType<typeof performanceFor>>;
