type Mic = {name:string;audio:string;pcm:string;angle:number;angles:number[]};
type Page = {name:string;sha:string;count:number};
// facts and parts are the digests of the hosted pieces of the solver's file.
// peaks holds, per cover, the exposure with its largest bend.
export type Binding = {audio:string; data:string; pcm:string; controls:string;mics:Mic[];pages:Page[];
  card:string;sheet:string;motion:string;facts:string;parts:string[];peaks:(number|null)[];hand?:string};
export type Gas = 'warm' | 'cold' | 'study';
export type Edition = Gas | 'gold' | 'ice' | 'sweep';
export const gasOf=(id:Edition):Gas=>id==='gold'?'warm':id==='ice'?'cold':id==='sweep'?'study':id;
export const editionFor=(gas:Gas,gold:boolean):Edition=>gold?({warm:'gold',cold:'ice',study:'sweep'} as const)[gas]:gas;
declare const __FLUTE__: Record<Edition,Binding>;
const bindings=typeof __FLUTE__==='undefined'?undefined:__FLUTE__;
export type Event = [number,number,number,number];
// The live stage needs only the physical instrument, without a take.
export type FluteGeometry = Pick<Metadata,'length'|'stub'|'holes'|'bore'|'cells'|'gas'|'ventCover'> & {
  metal:Pick<Metadata['metal'],'card'|'gauge'>;
};
export type Metadata = Omit<Binding,'data'|'facts'|'parts'|'peaks'|'card'> & {
  notes:Event[]; articulation?:string; length:number; stub:number; holes:number[][]; bore:number[];
  cells:number; frames:number; samples:number; rate:number; hz:number; ventCover?:[number,number];
  gas:number[]; scale:number[]; playback:number[]; cold:boolean; room:string; study:boolean;
  windows:number[]; pitch?:number[]; fullScale:number;
  axial:string; flight:string; substeps:number; intake?:string; suction?:string; jetLaw:string;
  metal:{card:string;density:number;young:number;poisson:number;gauge:number;ringHz:number;
    blankKg:number;tubePeak:number;coverPeak:number;stressPa:number};
};

// The sweep has one 24 ms capture per 100 ms, including the one at zero.
// Advance by slot, avoiding cumulative 0.1 s rounding at capture boundaries.
export const studySlot=(seconds:number,delta=0)=>
  Math.max(0,Math.min(175,Math.floor(seconds*10+1e-8)+delta));
export const exposureAt=(seconds:number)=>Math.floor(seconds*120+1e-8);

// Local plane-wave characteristics only. Vents scatter between the two.
export function splitWave(p:number,v:number,impedance:number){
  return [(p+impedance*v)/2,(p-impedance*v)/2] as const;
}

// Apply the same comparison before writing the bundle and before switching
// a live source. Only the study has a separate performance clock.
export function compatible(x:Metadata,y:Metadata){
  if(x.room!==y.room||x.length!==y.length||x.stub!==y.stub||x.metal.gauge!==y.metal.gauge||
     x.fullScale!==y.fullScale||JSON.stringify([x.holes,x.bore])!==JSON.stringify([y.holes,y.bore])||
     x.jetLaw!==y.jetLaw||JSON.stringify(x.ventCover)!==JSON.stringify(y.ventCover)||
     (x.study===y.study&&(x.controls!==y.controls||x.samples!==y.samples||x.intake!==y.intake||x.suction!==y.suction||
       x.articulation!==y.articulation||JSON.stringify(x.notes)!==JSON.stringify(y.notes)||JSON.stringify(x.windows)!==JSON.stringify(y.windows)))||
     (x.cold===y.cold&&JSON.stringify(x.gas)!==JSON.stringify(y.gas)))
    throw Error('Unpaired flute data');
}

function decode(s:string):ArrayBuffer{
  const native=(Uint8Array as typeof Uint8Array & {fromBase64?:(s:string)=>Uint8Array<ArrayBuffer>}).fromBase64;
  if(native)return native(s).buffer;
  const raw=atob(s),a=new Uint8Array(raw.length);
  for(let i=0;i<a.length;i++)a[i]=raw.charCodeAt(i);
  return a.buffer;
}
async function open(key:string,priority?:RequestPriority,signal?:AbortSignal):Promise<Response>{
  const inline=document.getElementById(key);
  if(inline)return new Response(decode(inline.textContent!));
  if(location.protocol==='file:'){
    return new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      let received=false;
      const fail=()=>reject(Error('Missing local data — '+key));
      Object.assign(script,{receive:(encoded:string)=>{
        received=true;
        try{resolve(new Response(decode(encoded)));}catch(e){reject(e);}
      }});
      script.src='./local/'+key+'.js';
      script.onerror=()=>{script.remove();fail();};
      script.onload=()=>{script.remove();if(!received)fail();};
      document.head.append(script);
    });
  }
  const response=await fetch('./'+key,{priority,signal});
  if(!response.ok) throw Error('Missing '+key);
  return response;
}
// A hosted part is the gzip of the low byte of every 16-bit code, then every
// high byte. Neighbouring codes share high bytes, so this is a third smaller
// than the solver's file. Fill dest in the original order as bytes arrive.
export async function unpackPart(packed:Response,dest:Uint8Array<ArrayBuffer>){
  const reader=packed.body!.pipeThrough(new DecompressionStream('gzip')).getReader();
  const low=(dest.length+1)>>1;
  let at=0;
  for(;;){
    const {value,done}=await reader.read();
    if(done)break;
    if(at+value.length>dest.length){await reader.cancel();throw Error('Oversize trace');}
    for(let i=0;i<value.length;i++,at++)dest[at<low?2*at:2*(at-low)+1]=value[i]!;
  }
  if(at!==dest.length)throw Error('Incomplete trace');
}
// Unpack one hosted part into its places in the solver's file.
export async function addPart(packed:Response,data:ArrayBuffer,ranges:readonly (readonly [number,number])[]){
  const bytes=new Uint8Array(ranges.reduce((sum,[,size])=>sum+size,0));
  await unpackPart(packed,bytes);
  let from=0;
  for(const [to,size] of ranges)new Uint8Array(data,to,size).set(bytes.subarray(from,from+=size));
}
async function asset(id:Edition, filename:string, expected:string, priority?:RequestPriority) {
  const key=id+'/'+filename;
  const bytes=await (await open(key,priority)).arrayBuffer();
  await verify(bytes,expected,key);
  return bytes;
}

export async function verify(bytes:ArrayBuffer,expected:string,key:string) {
  const sha=await crypto.subtle.digest('SHA-256',bytes);
  if (Array.from(new Uint8Array(sha),x=>x.toString(16).padStart(2,'0')).join('')!==expected)
    throw Error('Wrong performance file — '+key);
}

export const hasHands=()=>!!bindings?.warm.hand;
export async function handTrace(samples:number){
  const digest=bindings!.warm.hand!;
  const key='assets/hands-'+digest.slice(0,16)+'.bin';
  const bytes=await (await open(key)).arrayBuffer();
  await verify(bytes,digest,key);
  return unpackHands(bytes,samples);
}

// One row per millisecond plus the last endpoint. Use the same two
// knots and fraction as jet_pipe and the 48 kHz close-up.
export async function unpackHands(bytes:ArrayBuffer,samples:number){
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const codes=new Int16Array(await new Response(stream).arrayBuffer());
  const units=[...Array(10).fill([1e-6,1e-6,1e-4,1e-3,1e-6]).flat() as number[],
    .1,.1,1e-6,1e-6,1e-4,1e-5,1e-6,1e-7,1e-6,1e-5,
    1e-6,1e-6,2e-8,2e-8,1e-7,1e-7,1e-6,1e-6,1e-6];
  const width=units.length;
  if(codes.length!==width*(1+samples/48))throw Error('Incomplete player motion');
  for(let i=width;i<codes.length;i++)codes[i]=codes[i]!+codes[i-width]!;
  // One peak per uninterrupted touch under pressure or inward breath.
  // Index what the body did, including a brush that reached the palate.
  const releases=new Map<number,number>();
  function peaks(column:number){
    const times:number[]=[];
    let high=0;
    for(let base=0;base<codes.length;base+=width){
      const value=column===54&&codes[base+50]!<=0?0:codes[base+column]!;
      if(!value){
        // A release must actually restart the jet. Keep the first
        // flowing knot after contact, independent of the score clock.
        if(high&&column===54&&codes[base+51]!>0&&codes[base+57]!>0)
          releases.set(times[times.length-1]!,base/width);
        high=0;
      }
      else if(value>high){
        if(!high)times.push(0);
        times[times.length-1]=base/width;
        high=value;
      }
    }
    return times;
  }
  function read(sample:number){
    const s=Math.max(0,Math.min(sample,samples-1));
    const base=Math.floor(s/48)*width,a=(s%48)/48;
    const values=new Float32Array(width);
    for(let i=0;i<width;i++){
      const x=codes[base+i]!;
      values[i]=units[i]!*(x+a*(codes[base+width+i]!-x));
    }
    return values;
  }
  return Object.assign(read,{closures:peaks(54),releases,intakes:peaks(56)});
}

export const raySamples=84;
const liveWidth=5+33+2*33, rayWidth=18*raySamples;
export type LivePage={start:number;power:Float32Array[];waves:Float32Array[]};
// The solver's file holds one block after the other: the facts as JSON, every
// 120 Hz row, every live row, then the scales and codes of the 30 Hz rays. A
// hosted part holds five seconds of all four, so playback fetches what it needs.
export const partFrames=600;
function layout(facts:number,{frames,scale}:Metadata){
  const start=8+facts,row=2*scale.length,live=2*liveWidth,images=Math.ceil(frames/4);
  const liveStart=start+row*frames,raysStart=liveStart+live*frames;
  // timeline() reads the last second from one part.
  const count=Math.ceil((frames-120)/partFrames);
  const ranges=(part:number)=>{
    const a=part*partFrames,b=part===count-1?frames:a+partFrames;
    const i=a/4,j=Math.ceil(b/4);
    return [[start+row*a,row*(b-a)],[liveStart+live*a,live*(b-a)],
      [raysStart+4*i,4*(j-i)],[raysStart+4*images+rayWidth*i,rayWidth*(j-i)]] as const;
  };
  return {start,liveStart,raysStart,images,count,ranges,size:raysStart+images*(4+rayWidth)};
}
// Room for the whole of a solver's file, with only its facts filled in.
export function traceFile(facts:ArrayBuffer){
  const meta=JSON.parse(new TextDecoder().decode(facts)) as Metadata;
  const data=new ArrayBuffer(layout(facts.byteLength,meta).size),head=new DataView(data);
  head.setUint32(0,0x4a455435);
  head.setUint32(4,facts.byteLength,true);
  new Uint8Array(data).set(new Uint8Array(facts),8);
  return data;
}
export function loadTrace(data:ArrayBuffer,id:Edition,binding:Binding) {
  const gas=gasOf(id), gold=id!==gas;
  const reader=new DataView(data);
  const facts=data.slice(8,8+reader.getUint32(4,true));
  const meta=JSON.parse(new TextDecoder().decode(facts)) as Metadata;
  const width=meta.scale.length;
  const parts=layout(facts.byteLength,meta);
  const {start,liveStart,raysStart,images}=parts;
  if (reader.getUint32(0)!==0x4a455435 || meta.pcm!==binding.pcm || meta.controls!==binding.controls ||
      !meta.flight || meta.substeps!==4 ||
      !meta.axial || meta.jetLaw!=='shear' || (!meta.study&&(!meta.intake||!meta.suction)) ||
      !binding.sheet || !binding.motion || meta.sheet!==binding.sheet || meta.motion!==binding.motion ||
      meta.metal?.card!==binding.card || binding.card!==(gold?'gold-14k-px0314':'silver-pure-smith-fickett-nist1995') ||
      meta.audio!==binding.audio || meta.cold!==(gas==='cold') || meta.holes.length!==16 ||
      meta.study!==(gas==='study') || meta.notes.length!==(meta.study?0:1022) ||
      (meta.articulation!==undefined && (meta.articulation.length!==meta.notes.length ||
        !/^[tds][tds-]*$/.test(meta.articulation))) ||
      meta.samples!==(meta.study?17600:meta.notes.at(-1)![1]+2600)*48 ||
      (meta.study&&meta.pitch?.length!==176) ||
      meta.windows.length!==(meta.study?176:2044) || meta.hz!==120 || meta.rate!==48000 ||
      meta.windows.some((ms,i)=>{
        if(meta.study)return ms!==i*100;
        const [a,b]=meta.notes[i>>1]!;
        return ms!==(i%2===0?a:Math.floor((a+b)/2)-12);
      }) ||
      JSON.stringify(meta.mics)!==JSON.stringify(binding.mics) || meta.mics[0]?.pcm!==binding.pcm ||
      meta.mics[0]?.audio!==binding.audio || meta.room!=='gallery' ||
      JSON.stringify(meta.mics.map(m=>m.angles))!=='[[28,34],[-45],[45],[28,34]]' ||
      meta.mics.map(m=>m.name).join()!=='air.flac,head.flac,foot.flac,direct.flac' ||
      JSON.stringify(meta.pages)!==JSON.stringify(binding.pages) ||
      meta.pages.length!==Math.ceil(meta.windows.length/pageSize) ||
      meta.pages.some((p,i)=>p.count!==Math.min(pageSize,meta.windows.length-i*pageSize)) ||
      meta.cells!==128 || meta.bore.length!==meta.cells+1 ||
      width!==21+2*meta.bore.length+1+18+240+49 || meta.playback?.length!==liveWidth ||
      !meta.playback.every(x=>Number.isFinite(x)&&x>0) || data.byteLength!==parts.size ||
      meta.frames!==Math.floor(meta.samples/400))
    throw Error('Mismatched air column and sound');
  // Playback is random-access, including a loop wrap or a seek to the tail.
  // Only explicit close-ups need a separate microscope download.
  const liveAt=(index:number,j:number)=>
    reader.getInt16(liveStart+2*(index*liveWidth+j),true)*meta.playback[j]!;
  let page:LivePage|undefined;
  function timeline(index:number){
    const start=Math.min(Math.floor(index/meta.hz)*meta.hz,meta.frames-meta.hz);
    if(page?.start===start)return page;
    const power=Array.from({length:5},(_,k)=>{
      const values=new Float32Array(meta.hz);
      for(let i=0;i<meta.hz;i++)values[i]=liveAt(start+i,k);
      return values;
    });
    const waves=Array.from({length:2},(_,k)=>{
      const values=new Float32Array(meta.hz*33);
      for(let i=0;i<meta.hz;i++)for(let j=0;j<33;j++)
        values[i*33+j]=liveAt(start+i,38+k*33+j);
      return values;
    });
    page={start,power,waves};
    return page;
  }
  const velocity=(index:number,i:number)=>liveAt(index,5+i);
  const rates=Array.from({length:18},()=>new Float64Array(raySamples));
  let image=-1;
  function rays(index:number){
    const next=Math.floor(index/4);
    if(next!==image){
      const scale=reader.getFloat32(raysStart+4*next,true)/(127*127);
      let offset=raysStart+4*images+rayWidth*next;
      for(const signal of rates)for(let i=0;i<raySamples;i++){
        const code=reader.getInt8(offset++);
        signal[i]=scale*code*Math.abs(code);
      }
      image=next;
    }
    return rates;
  }
  const shell=(index:number)=>{
    const from=(index+1)*width-49;
    const values=new Array<number>(49);
    for(let j=0;j<values.length;j++)values[j]=reader.getInt16(start+2*(from+j),true)*meta.scale[width-49+j]!;
    return values;
  };
  // The largest bend of each cover, over the whole file. The builder asks once.
  const peaks=()=>Array.from({length:16},(_,vent)=>{
    let largest=0,at=0;
    for(let i=0;i<meta.frames;i++){
      const value=Math.abs(reader.getInt16(start+2*((i+1)*width-16+vent),true));
      if(value>largest){largest=value;at=i;}
    }
    return largest?at:null;
  });
  function peak(vent:number){
    const at=binding.peaks[vent]!;
    return at===null?null:at/meta.hz;
  }
  // Only unpack the five channels needed by the performance roll once.
  // Do not walk the 120 Hz file on every animation frame. A part that is
  // still arriving stays NaN, and the roll leaves a gap there.
  const breath=new Float32Array(meta.frames*5).fill(NaN);
  const rho=meta.gas[0]!;
  const inlet=21+2*meta.bore.length;
  function admit(part:number){
    const end=part===parts.count-1?meta.frames:(part+1)*partFrames;
    for(let i=part*partFrames;i<end;i++){
      const v=(k:number)=>meta.scale[k]!*reader.getInt16(start+2*(i*width+k),true);
      const p=v(0),h=v(2),span=v(3);
      breath[i*5]=p;
      breath[i*5+1]=v(1)*1000;
      breath[i*5+2]=h*span*1e6;
      breath[i*5+3]=800*h*span*Math.sqrt(2*p/rho); // integral of sech², L/s
      breath[i*5+4]=-1000*v(inlet); // positive inward
    }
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
      intake:breath[index*5+4]!, velocity:null as number[]|null,
      q:v.slice(-160,-80),drive:v.slice(-80),jet:null as number[]|null,jetPeak:0};
  };
  return {meta,facts,parts,admit,frame,shell,peaks,peak,breath,timeline,velocity,rays};
}
export type Exposure=ReturnType<ReturnType<typeof loadTrace>['frame']>;
export const rate=48000, count=1152, pageSize=32;
const channelsPerCapture=143;
const captureBytes=4*(channelsPerCapture+25*21)+channelsPerCapture*count;
export type Lens=ReturnType<typeof unpack>;
export function unpack(bytes:ArrayBuffer,page:Page,slot:number,startMs:number){
  const n=page.count, width=channelsPerCapture;
  if(bytes.byteLength!==n*captureBytes||slot<0||slot>=n)
    throw Error('Truncated microscope page');
  const scale=new Float32Array(bytes,slot*4*width,width);
  const controls=new Float32Array(bytes,(n*width+slot*525)*4,525);
  const series=new Int8Array(bytes,(width+525)*4*n+slot*width*count,width*count);
  // All channels live with the capture. Give each a disjoint view of one allocation.
  const stride=count*Float32Array.BYTES_PER_ELEMENT;
  const buffer=new ArrayBuffer(width*stride);
  const channels=Array.from(scale,(unit,j)=>{
    const values=new Float32Array(buffer,j*stride,count);
    for(let i=0;i<count;i++){
      const v=series[j*count+i]!;
      values[i]=unit*v*Math.abs(v)/(127*127);
    }
    return values;
  });
  function at(j:number,i:number){return channels[j]![i]!;}
  const control=(k:number,i:number)=>{
    const p=Math.floor(i/48)*21+k;
    return controls[p]!+(controls[p+21]!-controls[p]!)*(i%48)/48;
  };
  function samples(j:number,length:number,i:number){
    const values=new Array<number>(length);
    for(let k=0;k<length;k++)values[k]=at(j+k,i);
    return values;
  }
  function keyPositions(i:number){
    const keys=new Array<number>(16);
    for(let j=0;j<keys.length;j++)keys[j]=control(j+5,i);
    return keys;
  }
  // The acoustic probes refer to one 48 kHz interval. The solver holds
  // its player input for four ticks, taking the final jet into scope.
  const station0=(phase:number)=>phase===3?33:104+phase*13;
  // Use one vertical scale across all four substeps and the entire exposure.
  let jetPeak=0;
  for(let j=0;j<4;j++)for(let k=0;k<13;k++)
    jetPeak=Math.max(jetPeak,scale[station0(j)+k]!);
  const edge=new Float32Array(count*4);
  const crossings:number[]=[];
  let prev=0;
  for(let j=0;j<edge.length;j++){
    const sample=j>>2;
    const eta=edge[j]=at(station0(j%4)+12,sample);
    const side=control(0,sample)>0?Math.sign(eta-control(4,sample)):0;
    if(side*prev<0)crossings.push(j);
    prev=side;
  }
  function inspect(frame:Exposure,i:number,meta:Metadata,phase=3){
    const jet=samples(station0(phase),13,i);
    const pressure=control(0,i);
    const wave=meta.bore.map((_,k)=>{
      const s=k*32/meta.cells;
      return at(Math.floor(s),i)+(at(Math.ceil(s),i)-at(Math.floor(s),i))*(s%1);
    });
    return {...frame,pressure,reach:control(1,i),height:control(2,i),span:control(3,i),
      offset:control(4,i),speed:Math.sqrt(2*pressure/meta.gas[0]!),
      keys:keyPositions(i),jet,jetPeak,wave,flow:samples(51,18,i),
      velocity:samples(71,33,i)};
  }
  return {at,control,inspect,channels,startMs,edge,crossings};
}

// Bound whole-performance storage even after visiting all 24 recordings.
// A request shares its in-flight promise, but a failed load is retryable.
// load() can also drop its own entry later. Its signal aborts when another
// entry takes the place of this one. The entry in use goes last.
export function cache<K,V>(limit:number,load:(key:K,drop:()=>void,signal:AbortSignal)=>Promise<V>){
  const map=new Map<K,{task:Promise<V>;line:AbortController}>();
  return (key:K,inUse=key)=>{
    let entry=map.get(key);
    const used=map.get(inUse);
    if(used){map.delete(inUse);map.set(inUse,used);}
    if(entry)map.delete(key);
    else{
      const line=new AbortController();
      const drop=()=>{if(map.get(key)?.line===line)map.delete(key);};
      entry={task:load(key,drop,line.signal),line};
      entry.task.catch(drop);
    }
    map.set(key,entry);
    if(map.size>limit){
      const [old,{line}]=map.entries().next().value!;
      map.delete(old);line.abort();
    }
    return entry.task;
  };
}
// The player reads a recording while it arrives. Its file may come last.
export async function recordingFile(id:Edition,m:number,signal:AbortSignal){
  const mic=bindings![id].mics[m]!;
  return {file:await open(id+'/'+mic.name,'low',signal),mic};
}
// Waits, but not past the moment the connection comes back.
const calm=(ms:number)=>new Promise<void>(resolve=>{
  const go=()=>{clearTimeout(timer);removeEventListener('online',go);resolve();};
  const timer=setTimeout(go,ms);
  addEventListener('online',go);
});
const prepared=cache(3,async(id:Edition)=>{
  const binding=bindings![id];
  const data=traceFile(await asset(id,'facts.json',binding.facts));
  const trace=loadTrace(data,id,binding);
  const {parts}=trace,there=new Set<number>(),asked=new Set<number>(),failures=new Map<number,number>();
  if(parts.count!==binding.parts.length)throw Error('Mismatched parts');
  let running=0;
  const part=cache(parts.count,async(i:number)=>{
    // The page opens on the first part. The others share the line with the sound.
    const packed=await asset(id,'fields-'+i+'.bin',binding.parts[i]!,i?'low':undefined);
    await addPart(new Response(packed),data,parts.ranges(i));
    trace.admit(i);
    there.add(i);
  });
  const partAt=(seconds:number)=>Math.min(parts.count-1,Math.floor(exposureAt(Math.max(0,seconds))/partFrames));
  // Whether the fields of this moment have arrived. Until then every reader
  // of the trace finds zeros.
  const has=(seconds:number)=>there.has(partAt(seconds));
  const load=(seconds:number)=>part(partAt(seconds));
  // Whether this moment's part has failed and is being asked for again.
  const failing=(seconds:number)=>failures.has(partAt(seconds));
  // Ask for a stretch of the performance, three parts at a time and the first
  // at once. The page asks at every frame. tell() hears of each part that was
  // missing. After a failure it hears the error at once, and is called again
  // when the page may ask once more: a broken line gets some time.
  function supply(from:number,to:number,tell:(error?:unknown)=>void){
    const first=partAt(from);
    for(let i=first;i<=partAt(to);i++){
      if(there.has(i)||asked.has(i))continue;
      if(i!==first&&running>2)return;
      asked.add(i);running++;
      void part(i).finally(()=>{running--;}).then(()=>{
        failures.delete(i);asked.delete(i);tell();
      },async(e:unknown)=>{
        const n=failures.get(i)??0;
        failures.set(i,n+1);tell(e);
        await calm(Math.min(64000,2000*2**n));
        asked.delete(i);tell();
      });
    }
  }
  const pages=cache(2,async(p:number)=>{
    const page=binding.pages[p]!;
    const encoded=await asset(id,page.name,page.sha);
    const input=new Blob([encoded]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    const block=new Uint8Array(page.count*captureBytes);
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
    const p=Math.floor(index/pageSize);
    return unpack(await pages(p),binding.pages[p]!,index%pageSize,trace.meta.windows[index]!);
  }
  return {...trace,microscope,has,failing,load,supply,id,gas:gasOf(id),gold:id!==gasOf(id)};
});
export function performanceFor(id:Edition){return prepared(id);}
export type Take=Awaited<ReturnType<typeof performanceFor>>;
