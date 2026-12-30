// The same 48 kHz sample address controls sound, kinematics and probes.
// Mesh and action fields use SI. Palm coordinates are in keyboard mm.
type Field = Float32Array | Int16Array | Uint16Array | Int8Array | Uint32Array;
type Fields = Record<string, [number, number, string]>;
type Meta = {
  samples: number; hz: number; rank: number; step: number; stations: number; frames: number;
  limbStep: number; handStep?: number; peak: number; pa: number; page: number; kind: Edition; soft?: boolean;
  padScale: number[]; wristArc: number; length: number[][]; root: number[][];
  radii: number[][]; pulp: number[]; bend: number[]; planes?: [number,number];
};
export type Edition = "grand" | "dry" | "gold";
export type Mic = "hall" | "direct" | "bench" | "row";
// `board` has the shapes of the soundboard when they are a file of their own.
export type Files = {model:string; board?:string; pages:string[]; direct:string[]; hall?:string[]; bench?:string[]; row?:string[]};
declare const __STEINWAY__: Partial<Record<Edition, Files>>;
export const editions = __STEINWAY__;
export const RATE = 48000;
export const course = 13;
export const black=(midi:number)=>[1,3,6,8,10].includes(midi%12);
export const keyName = (key:number) => ["C","C♯","D","D♯","E","F","F♯","G","G♯","A","A♯","B"][key%12]!+(Math.floor(key/12)-1);
export const clamp = (x:number, lo:number, hi:number)=>Math.max(lo,Math.min(hi,x));
// The left pedal slides the keys, the levers and the hammers together
// towards the treble until each hammer misses the leftmost string of its
// course, the one that the solve leaves out of the blow. Drawn in
// proportion to the pedal's travel, up to a stop at 15 mm.
export const softPedal=(f:Frame)=>f.left?.[2]??(f.controls?.soft?.018:0);
export const slide=(f:Frame)=>.00324*clamp(softPedal(f)/.015,0,1);

// A line can hang without an error. When nothing has come for this long,
// a new request has a chance that the old one no longer has. Sound is
// asked for six seconds before it is due, so it cannot wait as long.
const SILENCE={high:4000,auto:12000,low:12000};
export class LineError extends Error {}
export async function readAsset(name:string,priority:"high"|"low"|"auto"="auto",signal?:AbortSignal) {
  const watch=new AbortController();
  const give=()=>watch.abort(signal!.reason);
  if(signal?.aborted)give();else signal?.addEventListener("abort",give,{once:true});
  let timer=0;
  const heard=()=>{
    clearTimeout(timer);
    timer=window.setTimeout(()=>watch.abort(new LineError("The connection stalled")),SILENCE[priority]);
  };
  const done=()=>{clearTimeout(timer);signal?.removeEventListener("abort",give);};
  heard();
  try{
    const r = await fetch(name,{priority,signal:watch.signal});
    if(r.status===429||r.status>=500)throw new LineError(`The server is busy (${r.status})`);
    if(!r.ok) throw new Error(`Missing recital data (${r.status})`);
    if(!r.body){done();return r;}
    return new Response(r.body.pipeThrough(new TransformStream<Uint8Array<ArrayBuffer>,Uint8Array<ArrayBuffer>>({
      transform(part,out){heard();out.enqueue(part);},flush:done})));
  }catch(e){done();throw e;}
}
// A phone that changes from one network to another drops what it was
// loading. Six seconds of sound are scheduled ahead: time to ask again.
export async function insist<T>(name:string,load:()=>Promise<T>,signal?:AbortSignal) {
  for(let wait=400;;wait*=2){
    try{return await load();}
    catch(e){
      // Browsers report a lost line as a TypeError, some of them the end
      // of the silence above as an AbortError.
      const line=e instanceof TypeError||e instanceof LineError||e instanceof DOMException&&e.name==="AbortError";
      if(signal?.aborted||!line)throw e;
      if(wait>3200)throw new LineError(name+" did not arrive. Check the connection and try again.",{cause:e});
      await new Promise(next=>setTimeout(next,wait));
    }
  }
}
async function packet<T>(url:string,priority:"low"|"auto"="auto",signal?:AbortSignal) {
  const r=await readAsset(url,priority,signal);
  if(!r.body) throw new Error("Missing performance stream");
  const bytes=await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const header=new DataView(bytes);
  if(header.getUint32(0)!==0x44323734) throw new Error("Unexpected piano export");
  const len=header.getUint32(4,true);
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,8,len))) as T & {fields:Fields};
  const fields: Record<string,Field>={};
  for(const [name,[base,count,fmt]] of Object.entries(meta.fields)) {
    const type=fmt==="<f4"?Float32Array:fmt==="<u2"?Uint16Array:fmt==="<u4"?Uint32Array:
      fmt==="<i2"?Int16Array:fmt==="|i1"?Int8Array:null;
    if(!type) throw new Error("Unknown probe format");
    fields[name]=new type(bytes,8+len+base,count);
  }
  function field(key:string, n?:number) {
    const a=fields[key];
    if(!a || (n!==undefined && a.length!==n))throw new Error("Invalid "+key+" in performance");
    return a;
  }
  return {meta,field};
}

export type Note = {
  id:number; key:number; digit:number; bar:number; x:number; z:number; speed:number;
  peak:number; kinetic:number; work:number; jacobian:number; start:number; launch:number;
  leave:number; off:number; end:number;
};
// What only the picture needs of a model.
function soundboard({meta,field}:Awaited<ReturnType<typeof packet<unknown>>>,rank:number) {
  const nodes=field("nodes"),board=field("shape",nodes.length/2*rank);
  const normal=field("normal",rank);
  const shape=new Float32Array(board.length),whole=board instanceof Int8Array?127:32767;
  for(let i=0;i<shape.length;i++)shape[i]=board[i]!*normal[i%rank]!/whole;
  return {nodes,triangles:field("triangles"),beams:field("beams"),shape,
    thickness:meta.fields.thickness?field("thickness",nodes.length/2):undefined};
}
export type Model = Awaited<ReturnType<typeof readModel>>;
export async function readModel(name:Edition) {
  const files=editions[name]!;
  const {meta,field}=await insist("The score",()=>packet<Meta>(files.model));
  const times=field("ticks"), info=field("notes");
  if(meta.kind!==name || meta.hz!==RATE || !meta.page || times.length%5 || info.length!==times.length*2
    ||files.pages.length!==Math.ceil(meta.samples/meta.page)||!times.length)throw new Error("Inconsistent recital clock");
  // The Op. 58 pickup is bar zero. Early exports counted it as one.
  const pickup=info[2]!;
  const notes:Note[]=[];
  for(let t=0;t<times.length;t+=5){
    const i=t*2;
    notes.push({id:notes.length,key:info[i]!,digit:info[i+1]!,bar:info[i+2]!-pickup,
      x:info[i+3]!,z:info[i+4]!,speed:info[i+5]!,peak:info[i+6]!,kinetic:info[i+7]!,
      work:info[i+8]!,jacobian:info[i+9]!,start:times[t]!,launch:times[t+1]!,leave:times[t+2]!,
      off:times[t+3]!,end:times[t+4]!});
  }
  const ordered=[...notes].sort((a,b)=>a.launch-b.launch||a.key-b.key);
  const fingers=new Map<number,Note[]>();
  for(const note of ordered){
    const list=fingers.get(note.digit);
    if(list)list.push(note);else fingers.set(note.digit,[note]);
  }
  const bars=new Map<number,number>();
  for(const n of ordered) if(!bars.has(n.bar))bars.set(n.bar,n.launch);
  // This is enough to play. The shapes of the soundboard are eight times
  // as much to load. form() adds them for the picture.
  const none=new Float32Array(),shapes:ReturnType<typeof soundboard>={nodes:none,triangles:none,beams:none,shape:none,thickness:undefined};
  let formed:Promise<void>|undefined;
  const model={files,meta,notes,ordered,fingers,bars,course:field("courses",88*course),sections:field("sections",88*2),
    modes:field("modes",2*meta.rank),envelope:field("envelope"),...shapes,
    form:():Promise<void>=>formed??=(async()=>{
      const part=files.board?await insist("The picture",()=>packet<unknown>(files.board!)):{meta,field};
      Object.assign(model,soundboard(part,meta.rank));
    })().catch(e=>{formed=undefined;throw e;})};
  return model;
}

function unpack(data:Field, magnitudes:ArrayLike<number>) {
  const result=new Float32Array(data.length);
  for(let i=0;i<data.length;i++) result[i]=data[i]!*magnitudes[i%magnitudes.length]!/32767;
  return result;
}
function at(data:ArrayLike<number>, width:number, ix:number, start:number=0, n=data.length/width):Float32Array {
  const t=clamp(ix,0,n-1);
  const k=Math.floor(t), f=t-k, row=(k+start)*width;
  const b=k+1<n?row+width:row;
  const point=new Float32Array(width);
  for(let j=0;j<width;j++) point[j]=(1-f)*data[row+j]!+f*data[b+j]!;
  return point;
}

// The limbs are sampled at 2 kHz. Between samples interpolate the
// contact channels only on the compressed part of a crossing. A straight
// fade through the entire interval leaves a force in the open gap.
function padAt(data:Float32Array,ix:number,arm:number,start=0,n=data.length/11){
  const u=at(data,11,ix,start,n);
  if(ix<=0||ix>=n-1||Number.isInteger(ix)||u[5]!+u[6]! === 0)return u;
  const k=Math.floor(ix),a=11*(start+k),b=a+11;
  const attached=(i:number)=>data[i+5]!+data[i+6]!>0;
  if(attached(a)===attached(b))return u;
  const on=attached(a)?a:b,off=on===a?b:a;
  const part=on===a?1-(ix-k):ix-k;
  const depth=data[on+5]!+data[on+6]!;
  const gap=Math.max(0,arm*data[off+2]!-data[off]!);
  const fraction=Math.max(0,part-(1-part)*gap/depth);
  for(let j=4;j<=7;j++)u[j]=fraction*data[on+j]!;
  return u;
}
type Span = {first:number;end:number;start:number;stop:number};
export type Page = Awaited<ReturnType<typeof readPage>>;
export type Frame = ReturnType<Page["at"]>&{
  live?: Map<number,{held:boolean;damped:boolean;hammerPositionM:number}>;
  // A controller reports the switches, not the position of a foot.
  controls?: {lastKey:number;soft:boolean;middle:boolean};
  dips?: Float32Array;
  /** A measured live pad. A scrubbed attack has its own mechanical clock. */
  touchTime?: number;
};
export type Blow = {
  note:Note; t:number; hit:number; peak:number; clear:number; caught:number; fullEnd:number;
  touches:number[];load:number;impulse:number;launchY:number;
  point:(sample:number)=>Float32Array;
};
export type Press = {note:Note; point:(sample:number)=>Float32Array};
export async function readPage(model:Model,index:number,signal?:AbortSignal) {
  const {meta:m,files,notes}=model;
  const {meta:span,field}=await packet<Span>(files.pages[index]!,"low",signal);
  const {first,end,start,stop}=span, n=end-first;
  if(start>index*m.page||stop<Math.min((index+1)*m.page,m.samples)||n<1)
    throw new Error("Lost a page of the score");
  const step=m.handStep??m.step, handRows=n*m.step/step;
  const palm=unpack(field("wrist",8*handRows),[800,128,96,64]);
  const joint=unpack(field("joint",30*handRows),[Math.PI]);
  const foot=unpack(field("foot"),m.padScale);
  const left=span.fields.left?unpack(field("left"),m.padScale):undefined;
  const limb=unpack(field("limb"),m.padScale);
  const active=field("held");
  const press:Press[]=[];
  for(let j=0;j<active.length;j+=3) {
    const note=notes[active[j]!]!;
    const base=active[j+1]!, len=active[j+2]!;
    if(!note || note.end-note.start!==len*m.limbStep || (base+len)*11>limb.length)
      throw new Error("Unbound finger");
    const arm=(246-note.z)/226;
    press.push({note,point:s=>padAt(limb,(s-note.start)/m.limbStep,arm,base,len)});
  }
  press.sort((a,b)=>a.note.start-b.note.start);
  const table=field("blows"), strokes=unpack(field("hammer"),field("hammerScale",15));
  const flight=new Map<number,Blow>();
  for(let i=0;i<table.length;i+=6){
    const note=notes[table[i]!]!, row=table[i+1]!, size=table[i+2]!, full=table[i+3]!, len=table[i+4]!;
    const t=note.launch;
    const force=(j:number)=>strokes[(row+j)*15+6]!+strokes[(row+j)*15+7]!+strokes[(row+j)*15+8]!;
    let a=0,b=full;
    while(a<b && !force(a))a++;
    while(b>a && !force(b-1))b--;
    if(size<full || len<full || row+size>strokes.length/15)throw new Error("Incomplete hammer history");
    const touches:number[]=[];
    let load=0,impulse=0,loaded=false;
    for(let j=a;j<b;j++){
      const value=force(j);
      if(!loaded&&value>0)touches.push(t+j);
      loaded=value>0;
      if(loaded)load++;
      impulse+=value/RATE;
    }
    // The first probe follows one integration step. Back up across that
    // free step to get the clearance below the vibrating unison at let-off.
    const launchY=strokes[row*15]!-strokes[row*15+1]!/RATE;
    const regular=full+Math.ceil((len-full)/12);
    const last=full+12*(regular-full-1);
    flight.set(note.id,{note,t,hit:t+a,clear:t+b,peak:t+table[i+5]!,caught:t+len,fullEnd:t+full,touches,load,impulse,launchY,
      point(s){
        const j=s-t;
        // Earlier pages omitted the final partial interval.
        const ix=size>regular&&j>last?regular-1+(j-last)/(len-1-last):
          j<=full?j:full+(j-full)/12;
        return at(strokes,15,ix,row,size);
      }});
  }
  const ledger=field("ledger",19*n);
  const heights=span.fields.guides?unpack(field("guides",88*n),[.008]):undefined;
  const qs=unpack(field("q",n*m.rank),field("qMax",m.rank));
  // Earlier pages carry the speeds unpacked.
  const speeds=field("vRms",n*m.rank),rms=span.fields.vMax?unpack(speeds,field("vMax",m.rank)):speeds;
  const stored=field("energy",88*n);
  const wires=field("strings",24*n),amp=field("amplitude",12*n);
  const y=field("wire",12*n*m.stations);
  const pedalAt=(s:number)=>padAt(foot,(s-start)/m.limbStep,1);
  function frame(s:number, prefer?:number, digit?:number) {
    const t=clamp(s/m.step-first,0,n-1), k=Math.round(t);
    const handTime=(s-first*m.step)/step;
    const key=new Map<number,{note:Note; u:Float32Array; launchY?:number}>();
    const hammer=new Map<number,{note:Note; u:Float32Array}>();
    const contacting=new Map<number,{note:Note; u:Float32Array}>();
    const edge=new Map<number,{note:Note;u:Float32Array;palm:Float32Array;free:Float32Array;mix:number}>();
    const foot=pedalAt(s);
    for(const p of press){
      const note=p.note;
      if(note.start>s+1.5*step)break;
      // A 2 kHz trajectory can start or end between two hand samples.
      // Join the exact endpoint to a free pose at least half a step
      // away. This avoids squeezing a whole move into a single sample.
      const onset=s<note.start;
      if(onset||s>=note.leave){
        const a=onset?note.start:note.leave;
        const h=(a-first*m.step)/step;
        const j=Math.round(h)+(onset?-1:1);
        const mix=(handTime-h)/(j-h);
        if(mix>=0&&mix<1&&j>=0&&j<handRows){
          const offset=30*j+(note.digit<0?0:15)+3*(Math.abs(note.digit)-1);
          edge.set(note.digit,{note,u:p.point(a),palm:at(palm,8,h),free:joint.subarray(offset,offset+3),mix});
        }
        if(onset)continue;
      }
      if(note.end<=s) continue;
      const u=p.point(s);
      key.set(note.key,{note,u,launchY:flight.get(note.id)?.launchY});
      if(note.leave>s) contacting.set(note.digit,{note,u});
    }
    for(const blow of flight.values()){
      if(s>=blow.t && s<blow.caught) hammer.set(blow.note.key,{note:blow.note,u:blow.point(s)});
    }
    // During a long rest the preceding stroke may live on another page.
    // A digit starts loading a lever *before* the hammer launches. During a
    // lift, keep its last stroke for navigation while the hand moves freely.
    const series=digit===undefined?model.ordered:model.fingers.get(digit)??model.ordered;
    const touching=digit===undefined?undefined:contacting.get(digit)?.note;
    const chosen=(prefer===undefined?undefined:notes[prefer])??touching??series[nearest(series,s)]!;
    const energy=new Float32Array(88);
    for(let i=0;i<88;i++)energy[i]=(stored[k*88+i]!*2/32767)**2;
    const wire=new Map<number,{y:Float32Array; bridge:number}>();
    for(let j=k*12;j<k*12+12;j++){
      const midi=wires[2*j]!;
      if(!midi)break;
      const u=new Float32Array(m.stations);
      for(let h=0;h<m.stations;h++)u[h]=amp[j]!*y[j*m.stations+h]!/127;
      wire.set(midi,{y:u,bridge:wires[2*j+1]!});
    }
    // The signed vibration plots are instantaneous stroboscopic samples.
    // Only the performer and his levers interpolate on the display clock.
    const q=qs.subarray(k*m.rank,(k+1)*m.rank);
    const vrms=rms.subarray(k*m.rank,(k+1)*m.rank);
    return {sample:s,measured:(k+first)*m.step,palm:at(palm,8,handTime),angles:at(joint,30,handTime),key,edge,
      hammer,contacting,foot,left:left&&padAt(left,(s-start)/m.limbStep,1),guides:heights&&at(heights,88,t),
      ledger:ledger.subarray(k*19,k*19+19),energy,wire,q,vrms,
      note:chosen,press:press.find(p=>p.note===chosen),blow:flight.get(chosen.id)};
  }
  return {span,frame,index,flight,press,pedalAt,ledger,at:frame};
}

export function nearest(notes:Note[],sample:number) {
  let lo=0,hi=notes.length;
  while(lo<hi) {
    const mid=(lo+hi)>>>1;
    if(notes[mid]!.launch<=sample)lo=mid+1;
    else hi=mid;
  }
  return Math.max(0,lo-1);
}
