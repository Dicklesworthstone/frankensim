import {columns,fullScalePa,instrument} from "./take.ts";
import {tick,ticksPerSecond as hz,type Command,type Note} from "./jig.ts";
import {pitch} from "./observatory.ts";
import {poseWidth} from "../windBoundary.ts";

export const articulations=["extend","tongue","fingers","strike","cut","slur"] as const;
export type Articulation=typeof articulations[number];
export type Gesture={bar:0|26|58;pressure:number;width:number;closure:number;articulation?:Articulation};
export type Reply=Pick<Note,"start"|"end"|"name"|"mask"|"bar">;
export const detailTicks=24;

// Both histories have identical input from tick 205 on. The initial drive
// is a gesture, never a note or an initial acoustic field.
function held(high:boolean,pressure:number){
  return Array.from({length:600},(_,k)=>{
    const lead=high?1000:230;
    const fraction=Math.min(1,Math.max(0,(k-140)/65));
    const envelope=Math.max(0,Math.min(1,k/17,(530-k)/24));
    return {mask:7,pa:(lead+(pressure-lead)*fraction)*envelope,tongue:0};
  });
}

export function reply(notes:Note[],bar:26|58){
  const n=notes.find(n=>n.bar===bar+1&&n.beat===0);
  if(!n||n.name!=="B6"||n.mask!==31)throw Error("Missing high reply");
  return n;
}

// The previous second supplies the entire state. Read the next packet
// for its controls alone. Both trials finish by letting the second B die
// away under the same 32 ms release, before the next fingering.
function repeat(packets:ArrayBuffer[],note:Reply){
  const release=hz+note.start%hz,stop=release+note.end-note.start;
  if(packets.length!==2||![release,stop].every(Number.isInteger)||
      stop<=release+detailTicks||stop>2*hz-60)throw Error("Incomplete reply");
  const commands:Command[]=[];
  let state:Uint8Array|undefined;
  for(const packet of packets){
    const data=new DataView(packet),offset=data.getUint32(0,true);
    if(offset<5||offset+hz*17!==packet.byteLength)throw Error("Bad reply packet");
    state??=new Uint8Array(packet,4,offset-4);
    for(let i=offset;i<packet.byteLength;i+=17){
      const j=commands.length;
      if(j<stop)commands.push({mask:data.getUint8(i),pa:data.getFloat64(i+1,true),tongue:data.getFloat64(i+9,true)});
      else{
        const last=commands[stop-1]!;
        commands.push({...last,pa:last.pa*Math.max(0,1-(j-stop+1)/12)});
      }
    }
  }
  return {commands,release,state};
}

export function rehearse(wasm:WebAssembly.Module,observer:WebAssembly.Module,card:string,
    gesture:Gesture,second:boolean,packets:ArrayBuffer[]=[],note?:Reply){
  const {bar,pressure,width,closure,articulation="extend"}=gesture;
  if(![0,26,58].includes(bar)||![pressure,width,closure].every(Number.isInteger)||
    !articulations.includes(articulation)||(!bar&&articulation!=="extend")||
    pressure<240||pressure>940||width<0||width>20||closure<0||closure>100)
    throw Error("Invalid breath gesture");
  if(bar&&(!note||note.name!=="B6"||note.mask!==31||note.bar!==bar+1))
    throw Error("Wrong reply");
  const {commands,release,state}=bar?repeat(packets,note!):
    {commands:held(second,pressure),release:225,state:undefined};
  // Never replace the first B's attack or the next fingering. During the
  // repeat L2 closes (strike through A), then L1 opens (cut from above).
  // Remove just the requested actions. The actual pad motion, tongue gap
  // and register still follow from the shared player's loaded state.
  if(!bar||second){
    if(articulation==="extend"){
      for(let i=release-width;i<release;i++)
        commands[i]!.tongue=Math.max(commands[i]!.tongue,closure/100);
    }else{
      for(let i=release-detailTicks;i<release+detailTicks;i++){
        const c=commands[i]!;
        if(articulation!=="tongue")c.tongue=0;
        if(articulation!=="fingers"&&articulation!=="strike")c.mask|=16;
        if(articulation!=="fingers"&&articulation!=="cut")c.mask&=~32;
      }
    }
  }

  const n=commands.length,voice=instrument(wasm,card,"breath");
  if(state)voice.restore(state);
  const rig=voice.body?.rig,motion=new Float32Array(rig?n*16*poseWidth:0);
  const mic=new Float32Array(n*tick),rows=new Float32Array(n*16*columns);
  const inputs=new Float32Array(n*2),rms=new Float32Array(n*111);
  const start=(release-detailTicks)*tick;
  const detail=new Float32Array(2*detailTicks*tick*columns);
  // Re-run only the 128 ms around release with every-sample observation.
  // Never take sound from the observer. Check its phase against both
  // native outputs before the worker hands the trial to the listener.
  let seen=0;
  const sensor=instrument(observer,card,"breath",(i,row)=>{
    if(i!==seen%tick||seen>=2*detailTicks*tick||row[164]!==mic[start+seen])
      throw Error("Lost the microphone clock");
    if(i%8===0){
      const at=(start+seen)/8*columns;
      for(let j=0;j<columns;j++)if(!Object.is(row[j],rows[at+j]))throw Error("Lost the field clock");
    }
    detail.set(row,seen++*columns);
  });
  for(const [k,c] of commands.entries()){
    if(k===release-detailTicks)sensor.restore(voice.snapshot());
    inputs[k*2]=c.pa;inputs[k*2+1]=c.tongue;
    const block=voice.step(c);
    if(voice.body)motion.set(voice.body.pose,k*16*poseWidth);
    mic.set(block.subarray(0,tick),k*tick);
    rows.set(block.subarray(tick),k*columns*16);
    for(let i=0;i<111;i++){
      let sum=0;
      for(let j=0;j<16;j++)sum+=block[tick+j*columns+16+i]!**2;
      rms[k*111+i]=Math.sqrt(sum/16);
    }
    if(k>=release-detailTicks&&k<release+detailTicks)sensor.step(c);
  }
  if(seen!==2*detailTicks*tick||!mic.every(x=>Math.abs(x)<fullScalePa)||
    !rows.every(Number.isFinite)||!motion.every(Number.isFinite)||!detail.every(Number.isFinite))throw Error("Invalid trial");
  // Independent of the commanded note. A zero means no reliable period.
  const frequencies=Float32Array.from(commands,(_,i)=>pitch(mic,i*tick));
  const fingers=Uint8Array.from(commands,c=>c.mask);
  return {mic,rows,rms,inputs,fingers,frequencies,detail,start,release,rig,motion};
}
export type Trial=ReturnType<typeof rehearse>;

// The two B trials share their complete history until the requested
// intervention. Locate the first numerical difference, with no hearing
// threshold. Round-off and grid dispersion affect this timestamp.
export function arrivals(a:Trial,b:Trial){
  const tickIndex=a.fingers.findIndex((x,i)=>x!==b.fingers[i]||a.inputs[2*i+1]!==b.inputs[2*i+1]);
  if(tickIndex<0)return [];
  const origin=tickIndex*tick;
  if(a.start!==b.start||origin<a.start||a.detail.length!==b.detail.length)
    throw Error("Different observation clocks");
  // A finger can change the bore and the microphone without changing
  // the imposed supply at all. Never invent an arrival at such a probe.
  return [0,56,126,164].flatMap(col=>{
    let i=col;
    while(i<a.detail.length&&a.detail[i]===b.detail[i])i+=columns;
    if(i>=a.detail.length)return [];
    const sample=a.start+(i-col)/columns;
    if(sample<origin)throw Error("No shared history for this stroke");
    return [{col,sample,elapsed:sample-origin}];
  });
}
