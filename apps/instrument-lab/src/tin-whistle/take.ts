import {rate,tick,type Command} from "./jig.ts";
import {playerPort} from "../windBoundary.ts";

// ABI v2. This is the same Rust module used in the worklet. Nothing in the
// render path reads reference-hz. Store all pressure samples and the first
// simultaneous (not averaged) probe row in each packet.
export const fullScalePa = 2.5;
export const columns = 166;
export const headerLength = 52;
export type Variant = "breath" | "ambient";
// Performance microphone on the player's side, upstream of the window.
// The card places the multi-aperture free-field receiver. Its position
// changes only propagation to the microphone.
export function performanceCard(card:string) {
  const original="(receiver :position (130mm 410mm 285mm)";
  if(card.split(original).length!==2) throw Error("Unexpected observer card");
  return card.replace(original,"(receiver :position (-150mm 410mm 245mm)");
}
export function instrument(module:WebAssembly.Module, text:string, variant:Variant,
  observe?:(i:number,row:Float32Array)=>void) {
  const port=playerPort(module);
  const imports:WebAssembly.Imports=port?{player:port.player}:{};
  if(observe){
    const callback=WebAssembly.Module.imports(module).some(i=>i.module==="trace"&&i.name==="row"&&i.kind==="function");
    const buffered=WebAssembly.Module.exports(module).some(e=>e.name==="device_observe_block"&&e.kind==="function");
    if(callback===buffered)throw Error("Expected exactly one full-rate observer");
    if(callback)imports.trace={
      row(i:number,at:number){observe(i,new Float32Array(device.memory.buffer,at,columns));}
    };
  }
  const device = new WebAssembly.Instance(module,imports).exports as {
    memory:WebAssembly.Memory;
    device_alloc:(size:number)=>number;
    device_load_fsim:(size:number, flags:number, sourcePorts:number)=>number;
    device_preset_mask:(i:number)=>number;
    device_preset_drive:(i:number)=>number;
    device_preset_count:()=>number;
    device_observe_block?:()=>number;
    device_step_block:(mask:number, drive:number, offset:number, tongue:number,
      vibrato:number, turbulence:number)=>number;
  };
  const bytes=new TextEncoder().encode(text);
  const ptr=device.device_alloc(bytes.length);
  if(!bytes.length||!ptr)throw Error("Device refused description size");
  new Uint8Array(device.memory.buffer,ptr,bytes.length).set(bytes);
  // The fitted hand has six contacts. Import-free and archived modules
  // consume only the first two arguments.
  const p=device.device_load_fsim(bytes.length,variant==="ambient"?16:0,port?6:0);
  if (!p) throw Error("Invalid device description");
  const geometry=new Float32Array(device.memory.buffer,p,headerLength).slice();
  if (![2,rate,tick,8,columns,110,24,6].every((x,i)=>geometry[i]===x))
    throw Error("Unsupported bore, jet or telemetry layout");
  const body=port?.fit(geometry,text,variant==="ambient");
  const keys=Array.from(text.matchAll(/^\s*\(preset "([^"]+)"/gm),([,name],i)=>({
    name:name!,mask:device.device_preset_mask(i),pressurePa:device.device_preset_drive(i),
  }));
  if (keys.length!==device.device_preset_count()) throw Error("Preset count mismatch");
  const edge=Number(text.match(/:edge-offset\s+([\d.]+)mm/)?.[1])/1000;
  const turbulence=Number(text.match(/:turbulence-gain\s+([\d.]+)/)?.[1]);
  if (!Number.isFinite(edge+turbulence)) throw Error("Missing edge or turbulence data");
  function step({mask,pa,tongue}:Command) {
    if(port&&(!Number.isInteger(mask)||mask<0||mask>63||!port.player.body_command(mask,pa,tongue)))
      throw Error("Player refused controls");
    // The current ABI records a whole block in this instance. Archived
    // editions call trace.row above for each frame during the step.
    const at=observe&&device.device_observe_block?.();
    if(at===0)throw Error("Solver refused full-rate observation");
    const offset=device.device_step_block(mask,port?Math.max(0,pa):pa,edge,tongue,0,turbulence);
    if (!offset) throw Error("Solver refused controls");
    if(observe&&at){
      const rows=new Float32Array(device.memory.buffer,at,tick*columns);
      for(let i=0;i<tick;i++)observe(i,rows.subarray(i*columns,(i+1)*columns));
    }
    return new Float32Array(device.memory.buffer,offset,tick+columns*tick/8);
  }
  const heaps=port?[device.memory,port.player.memory]:[device.memory];
  const size=()=>heaps.reduce((n,m)=>n+m.buffer.byteLength,0);
  return {geometry,keys,step,edge,turbulence,body,
    // Capture both the instrument and the body, including the incoming
    // source and its flight time. Only portable for the same card and ABI.
    snapshot:()=>{
      const bytes=new Uint8Array(size());
      let i=0;
      for(const m of heaps){bytes.set(new Uint8Array(m.buffer),i);i+=m.buffer.byteLength;}
      return bytes;
    },
    restore:(bytes:Uint8Array)=>{
      if(bytes.byteLength!==size())throw Error("Device state size");
      let i=0;
      for(const m of heaps){
        new Uint8Array(m.buffer).set(bytes.subarray(i,i+m.buffer.byteLength));
        i+=m.buffer.byteLength;
      }
    }};
}

export function solve(voice:ReturnType<typeof instrument>, controls:Command[]) {
  const pcm=new Float32Array(controls.length*tick);
  const fields=new Float32Array(controls.length*columns);
  for (const [i,c] of controls.entries()) {
    const packet=voice.step(c);
    for(let j=0;j<tick;j++){
      const p=packet[j]!;
      if (!(Math.abs(p)<fullScalePa)) throw Error("Invalid pressure or full scale exceeded at "+(i*tick+j));
      pcm[i*tick+j]=p;
    }
    const row=packet.subarray(tick,tick+columns);
    if(row[columns-2]!==packet[0] || !row.every(Number.isFinite)) throw Error("Invalid probe packet "+i);
    fields.set(row,i*columns);
  }
  return {pcm,fields};
}
