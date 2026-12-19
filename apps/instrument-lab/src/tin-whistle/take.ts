import {rate,tick,type Command} from "./jig.ts";

// ABI v2. This is the same Rust module used in the worklet. Nothing in the
// render path reads reference-hz. Store all pressure samples and the first
// simultaneous (not averaged) probe row in each packet.
export const fullScalePa = 2.5;
export const columns = 166;
export const headerLength = 52;
export type Variant = "breath" | "ambient";
// Performance microphone on the player's side, upstream of the window.
// Keep the original multi-aperture free-field receiver and direct noise.
export function performanceCard(card:string) {
  const original="(receiver :position (130mm 410mm 285mm)";
  if(card.split(original).length!==2) throw Error("Unexpected observer card");
  return card.replace(original,"(receiver :position (-150mm 410mm 245mm)");
}
export function instrument(module:WebAssembly.Module, text:string, variant:Variant,
  observe?:(i:number,row:Float32Array)=>void) {
  const device = new WebAssembly.Instance(module,observe?{trace:{
    row(i:number,at:number){observe(i,new Float32Array(device.memory.buffer,at,columns));}
  }}:{}).exports as {
    memory:WebAssembly.Memory;
    device_alloc:(size:number)=>number;
    device_load_fsim:(size:number, flags:number)=>number;
    device_preset_mask:(i:number)=>number;
    device_preset_drive:(i:number)=>number;
    device_preset_count:()=>number;
    device_step_block:(mask:number, drive:number, offset:number, tongue:number,
      vibrato:number, turbulence:number)=>number;
  };
  const bytes=new TextEncoder().encode(text);
  const ptr=device.device_alloc(bytes.length);
  new Uint8Array(device.memory.buffer,ptr,bytes.length).set(bytes);
  const p=device.device_load_fsim(bytes.length,variant==="ambient"?16:0);
  if (!p) throw Error("Invalid device description");
  const geometry=new Float32Array(device.memory.buffer,p,headerLength).slice();
  if (![2,rate,tick,8,columns,110,24,6].every((x,i)=>geometry[i]===x))
    throw Error("Unsupported bore, jet or telemetry layout");
  const keys=Array.from(text.matchAll(/^\s*\(preset "([^"]+)"/gm),([,name],i)=>({
    name:name!,mask:device.device_preset_mask(i),pressurePa:device.device_preset_drive(i),
  }));
  if (keys.length!==device.device_preset_count()) throw Error("Preset count mismatch");
  const edge=Number(text.match(/:edge-offset\s+([\d.]+)mm/)?.[1])/1000;
  const turbulence=Number(text.match(/:turbulence-gain\s+([\d.]+)/)?.[1]);
  if (!Number.isFinite(edge+turbulence)) throw Error("Missing edge or turbulence data");
  function step({mask,pa,tongue}:Command) {
    const offset=device.device_step_block(mask,pa,edge,tongue,0,turbulence);
    if (!offset) throw Error("Solver refused controls");
    return new Float32Array(device.memory.buffer,offset,tick+columns*tick/8);
  }
  return {geometry,keys,step,edge,turbulence,
    // The device's entire mutable state resides in this instance. A
    // checkpoint is portable only between identical card and module bytes.
    snapshot:()=>new Uint8Array(device.memory.buffer).slice(),
    restore:(bytes:Uint8Array)=>{
      if(bytes.byteLength!==device.memory.buffer.byteLength)throw Error("Device state size");
      new Uint8Array(device.memory.buffer).set(bytes);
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
