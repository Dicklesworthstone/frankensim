// New solves can link the pressure supply and optional full-rate observer
// directly. Only the archived edition needs WABT to expose these two ports.
// The published Rust ABI records i%8==0 in slot i/8. Visit the same readout
// after *every* call to sample(), copying each row before the slot is reused.
// No changes inside sample(), its inputs, or the audio path. Reject an
// unfamiliar compiler output rather than guessing at local numbers.
import {execFileSync} from "node:child_process";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {linkDevice} from "../../../tools/aeroacoustic/device.mjs";
import {connect,packPlayer} from "./flue-boundary.mjs";

// Use one coupled device for the performance, live play and full-rate
// observations. The supply build can be substituted for a controlled
// comparison, retaining exactly the embedded player and checkpoint ABI.
export function playingDevice(){
  const wasm=readFileSync(new URL("../src/coveredDuct.wasm",import.meta.url));
  if(!process.env.AEROACOUSTIC_SUPPLY_WASM)return wasm;
  const players=WebAssembly.Module.customSections(new WebAssembly.Module(wasm),"wind-player");
  if(players.length!==1)throw Error("Expected one pressure supply player");
  return deviceBytes(wasm,Buffer.from(players[0]),true);
}

export function microscope(wasm){
  return deviceBytes(wasm,null,true);
}
export function deviceBytes(wasm,player,trace=false,options=process.env){
  const supply=options.AEROACOUSTIC_SUPPLY_WASM;
  if(player&&supply){
    const device=readFileSync(supply);
    // Both roles restore the same linear memories from a checkpoint.
    linkDevice(device,player,true);
    return packPlayer(device,player);
  }
  if(createHash("sha256").update(wasm).digest("hex")!==
     "cfaee07afe41218acefcdc3eb7202020ccbbd4443c17e03c03c0442f2d3dd5bf"){
    linkDevice(wasm,player,trace||Boolean(player));
    return player?packPlayer(wasm,player):wasm;
  }
  const run=(command,args,input)=>execFileSync(command,args,{input,maxBuffer:16<<20});
  const raw=run("wasm2wat",["-"],wasm).toString();
  const wat=player?connect(raw):raw;
  const output=run("wat2wasm",["-","-o","-"],trace?observe(wat):wat);
  return player?packPlayer(output,player):output;
}
function observe(wat){
  const start=wat.indexOf("  (func $device_step_block ");
  const end=wat.indexOf("\n  (func ",start+1);
  if(start<0||end<0)throw Error("No device step");
  const lines=wat.slice(start,end).split("\n");
  function locate(sequence){
    const matches=lines.flatMap((_,j)=>sequence.every((s,i)=>lines[j+i]?.trim()===s)?[j]:[]);
    if(matches.length!==1)throw Error("Unrecognised telemetry loop");
    return matches[0];
  }
  const gate=locate(["local.get 53","i32.const 7","i32.and","br_if 0 (;@23;)"]);
  const last=locate(["local.get 1","f32.demote_f64","f32.store","end","local.get 53","i32.const 1"]);
  if(last<=gate||!lines.slice(gate,last).some(s=>s.trim()==="local.tee 56"))
    throw Error("Missing 166-column write");
  // Local 53 is the frame number, local 56 the base of this probe row.
  lines[gate+1]="i32.const 0";
  lines.splice(last+3,0,"local.get 53","local.get 56","call $observe");
  const insert=wat.indexOf("\n  (func ");
  if(insert<0||insert>=start)throw Error("Missing module header");
  return wat.slice(0,insert)+'\n  (import "trace" "row" (func $observe (param i32 i32)))'+
    wat.slice(insert,start)+lines.join("\n")+wat.slice(end);
}
