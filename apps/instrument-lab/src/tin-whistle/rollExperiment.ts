import {instrument,solve} from "./take.ts";
import type {Command,Note} from "./jig.ts";
import {fingerLead} from "./piper.ts";

export type Stroke={mode:"written"|"straight"|"lift"|"tap"|"pair";cut:number;strike:number;width:number};

// Begin one second into the uninterrupted performance, before the
// pickup. Use the second packet's *commands* only. Restoring its
// checkpoint would silently undo the listener's first finger movement.
export function rollExperiment(wasm:WebAssembly.Module,card:string,packets:ArrayBuffer[],
    note:Note,stroke:Stroke){
  const v=instrument(wasm,card,"breath");
  const s=note.start,e=note.end,len=e-s;
  if(note.name!=="G6"||note.mask!==7||![s,e].every(Number.isInteger)||s<375||e>1050||len<150||packets.length!==2)
    throw Error("Missing opening roll");
  const {mode,cut,strike,width}=stroke;
  if(!["written","straight","lift","tap","pair"].includes(mode)||
      ![cut,strike,width].every(Number.isInteger)||cut<10||cut>42||strike<55||strike>85||
      width<3||width>16)throw Error("Finger timing outside the note");
  const lift=s+Math.round(cut*len/100),tap=s+Math.round(strike*len/100);
  const commands:Command[]=[];
  for(const [p,raw] of packets.entries()){
    const data=new DataView(raw);
    const offset=data.getUint32(0,true);
    if(offset<5||offset+375*17!==raw.byteLength)throw Error("Bad roll checkpoint");
    if(!p)v.restore(new Uint8Array(raw,4,offset-4));
    for(let j=0;j<375;j++){
      const i=offset+j*17,k=375+p*375+j;
      if(k>=e){
        // Release the air in 32 ms, holding G. Let the bore ring down
        // into silence under identical conditions in every experiment.
        const last=commands[e-376]!;
        commands.push({mask:7,pa:last.pa*Math.max(0,1-(k-e+1)/12),tongue:last.tongue});
        continue;
      }
      let mask=data.getUint8(i);
      const target=k+(v.body?fingerLead:0);
      if(mode!=="written"&&k>=s&&target>=s+4&&target<e-4){
        mask=7;
        if((mode==="lift"||mode==="pair")&&target>=lift&&target<lift+width)mask=15;
        if((mode==="tap"||mode==="pair")&&target>=tap&&target<tap+width)mask=3;
      }
      commands.push({mask,pa:data.getFloat64(i+1,true),tongue:data.getFloat64(i+9,true)});
    }
  }
  const {pcm,fields}=solve(v,commands);
  return {mic:pcm,rows:fields};
}
