import {columns,instrument} from "./take.ts";
import {tick} from "./jig.ts";

// Use the normal one-second checkpoint. The observer never supplies
// playback audio. Every row is copied while the solver still owns it.
export function microscopePage(module:WebAssembly.Module,card:string,raw:Uint8Array,n:number){
  const input=new DataView(raw.buffer,raw.byteOffset,raw.byteLength);
  const offset=input.getUint32(0,true);
  if(!Number.isInteger(n)||n<1||n>375||offset+n*17!==raw.byteLength)
    throw Error("Invalid microscope interval");
  const rows=new Float32Array(n*tick*columns),mic=new Float32Array(n*tick);
  let frame=0;
  const v=instrument(module,card,"breath",(i,row)=>{
    if(i!==frame%tick||frame>=mic.length||row[7]!==row[151])
      throw Error("Lost jet sample");
    rows.set(row,frame*columns);
    mic[frame++]=row[164]!;
  });
  v.restore(raw.subarray(4,offset));
  for(let k=0;k<n;k++){
    const pos=offset+17*k;
    const block=v.step({mask:input.getUint8(pos),pa:input.getFloat64(pos+1,true),
      tongue:input.getFloat64(pos+9,true)});
    if(frame!==(k+1)*tick)throw Error("Incomplete sensor block");
    for(let j=0;j<tick;j++)if(block[j]!==mic[k*tick+j])throw Error("Divergent sample clock");
  }
  return {mic,rows};
}

// Crossing = change of side relative to the actual blade, never a
// threshold on microphone level. Retain the sample on the new side.
export function crossing(at:(i:number)=>Float32Array|undefined,edge:number,
  start:number,direction:number,end:number){
  for(let i=start+direction; i>0&&i<end; i+=direction){
    const a=at(i-1),b=at(i);
    if(!a||!b)break;
    if(b[5]!>0&&(a[7]!>=edge)!==(b[7]!>=edge))return i;
  }
  return -1;
}
