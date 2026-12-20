import {instrument,columns} from "./take.ts";
import {tick} from "./jig.ts";
import {poseWidth} from "../windBoundary.ts";

// A second of history from a checkpoint in the *same* continuous solve.
// The packet contains only the device state and binary player commands.
// Replaying it must give every pressure and field bit from the offline run.
export function resume(voice:ReturnType<typeof instrument>,packet:Uint8Array,n:number){
  const data=new DataView(packet.buffer,packet.byteOffset,packet.byteLength);
  const offset=data.getUint32(0,true);
  if(n<1||n>375||offset+17*n!==data.byteLength)throw Error("Bad checkpoint size");
  voice.restore(packet.subarray(4,offset));
  const mic=new Float32Array(n*tick),rows=new Float32Array(n*columns*16);
  const motion=new Float32Array(voice.body?n*poseWidth*16:0);
  for(let j=0;j<n;j++){
    const i=offset+17*j;
    const block=voice.step({mask:data.getUint8(i),pa:data.getFloat64(i+1,true),tongue:data.getFloat64(i+9,true)});
    mic.set(block.subarray(0,tick),j*tick);
    rows.set(block.subarray(tick),j*columns*16);
    if(voice.body)motion.set(voice.body.pose,j*poseWidth*16);
  }
  return {mic,rows,motion};
}
