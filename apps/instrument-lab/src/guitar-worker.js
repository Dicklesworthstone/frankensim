import {Guitar,INTERVAL} from "./guitar-engine.js";
import {solvePage} from "./guitar-pages.js";
let bank, samples, states, generation, have, waiting, partial;
function solve(index){
  const start=index*INTERVAL;
  bank.seek(start,states[index]);
  const result=solvePage(bank,Math.min(INTERVAL,samples-start));
  postMessage({generation,index,result},[result.checkpoints.buffer,result.traces.buffer,
    result.points.buffer,result.sections.buffer]);
}
self.onmessage=({data:m})=>{
  try {
    if(m.module) {
      generation=m.generation;
      bank=new Guitar(m.module,m.assembly,m.name);
      samples=m.assembly.player.samples;
      states=new Array(Math.ceil(samples/INTERVAL));
      have=0;waiting=[];partial=null;
      return;
    }
    if(m.generation!==generation)return;
    if(m.piece) {
      // Retain the transferred group. Only a split or unaligned state
      // needs a copy. A seek past a gap must never make that gap playable.
      const size=bank.state.byteLength;
      if(m.first!==undefined){have=m.first*size;partial=null;}
      const piece=m.piece;
      if(!Number.isSafeInteger(have)||have<0||have+piece.length>states.length*size)
        throw Error("Checkpoint outside the score");
      for(let k=0;k<piece.length;){
        const index=Math.floor(have/size),offset=have%size;
        const length=Math.min(piece.length-k,size-offset),at=piece.byteOffset+k;
        if(length===size&&at%8===0){
          states[index]=new Float64Array(piece.buffer,at,bank.state.length);
        }else{
          if(!offset)partial=new Uint8Array(size);
          partial.set(piece.subarray(k,k+length),offset);
          if(offset+length===size){
            states[index]=new Float64Array(partial.buffer);
            partial=null;
          }
        }
        have+=length;k+=length;
      }
      const next=waiting.filter(index=>states[index]);
      waiting=waiting.filter(index=>!states[index]);
      next.forEach(solve);
    } else if(states[m.index])solve(m.index);
    else waiting.push(m.index);
  } catch(e) {postMessage({generation,error:String(e)});}
};
