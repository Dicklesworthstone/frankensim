import {Guitar,INTERVAL} from "./guitar-engine.js";
import {solvePage} from "./guitar-pages.js";
let bank, samples, states, generation, have, waiting, ready;
function solve(index){
  const start=index*INTERVAL;
  const off=index*bank.state.length;
  bank.seek(start,states.subarray(off,off+bank.state.length));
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
      states=new Float64Array(Math.ceil(samples/INTERVAL)*bank.state.length);
      have=0;waiting=[];ready=new Uint8Array(Math.ceil(samples/INTERVAL));
      return;
    }
    if(m.generation!==generation)return;
    if(m.piece) {
      // A seek can put a later group ahead of one still in flight.
      // Only full states from this group are usable. A zero-filled
      // gap before it must never count as a solved checkpoint.
      const size=bank.state.byteLength;
      if(m.first!==undefined)have=m.first*size;
      const first=Math.floor(have/size);
      new Uint8Array(states.buffer).set(m.piece,have);
      have+=m.piece.length;
      ready.fill(1,first,Math.floor(have/size));
      const next=waiting.filter(index=>ready[index]);
      waiting=waiting.filter(index=>!ready[index]);
      next.forEach(solve);
    } else if(ready[m.index])solve(m.index);
    else waiting.push(m.index);
  } catch(e) {postMessage({generation,error:String(e)});}
};
