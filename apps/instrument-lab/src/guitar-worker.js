import {Guitar,INTERVAL} from "./guitar-engine.js";
import {solvePage} from "./guitar-pages.js";
let bank, samples, states, generation, have=0, waiting=[];
// The checkpoints arrive in order. A page ahead of them waits for its own.
const ready=index=>(index+1)*bank.state.byteLength<=have;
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
      return;
    }
    if(m.generation!==generation)return;
    if(m.piece) {
      new Uint8Array(states.buffer).set(m.piece,have);
      have+=m.piece.length;
      const next=waiting.filter(ready);
      waiting=waiting.filter(index=>!ready(index));
      next.forEach(solve);
    } else if(ready(m.index))solve(m.index);
    else waiting.push(m.index);
  } catch(e) {postMessage({generation,error:String(e)});}
};
