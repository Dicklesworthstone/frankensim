import {Guitar,INTERVAL} from "./guitar-engine.js";
import {solvePage} from "./guitar-pages.js";
let bank, samples, states, generation;
self.onmessage=({data:m})=>{
  try {
    if(m.module) {
      generation=m.generation;
      bank=new Guitar(m.module,m.assembly,m.name);
      samples=m.assembly.player.samples;
      states=new Float64Array(m.states);
      if(states.length!==Math.ceil(samples/INTERVAL)*bank.state.length) throw Error("Incomplete solve");
      return;
    }
    if(m.generation!==generation)return;
    const start=m.index*INTERVAL;
    const off=m.index*bank.state.length;
    bank.seek(start,states.subarray(off,off+bank.state.length));
    const result=solvePage(bank,Math.min(INTERVAL,samples-start));
    postMessage({generation,index:m.index,result},[result.checkpoints.buffer,result.traces.buffer,
      result.points.buffer,result.sections.buffer]);
  } catch(e) {postMessage({generation,error:String(e)});}
};
