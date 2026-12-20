import {Guitar,INTERVAL,STRIDE} from "./guitar-engine.js";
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
    const result=new Float32Array(STRIDE*Math.min(INTERVAL,samples-start));
    bank.solve(result.length/STRIDE,(t,row,n)=>result.set(row.subarray(0,n*STRIDE),(t-start)*STRIDE));
    postMessage({generation,index:m.index,result},[result.buffer]);
  } catch(e) {postMessage({generation,error:String(e)});}
};
