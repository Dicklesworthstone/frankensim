// Plays one or two channels exactly as the engine wrote them into shared memory (ring.ts).
import {RingReader} from "./ring.ts";

registerProcessor("fs-ring-sink",class extends AudioWorkletProcessor{
  constructor(options){super();this.ring=new RingReader(options.processorOptions.memory);}
  process(_inputs,outputs){return this.ring.pull(outputs[0][0],currentFrame,outputs[0][1]);}
});
