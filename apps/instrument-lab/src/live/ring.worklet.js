// Plays one channel exactly as an engine wrote it into shared memory (ring.ts): no gain, no limiter, no fade.
import {RingReader} from "./ring.ts";

registerProcessor("fs-ring-sink",class extends AudioWorkletProcessor{
  constructor(options){super();this.ring=new RingReader(options.processorOptions.memory);}
  process(_inputs,outputs){return this.ring.pull(outputs[0][0],currentFrame);}
});
