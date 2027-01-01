// The live engine in the audio thread of a context that plays to no speaker (host.js). One context
// holds one engine. The node puts out silence: the sound goes from worker.js to the sink of the
// page's own context, over the same port and with the same queue as from a Worker.
import './worklet-scope.js';
import { pump } from './worker.js';

registerProcessor('fs-live-engine', class extends AudioWorkletProcessor {
  constructor() {
    super();
    self.postMessage = (message, transfer) => this.port.postMessage(message, transfer);
    this.port.onmessage = (event) => self.onmessage(event);
  }

  process() {
    pump();
    return true;
  }
});
