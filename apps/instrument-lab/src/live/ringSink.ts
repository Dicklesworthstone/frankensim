// The page's side of ring.ts: a node that plays what an engine's Worker writes into `memory`.
import {loadWorkletModule} from "./liveAudio";
import {closeRing,ringMemory} from "./ring";
import worklet from "./ring.worklet.js?worker&url";

/** Whether this page may share memory between its threads. */
export const mayShare=()=>globalThis.crossOriginIsolated===true&&typeof SharedArrayBuffer==="function";

export async function createRingSink(context:AudioContext,destination:AudioNode){
  await loadWorkletModule(context,worklet);
  const memory=ringMemory();
  const node=new AudioWorkletNode(context,"fs-ring-sink",{numberOfInputs:0,numberOfOutputs:1,outputChannelCount:[1],processorOptions:{memory}});
  node.connect(destination);
  return{memory,dispose(){closeRing(memory);node.disconnect();}};
}
