import { LiveVoice, packetSize } from './flutePlayer.mjs';

// Time a disposable voice, including probe and room sends. Require
// substantial headroom inside 128 / 48000 s for mixing and scheduling.
// Batch four calls so reduced timer precision cannot admit a slow CPU.
function fits(module,card){
  const voice=new LiveVoice(module,card),packet=new Float32Array(packetSize);
  let total=0;
  for(let i=0;i<16;i++){
    if(i===0||i===8)voice.play({key:i?76:69,breath:1,vibrato:.5});
    const start=performance.now();
    for(let j=0;j<4;j++)voice.fill(packet);
    const elapsed=performance.now()-start;
    // The first 16 blocks include Wasm tier-up on some browsers.
    if(elapsed>20)return false;
    if(i<4)continue;
    if(elapsed<=0||elapsed>7)return false;
    total+=elapsed;
  }
  return total<=64; // At most half of the 48 measured quanta's budget.
}

// One producer, one consumer. Publish a slot only after writing its
// samples and probes. Where isolation isn't available transfer the
// same slots directly between the worker and the audio worklet.
const pool=[];
let player,port,count,back=0;
function pump(){
  // Slot 0 counts published packets. Slot 1 counts posted gestures.
  // Sleep only on the dedicated worker. Yield to its event loop when
  // input is due, including during a suspended audio context.
  while(!player.resting && (count?Atomics.load(count,1)===0:pool.length)){
    if(count&&Atomics.load(count,0)===pool.length){
      Atomics.wait(count,0,pool.length,32);
      continue;
    }
    const packet=count?pool[back]:pool.pop();
    player.fill(packet);
    if(count){
      back=(back+1)%pool.length;
      Atomics.add(count,0,1);
    }else port.postMessage(packet,[packet.buffer]);
  }
}
self.onmessage=({data})=>{
  if(data.module){
    if(data.mode==='direct'||(data.mode!=='buffered'&&fits(data.module,data.card))){
      self.postMessage('direct');
      return;
    }
    player=new LiveVoice(data.module,data.card);
    port=data.port;
    if(data.ring){
      count=new Int32Array(data.ring,0,2);
      for(let i=0;i<data.blocks;i++)pool.push(new Float32Array(data.ring,8+i*4*packetSize,packetSize));
    }else{
      for(let i=0;i<data.blocks;i++)pool.push(new Float32Array(packetSize));
      port.onmessage=({data})=>{pool.push(data);pump();};
    }
    self.postMessage('ready');
    return;
  }
  if(count)Atomics.sub(count,1,1);
  player.play(data);
  pump();
};
