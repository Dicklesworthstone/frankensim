import { Flutist } from './flutePlayer.mjs';

// One producer, one consumer. Publish a slot only after writing its
// samples and probes. Where isolation isn't available transfer the
// same slots directly between the worker and the audio worklet.
const pool=[];
let player,port,sources,count,timer;
let resting=true, remaining=0, block=0, back=0;
function pump(){
  while(!resting && (count?Atomics.load(count,0)<pool.length:pool.length)){
    const packet=count?pool[back]:pool.pop();
    const inspect=block++%6===0;
    player.render(128,inspect);
    packet.set(player.audio);
    packet.set(sources,256);
    if(!player.down){
      remaining-=128;
      resting=remaining<=0;
    }
    if(inspect||resting){
      packet.set(player.input.subarray(127*21),768);
      packet.set(player.probes,789);
      packet[949]=player.time;
    }else packet[949]=0;
    packet[950]=Number(resting);
    if(count){
      back=(back+1)%pool.length;
      Atomics.add(count,0,1);
    }else port.postMessage(packet,[packet.buffer]);
  }
  if(resting&&timer){clearInterval(timer);timer=undefined;}
}
self.onmessage=({data})=>{
  if(data.module){
    player=new Flutist(data.module,data.card);
    sources=new Float32Array(player.x.memory.buffer,player.x.buffer(5),512);
    if(data.ring){
      count=new Int32Array(data.ring,0,1);
      for(let i=0;i<data.blocks;i++)pool.push(new Float32Array(data.ring,4+i*3804,951));
    }else{
      for(let i=0;i<data.blocks;i++)pool.push(new Float32Array(951));
      port=data.port;
      port.onmessage=({data})=>{pool.push(data);pump();};
    }
    self.postMessage('ready');
    return;
  }
  player.gesture(data.key,data.breath,data.vibrato);
  if(data.key){
    resting=false;
    remaining=128*94;
    if(count&&!timer)timer=setInterval(pump,4);
  }
  pump();
};
