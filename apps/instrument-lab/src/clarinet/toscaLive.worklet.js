// One continuous warm clarinet. The worker supplies short blocks directly
// to the audio thread. A slow GPU or a busy page cannot schedule the notes.
const block=128, width=495, frames=4*block, pages=8;
const spot=block+16*width+29*block;
export function instrument({wasm,flags,support,seats,notes}){
  const api=new WebAssembly.Instance(wasm,{}).exports;
  if(!api.wind_init(flags,.5)||!api.wind_spot(-.30,Math.hypot(.29,.09)))
    throw Error("Cannot set up wind instrument");
  const keys=notes.map(({index,concert})=>({pads:api.wind_fingering(index),lip:seats[concert],concert}));
  let key=keys[0],blowing=false,tract=1024;
  let rest=.0004,pressure=0,target=0,opening=rest,ramp=0,tongue=0,tail=0,age=0;
  function play({note,breath,touch}){
    const next=keys[note];
    if(next){
      const i=support.findIndex(level=>level>=breath),lip=next.lip;
      const u=i>0?(breath-support[i-1])/(support[i]-support[i-1]):0;
      opening=(i<0?lip.at(-1):i?lip[i-1]+(lip[i]-lip[i-1])*u:lip[0])/1e6;
      const code=next.concert==="A4"?2064:1024;
      if(code!==tract && !api.wind_voice(code))throw Error("Unknown vocal tract");
      tract=code;
      if(!blowing||touch){tongue=6;age=0;}
      key=next;
      target=breath;
      ramp=blowing?6:10;
      blowing=true;
    }else{
      target=0;opening=.0004;ramp=26;tongue=0;
      blowing=false;tail=44;
    }
  }
  function render(buffer){
    const out=new Float32Array(buffer);
    for(let j=0;j<frames;j+=block){
      // A sustained breath leans into the note then eases back. Keep
      // the same air supply across a slur, even when the keys change.
      const t=age*block/48000;
      const lean=Math.max(0,Math.min(1,(t-.14)/.72));
      const effort=blowing?target*(1+.035*Math.sin(Math.PI*lean)**2):0;
      const p=ramp?pressure+(effort-pressure)/ramp:effort;
      const gap=ramp?rest+(opening-rest)/ramp:opening;
      const ptr=api.wind_span(0,block,key.pads,tongue ? .2 : 0,0,block,pressure,p,rest,gap);
      if(!ptr)throw Error("Wind solver refused a gesture");
      pressure=p;rest=gap;
      if(tongue)tongue--;
      if(ramp)ramp--;
      age++;
      const row=new Float32Array(api.memory.buffer,ptr,spot+block);
      for(let i=0;i<block;i++)out[j+i]=row[spot+i]/20;
      if(j+block===frames)out.set(row.subarray(block+15*width,block+16*width),frames);
    }
    if(!blowing)tail--;
    return !blowing && tail===0;
  }
  return {play,render,active:()=>blowing||tail>0};
}

if(typeof registerProcessor==="function"){
  registerProcessor("tosca-air",class extends AudioWorkletProcessor {
    constructor(){
      super();
      this.queue=[];
      this.index=0;
      this.started=false;
      this.port.onmessage=({data})=>{
        this.input=data;
        this.input.onmessage=({data})=>this.queue.push(data);
      };
    }
    process(_,outputs){
      const audio=outputs[0][0];
      for(let pos=0;pos<audio.length;){
        // A view change may occupy the worker soon after the attack.
        // Bank the whole pool at startup. After an underrun, also let
        // a short final tail through even if it cannot fill the queue.
        if(!this.started && this.queue.length<pages && !this.queue.some(p=>p.last))return true;
        const page=this.queue[0];
        if(!page){
          this.started=false;
          this.port.postMessage("late");
          return true;
        }
        this.started=true;
        const n=Math.min(audio.length-pos,frames-this.index);
        for(let i=0;i<n;i++)audio[pos++]=page.data[this.index++];
        if(this.index===frames){
          this.index=0;
          this.queue.shift();
          if(page.last||page.report)this.port.postMessage(page.data.slice(frames));
          if(page.last)this.started=false;
          this.input.postMessage(page.data.buffer,[page.data.buffer]);
        }
      }
      return true;
    }
  });
}else if(typeof self!=="undefined"){
  self.onmessage=({data:config})=>{
    const engine=instrument(config),output=config.port;
    // Reserve headroom for scheduling stalls while compiling the 3D
    // views. Never synthesize more than eight pages (85 ms) ahead.
    const pool=Array.from({length:pages},()=>new ArrayBuffer(4*(frames+width)));
    let serial=0;
    function pump(){
      while(pool.length && engine.active()){
        const buffer=pool.pop(),last=engine.render(buffer);
        output.postMessage({data:new Float32Array(buffer),last,report:++serial%3===0},[buffer]);
      }
    }
    output.onmessage=({data})=>{pool.push(data);pump();};
    self.onmessage=({data})=>{engine.play(data);pump();};
    self.postMessage("ready");
  };
}
