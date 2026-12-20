// One continuous warm clarinet, either on the audio clock or a short
// buffered worker queue. Neither path depends on the animation clock.
// The worker bridge can stall across a view change in WebKit. Start
// after eight pages as before, then allow four more in flight. Direct
// synthesis always runs on the current quantum with no page queue.
const block=128, width=495, frames=4*block, startPages=8, bank=startPages+4;
export const probes=width+12*12;
const allocate=()=>new ArrayBuffer(4*(2*frames+probes));
const spot=block+16*width+29*block;
export function instrument({wasm,flags,support,seats,notes}){
  const api=new WebAssembly.Instance(wasm,{}).exports;
  if(!api.wind_init(flags,.5)||!api.wind_spot(-.30,Math.hypot(.29,.09)))
    throw Error("Cannot set up wind instrument");
  let effortSetting=.75,muscles;
  if(!api.wind_player(effortSetting))throw Error("Cannot initialise the player's hands");
  const relaxed=api.wind_fingering(9); // written open G
  const keys=notes.map(({index,concert,vent=0,lip})=>({
    pads:api.wind_fingering(index)|(vent?1<<(vent-1):0),lip:lip??seats[concert],concert,
    lower:concert.endsWith("3") || /^(C|D|E|F|G)#?4$/.test(concert)
  }));
  let key=keys[0],blowing=false,tract=1024,prepare=false;
  let rest=.0004,pressure=0,target=0,opening=rest,ramp=0,tongue=0,tail=0,age=0,releasing=false;
  let vibrato=false,depth=0,phase=0,bias=0;
  function play({note,breath,touch,waver,grip,lipTrim}){
    if(lipTrim!==undefined){
      if(Number.isFinite(lipTrim))bias=Math.min(30,Math.max(-30,lipTrim))*1e-6;
      return;
    }
    if(grip!==undefined){
      if(api.wind_player(grip))effortSetting=grip;
      return;
    }
    if(waver!==undefined){vibrato=waver;return;}
    const next=keys[note];
    if(next){
      // The top fingering can fall into the first register under load.
      if(next.concert==="A#5")breath=Math.min(breath,2350);
      const i=support.findIndex(level=>level>=breath),lip=next.lip;
      const u=i>0?(breath-support[i-1])/(support[i]-support[i-1]):0;
      opening=(i<0?lip.at(-1):i?lip[i-1]+(lip[i]-lip[i-1])*u:lip[0])/1e6;
      const code=next.concert==="A4"?2064:1024;
      if(code!==tract && !api.wind_voice(code))throw Error("Unknown vocal tract");
      tract=code;
      // Damping the reed through a large register crossing keeps the old
      // bore mode from sustaining a twelfth above the new fingering.
      const throatLeap=(key.concert==="A4"&&next.concert.endsWith("5"))||
        (next.concert==="A4"&&key.concert.endsWith("5"));
      const nearBreak=key.concert==="F#4"||key.concert==="G4"||key.concert==="G#4";
      const smooth=nearBreak && (next.concert==="C#5"||next.concert==="D5");
      const crossing=blowing && !smooth && (key.lower!==next.lower||throatLeap);
      if(!blowing||releasing||touch||crossing){tongue=crossing?10:6;age=0;}
      if(next!==key||!blowing||touch)prepare=crossing;
      key=next;
      target=breath;
      ramp=crossing?14:blowing?6:10;
      blowing=true;releasing=false;
    }else if(blowing)releasing=true;
  }
  let row;
  function render(buffer,size=frames,stereo=false,report=true){
    const out=buffer instanceof Float32Array?buffer:new Float32Array(buffer);
    for(let j=0;j<size;j+=block){
      // A tap may end before the tongue clears. Let the attack speak,
      // without postponing a new fingering or holding a queue of notes.
      if(releasing && age>=21){
        target=0;opening=.0004;ramp=26;tongue=0;
        blowing=releasing=false;tail=176;
      }
      // A sustained breath leans into the note then eases back. Keep
      // the same air supply across a slur, even when the keys change.
      const t=age*block/48000;
      const lean=Math.max(0,Math.min(1,(t-.14)/.72));
      const swell=prepare?Math.min(1,Math.max(0,(t-.06)/.06)):1;
      // Player gesture in the range of the aria's lip inflections.
      // Ease into the motion after the attack, respecting the measured
      // rest limits. Never shift or modulate the output waveform.
      depth+=((vibrato && blowing && t>.12?1:0)-depth)*.034;
      phase=(phase+4.5*block/48000)%1;
      const pulse=depth*Math.sin(2*Math.PI*phase);
      const effort=blowing?(target-Math.max(0,target-2225)*(1-swell))*(1+.035*Math.sin(Math.PI*lean)**2-.027*pulse):0;
      const p=tongue>6?pressure-pressure/(tongue-6):ramp?pressure+(effort-pressure)/ramp:effort;
      const lip=Math.min(.00065,Math.max(.0004,opening+(blowing?bias:0)+18e-6*pulse));
      const gap=ramp?rest+(lip-rest)/ramp:lip;
      // Let the column ring down before lifting off the last fingering.
      const pads=!blowing && tail<100 ? relaxed : key.pads;
      const ptr=api.wind_span(0,block,pads,tongue ? .2 : 0,0,block,pressure,p,rest,gap);
      if(!ptr)throw Error("Wind solver refused a gesture");
      pressure=p;rest=gap;
      if(tongue)tongue--;
      if(ramp)ramp--;
      age++;
      if(!row||ptr!==row.byteOffset||row.buffer!==api.memory.buffer)
        row=new Float32Array(api.memory.buffer,ptr,spot+block);
      for(let i=0;i<block;i++){
        out[j+i]=row[spot+i]/20;
        if(stereo)out[size+j+i]=row[i]/20;
      }
      if(!blowing&&tail)tail--;
    }
    const last=!blowing && tail===0;
    if(report||last){
      const offset=stereo?2*size:size;
      out.set(row.subarray(block+15*width,block+16*width),offset);
      // Consume each pointer before calling another export. Reapplying
      // the effort only returns the current probes, never resets a hand.
      const hand=api.wind_player(effortSetting);
      if(!muscles||muscles.buffer!==api.memory.buffer||muscles.byteOffset!==hand)
        muscles=new Float32Array(api.memory.buffer,hand,probes-width);
      out.set(muscles,offset+width);
    }
    return last;
  }
  function room(){
    // Computed image sources at a pair of omni receivers. This impulse
    // expects the solver's on-axis 50 cm signal, not the close microphone.
    const p=api.wind_stereo();
    if(!p)return;
    const n=new Float32Array(api.memory.buffer,p,1)[0];
    return new Float32Array(api.memory.buffer,p+8,2*n).slice();
  }
  return {play,render,room,active:()=>blowing||tail>0};
}

if(typeof registerProcessor==="function"){
  registerProcessor("tosca-reed",class extends AudioWorkletProcessor {
    constructor({processorOptions}){
      super();
      this.engine=instrument(processorOptions);
      this.port.onmessage=({data})=>this.engine.play(data);
      this.samples=new Float32Array(2*block+probes);
      this.index=block;
      this.count=0;
    }
    process(_,outputs){
      const close=outputs[0][0],axis=outputs[1][0];
      for(let i=0;i<close.length;i++){
        if(this.index===block){
          if(!this.engine.active())return true;
          const report=++this.count%12===0;
          const last=this.engine.render(this.samples,block,true,report);
          if(last||report)this.port.postMessage(this.samples.subarray(2*block));
          this.index=0;
        }
        close[i]=this.samples[this.index];
        axis[i]=this.samples[block+this.index++];
      }
      return true;
    }
  });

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
      if(!this.queue.length&&!this.started)return true;
      const audio=outputs[0][0],axis=outputs[1][0];
      for(let pos=0;pos<audio.length;){
        if(!this.started && this.queue.length<startPages && !this.queue.some(p=>p.last))return true;
        const page=this.queue[0];
        if(!page){
          this.started=false;
          this.port.postMessage("late");
          return true;
        }
        this.started=true;
        const n=Math.min(audio.length-pos,frames-this.index);
        for(let i=0;i<n;i++){
          audio[pos]=page.data[this.index];
          axis[pos++]=page.data[frames+this.index++];
        }
        if(this.index===frames){
          this.index=0;
          this.queue.shift();
          if(page.last||page.report){
            const row=page.data.slice(2*frames);
            this.port.postMessage(row,[row.buffer]);
          }
          if(page.last)this.started=false;
          this.input.postMessage(page.data.buffer,[page.data.buffer]);
        }
      }
      return true;
    }
  });
}else if(typeof self!=="undefined"){
  self.onmessage=({data:config})=>{
    // Time a disposable voice outside the audio thread. Leave headroom
    // for the stereo convolver and host mixer. This measures throughput,
    // not a guarantee that every callback will meet its deadline.
    const trial=instrument(config),impulse=trial.room();
    let direct=config.mode==="direct";
    if(config.mode==="auto"){
      const scratch=new Float32Array(2*block+probes);
      trial.play({note:0,breath:2400});
      for(let i=0;i<12;i++)trial.render(scratch,block,true,false);
      const start=performance.now(),n=64;
      for(let i=0;i<n;i++){
        if(i===n/2)trial.play({note:6,breath:2400});
        trial.render(scratch,block,true,false);
      }
      direct=performance.now()-start<.80*n*block/48;
    }
    self.postMessage({direct,impulse},impulse?[impulse.buffer]:[]);
    if(direct)return;
    const engine=instrument(config),output=config.port;
    const pool=Array.from({length:bank},allocate);
    let serial=0;
    function pump(){
      while(pool.length && engine.active()){
        const buffer=pool.pop(),report=++serial%6===0;
        const last=engine.render(buffer,frames,true,report);
        output.postMessage({data:new Float32Array(buffer),last,report},[buffer]);
      }
    }
    output.onmessage=({data})=>{pool.push(data);pump();};
    self.onmessage=({data})=>{engine.play(data);pump();};
  };
}
