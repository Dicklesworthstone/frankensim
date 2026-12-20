// One continuous warm clarinet, either on the audio clock or a short
// buffered worker queue. Neither path depends on the animation clock.
// Leave more headroom for score playback across a WebKit view change.
// Manual playing keeps the shorter queue. Direct synthesis always runs
// on the current quantum with no page queue.
const block=128, width=495, frames=4*block, startPages=8, bank=startPages+4, extra=14;
const handWidth=12*(12+10)+3;
export const probes=width+handWidth+3; // intake flow, score frame and performance number
const words=2*frames+probes, capacity=bank+extra;
// WebKit can defer MessagePort transfers during a long main-thread draw.
// On isolated pages the producer and the audio callback share the same
// bounded bank. Only the producer advances its write position and only the
// consumer advances its read position. A slot stays occupied until the
// callback has copied its final sample and probes.
function pages(memory){
  const state=new Int32Array(memory,0,2); // occupied slots, playing the score
  const slots=Array.from({length:capacity},(_,i)=>{
    const start=4*(2+i*(words+2));
    return {data:new Float32Array(memory,start,words),
      flags:new Int32Array(memory,start+4*words,2)};
  });
  let index=0;
  return {
    size:()=>Atomics.load(state,0),
    scoring:()=>Atomics.load(state,1)!==0,
    score:on=>Atomics.store(state,1,Number(on)),
    next:()=>slots[index],
    publish(){
      index=(index+1)%capacity;
      Atomics.add(state,0,1);
    },
    collect(queue){
      const count=Atomics.load(state,0);
      while(queue.length<count){
        const slot=slots[index];
        slot.last=slot.flags[0];slot.report=slot.flags[1];
        queue.push(slot);
        index=(index+1)%capacity;
      }
    },
    release:()=>Atomics.sub(state,0,1)
  };
}
const spot=block+16*width+29*block;
export function instrument({wasm,flags,support,seats,notes,events=[],total=0}){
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
  const minimum=api.wind_minimum_rest();
  let cursor=-1,event=0,run=0,lastPads=relaxed;
  function play({note,breath,touch,waver,grip,lipTrim,perform}){
    if(lipTrim!==undefined){
      if(Number.isFinite(lipTrim))bias=Math.min(30,Math.max(-30,lipTrim))*1e-6;
      return;
    }
    if(grip!==undefined){
      if(api.wind_player(grip))effortSetting=grip;
      return;
    }
    if(waver!==undefined){vibrato=waver;return;}
    if(perform && events.length && total){
      api.wind_inhale(0);
      cursor=event=0;run=perform;blowing=true;releasing=false;
      prepare=false;tongue=ramp=tail=age=depth=0;
      return;
    }
    if(cursor>=0){
      api.wind_inhale(0);
      cursor=-1;age=21;
      if(!keys[note])releasing=true;
      else {blowing=false;touch=true;}
    }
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
  // Split at every command, including ones inside an audio quantum.
  // Pressure and lip ramps retain their absolute 40 Hz gesture clock.
  function aria(){
    let start=0,ptr=0;
    while(start<block){
      const frame=cursor+start;
      while(events[event+1]?.at<=frame)event++;
      const {at,inhale,index,close,tongue,tract:code,p,q,a,b}=events[event];
      if(inhale && frame===at && !api.wind_inhale(inhale))
        throw Error("Wind solver refused the intake at "+frame);
      if(code!==tract && !api.wind_voice(code))throw Error("Unknown vocal tract");
      tract=code;
      const end=Math.min(block,(events[event+1]?.at??total)-cursor);
      const lo=Math.max(minimum,Math.min(.00065,a+bias));
      const hi=Math.max(minimum,Math.min(.00065,b+bias));
      lastPads=api.wind_fingering(index)&~close;
      ptr=api.wind_span(start,end,lastPads,tongue,frame%1200,1200,p,q,lo,hi);
      if(!ptr)throw Error("Wind solver refused the score at "+frame);
      const u=((frame%1200)+end-start)/1200;
      rest=lo+(hi-lo)*u;pressure=p+(q-p)*u;
      start=end;
    }
    cursor+=block;
    if(cursor===total){blowing=false;cursor=-1;}
    return ptr;
  }
  function manual(){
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
      const pads=blowing ? key.pads : tail<100 ? relaxed : lastPads;
      lastPads=pads;
      const ptr=api.wind_span(0,block,pads,tongue ? .2 : 0,0,block,pressure,p,rest,gap);
      if(!ptr)throw Error("Wind solver refused a gesture");
      pressure=p;rest=gap;
      if(tongue)tongue--;
      if(ramp)ramp--;
      age++;
      return ptr;
  }
  let row;
  function render(buffer,size=frames,stereo=false,report=true){
    const out=buffer instanceof Float32Array?buffer:new Float32Array(buffer);
    for(let j=0;j<size;j+=block){
      const ptr=cursor>=0?aria():manual();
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
        muscles=new Float32Array(api.memory.buffer,hand,handWidth);
      out.set(muscles,offset+width);
      out[offset+probes-3]=api.wind_inflow();
      out[offset+probes-2]=cursor;
      out[offset+probes-1]=run;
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
  return {play,render,room,active:()=>blowing||tail>0,performing:()=>cursor>=0};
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
    constructor({processorOptions}){
      super();
      this.queue=[];
      this.index=0;
      this.started=false;
      if(processorOptions?.shared){
        this.shared=pages(processorOptions.shared);
        return;
      }
      this.port.onmessage=({data})=>{
        this.input=data;
        this.input.onmessage=({data})=>{
          // During a takeover the worker switches to a smaller bank.
          // Don't wait for more score pages than it can now supply.
          if(data==="manual"){
            for(const page of this.queue)page.aria=false;
          }else this.queue.push(data);
        };
      };
    }
    process(_,outputs){
      this.shared?.collect(this.queue);
      if(!this.queue.length&&!this.started)return true;
      const audio=outputs[0][0],axis=outputs[1][0];
      for(let pos=0;pos<audio.length;){
        if(!this.started){
          const aria=this.shared?this.shared.scoring():this.queue[0]?.aria;
          if(this.queue.length<startPages+(aria?extra:0) && !this.queue.some(p=>p.last))return true;
        }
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
          if(this.shared)this.shared.release();
          else this.input.postMessage(page.data.buffer,[page.data.buffer]);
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
    const shared=!direct && self.crossOriginIsolated && typeof SharedArrayBuffer==="function"
      ?new SharedArrayBuffer(4*(2+capacity*(words+2))):undefined;
    self.postMessage({direct,impulse,shared},impulse?[impulse.buffer]:[]);
    if(direct)return;
    const engine=instrument(config),output=config.port;
    let serial=0;
    if(shared){
      output.close();
      const ring=pages(shared);
      let timer;
      function fill(){
        // Limit each batch to the vacancies observed on entry. If the
        // reader catches up mid-batch, still yield to note-off and stop.
        const limit=engine.performing()?capacity:bank;
        for(let i=ring.size();i<limit && engine.active();i++){
          const slot=ring.next(),report=++serial%6===0;
          slot.flags[0]=engine.render(slot.data,frames,true,report);
          slot.flags[1]=report;
          ring.publish();
        }
        // Never wait on the audio thread. Sleep on the worker for less
        // than one page, yielding to gestures, and stop polling at rest.
        if(engine.active() && timer===undefined)
          timer=setTimeout(()=>{timer=undefined;fill();},4);
      }
      self.onmessage=({data})=>{
        engine.play(data);
        ring.score(engine.performing());
        fill();
      };
      return;
    }
    const pool=Array.from({length:capacity},()=>new ArrayBuffer(4*words));
    function pump(){
      while(pool.length>(engine.performing()?0:extra) && engine.active()){
        const aria=engine.performing();
        const buffer=pool.pop(),report=++serial%6===0;
        const last=engine.render(buffer,frames,true,report);
        output.postMessage({data:new Float32Array(buffer),last,report,aria},[buffer]);
      }
    }
    output.onmessage=({data})=>{pool.push(data);pump();};
    self.onmessage=({data})=>{
      const scoring=engine.performing();
      engine.play(data);
      if(scoring && !engine.performing())output.postMessage("manual");
      pump();
    };
  };
}
