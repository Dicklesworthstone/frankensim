// One continuous warm clarinet, either on the audio clock or a short
// buffered worker queue. Neither path depends on the animation clock.
// Leave more headroom for score playback across a WebKit view change.
// Manual playing keeps the shorter queue. Direct synthesis always runs
// on the current quantum with no page queue.
const block=128, width=495, frames=4*block, startPages=8, bank=startPages+4, extra=14;
// The original 275 body probes retain their offsets. Each pad adds
// eight material columns (deep layer, skin, seat clearance) in metres.
export const perimeter=width+12*(12+10)+3+8;
export const oral=perimeter+12*8*3;
export const tipPeak=oral+11; // N, then contact samples out of 128
const handWidth=tipPeak+2-width;
export const travel=width+handWidth; // minimum and maximum gap in this quantum
export const probes=travel+2+4; // audio clock, intake, score frame and run
// Keep every 128-frame pose, even in buffered mode. Never present the
// last pose of a 512-frame page while playing its first quantum.
const words=2*frames+4*probes, capacity=bank+extra;
// One writer (keyboard), one reader (producer). Keep a complete ordered
// gesture, including the note-off, even while the worker is filling audio.
const strokes=["legato","portato","staccato"];
const depth=128, stride=6, header=16+depth*stride*8;
export function gestures(memory){
  const state=new Int32Array(memory,0,4),slots=new Float64Array(memory,16,stride*depth);
  let next=0;
  return {
    send(g){
      if(Atomics.load(state,2)===depth)return false;
      const i=next*stride;
      if("note" in g){
        // A release has no attack flag. Use that word for its velocity.
        slots[i]=0;slots[i+1]=g.note;slots[i+2]=g.breath;slots[i+3]=g.note<0?(g.release??-1):+g.touch;
        slots[i+4]=strokes.indexOf(g.articulation);
        slots[i+5]=g.velocity??.5;
      }else{
        slots[i]="grip" in g?1:"lipTrim" in g?2:"perform" in g?3:4;
        slots[i+1]=g.grip??g.lipTrim??g.perform??+g.waver;
      }
      next=(next+1)%depth;
      Atomics.add(state,2,1);Atomics.notify(state,0,1);
      return true;
    },
    drain(engine){
      for(let count=Atomics.load(state,2);count>0;count--){
        const i=next*stride,value=slots[i+1];
        switch(slots[i]){
          case 0:engine.play({note:value,breath:slots[i+2],touch:value>=0 && !!slots[i+3],
            articulation:strokes[slots[i+4]],velocity:slots[i+5],
            release:value<0 && slots[i+3]>=0?slots[i+3]:undefined});break;
          case 1:engine.play({grip:value});break;
          case 2:engine.play({lipTrim:value});break;
          case 3:engine.play({perform:value});break;
          case 4:engine.play({waver:value});break;
        }
        next=(next+1)%depth;
        Atomics.sub(state,2,1);
      }
    }
  };
}
// WebKit can defer MessagePort transfers during a long main-thread draw.
// On isolated pages the producer and the audio callback share the same
// bounded bank. Only the producer advances its write position and only the
// consumer advances its read position. A slot stays occupied until the
// callback has copied its final sample and probes.
function pages(memory){
  const state=new Int32Array(memory,0,3); // occupied, playing the score, gestures in transit
  const slots=Array.from({length:capacity},(_,i)=>{
    const start=header+4*i*(words+1);
    return {data:new Float32Array(memory,start,words),
      flags:new Int32Array(memory,start+4*words,1)};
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
        slot.last=slot.flags[0];
        queue.push(slot);
        index=(index+1)%capacity;
      }
    },
    release(){Atomics.sub(state,0,1);Atomics.notify(state,0,1);},
    // Dedicated worker only. A concurrent release makes the comparison
    // fail immediately. Never block the audio callback or main thread.
    wait:count=>Atomics.wait(state,0,count,5)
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
  let key=keys[0],blowing=false,tract=1024,raised=0,prepare=false;
  let rest=.0004,pressure=0,target=0,opening=rest,ramp=0,tail=0,age=0,releasing=false;
  let articulation="legato",remaining=0,duration=0,peak=0,unload=0,seal=false;
  // Player cues, in audio quanta and newtons. The muscle moves through
  // a free gap before loading the reed. Neither the time of first contact
  // nor the acoustic length of a note is prescribed here.
  function stroke(quanta,force,hold=false){
    remaining=duration=quanta*block;
    peak=force;seal=hold;
  }
  let vibrato=0,depth=0,phase=0,bias=0,releaseBlocks=26;
  const minimum=api.wind_minimum_rest();
  let cursor=-1,event=0,run=0,lastPads=relaxed;
  function play({note,breath,touch,waver,grip,lipTrim,perform,release,articulation:style,velocity}){
    if(lipTrim!==undefined){
      if(Number.isFinite(lipTrim))bias=Math.min(30,Math.max(-30,lipTrim))*1e-6;
      return;
    }
    if(grip!==undefined){
      if(api.wind_player(grip))effortSetting=grip;
      return;
    }
    if(waver!==undefined){vibrato=Math.min(1,Math.max(0,+waver||0));return;}
    if(perform && events.length && total){
      api.wind_inhale(0);
      api.wind_reach(0,0);
      cursor=event=0;run=perform;blowing=true;releasing=false;
      prepare=false;raised=remaining=unload=ramp=tail=age=depth=0;
      articulation="legato";
      return;
    }
    if(cursor>=0){
      api.wind_inhale(0);
      api.wind_reach(0,0);
      cursor=-1;age=21;
      if(!keys[note])releasing=true;
      else {blowing=false;touch=true;}
    }
    const next=keys[note];
    if(next){
      // The top fingering can fall into the first register under load.
      if(next.concert==="A#5")breath=Math.min(breath,2350);
      // A slider or breath-controller message is not a new fingering.
      // In particular, preserve the voicing set up by a register leap.
      // A stroke switch on a held key governs its eventual release.
      articulation=style??"legato";
      const shaping=next===key && blowing && !releasing && !touch;
      if(shaping && breath===target)return;
      const i=support.findIndex(level=>level>=breath),lip=next.lip;
      const u=i>0?(breath-support[i-1])/(support[i]-support[i-1]):0;
      opening=(i<0?lip.at(-1):i?lip[i-1]+(lip[i]-lip[i-1])*u:lip[0])/1e6;
      if(shaping){
        target=breath;
        ramp=Math.max(ramp,6);
        return;
      }
      // Damping the reed through a large register crossing keeps the old
      // bore mode from sustaining a twelfth above the new fingering.
      const throatLeap=(key.concert==="A4"&&next.concert.endsWith("5"))||
        (next.concert==="A4"&&key.concert.endsWith("5"));
      const nearBreak=key.concert==="F#4"||key.concert==="G4"||key.concert==="G#4";
      const smooth=nearBreak && (next.concert==="C#5"||next.concert==="D5");
      const crossing=blowing && !smooth && (key.lower!==next.lower||throatLeap);
      // Raise the tongue (Ee) for a leap from the long tube in the
      // first register. Keep the short throat-note transitions legato.
      const high=crossing && key.lower && !nearBreak && !next.lower;
      const code=next.concert==="A4"?2064:high?2048:1024;
      if(code!==tract && !api.wind_voice(code))throw Error("Unknown vocal tract");
      tract=code;
      // The raised tongue catches the upper register. Left there, it
      // holds the top notes flat, A5 by a semitone. Lower it 40 ms
      // after the seal opens. The solo's player waits 120 ms.
      raised=high?31:0;
      // A transfer between two loaded paddles needs unloading and a
      // lateral stroke before the next attack. Keep the breath moving
      // behind the tongue while the index rolls across.
      // The little fingers alternate on the low notes. Only the
      // unduplicated side banks need the same digit on both touches.
      const lever=(mask,bank)=>bank.find(id=>(mask>>>(id-1))&1);
      const transfer=blowing && [[21,20],[17,12]].some(bank=>{
        const from=lever(key.pads,bank),to=lever(next.pads,bank);
        return from && to && from!==to;
      });
      // Seat the hand before the tongue releases, including the extra
      // travel across the register break. Rearticulation in place has
      // no hand preparation. One quantum is 2.67 ms.
      const change=next!==key;
      if(!blowing||releasing||touch||crossing||transfer||articulation!=="legato"){
        const strength=Number.isFinite(velocity)?Math.min(1,Math.max(0,velocity)):.5;
        // Seal the reed while seating a new hand or unloading a paddle.
        // Otherwise keep the air moving underneath the tongue.
        const seat=crossing?(next.lower?12:16):transfer?20:!blowing||releasing&&change?12:0;
        unload=transfer&&!crossing?0:Math.max(0,seat-6);
        if(seat)stroke(seat,.2,true);
        else if(articulation==="staccato")stroke(24,.12+.08*strength);
        else if(articulation==="portato")stroke(18,.035+.035*strength);
        else stroke(7,.12+.08*strength);
        age=0;
      }
      if(next!==key||!blowing||touch)prepare=crossing;
      key=next;
      target=breath;
      ramp=crossing?14:blowing?6:10;
      blowing=true;releasing=false;
    }else if(blowing){
      // MIDI key-up speed shapes how quickly the player lets the air
      // out of the note. Other gestures keep their original release.
      releaseBlocks=Number.isFinite(release)?Math.round(26*(1.5-Math.max(0,Math.min(1,release)))):26;
      releasing=true;
    }
  }
  // Split at every command, including ones inside an audio quantum.
  // Pressure and lip ramps retain their absolute 40 Hz gesture clock.
  function aria(){
    let start=0,ptr=0;
    while(start<block){
      const frame=cursor+start;
      while(events[event+1]?.at<=frame)event++;
      const {at,inhale,reach,index,close,open=0,tongue,tract:code,p,q,a,b}=events[event];
      if(reach && frame===at && !api.wind_reach(reach&15,reach>>4))
        throw Error("Wind solver refused the reach at "+frame);
      if(inhale && frame===at && !api.wind_inhale(inhale))
        throw Error("Wind solver refused the intake at "+frame);
      if(code!==tract && !api.wind_voice(code))throw Error("Unknown vocal tract");
      tract=code;
      const end=Math.min(block,(events[event+1]?.at??total)-cursor);
      const lo=Math.max(minimum,Math.min(.00065,a+bias));
      const hi=Math.max(minimum,Math.min(.00065,b+bias));
      lastPads=(api.wind_fingering(index)|open)&~close;
      ptr=api.wind_span(start,end,lastPads,tongue,frame%1200,1200,p,q,lo,hi);
      if(!ptr)throw Error("Wind solver refused the score at "+frame);
      const u=((frame%1200)+end-start)/1200;
      rest=lo+(hi-lo)*u;pressure=p+(q-p)*u;
      start=end;
    }
    cursor+=block;
    if(cursor===total){api.wind_reach(0,0);blowing=false;cursor=-1;}
    return ptr;
  }
  function manual(){
      // A tap may end before the tongue clears. Let the attack speak,
      // without postponing a new fingering or holding a queue of notes.
      if(releasing && age>=21 && !remaining){
        target=0;opening=.0004;ramp=releaseBlocks;
        if(articulation==="staccato"){
          ramp=Math.round(ramp/2);
          stroke(ramp+4,.14);
        }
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
      depth+=((blowing && t>.12?vibrato:0)-depth)*.034;
      phase=(phase+4.5*block/48000)%1;
      const pulse=depth*Math.sin(2*Math.PI*phase);
      const effort=blowing?(target-Math.max(0,target-2225)*(1-swell))*(1+.035*Math.sin(Math.PI*lean)**2-.027*pulse):0;
      const p=unload?pressure-pressure/unload:ramp?pressure+(effort-pressure)/ramp:effort;
      const lip=Math.min(.00065,Math.max(.0004,opening+(blowing?bias:0)+18e-6*pulse));
      const gap=ramp?rest+(lip-rest)/ramp:lip;
      // Let the column ring down before lifting off the last fingering.
      const pads=blowing ? key.pads : tail<100 ? relaxed : lastPads;
      lastPads=pads;
      // Sample a smooth tongue gesture every millisecond, as in the
      // score. Keep the pressure and jaw ramps on their original clock.
      let ptr=0;
      for(let start=0;start<block;){
        const elapsed=duration-remaining;
        const step=remaining&&!seal?Math.min(48-elapsed%48,block-start):block;
        // The blade of the tongue has finite inertia, including when
        // the request to hold a seal ends.
        const sample=elapsed-elapsed%48;
        const middle=(sample+Math.min(sample+48,duration))*.5;
        const force=!remaining?0:seal?peak:peak*Math.sin(Math.PI*middle/duration)**2;
        ptr=api.wind_span(start,start+step,pads,force,start,block,pressure,p,rest,gap);
        if(!ptr)throw Error("Wind solver refused a gesture");
        if(remaining)remaining-=step;
        start+=step;
      }
      pressure=p;rest=gap;
      if(raised && !--raised){
        if(!api.wind_voice(1024))throw Error("Unknown vocal tract");
        tract=1024;
      }
      if(unload)unload--;
      else if(ramp)ramp--;
      age++;
      return ptr;
  }
  let row;
  const active=()=>blowing||tail>0;
  // The acoustic tail can finish during a quiet inspiration. Keep
  // stepping the same pump until its reserve is within 1 mL of full.
  // A new gesture takes over immediately, without resetting the lungs.
  const needsRender=()=>active() || (muscles!==undefined && muscles[267]<.004999);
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
      const base=stereo?2*size:size;
      const history=out.length>=base+size/block*probes;
      if(!history && j+block<size)continue;
      if(!report && (blowing||tail))continue;
      const offset=base+(history?j/block*probes:0);
      out.set(row.subarray(block+15*width,block+16*width),offset);
      // A single animation pose undersamples even a low note. Keep the
      // range of all sixteen measured openings for the contact timeline.
      let lo=Infinity,hi=-Infinity;
      for(let k=block+2;k<block+16*width;k+=width){
        lo=Math.min(lo,row[k]);hi=Math.max(hi,row[k]);
      }
      out[offset+travel]=lo;out[offset+travel+1]=hi;
      // Consume each pointer before calling another export. Reapplying
      // the effort only returns the current probes, never resets a hand.
      const hand=api.wind_player(effortSetting);
      if(!muscles||muscles.buffer!==api.memory.buffer||muscles.byteOffset!==hand)
        muscles=new Float32Array(api.memory.buffer,hand,handWidth);
      out.set(muscles,offset+width);
      out[offset+probes-4]=0; // stamped by the consumer
      out[offset+probes-3]=api.wind_inflow();
      out[offset+probes-2]=cursor;
      out[offset+probes-1]=run;
    }
    return !needsRender();
  }
  function room(){
    // Computed image sources at a pair of omni receivers. This impulse
    // expects the solver's on-axis 50 cm signal, not the close microphone.
    const p=api.wind_stereo();
    if(!p)return;
    const n=new Float32Array(api.memory.buffer,p,1)[0];
    return new Float32Array(api.memory.buffer,p+8,2*n).slice();
  }
  return {play,render,room,active,needsRender,performing:()=>cursor>=0};
}

if(typeof registerProcessor==="function"){
  registerProcessor("tosca-reed",class extends AudioWorkletProcessor {
    constructor({processorOptions}){
      super();
      this.engine=instrument(processorOptions);
      this.port.onmessage=({data})=>this.engine.play(data);
      this.samples=new Float32Array(2*block+probes);
      this.index=block;
    }
    process(_,outputs){
      const close=outputs[0][0],axis=outputs[1][0];
      for(let i=0;i<close.length;i++){
        if(this.index===block){
          if(!this.engine.needsRender())return true;
          this.engine.render(this.samples,block,true);
          this.index=0;
        }
        close[i]=this.samples[this.index];
        axis[i]=this.samples[block+this.index++];
        if(this.index===block){
          this.samples[this.samples.length-4]=currentTime+(i+1)/48000;
          this.port.postMessage(this.samples.subarray(2*block));
        }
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
        const n=Math.min(audio.length-pos,block-this.index%block);
        for(let i=0;i<n;i++){
          audio[pos]=page.data[this.index];
          axis[pos++]=page.data[frames+this.index++];
        }
        if(this.index%block===0){
          const end=2*frames+this.index/block*probes;
          const row=page.data.slice(end-probes,end);
          row[probes-4]=currentTime+pos/48000;
          this.port.postMessage(row,[row.buffer]);
        }
        if(this.index===frames){
          this.index=0;
          this.queue.shift();
          if(page.last)this.started=false;
          if(this.shared)this.shared.release();
          else this.input.postMessage(page.data.buffer,[page.data.buffer]);
        }
      }
      return true;
    }
  });
}else if(typeof self!=="undefined" && typeof document==="undefined"){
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
        trial.render(scratch,block,true);
      }
      direct=performance.now()-start<.80*n*block/48;
    }
    const shared=!direct && self.crossOriginIsolated && typeof SharedArrayBuffer==="function"
      ?new SharedArrayBuffer(header+4*capacity*(words+1)):undefined;
    self.postMessage({direct,impulse,shared},impulse?[impulse.buffer]:[]);
    if(direct)return;
    const engine=instrument(config),output=config.port;
    if(shared){
      output.close();
      const ring=pages(shared),commands=gestures(shared);
      let timer;
      function fill(){
        // WebKit can defer background timers for longer than an entire
        // bank after a camera change. Pace this worker from the reader.
        // Read gestures at each page and back off on suspension.
        let idle=0;
        for(;;){
          commands.drain(engine);
          ring.score(engine.performing());
          if(!engine.needsRender())return;
          const limit=engine.performing()?capacity:bank;
          const count=ring.size();
          if(count>=limit){
            if(++idle>40){
              timer=setTimeout(()=>{timer=undefined;fill();},25);
              return;
            }
            ring.wait(count);
            continue;
          }
          idle=0;
          const slot=ring.next();
          slot.flags[0]=engine.render(slot.data,frames,true);
          ring.publish();
        }
      }
      self.onmessage=()=>{
        if(timer!==undefined){clearTimeout(timer);timer=undefined;}
        fill();
      };
      return;
    }
    const pool=Array.from({length:capacity},()=>new ArrayBuffer(4*words));
    function pump(){
      while(pool.length>(engine.performing()?0:extra) && engine.needsRender()){
        const aria=engine.performing();
        const buffer=pool.pop();
        const last=engine.render(buffer,frames,true);
        output.postMessage({data:new Float32Array(buffer),last,aria},[buffer]);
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
