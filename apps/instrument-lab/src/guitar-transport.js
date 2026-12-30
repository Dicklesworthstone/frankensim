import {Guitar,RATE,STRIDE,SECTION,INTERVAL,PA_FULL_SCALE,STUDIO,HALL,baseName,liveAssembly,replayAssembly} from "./guitar-engine.js";
import {at,moment,PACKET,ROW_AT,SECTION_AT,width,traceAt} from "./guitar-pages.js";
import liveURL from "./guitar-live.js?worker&url";
import {playAsMusic} from "./live/liveAudio";
import {insistOn} from "./insist";

export const channels=[0,1,2,STUDIO,HALL];
const HISTORY=16*PACKET;
const packaged=typeof __GUITAR_BASE__==="string";
export const dataURL=packaged?__GUITAR_BASE__:"./data/guitar/";
// A lost line is waited out. A copy that `make` cannot use is fetched again.
const read=(name,make,signal)=>insistOn(dataURL+name,make,signal);
export const readProgram=()=>read("guitar.wasm",file=>WebAssembly.compile(file));
export const readInstruments=()=>readJSON(packaged?"instruments.json":"assembly.json");

const readJSON=(file,signal)=>read(file,async bytes=>{
  try{return JSON.parse(new TextDecoder().decode(bytes));}
  catch{throw Error("Could not read "+file);}
},signal);
async function soundbox(bank,vertices,signal){
  if(!bank.response){
    // Older published assemblies split out the room paths alone.
    return typeof bank.arrivals==="string"?{arrivals:await readJSON(bank.arrivals,signal)}:null;
  }
  const {modes,shapes,air,arrivals}=await readJSON(bank.response,signal)??{};
  // The plate and air views project the first sixteen modes on this mesh.
  const field=rows=>Array.isArray(rows)&&rows.length>=16&&rows.every(r=>r?.length===vertices);
  if(!field(shapes)||!field(air)||!Array.isArray(modes)||!arrivals)
    throw Error("Incomplete soundbox data in "+bank.response);
  return {modes,shapes,air,arrivals};
}

// One page = one second of solved acoustic and mechanical samples.
// Page seeks start from the exact physical state, including wall travel,
// dampers, partial nail strokes and the motion of unplayed strings.
class Pages {
  constructor(module,assembly,notify,fail){
    this.module=module;this.a=assembly;
    this.pages=new Map();
    this.pending=new Map();
    this.version=0;
    this.notify=notify;this.fail=fail;
  }
  // `choice` ends the downloads when the listener has chosen again.
  async open(version,assembly,clock,choice){
    const name=baseName(version);
    const bank=name==="gold"?assembly.gold:assembly.wood;
    const count=Math.ceil(assembly.player.samples/INTERVAL);
    const pack=packaged?__GUITAR_PACK__:count;
    const group=i=>Math.floor(i/pack)*pack;
    const fetchGroup=(first,signal)=>packaged?
      read(version+"."+pack+"."+first+".bin",packed=>
        new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(),signal):
      read(version+".bin",async bytes=>bytes,signal);
    const at=Math.floor(clock.current()/INTERVAL);
    const file=assembly.scores?.[version]??version+".json";
    // Holding just the active score also avoids a second JSON parse
    // when switching finishes. Do not retain a bank of old gestures.
    const [opening,commands,response]=await Promise.all([
      fetchGroup(group(at),choice),
      !packaged?null:file===this.scoreFile?this.a.commands:readJSON(file,choice),
      soundbox(bank,assembly.vertices.length,choice)
    ]);
    // Validate on a private copy. A failed switch must leave both the
    // playing body and the next attempt's download intact.
    if(response){
      const body=name==="gold"?"gold":"wood";
      assembly={...assembly,[body]:{...bank,...response}};
    }
    if(packaged){
      if(!Array.isArray(commands)||!commands.length)throw Error("Missing performance in "+file);
      assembly={...assembly,commands};
    }
    const score=replayAssembly(assembly,name);
    const replay=new Guitar(this.module,score,name);
    const size=replay.state.byteLength;
    const checked=(first,buffer)=>{
      if(buffer.byteLength!==size*Math.min(pack,count-first))
        throw Error("Incomplete "+version+" checkpoints at "+first+" s");
      return new Uint8Array(buffer);
    };
    // Keep the old instrument playing until the new cursor and its
    // immediate neighbours are ready, even if it crossed a group boundary.
    const primed=new Map([[group(at),checked(group(at),opening)]]);
    for(;;){
      const i=Math.floor(clock.current()/INTERVAL);
      const next=[i,i+1];
      if(clock.playing)next.push(i+2,i+3,Math.floor((clock.loop?.[0]??-INTERVAL)/INTERVAL));
      const missing=new Set(next.filter(k=>k>=0&&k<count).map(group).filter(k=>!primed.has(k)));
      if(!missing.size)break;
      await Promise.all([...missing].map(async k=>primed.set(k,checked(k,await fetchGroup(k,choice)))));
    }
    choice?.throwIfAborted();
    const worker=new Worker(new URL("./guitar-worker.js",import.meta.url),{type:"module"});
    if(response)Object.assign(bank,response,{response:undefined});
    this.scoreFile=file;
    const generation=++this.version;
    this.worker?.terminate();
    this.worker=worker;
    this.line?.abort();
    const {signal}=this.line=new AbortController();
    this.a=assembly;
    this.replay=replay;
    for(const callback of this.pending.values())callback(null);
    this.pages.clear();this.pending.clear();
    const abort=e=>{
      if(this.version!==generation)return;
      for(const callback of this.pending.values())callback(null);
      this.pending.clear();worker.terminate();this.worker=null;
      this.fail(e);
    };
    worker.onerror=e=>abort(Error(e.message||"The solver did not start."));
    worker.onmessage=({data:d})=>{
      if(d.generation!==this.version)return;
      if(d.error){abort(Error(d.error));return;}
      const page={...d.result,buffers:new Map()};
      this.pages.set(d.index,page);
      while(this.pages.size>5)this.pages.delete(this.pages.keys().next().value);
      this.pending.get(d.index)?.(page);
      this.pending.delete(d.index);
      this.notify(d.index);
    };
    // The replay instance has copied its card to WASM. Transfer the
    // original buffer to the solver instead of packing a second copy.
    worker.postMessage({module:this.module,assembly:score,name,generation},[score.wood.packed.buffer]);
    const sent=new Set();
    const send=(first,piece)=>{
      if(this.version===generation)worker.postMessage({generation,first,piece},[piece.buffer]);
    };
    for(const [first,piece] of primed){sent.add(first);send(first,piece);}
    this.provide=index=>{
      const first=group(index);
      if(sent.has(first))return;
      sent.add(first);
      fetchGroup(first,signal).then(b=>send(first,checked(first,b))).catch(e=>{
        if(this.version!==generation)return;
        // These seconds are missing and nothing else is. The solver goes on
        // with the others, and playing here again asks for them again.
        sent.delete(first);
        let wanted=false;
        for(const [index,callback] of this.pending)if(group(index)===first){
          this.pending.delete(index);callback(null);wanted=true;
        }
        if(wanted)this.fail(Error("This part of the performance did not arrive.",{cause:e}));
      });
    };
    // On a slow line eight seconds of states take longer than the three
    // that are solved ahead. Fetch the next group while this one plays.
    this.ahead=index=>{
      const next=group(index)+pack;
      if(next<count)this.provide(next);
    };
  }
  request(index){
    if(!this.worker||index<0||index*INTERVAL>=this.a.player.samples)return null;
    const page=this.pages.get(index);
    if(page){
      this.pages.delete(index);this.pages.set(index,page);
      return page;
    }
    if(this.pending.has(index))return this.pending.get(index).promise;
    let done;
    const promise=new Promise(resolve=>{done=resolve;});
    done.promise=promise;
    this.pending.set(index,done);
    this.provide(index);
    this.worker.postMessage({generation:this.version,index});
    return promise;
  }
  at(t,ch){
    if(t<0)return 0;
    const page=this.pages.get(Math.floor(t/INTERVAL));
    return page?at(page,t,ch):NaN;
  }
  moment(t,moving){
    const page=this.pages.get(Math.floor(t/INTERVAL));
    return page?moment(this.replay,page,t,moving):null;
  }
}

export class Transport {
  constructor(module,a,redraw,fail){
    this.a=a;this.module=module;this.limit=a.player.samples;
    this.t=Math.max(0,a.player.bars[0][0]-Math.round(.24*RATE));
    this.rate=1;this.ear=HALL;this.loop=null;
    this.band=440;this.isolate=false;
    this.manual=false;this.playing=false;this.segments=[];this.revision=0;
    this.redraw=redraw;this.fail=fail;
    this.pages=new Pages(module,a,i=>{
      if(Math.abs(i-Math.floor(this.t/INTERVAL))<=1)redraw();
    },fail);
    this.history=new Float32Array(HISTORY*width);
    this.liveRow=new Float32Array(STRIDE);
    this.stamps=new Float64Array(HISTORY/PACKET);
    this.at=(t,ch)=>{
      if(this.manual){
        const i=t%HISTORY;
        if(t<0||this.stamps[Math.floor(i/PACKET)]!==t-t%PACKET)return NaN;
        return traceAt(this.history,i,ch);
      }
      return this.pages.at(t,ch);
    };
    this.traceSpan=t=>{
      if(t<0)return {end:0};
      if(this.manual){
        const i=t%HISTORY,start=t-t%PACKET;
        const traces=this.stamps[Math.floor(i/PACKET)]===start?this.history:null;
        return {traces,origin:t-i,end:start+PACKET};
      }
      const index=Math.floor(t/INTERVAL);
      return {traces:this.pages.pages.get(index)?.traces,origin:index*INTERVAL,end:(index+1)*INTERVAL};
    };
  }
  async context(){
    if(!this.ctx){
      playAsMusic();
      const made=this.ctx=new AudioContext({sampleRate:RATE,latencyHint:"interactive"});
      // A call or an alarm takes the device away and may not give it back.
      made.onstatechange=()=>{if(this.ctx===made)this.heard?.(made.state==="running");};
    }
    const ctx=this.ctx;
    if(ctx.sampleRate!==RATE)throw Error("This studio needs a 48 kHz audio context.");
    if(this.monitor?.input.context!==ctx){
      // Listening aid downstream of both players. Leave the buffers,
      // live pressure and FFT untouched, including when a band is soloed.
      const input=ctx.createGain(),dry=ctx.createGain(),wet=ctx.createGain();
      const filter=ctx.createBiquadFilter();
      filter.type="bandpass";filter.Q.value=4;
      dry.gain.value=this.isolate?0:1;wet.gain.value=this.isolate?1:0;
      input.connect(dry).connect(ctx.destination);
      input.connect(filter).connect(wet).connect(ctx.destination);
      this.monitor={input,dry,wet,filter};
    }
    this.listen(this.band,this.isolate);
    if(ctx.state!=="running")await ctx.resume();
    return ctx;
  }
  // A finger on a string starts the sound again after an interruption.
  wake(){
    if(this.live&&this.ctx.state!=="running")this.ctx.resume().catch(()=>{});
  }
  listen(hz,on){
    const toggle=this.isolate!==on;
    this.band=hz;this.isolate=on;
    if(!this.ctx||this.monitor?.input.context!==this.ctx)return;
    const {filter,dry,wet}=this.monitor,now=this.ctx.currentTime;
    // The cursor is in score Hz. Slow replay lowers the audible pitch.
    filter.frequency.setTargetAtTime(hz*(this.manual?1:this.rate),now,.008);
    if(toggle)for(const [param,to] of [[dry.gain,on?0:1],[wet.gain,on?1:0]]){
      const from=param.value;
      param.cancelScheduledValues(now);
      param.setValueAtTime(from,now);
      param.linearRampToValueAtTime(to,now+.008);
    }
  }
  get buffering(){
    return this.playing&&!this.slow&&!this.segments.length;
  }
  current(){
    if(!this.playing)return this.t;
    if(this.slow){
      const {from,start,inspection}=this.slow;
      const rate=inspection?.speed??this.rate;
      const tick=from+Math.floor((performance.now()-start)*rate*RATE/1000);
      // A silent, one-shot excursion has its own bounds. It can straddle
      // a bar line without changing the listener's loop or playback rate.
      if(inspection){
        if(tick<inspection.end)return this.t=tick;
        this.playing=false;
        this.slow=null;
        return this.t=inspection.peak;
      }
      const [lo,hi]=this.loop??[0,this.limit];
      this.t=tick<hi?tick:this.loop?lo+(tick-hi)%(hi-lo):hi-1;
      if(!this.loop&&tick>=hi){
        this.playing=false;
        this.slow=null;
      }
      const index=Math.floor(this.t/INTERVAL);
      this.pages.request(index);
      if(this.loop&&hi-this.t<=4096)this.pages.request(Math.floor(lo/INTERVAL));
      else if(this.t%INTERVAL>INTERVAL-4096)this.pages.request(index+1);
      return this.t;
    }
    const time=this.ctx.currentTime;
    for(const part of this.segments){
      if(time<part.start)break;
      this.t=Math.min(part.end-1,part.sample+Math.floor((time-part.start)*this.rate*RATE));
    }
    return this.t;
  }
  stop(){
    this.revision++;
    this.current();
    this.playing=false;
    this.slow=null;
    for(const s of this.segments){
      s.node.onended=null;s.node.stop();s.node.disconnect();
    }
    this.segments=[];
  }
  async warm(t){
    const index=Math.floor(t/INTERVAL);
    const token=this.revision;
    await this.pages.request(index);
    if(token!==this.revision)return;
    if(t%INTERVAL<4096)this.pages.request(index-1);
    if(t%INTERVAL>INTERVAL/4)this.pages.request(index+1);
  }
  async move(t,play,inspection){
    this.stop();
    this.t=Math.max(0,Math.min(this.limit-1,Math.floor(t)));
    if(!play){await this.warm(this.t);this.redraw();return;}
    const token=this.revision;
    // At 1/400 speed advance the inspection cursor by 120 original
    // samples per second. There is no resampled audio at this speed.
    if(inspection||this.rate===.0025){
      await this.warm(this.t);
      if(inspection&&token===this.revision&&Math.floor((inspection.end-1)/INTERVAL)!==Math.floor(this.t/INTERVAL))
        await this.warm(inspection.end-1);
      if(token!==this.revision)return;
      this.slow={from:this.t,start:performance.now(),inspection};
      this.playing=true;
      this.redraw();
      return;
    }
    const ctx=await this.context();
    if(token!==this.revision)return;
    this.playing=true;
    this.redraw();
    let sample=this.t, when=0;
    const bounds=from=>{
      const end=Math.min(this.limit,from+INTERVAL-from%INTERVAL,this.loop?.[1]??this.limit);
      if(from>=end)throw Error("Empty loop interval");
      return [end,end===this.loop?.[1]?this.loop[0]:end];
    };
    // A seek may have a single sample left in the current second.
    // Solve two successors before committing to an audio start time.
    // This includes a loop wrap or a jump into a cold network group.
    const lead=[];
    for(let t=sample;lead.length<3&&t<this.limit;){
      lead.push(this.pages.request(Math.floor(t/INTERVAL)));
      t=bounds(t)[1];
    }
    await Promise.all(lead);
    if(token!==this.revision)return;
    const fill=async()=>{
      // Schedule contiguous buffers ahead on the AudioContext clock.
      // Never depend on a canvas frame or on wall-clock timers for audio.
      if(token!==this.revision||this.filling===token)return;
      this.filling=token;
      try {
        while(this.segments.length<4&&sample<this.limit&&token===this.revision){
          const [end,next]=bounds(sample);
          const page=await this.pages.request(Math.floor(sample/INTERVAL));
          if(token!==this.revision||!page)return;
          let buffer=page.buffers.get(this.ear);
          if(!buffer){
            buffer=ctx.createBuffer(1,page.length,RATE);
            const out=buffer.getChannelData(0);
            for(let j=0;j<out.length;j++)out[j]=at(page,j,this.ear)/PA_FULL_SCALE;
            page.buffers.set(this.ear,buffer);
          }
          const node=ctx.createBufferSource();
          node.buffer=buffer;node.playbackRate.value=this.rate;node.connect(this.monitor.input);
          if(!when)when=ctx.currentTime+.035;
          if(when<ctx.currentTime){
            this.underruns=(this.underruns??0)+1;
            when=ctx.currentTime+.015;
          }
          const segment={node,sample,start:when,end};
          this.segments.push(segment);
          node.onended=()=>{
            node.disconnect();
            if(token!==this.revision)return;
            const index=this.segments.indexOf(segment);
            if(index>=0)this.segments.splice(index,1);
            if(!this.segments.length&&sample>=this.limit&&this.filling!==token){
              this.t=this.limit-1;
              this.playing=false;this.redraw();
            } else fill().catch(this.fail);
          };
          node.start(when,(sample%INTERVAL)/RATE,(end-sample)/RATE);
          // The display sleeps while the worker prepares the first
          // playable page, including after a seek or an underrun.
          if(this.segments.length===1)this.redraw();
          when+=(end-sample)/(RATE*this.rate);
          sample=next;
        }
        if(!this.loop)this.pages.ahead(Math.floor(this.current()/INTERVAL));
      } finally{if(this.filling===token)this.filling=null;}
    };
    await fill();
  }
  send(message){
    if(!this.live)return;
    this.live.port.postMessage({...message,frame:Math.round(this.ctx.currentTime*RATE)+151});
  }
  async hand(on){
    this.stop();
    this.manual=on;
    if(this.live){
      this.live.port.onmessage=null;
      this.live.onprocessorerror=null;
      this.live.port.postMessage({close:true});
      this.live.disconnect();this.live=null;
    }
    if(!on){this.redraw();return;}
    const token=this.revision;
    const ctx=await this.context();
    if(!ctx.audioWorklet)throw Error("Live play needs HTTPS or localhost and an AudioWorklet.");
    if(!this.worklet){
      // The browser gives no sign of a module that stalls on its way.
      // Bring it here first; addModule() then finds it in the cache.
      await insistOn(liveURL,async()=>{});
      if(token!==this.revision)return;
      try{
        await ctx.audioWorklet.addModule(liveURL);
      }catch(e){
        // A failed fetch stays in this worklet's module map. Retrying
        // in the same context can fail without another network request.
        if(this.ctx===ctx)this.ctx=null;
        await ctx.close();
        throw e;
      }
      this.worklet=true;
    }
    if(token!==this.revision)return;
    this.liveTime=0;
    this.plan=null;
    this.section=null;
    this.stamps.fill(-1);
    const assembly=liveAssembly(this.a,this.name);
    const live=this.live=new AudioWorkletNode(ctx,"nylon",{
      numberOfInputs:0,numberOfOutputs:1,outputChannelCount:[1],
      processorOptions:{module:this.module,assembly,name:this.name,listener:this.ear}
    });
    live.onprocessorerror=()=>this.fail(Error("AudioWorklet stopped"));
    live.port.onmessage=({data:d})=>{
      if(this.live!==live)return;
      if(d.error){this.fail(Error(d.error));return;}
      // Frames and the circular history both begin on packet boundaries.
      // Stamp complete packets so a late canvas never shows an old trace
      // in the place of one the worklet skipped.
      const i=d.frame%HISTORY;
      this.stamps[i/PACKET]=d.frame;
      this.history.set(d.probes.subarray(0,ROW_AT),i*width);
      this.liveRow.set(d.probes.subarray(ROW_AT,SECTION_AT));
      this.liveTime=d.frame+PACKET-1;
      this.observe?.(d.frame,this.liveTime,this.liveRow);
      if(d.plan)this.plan=d.plan;
      this.section??=new Float32Array(SECTION);
      this.section.set(d.probes.subarray(SECTION_AT));
      live.port.postMessage({returned:d.probes},[d.probes.buffer]);
      this.redraw();
    };
    live.connect(this.monitor.input);
  }
  async load(version,a){
    // The opened bank replaces the playing one once it has solved this second
    // and the next two: the music moves on meanwhile, and move() may need one more.
    const index=Math.floor(this.current()/INTERVAL);
    if(this.playing)await Promise.all([0,1,2].map(n=>this.pages.request(index+n)));
    const replay=this.playing&&!this.slow?.inspection;
    this.stop();
    this.name=baseName(version);
    this.a=a;
    this.limit=a.player.samples;
    if(this.manual)await this.hand(true);
    else await this.move(this.t,replay);
  }
}
